"""Single-file GLB 2.0 preview builder & cache manager for Three.js viewport."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import struct
from typing import Any, Callable, Sequence
import uuid
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from .geometry_converter import GeometryConvertResult, normalize_virtual_path
from .armor_wheel_sections import (
    WHEEL_SECTION_VEHICLES, PAGE4_WHEEL_SECTIONS, PAGE5_WHEEL_SECTIONS, PAGE6_WHEEL_SECTIONS, PAGE7_WHEEL_SECTIONS,
    PAGE8_WHEEL_SECTIONS,
    PAGE9_WHEEL_SECTIONS,
)
from .wreck_islands import WRECK_ISLAND_VEHICLES
from .wreck_placements import POSE_VEHICLES
from .texture_pipeline import _linear_to_srgb, _srgb_to_linear

ProgressCallback = Callable[[str, int, str], None]

_GLTF_MAGIC = 0x46546C67
_GLTF_VERSION = 2
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942

_COMP_DTYPE: dict[int, Any] = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}

# Pure +90 deg X rotation converting CryEngine Z-up (x, y, z) to glTF Y-up (x, z, -y).
_C_CRY_TO_GLTF = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass
class PreviewResult:
    cache_key: str
    glb_path: Path
    cached: bool
    stats: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "glb_path": str(self.glb_path),
            "cached": bool(self.cached),
            "stats": dict(self.stats),
            "warnings": list(self.warnings),
        }


def _pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + fill * (4 - rem)


def _mat4_from_list(vals: Sequence[float] | None) -> np.ndarray:
    if not vals or len(vals) != 16:
        return np.eye(4, dtype=np.float64)
    return np.array(vals, dtype=np.float64).reshape((4, 4))


def _cry_mat_to_gltf(mat_cry: np.ndarray) -> np.ndarray:
    return _C_CRY_TO_GLTF @ mat_cry @ _C_CRY_TO_GLTF.T


def _rot_only_3x3(mat: np.ndarray) -> np.ndarray:
    """Return column-normalized 3x3 rotation matrix from a 3x3 or 4x4 matrix."""
    r = np.array(mat[:3, :3], dtype=np.float64, copy=True)
    for col in range(3):
        n = float(np.linalg.norm(r[:, col]))
        if n > 1e-8:
            r[:, col] /= n
    return r


def _orthonormalize_rigid(mat: np.ndarray) -> np.ndarray:
    """Strip 3dsMax CGA dummy/bone scale from an attachment matrix while preserving position and rotation."""
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = _rot_only_3x3(mat)
    out[:3, 3] = mat[:3, 3]
    return out


def _resolve_cgf_relative_transform(
    m_root: np.ndarray,
    w_cgf: np.ndarray,
    cga_local: np.ndarray | None,
    attach_prefix: np.ndarray,
) -> np.ndarray:
    """Resolve Pattern A/B/C CGF root replacement relative to attach_prefix in glTF space."""
    r_root = _rot_only_3x3(m_root)
    r_wcgf = _rot_only_3x3(w_cgf)
    root_non_id = float(np.max(np.abs(r_root - np.eye(3)))) > 1e-3
    if not root_non_id:
        # An unreset child can repeat the CGA socket translation even with
        # identity rotation (Boxer Brimstone/Starstreak/Hybrid: exactly 0.5 m).
        # Require a source-local match, not proximity to an arbitrary world pose.
        if (cga_local is not None
                and float(np.linalg.norm(cga_local[:3, 3])) > 0.2
                and float(np.linalg.norm(w_cgf[:3, 3] - cga_local[:3, 3])) < 1e-4):
            relative = w_cgf.copy()
            relative[:3, 3] = 0.0
            return relative
        return w_cgf

    r_att = _rot_only_3x3(attach_prefix)
    r_cga = _rot_only_3x3(cga_local) if cga_local is not None else np.eye(3, dtype=np.float64)
    cga_non_id = cga_local is not None and float(np.max(np.abs(r_cga - np.eye(3)))) > 1e-3
    att_non_id = float(np.max(np.abs(r_att - np.eye(3)))) > 1e-3

    # When neither CGA parent nor attach_prefix carries rotation, the CGF root rotation
    # is the part's own intentional pose (e.g. Pereh launcher/sight, T-90M shellejector).
    if not cga_non_id and not att_non_id:
        return w_cgf

    err_root_cga = float(np.max(np.abs(r_root - r_cga)))
    err_root_att = float(np.max(np.abs(r_root - r_att)))
    err_w_cga = float(np.max(np.abs(r_wcgf - r_cga)))
    err_w_att = float(np.max(np.abs(r_wcgf - r_att)))

    min_root_err = min(err_root_cga if cga_non_id else 9.0, err_root_att if att_non_id else 9.0)
    min_w_err = min(err_w_cga if cga_non_id else 9.0, err_w_att if att_non_id else 9.0)

    # Pattern B: internal root@child chain combines to match CGA_local/attach (Boxer-CRV, Leopard2)
    # strictly closer than m_root alone.
    if min_w_err < 0.08 and min_w_err + 1e-3 < min_root_err:
        r_cancel = np.eye(4, dtype=np.float64)
        r_cancel[:3, :3] = r_cga if (cga_non_id and (not att_non_id or err_w_cga <= err_w_att)) else r_att
        return np.linalg.inv(r_cancel) @ w_cgf

    # Pattern A/C & rotated-parent unreset CGF root (e.g. T-90A hatch, ZTQ-15 era03/04,
    # BVP-M2/NM-142 missiles, CV90-Mk4 missiles, T-80UM era02): cancel ONLY m_root's rotation
    # (and translation) at unit scale so reciprocal root/child scales (e.g. ZTZ-20 0.5/2.0) stay intact.
    # Also cancel baked child translation when child w_cgf[:3,3] duplicates cga_local/attach_prefix (Type96 era01..06).
    cancel_t = m_root[:3, 3].copy()
    w_t = w_cgf[:3, 3]
    if (
        cga_local is not None
        and float(np.linalg.norm(cga_local[:3, 3])) > 0.2
        and float(np.linalg.norm(w_t - cga_local[:3, 3])) < 0.08
    ) or (
        float(np.linalg.norm(attach_prefix[:3, 3])) > 0.2
        and float(np.linalg.norm(w_t - attach_prefix[:3, 3])) < 0.08
    ):
        cancel_t = w_t.copy()
    r_root_only = np.eye(4, dtype=np.float64)
    r_root_only[:3, :3] = r_root
    r_root_only[:3, 3] = cancel_t
    return np.linalg.inv(r_root_only) @ w_cgf


def _transform_aabb_cry(mn_gltf: np.ndarray, mx_gltf: np.ndarray, m_gltf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    corners = np.array(
        [[x, y, z, 1.0] for x in (mn_gltf[0], mx_gltf[0]) for y in (mn_gltf[1], mx_gltf[1]) for z in (mn_gltf[2], mx_gltf[2])],
        dtype=np.float64,
    )
    wg = (m_gltf @ corners.T).T[:, :3]
    wc = np.stack([wg[:, 0], -wg[:, 2], wg[:, 1]], axis=1)
    return wc.min(axis=0), wc.max(axis=0)


def _is_unreset_cgf_translation(
    hull_cry_bounds: tuple[np.ndarray, np.ndarray] | None,
    mn_gltf: np.ndarray,
    mx_gltf: np.ndarray,
    m_root: np.ndarray,
    w_cgf: np.ndarray,
    attach_prefix: np.ndarray,
) -> bool:
    """Detect unreset 3dsMax node translations on R==I CGFs (e.g. K1A1 spacedstock, KF51 era26..30)."""
    if hull_cry_bounds is None:
        return False
    if float(np.linalg.norm(attach_prefix[:3, 3])) > 1e-3:
        return False
    if float(np.max(np.abs(_rot_only_3x3(m_root) - np.eye(3)))) > 1e-2:
        return False
    if float(np.max(np.abs(_rot_only_3x3(w_cgf) - np.eye(3)))) > 1e-2:
        return False
    if float(np.linalg.norm(w_cgf[:3, 3])) <= 0.30:
        return False

    h_min, h_max = hull_cry_bounds
    w_zero = w_cgf.copy()
    w_zero[:3, 3] = 0.0
    raw_min, raw_max = _transform_aabb_cry(mn_gltf, mx_gltf, attach_prefix @ w_zero)
    fits_hull = (
        raw_min[2] >= h_min[2] - 0.10
        and raw_min[0] >= h_min[0] - 0.20
        and raw_max[0] <= h_max[0] + 0.20
        and raw_min[1] >= h_min[1] - 0.20
        and raw_max[1] <= h_max[1] + 0.20
    )
    if not fits_hull:
        return False

    aft_min, aft_max = _transform_aabb_cry(mn_gltf, mx_gltf, attach_prefix @ w_cgf)
    out_of_hull = (
        (aft_min[2] < 0.05 and raw_min[2] > 0.20)
        or aft_min[2] < h_min[2] - 0.15
        or aft_min[0] < h_min[0] - 0.40
        or aft_max[0] > h_max[0] + 0.40
        or aft_min[1] < h_min[1] - 0.40
        or aft_max[1] > h_max[1] + 0.40
    )
    return bool(out_of_hull)


def _is_prebaked_world_cgf_attach(
    hull_cry_bounds: tuple[np.ndarray, np.ndarray] | None,
    mn_gltf: np.ndarray,
    mx_gltf: np.ndarray,
    m_root: np.ndarray,
    rel_w: np.ndarray,
    attach_prefix: np.ndarray,
    part_id: str = "",
    parent_node: str = "",
) -> bool:
    """Detect CGFs whose vertices are pre-baked in vehicle-world coords while attached to non-zero CGA node."""
    if hull_cry_bounds is None:
        return False
    # Tall turret-local skin decorations are not evidence of world baking.
    if parent_node.lower().startswith("turret_misc"):
        return False
    if float(np.linalg.norm(attach_prefix[:3, 3])) <= 0.5:
        return False
    if float(np.max(np.abs(_rot_only_3x3(m_root) - np.eye(3)))) > 1e-2:
        return False
    if float(np.max(np.abs(_rot_only_3x3(rel_w) - np.eye(3)))) > 1e-2:
        return False

    h_min, h_max = hull_cry_bounds
    raw_min, raw_max = _transform_aabb_cry(mn_gltf, mx_gltf, rel_w)
    raw_in_range = (
        raw_min[2] > 0.85
        and raw_max[2] <= 3.20
        and raw_min[0] >= h_min[0] - 0.50
        and raw_max[0] <= h_max[0] + 0.50
        and raw_min[1] >= h_min[1] - 0.50
        and raw_max[1] <= h_max[1] + 0.50
    )
    if not raw_in_range:
        return False

    aft_min, aft_max = _transform_aabb_cry(mn_gltf, mx_gltf, attach_prefix @ rel_w)
    is_hull_or_noeffect = "_hull" in part_id.lower() or parent_node.lower().startswith(("hull", "noeffect"))
    aft_pushed_far = (
        aft_max[2] > max(float(h_max[2]), 2.5) + 1.0
        or (is_hull_or_noeffect and raw_max[2] <= h_max[2] + 0.25 and aft_min[2] > h_max[2] + 0.50)
        or aft_max[1] > h_max[1] + 1.50
        or aft_min[1] < h_min[1] - 1.50
        or aft_max[0] > h_max[0] + 1.00
        or aft_min[0] < h_min[0] - 1.00
    )
    return bool(aft_pushed_far)


def _gltf_node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node and len(node["matrix"]) == 16:
        # glTF matrices are column-major 16 floats.
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4)).T
    m = np.eye(4, dtype=np.float64)
    if "scale" in node:
        sx, sy, sz = (float(x) for x in node["scale"][:3])
        m = np.diag([sx, sy, sz, 1.0])
    if "rotation" in node:
        qx, qy, qz, qw = (float(x) for x in node["rotation"][:4])
        r = np.eye(4, dtype=np.float64)
        r[0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
        r[0, 1] = 2.0 * (qx * qy - qz * qw)
        r[0, 2] = 2.0 * (qx * qz + qy * qw)
        r[1, 0] = 2.0 * (qx * qy + qz * qw)
        r[1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
        r[1, 2] = 2.0 * (qy * qz - qx * qw)
        r[2, 0] = 2.0 * (qx * qz - qy * qw)
        r[2, 1] = 2.0 * (qy * qz + qx * qw)
        r[2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
        m = r @ m
    if "translation" in node:
        tx, ty, tz = (float(x) for x in node["translation"][:3])
        t = np.eye(4, dtype=np.float64)
        t[:3, 3] = [tx, ty, tz]
        m = t @ m
    return m


def _read_chr_node_matrices_gltf(chr_path: Path) -> dict[str, np.ndarray]:
    """Parse 0xCCCC000B (0x823/0x824) world matrices from a .chr file in glTF Y-up."""
    out: dict[str, np.ndarray] = {}
    if not chr_path.is_file():
        return out
    data = chr_path.read_bytes()
    if len(data) < 20:
        return out
    chunks: list[tuple[int, int, int, int]] = []
    if data[:4] == b"CrCh":
        file_ver, num_chunks, table_off = struct.unpack_from("<III", data, 4)
        for i in range(num_chunks):
            off = table_off + i * 16
            if off + 16 > len(data):
                break
            ctype_lo, cver, cid, _csize, coff = struct.unpack_from("<HHiII", data, off)
            chunks.append((ctype_lo + 0xCCCBF000, cver, coff, cid))
    elif data[:7] == b"CryTek\x00":
        _ftype, file_ver, table_off = struct.unpack_from("<III", data, 8)
        if table_off + 4 > len(data):
            return out
        num_chunks = struct.unpack_from("<I", data, table_off)[0]
        step = 16 if file_ver == 0x744 else 20
        for i in range(num_chunks):
            off = table_off + 4 + i * step
            if off + step > len(data):
                break
            ctype, cver, coff, cid = struct.unpack_from("<IIIi", data, off)
            chunks.append((ctype, cver, coff, cid))
    else:
        return out

    hdr_skip = 16 if file_ver in (0x744, 0x745) else 0
    raw_nodes: dict[int, tuple[str, int, np.ndarray]] = {}
    for ctype, cver, coff, cid in chunks:
        if ctype != 0xCCCC000B or cver not in (0x823, 0x824):
            continue
        doff = coff + hdr_skip
        if doff + 148 > len(data):
            continue
        name = data[doff : doff + 64].split(b"\x00")[0].decode("utf-8", errors="replace").strip().lower()
        _obj_id, parent_id = struct.unpack_from("<2i", data, doff + 64)
        m = list(struct.unpack_from("<16f", data, doff + 84))
        lmat = np.array(
            [
                [m[0], m[4], m[8], m[12] * 0.01],
                [m[1], m[5], m[9], m[13] * 0.01],
                [m[2], m[6], m[10], m[14] * 0.01],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        raw_nodes[cid] = (name, parent_id, lmat)

    w_cache: dict[int, np.ndarray] = {}

    def resolve_w(cid: int, visiting: set[int]) -> np.ndarray:
        if cid in w_cache:
            return w_cache[cid]
        _nm, pid, lmat = raw_nodes[cid]
        if pid in raw_nodes and pid != cid and pid not in visiting:
            visiting.add(cid)
            w = resolve_w(pid, visiting) @ lmat
            visiting.remove(cid)
        else:
            w = lmat
        w_cache[cid] = w
        return w

    for cid, (name, _pid, _lmat) in raw_nodes.items():
        if name:
            out[name] = _cry_mat_to_gltf(resolve_w(cid, set()))
    return out


def _read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"GLB too short: {path}")
    magic, version, _total_len = struct.unpack_from("<III", raw, 0)
    if magic != _GLTF_MAGIC or version != _GLTF_VERSION:
        raise ValueError(f"Invalid GLB header in {path}")
    offset = 12
    gltf_json: dict[str, Any] = {}
    bin_blob = b""
    while offset + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_data = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == _CHUNK_JSON:
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN:
            bin_blob = chunk_data
    return gltf_json, bin_blob


def _read_accessor_array(gltf: dict[str, Any], bin_blob: bytes, accessor_idx: int) -> np.ndarray:
    acc = gltf["accessors"][accessor_idx]
    count = int(acc["count"])
    comp_type = int(acc["componentType"])
    acc_type = str(acc["type"])
    dtype = np.dtype(_COMP_DTYPE[comp_type]).newbyteorder("<")
    n_comp = _TYPE_COUNTS[acc_type]
    if "bufferView" not in acc:
        return np.zeros((count, n_comp) if n_comp > 1 else (count,), dtype=dtype)

    bv = gltf["bufferViews"][int(acc["bufferView"])]
    bv_offset = int(bv.get("byteOffset", 0))
    acc_offset = int(acc.get("byteOffset", 0))
    elem_bytes = dtype.itemsize * n_comp
    stride = int(bv.get("byteStride", 0)) or elem_bytes
    start = bv_offset + acc_offset

    if stride == elem_bytes:
        arr = np.frombuffer(bin_blob, dtype=dtype, count=count * n_comp, offset=start)
        return arr.reshape((count, n_comp)) if n_comp > 1 else arr.copy()

    out = np.empty((count, n_comp), dtype=dtype)
    for i in range(count):
        off = start + i * stride
        out[i] = np.frombuffer(bin_blob, dtype=dtype, count=n_comp, offset=off)
    return out if n_comp > 1 else out[:, 0]


def _encode_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()


_PROXY_PART_TOKENS = (
    "proxy",
    "physics",
    "collision",
    "nodraw",
    "decal_slot",
)
_GENERIC_MAT_NAME_RE = re.compile(r"^material(\d+)$", re.IGNORECASE)
_CREW_TOKEN_RE = re.compile(r"(?:^|[/_-])crew(?:$|[/_-]|\d)")
_ALPHA_CLIP_DOUBLE_SIDED_KEYS = ("track", "tread", "cage", "lattice", "net", "wire", "camonet")


def _extract_generic_mat_slot_index(raw_mat_name: str) -> int | None:
    m = _GENERIC_MAT_NAME_RE.match(str(raw_mat_name or "").strip())
    return int(m.group(1)) if m else None


def _is_proxy_or_collision_part(
    part_id: str,
    source_path: str,
    parent_node: str,
    category: str,
    raw_mat_names: Sequence[str] = (),
    *,
    has_real_uv: bool = False,
) -> bool:
    ident = f"{part_id} {source_path} {parent_node} {category}".lower()
    if any(tok in ident for tok in _PROXY_PART_TOKENS) or _CREW_TOKEN_RE.search(ident):
        return True
    if not has_real_uv and ("spacedstock" in ident or "armor_spaced_stock" in ident):
        return True
    for raw_name in raw_mat_names:
        low = str(raw_name or "").strip().lower()
        if not low or _GENERIC_MAT_NAME_RE.match(low):
            continue
        if any(tok in low for tok in ("proxy", "nodraw", "physics", "collision")):
            return True
    return False


def _pick_fallback_material_key(
    mat_specs: dict[str, Any],
    *,
    part_id: str,
    source_path: str,
    parent_node: str,
    category: str,
    slot_index_hint: int | None = None,
) -> str | None:
    hint = f"{part_id} {source_path} {category} {parent_node}".lower()
    want_tread = any(k in hint for k in ("tread", "track"))
    want_garage_tread = want_tread and any(k in hint for k in ("garage", "_g"))
    want_susp = any(k in hint for k in ("suspension", "wheel"))
    want_cannon = any(k in hint for k in ("cannon", "cannonbase", "gun", "mantlet", "barrel", "ordnance"))
    want_hull_explicit = "hull" in hint and "turret" not in hint
    want_turret = (
        not want_cannon
        and not want_tread
        and not want_susp
        and not want_hull_explicit
        and any(k in hint for k in ("turret", "aps", "cupola", "hatch", "optic", "sight", "radar", "mg", "launcher", "atgm"))
    )

    candidates: list[tuple[int, int, str]] = []
    for key, spec in mat_specs.items():
        shader_low = str(getattr(spec, "shader", "") or "").strip().lower()
        mat_name_low = str(getattr(spec, "material_name", "") or "").strip().lower()
        src_mtl_low = str(getattr(spec, "source_mtl", "") or "").strip().lower()
        if shader_low == "nodraw" or any(tok in mat_name_low for tok in ("proxy", "nodraw", "physics", "collision")):
            continue
        score = 100
        is_glass_or_fx = any(tok in mat_name_low for tok in ("glass", "light", "emissive", "decal", "lattice", "cloth"))
        is_spaced_mtl = "spaced_armor" in src_mtl_low or "spacedarmor" in src_mtl_low
        is_antenna_mtl = "vehicles_common" in src_mtl_low or "antenna" in src_mtl_low
        if is_glass_or_fx:
            score += 80
        if is_spaced_mtl:
            score += 50
        if is_antenna_mtl:
            score += 40

        if want_tread:
            if "track" in mat_name_low or "tread" in mat_name_low or "track" in src_mtl_low or "tread" in src_mtl_low:
                score -= 60
                is_garage_mat = "garage" in mat_name_low or "_g" in mat_name_low
                if want_garage_tread == is_garage_mat:
                    score -= 10
            elif "hull" in src_mtl_low or "hull" in mat_name_low:
                score -= 30
        elif want_susp:
            if "hull" in src_mtl_low and "hull" in mat_name_low:
                score -= 55
            elif "hull" in src_mtl_low or "wheels" in mat_name_low:
                score -= 40
        elif want_cannon:
            if "cannon" in src_mtl_low or "cannon" in mat_name_low:
                score -= 60
            elif "turret" in src_mtl_low or "turret" in mat_name_low:
                score -= 45
            elif "hull" in src_mtl_low and "hull" in mat_name_low:
                score -= 30
        elif want_turret:
            if "turret" in src_mtl_low or "turret" in mat_name_low:
                score -= 60
            elif "hull" in src_mtl_low and "hull" in mat_name_low:
                score -= 35
        else:
            if "hull" in src_mtl_low and "hull" in mat_name_low:
                score -= 60
            elif "hull" in src_mtl_low:
                score -= 40
            elif "turret" in src_mtl_low or "turret" in mat_name_low:
                score -= 25

        slot_idx = int(getattr(spec, "slot_index", 0) or 0)
        if slot_index_hint is not None and slot_idx == slot_index_hint and not is_glass_or_fx and not is_spaced_mtl and not is_antenna_mtl:
            score -= 80
        candidates.append((score, slot_idx, str(key)))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[0][2]


# Scope the one-time rebuild to changed asset families and modes. Use stable
# catalog identifiers, not pagination or the user's current filters. This is
# independent of the effective-module cache identity used by armor.
_V38_ALL = frozenset({
    "PL-01", "AMPV-30-Reaper-LV", "Stridsvagn2000", "T-15", "T-15-Kinzhal",
    "T-90M-Proryv", "Type100-CSV", "Type625E", "Type99A2", "Type99A2-BTN",
    "Type99A2-140", "XM1302", "ZTZ-20", "Abrams-AGDS", "B1Centauro120", "BMP-2M",
})
_V38_VISUAL = frozenset({"Puma", "T-14-152", "Type99B", "XK3"})
_V38_PHYSICAL = frozenset({
    "RST-V-Shadow", "TOS-1M", "Type10", "XM2001-Crusader", "ZBD-100", "ZTZ-100",
    "Msta-S", "AS21", "BMPT-72-BTN", "BMPT-72", "Boxer-CRV",
})
_SOURCE_REVISIONS_38 = {
    "intact": _V38_ALL | _V38_VISUAL | {"Leopard2-Pz87-140", "Sphinx", "Wilk-XC-8"},
    "armor": _V38_ALL | _V38_PHYSICAL,
    "wreck": _V38_ALL | _V38_VISUAL | _V38_PHYSICAL | {
        "Leopard2-Pz87-140", "T-14-BTN", "T-14", "VN20", "XM1A3", "B1Draco", "BM-Oplot", "Sphinx",
    },
}

# v39 uses the same canonical mode inputs as the resolver. A paint-only
# selection must not invalidate an unchanged armor or damaged-model cache.
_V39_ALL_MODES = frozenset({"Leopard2-Pz87-140_Hull01", "BMPT-72-BTN_Hull01", "BMPT-72_Hull01"})
_V39_APPEARANCES = {
    ("T-14_Hull01", "T-14_VictoryDay_Skin_Bundle"): {"intact"},
    ("Type99A2_Hull01", "Type99A2_CNAD2021_Skin_Bundle"): {"intact"},
    ("Type10_Hull01", "Type10_BattlePass05_Skin_Bundle"): {"intact", "wreck"},
}

# Reuse at the canonical mode/vehicle level for module-only geometry.
# Paint-specific, intact-only corrections are listed separately below.
_SOURCE_REVISIONS_40 = {
    "intact": {
        "Bulsae-6", "Challenger2-BTN", "Challenger2", "CRAB", "K-153", "BMP-Kurganets-25",
        "M1-TTB", "M8", "M8-BTN", "Merkava-IV", "Otomatic", "PzH2000", "MMEV",
        "QN-506", "T-80BVM", "T-90MS", "T-90MS-BTN", "Type99A", "ZTQ-15", "ASCOD-LT-105",
        "Khrizantema-9P157-2", "Al-Hussein",
    },
    "armor": {
        "Bulsae-6", "CRAB", "NGAFV", "BMP-Kurganets-25", "Leclerc-AZUR",
        "Leclerc-T40", "M1-TTB", "M8", "M8-BTN", "QN-506", "Type99A",
        "WPB-Anders", "ASCOD-LT-105",
    },
    "wreck": {
        "Bulsae-6", "Challenger2-BTN", "CRAB", "CV90120-Ghost", "Challenger2",
        "NGAFV", "K-153", "BMP-Kurganets-25", "Leclerc-AZUR", "Leclerc-T40",
        "Leopard2A6", "Leopard2A6-BTN", "M1-TTB", "M1A2-SEP-v2", "M1A2-SEP-v2-BTN",
        "M8", "M8-BTN", "Merkava-IV", "Otomatic", "PzH2000", "PLZ-05", "QN-506",
        "MMEV", "T-80BVM", "T-90MS", "T-90MS-BTN", "T249", "Type99A", "VT-5",
        "WPB-Anders", "ZTL-11", "ZTQ-15", "Sprut-SD-2S25", "Derivatsiya-2S38",
        "Khrizantema-9P157-2", "Al-Hussein", "AMX-10RCR", "AS-90", "ASCOD-LT-105",
    },
}
_V40_INTACT_SKINS = {
    ("Leclerc-AZUR_Hull01", "Leclerc-AZUR_BastilleDay21_Skin_Bundle"),
    ("Leopard2A6_Hull01", "Leopard2A6_DEUD2021_Skin_Bundle"),
    ("Leopard2A6_Hull01", "Leopard2A6_MadMax_Skin_Bundle"),
    ("M1A2-SEP-v2_Hull01", "M1A2-SEP-v2_War-Pig_Skin_Bundle"),
    ("T249_Hull01", "T249_Gunslinger_Skin_Bundle"),
    ("T249_Hull01", "T249_GunslingerCN_Skin_Bundle"),
}


# Tags with visible thin-sheet materials in the complete vehicle and skin catalog.
_V57_GLASS_INTACT = frozenset({
    "AFT-10_Hull01", "AMX-10P-PAC90_Hull01", "AMX-13-DCA_Hull01", "AMX-50_Hull01",
    "ASCOD-LT-105_Hull01", "Abrams-AGDS_Hull01", "Abrams-X_Hull01", "Al-Hussein_Hull01",
    "Arjun_Hull01", "B1Centauro120_Hull01", "B1Centauro155_Hull01", "B1Centauro_Hull01",
    "B1Draco_Hull01", "BM-2T-Stalker_Hull01", "BM-Oplot_Hull01", "BMD-1P_Hull01", "BMD-1_Hull01",
    "BMD-2M_Hull01", "BMD-2_Hull01", "BMP-1_Hull01", "BMP-3M-Drag125_Hull01",
    "BMP-Kurganets-25_Hull01", "BMPT-2017_Hull01", "BMPT-2025_Hull01", "BMPT_Hull01",
    "BVP-M-80A_Hull01", "BWP-2000_Hull01", "Borsuk-IFV_Hull01", "Boxer-CRV_Hull01", "C1_Hull01",
    "CATTB_Hull01", "CV90-Mk4_Hull01", "CV90105-TML_Hull01", "CV90120-Ghost_Hull01",
    "Centauro-2_Hull01", "Centurion-AVRE_Hull01", "Centurion-MK11_Hull01", "Challenger1-Falc_Hull01",
    "Challenger1_Hull01", "Challenger2-140_Hull01", "Challenger2-SFII_Hull01", "Challenger2_Hull01",
    "Derivatsiya-2S38_Hull01", "EBRC-Jaguar_Hull01", "EE-18-Sucuri-II_Hull01", "EE-T1-Osorio_Hull01",
    "EMBT_Hull01", "ERC90-F4_Hull01", "FV101-90_Hull01", "FV101-Kastet_Hull01", "FV107_Hull01",
    "FV4201-800_Hull01", "FV4201-Mk11_Hull01", "FV4201-Mk2_Hull01", "FV4201-Mk6-Promo_Hull01",
    "FV4201_Hull01", "FV510_Hull01", "FV721_Hull01", "Gepard_Hull01", "Griffin-120_Hull01",
    "Griffin-50_Hull01", "IS-7_Hull01", "K-153_Hull01", "K1A1_Hull01", "K2-BlackPanther_Hull01",
    "K21_Hull01", "KF41_Hull01", "KF51-Panther_Hull01", "KTO-Rosomak-M1_Hull01", "KTO-Rosomak_Hull01",
    "Kampfpanzer70_Hull01", "KornetEM_Hull01", "LAV-150-90_Hull01", "LAV-150_Hull01",
    "Leclerc-AZUR_Hull01", "Leclerc-Proto_Hull01", "Leopard-Cockerill_Hull01", "Leopard1_Hull01",
    "Leopard2-Pz87-140_Hull01", "Leopard2A4Evo_Hull01", "Leopard2A4Revo_Hull01",
    "Leopard2A6-BTN_Hull01", "Leopard2A6_Hull01", "Leopard2A7-140_Hull01", "Leopard2_Hull01",
    "LynxSkyranger_Hull01", "M-50_Hull01", "M-51_Hull01", "M-60T-Sabra_Hull01", "M1128Stryker_Hull01",
    "M113-ACAV_Hull01", "M113-Hellfire_Hull01", "M1A1-Storm_Hull01", "M1A1_Hull01",
    "M1A2-SEP-v2-BTN_Hull01", "M1A2-SEP-v2_Hull01", "M1A2_Hull01", "M1_Hull01", "M2020_Hull01",
    "M2Bradley-AAWS-H_Hull01", "M41_Hull01", "M551_Hull01", "M60-2000_Hull01", "M60A1_Hull01",
    "M60A2_Hull01", "M60A3-SLEP_Hull01", "M60A3_Hull01", "M60_Hull01", "M8-BTN_Hull01",
    "M8-MGM-166_Hull01", "M8_Hull01", "MBT-70_Hull01", "MMEV_Hull01", "MPF-LT_Hull01",
    "Marder-2-IFV_Hull01", "Merkava-IIB_Hull01", "Merkava-IIC_Hull01", "Merkava-IVM_Hull01",
    "Merkava-IV_Hull01", "Msta-S_Hull01", "NGAFV_Hull01", "NM-142_Hull01", "Namer-IFV_Hull01",
    "OA-82-Jarmila-2_Hull01", "OF-40_Hull01", "OT-64Cobra_Hull01", "Object120_Hull01",
    "Object187_Hull01", "Object225_Hull01", "Object490_Hull01", "Otomatic_Hull01", "PLZ-05_Hull01",
    "PLZ-89_Hull01", "PT-76_Hull01", "PT-85_Hull01", "PTZ-89_Hull01", "QN-506_Hull01", "RDF-LT_Hull01",
    "RST-V-Shadow_Hull01", "SBS-Pindad_Hull01", "Sabre_Hull01", "Seongun-915_Hull01",
    "ShotKalDalet_Hull01", "Sphinx_Hull01", "Sprut-SD-2S25_Hull01", "Stridsvagn2000_Hull01",
    "T-14-152_Hull01", "T-14-BTN_Hull01", "T-14_Hull01", "T-15-Kinzhal_Hull01", "T-15_Hull01",
    "T-55-Enigma_Hull01", "T-55M1_Hull01", "T-55_Hull01", "T-72B3-NoSkin_Hull01", "T-72B_Hull01",
    "T-80U_Hull01", "T-80_Hull01", "T-90-Burlak_Hull01", "T-90A_Hull01", "T-90MS-BTN_Hull01",
    "T-90MS_Hull01", "T-90_Hull01", "T249_Hull01", "T92LT_Hull01", "T92_Hull01", "TR-85M1_Hull01",
    "Taifun-VDV_Hull01", "Type100-CSV_Hull01", "Type10_Hull01", "Type16-MCV_Hull01",
    "Type59-IIA_Hull01", "Type59_Hull01", "Type625E_Hull01", "Type69_Hull01", "Type74_Hull01",
    "Type89_Hull01", "Type96A_Hull01", "Type96_Hull01", "Type99A2-140_Hull01", "Type99A2-BTN_Hull01",
    "Type99A2_Hull01", "Type99A_Hull01", "VBL-TOW_Hull01", "VBLSWB_Hull01", "VBR_Hull01",
    "VN20_Hull01", "VT-4_Hull01", "WZ-501_Hull01", "Wilk-XC-8_Hull01", "Wilk_Hull01", "XK3_Hull01",
    "XM1-FSED_Hull01", "XM1A3_Hull01", "XM2001-Crusader_Hull01", "ZBD-100_Hull01", "ZTQ-15_Hull01",
    "ZTZ-100_Hull01",
})
_V57_GLASS_WRECK = frozenset({
    "KF41_Hull01", "NGAFV_Hull01", "Stridsvagn2000_Hull01", "Wilk-XC-8_Hull01", "Wilk_Hull01",
})


class PreviewBuilder:
    """Builds and caches lightweight single-file GLB previews for Three.js."""

    DEFAULT_PREVIEW_MAX_RES = 1024

    def __init__(
        self,
        cache_dir: str | Path,
        pak_repo: Any,
        asset_resolver: Any,
        geometry_converter: Any,
        texture_pipeline: Any,
        armor_extractor: Any,
        wreck_pipeline: Any,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.previews_dir = self.cache_dir / "previews"
        self.work_root = self.cache_dir / "work"
        self.previews_dir.mkdir(parents=True, exist_ok=True)

        self.pak_repo = pak_repo
        self.asset_resolver = asset_resolver
        self.geometry_converter = geometry_converter
        self.texture_pipeline = texture_pipeline
        self.armor_extractor = armor_extractor
        self.wreck_pipeline = wreck_pipeline

    @staticmethod
    def make_cache_key(
        vehicle_tag: str,
        mode: str,
        skin_tag: str,
        module_tags: Sequence[str] | None,
        include_collision_proxies: bool = True,
        *, vehicle_record: dict[str, Any] | None = None,
    ) -> str:
        safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", str(vehicle_tag).strip()).strip("_") or "vehicle"
        safe_mode = re.sub(r"[^A-Za-z0-9_-]+", "_", str(mode).strip().lower()).strip("_") or "intact"
        canon_skin = str(skin_tag or "__default__").strip()
        canon_mods = sorted({str(m).strip() for m in (module_tags or []) if str(m).strip()})
        # Source precedence changed for vehicle textures and their split DDS
        # streams. Old cache entries may reference the localized replacement.
        pipeline_revision = "20261213-source-bindings-v34"
        if safe_mode in ("armor", "wreck"):
            from .asset_resolver import AssetResolver
            pipeline_revision = "20261213-module-armor-wreck-v36"
            if safe_mode == "wreck" and vehicle_tag == "BMPT-2025_Hull01":
                pipeline_revision = "20261213-bmpt-damaged-atlas-v37"
            canon_skin, canon_mods = AssetResolver.preview_inputs(
                vehicle_tag, safe_mode, canon_skin, module_tags, vehicle_record)
        if str(vehicle_tag).removesuffix("_Hull01") in _SOURCE_REVISIONS_38.get(safe_mode, ()):
            pipeline_revision = "20261213-source-alignment-v38"
        if (vehicle_tag in _V39_ALL_MODES
                or (vehicle_tag == "Puma_Hull01" and safe_mode == "wreck")
                or safe_mode in _V39_APPEARANCES.get((vehicle_tag, canon_skin), ())):
            pipeline_revision = "20261213-page2-attachments-v39"
        if (str(vehicle_tag).removesuffix("_Hull01") in _SOURCE_REVISIONS_40.get(safe_mode, ())
                or (safe_mode == "intact" and (vehicle_tag, canon_skin) in _V40_INTACT_SKINS)):
            pipeline_revision = "20261214-page3-source-alignment-v40"
        # Intact and armor ARAT layouts have not changed. Wrecks now use
        # the matching broken source for either layout.
        vehicle_base = str(vehicle_tag).removesuffix("_Hull01")
        tusk_layout = vehicle_base == "M1A2-SEP-v2" and (
            "M1A2-SEP-v2_Armor_ERA" in canon_mods
            or canon_skin == "M1A2-SEP-v2_War-Pig_Skin_Bundle"
        )
        if (vehicle_base in {"CV90120-Ghost", "Leclerc-T40", "MMEV", "WPB-Anders", "M1A2-SEP-v2-BTN"}
                or tusk_layout
                or (vehicle_base == "M1A2-SEP-v2" and safe_mode == "wreck")
                or (safe_mode == "armor" and (
                    vehicle_base in WHEEL_SECTION_VEHICLES
                    or vehicle_base in {"EBRC-Jaguar", "Boxer-CRV"}))):
            pipeline_revision = "20261214-armor-sections-v41"
        if safe_mode == "intact" and (
            vehicle_tag in {"Leopard2-Pz87-140_Hull01", "Al-Hussein_Hull01",
                            "AMPV-30_Hull01", "M2020_Hull01", "EMBT_Hull01", "Puma_Hull01",
                            "EBRC-Jaguar_Hull01", "T-90M-Proryv_Hull01", "B1Draco_Hull01"}
            or (vehicle_tag == "Object640-NoSkin_Hull01"
                and canon_skin in {"__default__", "Object640-NoSkin_CyberTech_Skin_Bundle"})
            or (vehicle_tag == "B1Centauro120_Hull01" and canon_skin == "B1Centauro120_Ibis_Skin_Bundle")
            or (vehicle_tag == "ZTZ-20_Hull01" and canon_skin == "ZTZ-20_TJ101_Skin_Bundle")
            or (vehicle_tag == "Challenger2-140_Hull01" and canon_skin == "Challenger2-140_VictoryDay_Skin_Bundle")
        ):
            pipeline_revision = "20261215-intact-sockets-v42"
        if ((vehicle_tag in {"Al-Hussein_Hull01", "Namer-IFV_Hull01", "Type625E_Hull01"}
             and safe_mode in {"intact", "wreck"})
                or (safe_mode == "wreck" and (
                    vehicle_tag in {"M2020_Hull01", "KornetEM_Hull01", "Leclerc-Termi_Hull01",
                                    "BMP-2M_Hull01", "Object490_Hull01", "Borsuk-IFV_Hull01",
                                    "VN20_Hull01"}
                    or vehicle_tag in WRECK_ISLAND_VEHICLES or vehicle_tag in POSE_VEHICLES
                ))):
            pipeline_revision = "20261215-mesh-alignment-v43"
        from .asset_resolver import REQUIRED_VARIANT_GROUPS, WRECK_ANIMATED_PAIRS
        if (safe_mode == "wreck" and vehicle_tag in WRECK_ANIMATED_PAIRS
                and (vehicle_tag != "B1Draco_Hull01" or "B1Draco_Ability_Radar" in canon_mods)):
            pipeline_revision = "20261215-wreck-radar-v44"
        if (vehicle_base in {"BMPT", "BMPT-2017", "BMPT-Proto", "Challenger1-Falc",
                            "Leopard2A4Evo", "Leopard2A4Revo", "BTR-82A",
                            "T-64BV-2022-2023", "BM-2T-Stalker"}
                or (safe_mode == "intact" and (vehicle_base == "SBS-Pindad"
                    or (vehicle_base == "T-80UM" and canon_skin == "T-80UM_Defender_Skin_Bundle")))
                or (safe_mode == "armor" and (vehicle_base in PAGE4_WHEEL_SECTIONS
                                             or vehicle_base in {"M1134", "K21", "T-64BV-2022-2023"}))
                or (safe_mode in {"intact", "wreck"} and vehicle_base in {"C1", "M1128Stryker"})
                or (safe_mode == "intact" and vehicle_base == "BMP-3M-Drag125"
                    and canon_skin == "BMP-3M-Drag125_DotFD_Skin_Bundle")
                or (safe_mode == "wreck" and vehicle_base in {
                    "BMP-3M-Drag125", "M2Bradley-AAWS-H", "M2Bradley", "CV90-Mk4", "Gepard", "Griffin-120",
                    "Griffin-50", "K21", "KTO-Rosomak-M1", "XM1-FSED", "M1A2", "Marder-2-IFV", "Merkava-III",
                    "Pereh", "RDF-LT-Ares", "SBS-Pindad", "T-64BV-2022-2023", "T-80UM", "T-90-Burlak", "BM-2T-Stalker",
                    "ASCOD-LT-105", "ST1",
                })
                or (safe_mode == "intact" and vehicle_base == "Leopard2A5"
                    and canon_skin == "Leopard2A5_Barracuda_Skin_Bundle")
                or (safe_mode == "intact" and vehicle_base == "M1A2"
                    and canon_skin in {"M1A2_VictoryDay_Skin_Bundle", "M1A2-SEP-v2_Skin_Bundle",
                                      "M1A2-USArmedForces_Skin_Bundle"})
                or (safe_mode == "wreck" and vehicle_base == "Leopard-Cockerill")):
            pipeline_revision = "20261215-page4-v45"
        if (vehicle_base in {"B1Centauro", "Leopard2", "Type98G", "Type9910", "BKM-1", "VCAC-Mephisto",
                             "M60-2000", "M-60T-Sabra", "Merkava-IIB", "Palmaria", "PLZ-89", "FV510"}
                or (safe_mode == "armor" and (vehicle_base in PAGE5_WHEEL_SECTIONS or vehicle_base in {
                    "Arjun", "BMD-2M", "BMP-1AM", "CV90105-TML", "ELKE", "Object187", "Olifant-Mk2", "T-64BV"}))
                or (safe_mode == "intact" and vehicle_base in {
                    "Type96B", "VBR", "Arjun", "BWP-2000", "CV90105-TML", "HSTV-L", "ELKE", "Leclerc-Proto",
                    "Olifant-Mk2", "PTZ-89", "T-64BV", "NM-142", "Challenger1", "VickersMk7"})
                or (safe_mode == "intact" and vehicle_base == "BMD-2M" and canon_skin == "BMD-2M_LabourDay_Skin_Bundle")
                or (safe_mode == "wreck" and vehicle_base in {
                    "T-90A", "BMD-2M", "M1A1-Storm", "M1A1", "ELKE", "VT-4", "VBR", "VickersMk7",
                    "VN-17", "BMP-1AM", "BMP-3M", "Challenger1", "CV90105-TML", "K1A1", "Leclerc-Proto",
                    "PTL02", "Stingray2", "T-64BV"})):
            pipeline_revision = "20261216-page5-v46"
        if ((safe_mode == "armor" and (vehicle_base in PAGE6_WHEEL_SECTIONS or vehicle_base == "FV721"))
                or (safe_mode == "intact" and vehicle_base in {
                    "TAM2-IP", "Type89", "Type90", "ZBD-04A", "Akatsiya2S3", "BMD-4", "BMP-3",
                    "BVP-M2", "C13-TUA", "DFSV", "FV101-Kastet", "FV721", "Kampfpanzer70",
                    "M60A3-SLEP", "MBT-70", "Merkava-IIC", "Object287", "Object787", "Seongun-915"})
                or (safe_mode == "intact" and vehicle_base == "T-90" and canon_skin == "T-90-BP3_Skin_Bundle")
                or (safe_mode == "intact" and vehicle_base == "ZUBR-PSP" and canon_skin == "ZUBR-PSP_NGoR_Skin_Bundle")
                or (safe_mode == "intact" and vehicle_base == "Leopard2AV" and canon_skin != "Leopard2AV_Snow_Skin_Bundle")
                or (safe_mode == "intact" and vehicle_base == "RDF-LT"
                    and canon_skin in {"RDF-LT_DragonBoat_Skin_Bundle", "RDF-LT_BattlePass04_Skin_Bundle"})
                or (safe_mode == "wreck" and vehicle_base in {
                    "T-72M4-CZ", "T-80U", "T-90", "TAM2-IP", "Type16-MCV", "Type89", "Type90",
                    "Type96A", "VBLSWB", "Wiesel1-HOT", "ZBD-04A", "Akatsiya2S3", "BMP-3", "BVP-M2",
                    "C13-TUA", "EE-18-Sucuri-II", "FV101-Kastet", "FV721", "Kampfpanzer70", "LAV-600",
                    "M1", "M60A3-SLEP", "MBT-70", "Merkava-IIC", "Strela-10", "Object287", "Object787",
                    "EE-T1-Osorio", "Seongun-915"})):
            pipeline_revision = "20261216-page6-v47"
        if safe_mode == "intact" and vehicle_base == "BMP-Kurganets-25":
            pipeline_revision = "20261216-kurganets-empty-pairs-v48"
        if safe_mode == "wreck":
            from .wreck_attachments import refresh_wreck_preview, refresh_wreck_details
            if refresh_wreck_preview(vehicle_tag, canon_skin, canon_mods):
                pipeline_revision = "20261216-wreck-components-v49"
            if refresh_wreck_details(vehicle_tag, canon_skin, canon_mods):
                pipeline_revision = "20261216-wreck-detail-streams-v50"
        if ((safe_mode == "armor" and (vehicle_base in PAGE7_WHEEL_SECTIONS or vehicle_base in {
                    "AMX-13-DCA", "AMX-40", "BMD-2", "BMP-2", "FV4201", "FV4201-Mk11", "FV4201-Mk6-Promo",
                    "IT-1", "M60A3", "Magach-6B", "Merkava-I", "Taifun", "Type96", "ZBL-09"}))
                or (safe_mode == "intact" and vehicle_base in {
                    "AMX-13-DCA", "AMX-40", "BMD-2", "BMP-2", "IT-1", "Leopard1A5", "M60A2", "M60A3",
                    "Magach-6B", "Merkava-I", "OT-64Cobra", "T-64A", "T-72A", "T-72B", "T-72M1", "T-72Ural",
                    "T-80B", "TR-85M1", "Taifun", "XM1", "ZBL-09"})
                or (safe_mode == "wreck" and vehicle_base in {
                    "AMX-13-DCA", "AMX-40", "BMP-2", "BVP-M-80A", "Begleitpanzer57", "ERC90-F4", "FV4201",
                    "FV4201-Mk11", "FV4201-Mk6-Promo", "IT-1", "M551", "M60A2", "M60A3", "Magach-6B",
                    "Merkava-I", "OT-64Cobra", "Object120", "Rooikat76", "Stingray1", "T-64A", "T-72B", "T-72M1",
                    "T-72Ural", "T-80", "T-80B", "TR-85M1", "Taifun", "Type96", "VickersVFM5", "WZ-1224", "XM1",
                    "ZBL-09"})):
            pipeline_revision = "20261217-page7-v51"
        if safe_mode == "wreck" and vehicle_base == "AMX-13-DCA":
            pipeline_revision = "20261217-dca-v51b"
        if ((safe_mode == "armor" and (vehicle_base in PAGE8_WHEEL_SECTIONS or vehicle_base in {
                    "Wiesel1", "BMD-1P", "BMP-1P", "Magach-5", "ZSU-23-4-Shilka", "OA-82-Jarmila-2",
                    "FV4201-Mk2", "M60A1", "Gvosdika2S1", "FV433Abbot-Mk2", "FV433Abbot"}))
                or (safe_mode == "intact" and vehicle_base in {
                    "Type74", "VBL-TOW", "Wiesel1", "Gvosdika2S1", "AMX-30B2", "AMX-30B2-Brenus",
                    "BMP-1P", "Centurion-MK11", "FV101-90", "FV433Abbot-Mk2", "FV433Abbot", "LAV-150-90",
                    "M60A1", "OF-40", "T-55M1", "T-62M", "T-64", "Type59-IIA", "Type80-II"})
                or (safe_mode == "wreck" and vehicle_base in {
                    "Type74", "Type85-IIM", "VBL-TOW", "Wiesel1", "XM247", "Gvosdika2S1", "Zhalo-S-2S14",
                    "AMX-10P-PAC90", "AMX-30B2", "AMX-30B2-Brenus", "BMD-1P", "BMP-1P", "BWP-1",
                    "Centurion-MK11", "FV101-90", "FV433Abbot-Mk2", "FV433Abbot", "IS-7", "LAV-150-90",
                    "M50-Ontos", "M60A1", "Magach-5", "Object430", "OF-40", "ShotKalDalet", "T-62M",
                    "T-64", "Type80-II", "WZ-501", "ZSU-23-4-Shilka", "AMX-50", "BMP-1", "FV4201-Mk2"})):
            pipeline_revision = "20261217-page8-v52"
        if ((safe_mode == "armor" and (vehicle_base in PAGE9_WHEEL_SECTIONS or vehicle_base in {
                     "M113-ACAV", "XM800T", "FV107", "PT-76", "Leopard1"}))
                or vehicle_base in {"T-55", "Tiran6", "T-62", "Type79"}
                or (safe_mode == "intact" and vehicle_base in {
                    "Leopard1", "LAV-150", "M-51", "M-50", "M113-ACAV", "Type69", "Type59", "T-55-Enigma"})
                or (safe_mode == "wreck" and vehicle_base in {
                    "Leopard1", "M108", "M60", "OT-65A", "M48A3", "M-51", "T92", "T92LT",
                    "M41", "M-50", "PT-85", "PT-76", "M113-ACAV"})):
            pipeline_revision = "20261217-page9-v53"
        if ((safe_mode == "intact" and vehicle_base in {
                "M2020", "M8-MGM-166", "AMPV-30-Reaper-LV", "KF51-Panther"})
                or (safe_mode in {"intact", "wreck"} and (
                    vehicle_base == "M48-GAU-8" or (vehicle_base == "Object195"
                        and canon_skin != "Object195_BattlePass06_Skin_Bundle")))
                or (safe_mode == "wreck" and (
                    vehicle_base == "LynxSkyranger" or (vehicle_base == "KornetEM"
                        and canon_skin == "KornetEM_HighTech_Skin_Bundle")))):
            pipeline_revision = "20261217-page1-fittings-v54"
        if ((safe_mode == "intact" and vehicle_base == "AMPV-30-Reaper-LV")
                or (safe_mode == "wreck" and vehicle_base == "LynxSkyranger")):
            pipeline_revision = "20261217-reaper-roof-lynx-wreck-v55"
        if ((safe_mode == "wreck" and vehicle_base == "Puma")
                or (safe_mode in {"intact", "wreck"} and vehicle_base == "Msta-S"
                    and canon_skin == "__default__")
                or (safe_mode == "intact" and (
                    (vehicle_base == "Wilk-XC-8" and canon_skin == "Wilk-XC-8_S7TH_Skin_Bundle")
                    or (vehicle_base == "BMP-2M" and "BMP-2M_Armor_Applique01" not in canon_mods)))):
            pipeline_revision = "20261219-page2-inserts-v56"
        if ((safe_mode == "intact" and (vehicle_tag in _V57_GLASS_INTACT or vehicle_base == "Otomatic"))
                or (safe_mode == "wreck" and (vehicle_tag in _V57_GLASS_WRECK or
                    (vehicle_base == "BMP-Kurganets-25" and canon_skin == "__default__")))
                or vehicle_base in {"Challenger2-BTN", "Merkava-IV", "NGAFV", "M8", "M8-BTN",
                                    "M1A2-SEP-v2", "M1A2-SEP-v2-BTN"}
                or (vehicle_base == "Leclerc-AZUR" and "Leclerc-AZUR_Armor_Applique01" not in canon_mods)
                or (vehicle_base == "Challenger2" and canon_skin == "__default__" and
                    {"Challenger2_Armor_APS", "Challenger2_Armor_ERA"}.intersection(canon_mods))):
            pipeline_revision = "20261219-vehicle-optics-fittings-v57"
        if (vehicle_base in {"M8", "M8-BTN"} or
                (safe_mode == "intact" and (vehicle_base == "Challenger2-BTN" or
                    (vehicle_base == "Challenger2" and canon_skin == "__default__"
                     and "Challenger2_Armor_APS" in canon_mods)))):
            pipeline_revision = "20261220-aps-and-m8-v58"
        if vehicle_base in {"M8", "M8-BTN"} and safe_mode in {"intact", "wreck"}:
            pipeline_revision = "20261220-m8-hull-pods-v59"
        if vehicle_base in {"Challenger2", "Challenger2-BTN"} and (
                safe_mode == "armor" or (safe_mode == "intact" and
                    (vehicle_base == "Challenger2-BTN" or canon_skin == "__default__"))):
            pipeline_revision = "20261220-challenger-rear-fittings-v60"
        if ((vehicle_base == "Challenger2-BTN" and canon_skin == "Challenger2-BTN_Skin_Camo"
             and safe_mode == "intact") or
                (vehicle_base == "Challenger2" and canon_skin == "Challenger2_S6TH_Skin_Bundle"
                 and ((safe_mode == "wreck" and
                       {"Challenger2_Armor_ERA", "Challenger2_Armor_APS"}.intersection(canon_mods))
                      or (safe_mode == "intact" and "Challenger2_Armor_ERA" in canon_mods
                          and "Challenger2_Armor_APS" not in canon_mods)))):
            pipeline_revision = "20261220-challenger-samurai-hades-v61"
        if vehicle_base == "Challenger2" and "Challenger2_Armor_APS" in canon_mods:
            pipeline_revision = "20261220-challenger-aps-socket-v62"
        if (vehicle_base == "Challenger2-BTN" or
                (vehicle_base == "Challenger2" and (
                    ("Challenger2_Armor_APS" in canon_mods and
                     (safe_mode != "intact" or canon_skin == "__default__"))
                    or (safe_mode == "wreck" and canon_skin == "Challenger2_FaughBallaghBP10_Skin_Bundle"
                        and "Challenger2_Armor_ERA" in canon_mods)))):
            pipeline_revision = "20261223-challenger-aps-mounts-v63"
            if vehicle_base == "Challenger2-BTN" or "Challenger2_Armor_APS" in canon_mods:
                pipeline_revision = "20261224-challenger-aps-clearance-v64"
        if (vehicle_base == "Challenger2-BTN" or (vehicle_base == "Challenger2" and
                (safe_mode != "intact" or canon_skin == "__default__"))):
            pipeline_revision = "20261224-challenger-family-v65"
        if (vehicle_base in {"Leopard2A6", "Leopard2A6-BTN", "Leopard2A7-140"}
                or (vehicle_base == "Boxer-Tracked" and safe_mode in {"armor", "intact"})
                or (vehicle_base in {"XM1A3", "CV90120-Ghost"} and safe_mode == "intact")
                or (vehicle_base == "Khrizantema-9P157-2" and safe_mode == "wreck")):
            pipeline_revision = "20261224-parts-v66"
        from .stock_surfaces import INTACT_FIXES, WRECK_FIXES
        if ((safe_mode == "intact" and vehicle_base in INTACT_FIXES)
                or (safe_mode == "wreck" and vehicle_base in WRECK_FIXES)):
            pipeline_revision = "20261224-stock-surfaces-v67"
        from .vehicle_fitments import REVIEWED
        if vehicle_base in REVIEWED:
            pipeline_revision = "20261225-fitments-v68"
        if vehicle_base == "VickersMk7":
            pipeline_revision = "20261225-vickers-l44-v69"
        if vehicle_base in {"Type74", "SBS-Pindad"}:
            pipeline_revision = "20261225-enigma-v70"
        if vehicle_base in {"BMP-3", "C13-TUA", "Rooikat76", "M60A1", "Challenger1"}:
            pipeline_revision = "20261225-era-mount-optic-v71"
        if vehicle_base in {
            "BTR-82A", "KTO-Rosomak-M1", "SBS-Pindad", "ST1", "T-72B3-NoSkin", "VBR", "VickersMk7",
            "VN-17", "BKM-1", "ELKE", "KTO-Rosomak", "M1A1-Storm", "C13-TUA", "Kampfpanzer70",
            "Object287", "T-72-Wilk", "BMD-2", "FV4201", "FV4201-Mk6-Promo", "T-64A", "T-72Ural",
            "T-72A", "T-72M1", "Type74", "Wiesel1", "M60A1", "M108", "T-62", "PT-76",
        }:
            pipeline_revision = "20261225-remaining-v72-final"
        if vehicle_base in {"T-72A", "T-72M1", "T-72-Wilk", "ST1", "VickersMk7", "VN-17", "ELKE",
                            "KTO-Rosomak", "C13-TUA", "Object287", "FV4201-Mk6-Promo", "T-64A", "Wiesel1"}:
            pipeline_revision = "20261225-t72-fittings-v73"
        if vehicle_base in {"VickersMk7", "KTO-Rosomak", "T-72A"}:
            pipeline_revision = "20261225-sockets-v74"
        if vehicle_base == "T-72A" and safe_mode == "intact":
            pipeline_revision = "20261225-t72a-side-paint-v76"
        if vehicle_base == "XM1" and safe_mode == "intact":
            pipeline_revision = "20261226-xm1-fox-gear-v78"
        if vehicle_base in {"Type99A", "Type99A2", "Type99A2-BTN", "Type99A2-140"} and safe_mode in {"intact", "wreck"}:
            pipeline_revision = "20261226-type99a-rangefinder-v82"
        if (safe_mode == "intact" and vehicle_tag == "Type99A2_Hull01"
                and canon_skin == "Type99A2_OverMoon_Skin_Bundle"):
            pipeline_revision = "20261227-moon-dragon-bp9-rgb-v90"
        if vehicle_base == "Leclerc-Termi":
            pipeline_revision = "20261227-leclerc-t4-azur-v95" + ("-default" if module_tags is None else "")
            if safe_mode == "intact" and canon_skin.lower() == "leclerc-termi_s7th_skin_bundle":
                pipeline_revision += "-lava-v96-front"
        if safe_mode in {"intact", "wreck"}:
            pipeline_revision += "-surface-v100"
        if (safe_mode == "intact" and vehicle_tag == "ZTQ-15_Hull01"
                and canon_skin == "ZTQ-15_CNAA2021_Skin_Bundle"):
            pipeline_revision += "-awakening-cn-v113"
        if safe_mode == "intact" and vehicle_tag in REQUIRED_VARIANT_GROUPS:
            # Legacy requests may send both alternatives. The resolver keeps
            # the last explicit choice, so sorting alone would collide.
            _, variants = REQUIRED_VARIANT_GROUPS[vehicle_tag]
            if len(variants.intersection(canon_mods)) > 1:
                last = next(str(m).strip() for m in reversed(module_tags or []) if str(m).strip() in variants)
                canon_mods = [m for m in canon_mods if m not in variants or m == last]
        digest_src = json.dumps(
            {
                "vehicle_tag": str(vehicle_tag),
                "mode": safe_mode,
                "skin_tag": canon_skin,
                "module_tags": canon_mods,
                "pipeline_revision": pipeline_revision,
                **({"include_collision_proxies": bool(include_collision_proxies)} if safe_mode == "armor" else {}),
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        h12 = hashlib.sha256(digest_src).hexdigest()[:12]
        return f"{safe_tag}__{safe_mode}__{h12}"

    def get_cached(self, cache_key: str) -> Path | None:
        p = self.previews_dir / f"{cache_key}.glb"
        if not p.is_file() or p.stat().st_size < 20:
            return None
        try:
            with p.open("rb") as fh:
                if fh.read(4) != b"glTF":
                    return None
        except OSError:
            return None
        return p

    def _extract_plan_sources(
        self,
        asset_plan: Any,
        source_dir: Path,
        warnings: list[str],
    ) -> None:
        candidates: list[str] = []

        def add(val: str | None) -> None:
            if val and isinstance(val, str):
                norm = val.strip().replace("\\", "/").lstrip("/")
                if norm and norm not in candidates:
                    candidates.append(norm)

        add(getattr(asset_plan, "main_model_path", None))
        add(getattr(asset_plan, "cdf_path", None))
        for part in getattr(asset_plan, "parts", []) or []:
            add(getattr(part, "source_path", None))
        for mtl in getattr(asset_plan, "material_files", []) or []:
            add(mtl)
        for orig_p, override_p in (getattr(asset_plan, "palette_overrides", {}) or {}).items():
            add(orig_p)
            add(override_p)
        for phys in getattr(asset_plan, "physics_sources", []) or []:
            add(phys)
        for tex in getattr(asset_plan, "universal_textures", []) or []:
            add(tex)

        from .pak_reader import staged_source_files
        existing = staged_source_files(self.pak_repo, candidates, warnings)

        extracted: dict[str, Path] = {}
        if existing:
            extracted.update(self.pak_repo.extract_many(existing, source_dir, preserve_tree=True))

        # Discover textures referenced by extracted .mtl XMLs
        mtl_tex: list[str] = []
        seen_tex: set[str] = set()
        for vp, local_p in extracted.items():
            if not vp.lower().endswith(".mtl") or not local_p.is_file():
                continue
            try:
                root = ET.fromstring(local_p.read_text(encoding="utf-8", errors="ignore"))
            except ET.ParseError:
                continue
            for tex_el in root.iter("Texture"):
                raw_f = (tex_el.attrib.get("File") or "").strip().replace("\\", "/").lstrip("/")
                if not raw_f:
                    continue
                norm = raw_f.lower()
                if not norm.endswith(".dds"):
                    norm = os.path.splitext(norm)[0] + ".dds"
                if norm not in seen_tex and norm not in extracted and self.pak_repo.exists(norm):
                    seen_tex.add(norm)
                    mtl_tex.append(norm)

        if mtl_tex:
            self.pak_repo.extract_many(mtl_tex, source_dir, preserve_tree=True)
            extra_mips = [
                f"{vp}.{mip}"
                for vp in mtl_tex
                if vp.lower().endswith(".dds")
                for mip in range(10)
                if self.pak_repo.exists(f"{vp}.{mip}")
            ]
            if extra_mips:
                self.pak_repo.extract_many(extra_mips, source_dir, preserve_tree=True)

    @staticmethod
    def _assemble_pbr_glb(
        geometry_result: GeometryConvertResult,
        texture_result: Any,
        mode: str,
        out_glb_path: Path | None,
        warnings: list[str],
        *,
        surface_rows: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # A geometry-only pass uses exactly the same CGA/CHR transforms, LBS,
        # visibility and slot resolution as the GLB. It reads no baked PNGs.
        if surface_rows is None and out_glb_path is None:
            raise ValueError("A GLB destination is required outside the surface audit")
        cga_nodes = list(getattr(geometry_result, "cga_nodes", []) or [])
        cga_by_name = {}
        same_name_children = {}
        for n in cga_nodes:
            if not n.get("name"):
                continue
            key = str(n.get("name_lower") or n["name"].lower()).strip()
            # The M8 CGA contains a socket "missile17" and its child
            # "Missile17". The mesh's local identity must not erase the
            # socket's parent transform (or the decals attached to it).
            is_child = str(n.get("parent_name") or "").strip().lower() == key
            (same_name_children if is_child else cga_by_name)[key] = n
        mat_specs = dict(getattr(texture_result, "materials", {}) or {})

        bin_chunks: list[bytes] = []
        bin_len = 0

        def append_bin(data: bytes) -> tuple[int, int]:
            nonlocal bin_len
            padded = _pad4(data)
            off = bin_len
            bin_chunks.append(padded)
            bin_len += len(padded)
            return off, len(data)

        gltf_buffer_views: list[dict[str, Any]] = []
        gltf_accessors: list[dict[str, Any]] = []
        gltf_images: list[dict[str, Any]] = []
        gltf_textures: list[dict[str, Any]] = []
        gltf_samplers: list[dict[str, Any]] = [
            {
                "magFilter": 9729,
                "minFilter": 9987,
                "wrapS": 10497,
                "wrapT": 10497,
            }
        ]
        gltf_materials: list[dict[str, Any]] = []
        gltf_meshes: list[dict[str, Any]] = []
        gltf_nodes: list[dict[str, Any]] = []

        def add_image_bytes(png_bytes: bytes, name: str) -> int:
            off, byte_len = append_bin(png_bytes)
            bv_idx = len(gltf_buffer_views)
            gltf_buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": byte_len})
            img_idx = len(gltf_images)
            gltf_images.append({"name": name, "bufferView": bv_idx, "mimeType": "image/png"})
            tex_idx = len(gltf_textures)
            gltf_textures.append({"sampler": 0, "source": img_idx})
            return tex_idx

        mat_index_map: dict[str, int] = {}

        def get_or_build_material(mkey: str) -> int | None:
            if mkey in mat_index_map:
                return mat_index_map[mkey]
            spec = mat_specs.get(mkey)
            if spec is None:
                return None

            shader_low = str(getattr(spec, "shader", "")).lower()
            mat_name_low = str(getattr(spec, "material_name", "")).lower()
            if (
                shader_low == "nodraw"
                or (mode == "wreck" and mat_name_low.startswith("proxy"))
                or "gunheat" in mat_name_low
                or "barrelheat" in mat_name_low
            ):
                return None

            if surface_rows is not None:
                return 0
            tex_paths = dict(getattr(spec, "textures", {}) or {})
            cs_map = dict(getattr(spec, "colorspaces", {}) or {})
            scalar = dict(getattr(spec, "scalar_defaults", {}) or {})
            # AZUR's additive lava is named Cage but only its front faces draw.
            is_track_mat = not scalar.get("s7th_additive") and any(
                tok in mat_name_low for tok in _ALPHA_CLIP_DOUBLE_SIDED_KEYS
            )
            alpha_mode = str(getattr(spec, "alpha_mode", "OPAQUE"))
            ao_strength = float(getattr(spec, "ao_strength", 0.0))

            pbr_mr: dict[str, Any] = {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            }
            mat_dict: dict[str, Any] = {
                "name": mkey,
                "pbrMetallicRoughness": pbr_mr,
                "doubleSided": True if is_track_mat else bool(getattr(spec, "double_sided", False)),
            }

            # BaseColor (+ embedded Alpha for CLIP/BLEND)
            bc_path = tex_paths.get("base_color")
            al_path = tex_paths.get("alpha")
            ao_in_base = False
            bc_img = None
            if bc_path and Path(bc_path).is_file():
                try:
                    bc_img = Image.open(bc_path).convert("RGBA" if alpha_mode in ("CLIP", "BLEND") else "RGB")
                    # Match the source albedo AO branch and Blender's
                    # BaseColor + AO Multiply. glTF occlusionTexture affects
                    # indirect lighting, so using it alone loses the source
                    # multiplication on directly lit surfaces.
                    ao_path = tex_paths.get("ao")
                    if ao_strength > 0 and ao_path and Path(ao_path).is_file():
                        ao_img = Image.open(ao_path).convert('L')
                        if ao_img.size != bc_img.size:
                            ao_img = ao_img.resize(bc_img.size,Image.Resampling.BILINEAR)
                        pixels=np.asarray(bc_img,dtype=np.uint8).copy()
                        ao=np.asarray(ao_img,dtype=np.float32)/255.0
                        strength=min(1.0,max(0.0,ao_strength))
                        linear=_srgb_to_linear(pixels[:,:,:3].astype(np.float32)/255.0)
                        rgb=_linear_to_srgb(linear*(1.0-strength+strength*ao[:,:,None]))
                        pixels[:,:,:3]=np.rint(rgb*255).astype(np.uint8)
                        bc_img=Image.fromarray(pixels)
                        ao_in_base=True
                    if alpha_mode in ("CLIP", "BLEND") and al_path and Path(al_path).is_file():
                        al_img = Image.open(al_path).convert("L")
                        if al_img.size != bc_img.size:
                            al_img = al_img.resize(bc_img.size, Image.Resampling.BILINEAR)
                        bc_img.putalpha(al_img)
                    pbr_mr["baseColorTexture"] = {"index": add_image_bytes(_encode_png_bytes(bc_img), f"{mkey}_base")}
                except Exception as exc:
                    warnings.append(f"Preview texture load failed ({bc_path}): {exc}")

            # Pack glTF metallicRoughnessTexture (G=Roughness, B=Metallic)
            met_path = tex_paths.get("metallic")
            rough_path = tex_paths.get("roughness")
            if rough_path and Path(rough_path).is_file():
                try:
                    r_arr = np.asarray(Image.open(rough_path).convert("L"), dtype=np.uint8)
                    if met_path and Path(met_path).is_file():
                        m_img = Image.open(met_path).convert("L")
                        if m_img.size != (r_arr.shape[1], r_arr.shape[0]):
                            m_img = m_img.resize((r_arr.shape[1], r_arr.shape[0]), Image.Resampling.BILINEAR)
                        m_arr = np.asarray(m_img, dtype=np.uint8)
                    else:
                        m_arr = np.zeros_like(r_arr, dtype=np.uint8)
                    mr_rgb = np.stack([np.full_like(r_arr, 255), r_arr, m_arr], axis=-1)
                    coating = tex_paths.get("coating_specular")
                    mr_image = Image.fromarray(mr_rgb, mode="RGB")
                    if coating:
                        # KHR_materials_specular reads alpha only. G/B remain
                        # the core roughness/metallic channels, independent of opacity.
                        with Image.open(coating) as channel:
                            mr_image.putalpha(channel.convert("L"))
                    mr_tex = add_image_bytes(_encode_png_bytes(mr_image), f"{mkey}_mr")
                    pbr_mr["metallicRoughnessTexture"] = {"index": mr_tex}
                    if coating:
                        mat_dict.setdefault("extensions", {})["KHR_materials_specular"] = {
                            "specularTexture": {"index": mr_tex}}
                except Exception as exc:
                    warnings.append(f"Preview MR pack failed ({mkey}): {exc}")
                    pbr_mr["metallicFactor"] = 0.0
                    pbr_mr["roughnessFactor"] = 0.5
            else:
                pbr_mr["metallicFactor"] = 0.0
                pbr_mr["roughnessFactor"] = 0.5

            # Occlusion
            ao_path = tex_paths.get("ao")
            if not ao_in_base and ao_path and ao_strength > 0.0 and Path(ao_path).is_file():
                try:
                    ao_img = Image.open(ao_path).convert("L")
                    mat_dict["occlusionTexture"] = {
                        "index": add_image_bytes(_encode_png_bytes(ao_img), f"{mkey}_ao"),
                        "strength": min(1.0, max(0.0, ao_strength)),
                    }
                except Exception:
                    pass

            # Normal
            norm_path = tex_paths.get("normal")
            if norm_path and Path(norm_path).is_file():
                try:
                    norm_img = Image.open(norm_path).convert("RGB")
                    mat_dict["normalTexture"] = {
                        "index": add_image_bytes(_encode_png_bytes(norm_img), f"{mkey}_norm"),
                    }
                except Exception:
                    pass

            # Emission
            em_path = tex_paths.get("emission")
            em_strength = float(getattr(spec, "emission_strength", 0.0))
            if em_path and em_strength > 0.0 and Path(em_path).is_file():
                try:
                    with Image.open(em_path) as em_src:
                        em_size = em_src.size
                        log_scale = scalar.get("emission_log2_scale")
                        if log_scale:
                            encoded = np.asarray(em_src, dtype=np.float32) / 65535.0
                            values = ((np.exp2(encoded * log_scale) - 1.0) / em_strength)[:, :, None]
                        else:
                            values = np.asarray(em_src.convert("RGBA"), dtype=np.float32) / 255.0
                    if cs_map.get("emission", "sRGB") == "Non-Color":
                        # AT_LayeredPaint adds emission after ApplyAO. bc_img
                        # already has AO baked in for the reflected component.
                        if bc_img is None or not bc_path:
                            raise ValueError("Layered emission needs BaseColor")
                        with Image.open(bc_path) as raw_base:
                            base = raw_base.convert("RGB").resize(em_size, Image.Resampling.BILINEAR)
                        linear = _srgb_to_linear(np.asarray(base, dtype=np.float32) / 255.0)
                        linear *= values[:, :, :1]
                        if log_scale:
                            # Fill the GLB's 8-bit RGB range after tinting. Transfer
                            # the inverse scale into KHR_materials_emissive_strength.
                            peak = float(linear.max())
                            if peak > 0.0:
                                linear /= peak
                                em_strength *= peak
                    else:
                        linear = _srgb_to_linear(values[:, :, :3])
                        if scalar.get("emission_mode", "alpha_glow") == "alpha_glow":
                            linear *= values[:, :, 3:4]
                    em_img = Image.fromarray(np.rint(_linear_to_srgb(linear) * 255).astype(np.uint8))
                    mat_dict["emissiveTexture"] = {
                        "index": add_image_bytes(_encode_png_bytes(em_img), f"{mkey}_em"),
                    }
                    ef = min(1.0, em_strength)
                    mat_dict["emissiveFactor"] = [ef, ef, ef]
                    if em_strength > 1.0:
                        mat_dict.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {"emissiveStrength": em_strength}
                except Exception as exc:
                    warnings.append(f"Preview emission failed ({mkey}): {exc}")

            # Alpha modes
            if alpha_mode == "CLIP":
                mat_dict["alphaMode"] = "MASK"
                cutoff = float(getattr(spec, "alpha_threshold", 0.5))
                if is_track_mat and cutoff > 0.5:
                    cutoff = 0.5
                mat_dict["alphaCutoff"] = cutoff
            elif alpha_mode == "BLEND":
                mat_dict["alphaMode"] = "BLEND"
                if scalar.get("s7th_additive"):
                    # glTF has no additive blend mode. Both project viewers
                    # honor this hint, third-party viewers retain BLEND.
                    mat_dict["extras"] = {"s7thAdditive": True}
            elif alpha_mode == "THIN_SHEET":
                tint = scalar.get("tint_color") or [0.701, 0.708, 0.625]
                cloud = float(getattr(spec, "tint_cloudiness", None) or scalar.get("tint_cloudiness") or 0.05)
                # Glass BaseColor already includes the source tint. A second
                # multiplication in glTF darkened lenses independently of AO.
                rgb = [1.0, 1.0, 1.0] if "baseColorTexture" in pbr_mr else list(map(float, tint[:3]))
                pbr_mr["baseColorFactor"] = [*rgb, max(0.22, min(0.85, cloud * 4.0))]
                if "sheet_opacity" in scalar:
                    # The coloured lens has its tint baked into BaseColor.
                    pbr_mr["baseColorFactor"] = [1.0, 1.0, 1.0, float(scalar["sheet_opacity"])]
                pbr_mr["metallicFactor"] = 0.0
                pbr_mr["roughnessFactor"] = 0.15
                mat_dict["alphaMode"] = "OPAQUE" if scalar.get("opaque_mirror") else "BLEND"
            else:
                mat_dict["alphaMode"] = "OPAQUE"

            idx = len(gltf_materials)
            gltf_materials.append(mat_dict)
            mat_index_map[mkey] = idx
            return idx

        def add_accessor(arr: np.ndarray, target: int, acc_type: str, comp_type: int, with_minmax: bool = False) -> int:
            raw_bytes = np.ascontiguousarray(arr).tobytes()
            off, byte_len = append_bin(raw_bytes)
            bv_idx = len(gltf_buffer_views)
            gltf_buffer_views.append(
                {
                    "buffer": 0,
                    "byteOffset": off,
                    "byteLength": byte_len,
                    "target": target,
                }
            )
            acc: dict[str, Any] = {
                "bufferView": bv_idx,
                "componentType": comp_type,
                "count": int(arr.shape[0]),
                "type": acc_type,
            }
            if with_minmax and len(arr) > 0:
                acc["min"] = [float(x) for x in arr.min(axis=0)]
                acc["max"] = [float(x) for x in arr.max(axis=0)]
            idx = len(gltf_accessors)
            gltf_accessors.append(acc)
            return idx

        ordered_parts = sorted(
            list(getattr(geometry_result, "parts", []) or []),
            key=lambda p: (0 if str(getattr(p, "category", "")).lower() == "main" else 1),
        )
        main_world_gltf: dict[str, np.ndarray] = {}
        hull_cry_bounds: tuple[np.ndarray, np.ndarray] | None = None
        mesh_reuse_cache: dict[tuple[str, int, int, tuple[str, ...]], int] = {}
        total_tris = 0
        total_nodes = 0

        for part in ordered_parts:
            if not getattr(part, "visible", True):
                continue
            glb_p = Path(str(part.glb_path))
            if not glb_p.is_file():
                continue

            try:
                src_gltf, src_bin = _read_glb(glb_p)
            except Exception as exc:
                warnings.append(f"Failed to read GLB {glb_p}: {exc}")
                continue

            src_nodes = src_gltf.get("nodes") or []
            src_meshes = src_gltf.get("meshes") or []
            src_mats = src_gltf.get("materials") or []
            parent_of: dict[int, int] = {}
            for p_idx, nd in enumerate(src_nodes):
                for ch_idx in nd.get("children", []):
                    parent_of[int(ch_idx)] = p_idx

            is_main = str(part.category).lower() == "main"
            part_mat_slots = list(getattr(part, "material_slots", []) or [])
            part_source_low = str(part.source_path).lower()
            is_chr = part_source_low.endswith(".chr")

            # Parse 0xCCCC000B nodes from paired .chr file when present (exact vehicle-space placement)
            part_cry_gltf: dict[str, np.ndarray] = {}
            has_chr_file = False
            if is_chr:
                chr_local = glb_p.with_suffix(".chr")
                if chr_local.is_file():
                    has_chr_file = True
                    part_cry_gltf = _read_chr_node_matrices_gltf(chr_local)

            # Compute local and world matrices in glTF Y-up for every node in this GLB
            local_mats: dict[int, np.ndarray] = {}
            mesh_children = set()
            for idx, nd in enumerate(src_nodes):
                nlow = str(nd.get("name", "")).strip().lower()
                if is_main and nlow in cga_by_name:
                    pose = cga_by_name[nlow]
                    if (nlow in same_name_children and idx in parent_of
                            and str(src_nodes[parent_of[idx]].get("name", "")).strip().lower() == nlow):
                        pose = same_name_children[nlow]
                        mesh_children.add(idx)
                    local_mats[idx] = _cry_mat_to_gltf(_mat4_from_list(pose["local_matrix"]))
                else:
                    local_mats[idx] = _gltf_node_local_matrix(nd)

            world_cache: dict[int, np.ndarray] = {}

            def get_node_world(idx: int) -> np.ndarray:
                if idx in world_cache:
                    return world_cache[idx]
                loc = local_mats[idx]
                if idx in parent_of:
                    w = get_node_world(parent_of[idx]) @ loc
                else:
                    w = loc
                world_cache[idx] = w
                return w

            for idx, nd in enumerate(src_nodes):
                w = get_node_world(idx)
                if is_main and nd.get("name") and idx not in mesh_children:
                    main_world_gltf[str(nd["name"]).strip().lower()] = w

            # Precompute rest-pose skinning data for any skinned nodes in this GLB
            src_skins = src_gltf.get("skins") or []
            skin_eval: dict[int, tuple[np.ndarray, bool, np.ndarray, np.ndarray, float]] = {}
            for s_idx, sk in enumerate(src_skins):
                joint_indices = [int(j) for j in sk.get("joints", [])]
                if not joint_indices:
                    continue
                j_worlds = [get_node_world(ji) for ji in joint_indices]
                if "inverseBindMatrices" in sk:
                    ibms = (
                        _read_accessor_array(src_gltf, src_bin, int(sk["inverseBindMatrices"]))
                        .astype(np.float64)
                        .reshape(-1, 4, 4)
                        .transpose(0, 2, 1)
                    )
                    jmats = np.array(
                        [j_worlds[k] @ ibms[k] for k in range(min(len(j_worlds), len(ibms)))],
                        dtype=np.float64,
                    )
                else:
                    jmats = np.array(j_worlds, dtype=np.float64)
                needs_lbs = bool(len(jmats) > 0 and np.max(np.abs(jmats - np.eye(4))) > 1e-4)
                skin_root = j_worlds[0]
                fallback_root = skin_root
                if np.allclose(fallback_root, np.eye(4), atol=1e-4):
                    for jw in j_worlds:
                        if not np.allclose(jw, np.eye(4), atol=1e-4):
                            fallback_root = jw
                max_joint_pos = max((float(np.linalg.norm(jw[:3, 3])) for jw in j_worlds), default=0.0)
                skin_eval[s_idx] = (jmats, needs_lbs, fallback_root, skin_root, max_joint_pos)

            # Determine root offset transform for non-main attachment parts
            attach_prefix = np.eye(4, dtype=np.float64)
            parent_cga_local_gltf: np.ndarray | None = None
            is_cgf = part_source_low.endswith(".cgf")
            if not is_main:
                p_node_low = str(part.parent_node or "root").lower()
                parent_world = main_world_gltf.get(p_node_low)
                if p_node_low in cga_by_name:
                    parent_cga_local_gltf = _orthonormalize_rigid(
                        _cry_mat_to_gltf(_mat4_from_list(cga_by_name[p_node_low]["local_matrix"]))
                    )
                    if parent_world is None:
                        parent_world = _cry_mat_to_gltf(_mat4_from_list(cga_by_name[p_node_low]["world_matrix"]))

                if part.attach_transform is not None:
                    att_gltf = _cry_mat_to_gltf(_mat4_from_list(part.attach_transform))
                    is_id = np.allclose(att_gltf, np.eye(4), atol=1e-4)
                    if is_id and parent_world is not None and not getattr(part, "explicit_placement", False):
                        attach_prefix = _orthonormalize_rigid(parent_world)
                    else:
                        attach_prefix = _orthonormalize_rigid(att_gltf)
                elif parent_world is not None:
                    attach_prefix = _orthonormalize_rigid(parent_world)

            # Emit visible mesh nodes
            for idx, nd in enumerate(src_nodes):
                if "mesh" not in nd:
                    continue
                nname = str(nd.get("name", ""))
                nlow = nname.strip().lower()
                if "$lod" in nlow or nname.startswith("Icosphere"):
                    continue
                # Skip if any ancestor is an LOD node
                cur = idx
                lod_anc = False
                while cur in parent_of:
                    cur = parent_of[cur]
                    if "$lod" in str(src_nodes[cur].get("name", "")).lower():
                        lod_anc = True
                        break
                if lod_anc:
                    continue

                mesh_idx = int(nd["mesh"])
                if mesh_idx < 0 or mesh_idx >= len(src_meshes) or not src_meshes[mesh_idx]:
                    continue

                skin_idx = nd.get("skin")
                skin_info = skin_eval.get(int(skin_idx)) if skin_idx is not None else None
                raw_prims = src_meshes[mesh_idx].get("primitives", [])
                resolved_mkeys: list[str | None] = []
                raw_mat_per_prim: list[str] = []
                raw_mat_names: list[str] = []
                any_mapped_in_mesh = False
                has_real_uv = False
                for prim in raw_prims:
                    attrs = prim.get("attributes") or {}
                    if "POSITION" not in attrs:
                        resolved_mkeys.append(None)
                        raw_mat_per_prim.append("")
                        continue
                    if not has_real_uv and "TEXCOORD_0" in attrs:
                        u_arr = _read_accessor_array(src_gltf, src_bin, int(attrs["TEXCOORD_0"])).astype(np.float32)
                        if len(u_arr) > 0 and float(np.ptp(u_arr, axis=0).max()) > 1e-5:
                            has_real_uv = True
                    src_mat_idx = prim.get("material")
                    raw_mat_name = ""
                    mkey_p: str | None = None
                    if src_mat_idx is not None and 0 <= int(src_mat_idx) < len(src_mats):
                        raw_mat_name = re.sub(r"\.\d+$", "", str(src_mats[int(src_mat_idx)].get("name", "")))
                        if raw_mat_name in mat_specs:
                            mkey_p = raw_mat_name
                    if mkey_p is None and src_mat_idx is not None and 0 <= int(src_mat_idx) < len(part_mat_slots):
                        cand2 = part_mat_slots[int(src_mat_idx)]
                        if cand2 in mat_specs:
                            mkey_p = cand2
                    # A CDF Material override belongs to this instance, not every
                    # object that happens to share the geometry's embedded MTL.
                    override_slots = getattr(part, "material_override_slots", []) or []
                    slot_match = re.search(r"__(\d+)__", raw_mat_name)
                    slot_id = int(slot_match.group(1)) if slot_match else int(src_mat_idx or 0)
                    if override_slots and 0 <= slot_id < len(override_slots):
                        mkey_p = override_slots[slot_id] if override_slots[slot_id] in mat_specs else None
                    if raw_mat_name:
                        raw_mat_names.append(raw_mat_name)
                    if mkey_p is not None:
                        any_mapped_in_mesh = True
                    resolved_mkeys.append(mkey_p)
                    raw_mat_per_prim.append(raw_mat_name)

                fallback_per_prim: list[str | None] = [None] * len(raw_prims)
                if (
                    not any_mapped_in_mesh
                    and any("POSITION" in (pr.get("attributes") or {}) for pr in raw_prims)
                    and not _is_proxy_or_collision_part(
                        str(part.part_id),
                        str(part.source_path),
                        str(part.parent_node),
                        str(part.category),
                        raw_mat_names,
                        has_real_uv=has_real_uv,
                    )
                ):
                    fb_cache: dict[int | None, str | None] = {}
                    for prim_idx, prim in enumerate(raw_prims):
                        if "POSITION" not in (prim.get("attributes") or {}):
                            continue
                        slot_hint = _extract_generic_mat_slot_index(raw_mat_per_prim[prim_idx])
                        if slot_hint not in fb_cache:
                            fb_cache[slot_hint] = _pick_fallback_material_key(
                                mat_specs,
                                part_id=str(part.part_id),
                                source_path=str(part.source_path),
                                parent_node=str(part.parent_node),
                                category=str(part.category),
                                slot_index_hint=slot_hint,
                            )
                        fallback_per_prim[prim_idx] = fb_cache[slot_hint]

                fallback_sig = tuple(fb or "" for fb in fallback_per_prim)
                cache_mkey = (
                    str(glb_p),
                    mesh_idx,
                    int(skin_idx) if skin_idx is not None else -1,
                    tuple(part_mat_slots),
                    tuple(resolved_mkeys),
                    fallback_sig,
                )
                if cache_mkey in mesh_reuse_cache:
                    out_mesh_idx = mesh_reuse_cache[cache_mkey]
                else:
                    chosen_fbs = sorted({fb for fb in fallback_per_prim if fb})
                    if chosen_fbs:
                        warnings.append(
                            f"Preview material fallback for '{part.part_id}' ({part.source_path}): "
                            f"unmapped {sorted(set(raw_mat_names)) or ['<none>']} -> {chosen_fbs[0] if len(chosen_fbs) == 1 else chosen_fbs}"
                        )
                    new_prims: list[dict[str, Any]] = []
                    for prim_idx, prim in enumerate(raw_prims):
                        attrs = prim.get("attributes") or {}
                        if "POSITION" not in attrs:
                            continue

                        mkey = resolved_mkeys[prim_idx] if resolved_mkeys[prim_idx] is not None else fallback_per_prim[prim_idx]
                        if mkey is None:
                            continue

                        out_mat_idx = get_or_build_material(mkey)
                        if out_mat_idx is None:
                            continue

                        pos = _read_accessor_array(src_gltf, src_bin, int(attrs["POSITION"])).astype(np.float32)
                        norm = (
                            _read_accessor_array(src_gltf, src_bin, int(attrs["NORMAL"])).astype(np.float32)
                            if "NORMAL" in attrs
                            else None
                        )

                        # Apply static rest-pose LBS if joint_world @ IBM deviates from identity
                        if skin_info is not None and skin_info[1] and "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                            jmats = skin_info[0]
                            jnts = _read_accessor_array(src_gltf, src_bin, int(attrs["JOINTS_0"])).astype(np.int64)
                            wts = _read_accessor_array(src_gltf, src_bin, int(attrs["WEIGHTS_0"])).astype(np.float64)
                            jnts = np.clip(jnts, 0, len(jmats) - 1)
                            w_sum = wts.sum(axis=1, keepdims=True)
                            wts = np.where(w_sum > 1e-6, wts / np.maximum(w_sum, 1e-6), 0.0)
                            blend_m = np.einsum("vk,vkij->vij", wts, jmats[jnts])
                            pos_h = np.concatenate([pos.astype(np.float64), np.ones((len(pos), 1), dtype=np.float64)], axis=1)
                            pos = np.einsum("vij,vj->vi", blend_m, pos_h)[:, :3].astype(np.float32)
                            if norm is not None:
                                nrm_t = np.einsum("vij,vj->vi", blend_m[:, :3, :3], norm.astype(np.float64))
                                nrm_len = np.linalg.norm(nrm_t, axis=1, keepdims=True)
                                norm = np.where(nrm_len > 1e-8, nrm_t / np.maximum(nrm_len, 1e-8), norm).astype(np.float32)

                        new_attrs: dict[str, int] = {
                            "POSITION": add_accessor(pos, 34962, "VEC3", 5126, with_minmax=True)
                        }
                        if norm is not None:
                            new_attrs["NORMAL"] = add_accessor(norm, 34962, "VEC3", 5126)
                        if "TEXCOORD_0" in attrs:
                            uv = _read_accessor_array(src_gltf, src_bin, int(attrs["TEXCOORD_0"])).astype(np.float32)
                            new_attrs["TEXCOORD_0"] = add_accessor(uv, 34962, "VEC2", 5126)
                        if ("COLOR_0" in attrs and
                                gltf_materials[out_mat_idx].get("extras", {}).get("s7thAdditive")):
                            rgba = _read_accessor_array(src_gltf, src_bin, int(attrs["COLOR_0"])).astype(np.float32)
                            new_attrs["COLOR_0"] = add_accessor(rgba, 34962, "VEC4", 5126)

                        new_prim: dict[str, Any] = {
                            "attributes": new_attrs,
                            "material": out_mat_idx,
                            "mode": int(prim.get("mode", 4)),
                        }
                        if "indices" in prim:
                            ind = _read_accessor_array(src_gltf, src_bin, int(prim["indices"]))
                            if len(pos) <= 65535 and int(ind.max(initial=0)) <= 65535:
                                ind_arr = ind.astype(np.uint16)
                                ind_comp = 5123
                            else:
                                ind_arr = ind.astype(np.uint32)
                                ind_comp = 5125
                            new_prim["indices"] = add_accessor(ind_arr, 34963, "SCALAR", ind_comp)
                            total_tris += len(ind_arr) // 3
                        else:
                            total_tris += len(pos) // 3

                        if surface_rows is not None and "indices" in prim and "TEXCOORD_0" in attrs:
                            new_prim["_surface"] = (prim_idx, mkey, pos, uv, ind_arr, norm)
                        new_prims.append(new_prim)

                    if not new_prims:
                        continue

                    out_mesh_idx = len(gltf_meshes)
                    gltf_meshes.append({"name": nname or part.part_id, "primitives": new_prims})
                    mesh_reuse_cache[cache_mkey] = out_mesh_idx

                if is_main:
                    w_mat = get_node_world(idx)
                    if nlow == "hull":
                        p0 = gltf_meshes[out_mesh_idx]["primitives"][0]
                        acc0 = gltf_accessors[p0["attributes"]["POSITION"]]
                        hull_cry_bounds = _transform_aabb_cry(
                            np.array(acc0["min"], dtype=np.float64),
                            np.array(acc0["max"], dtype=np.float64),
                            w_mat,
                        )
                elif getattr(part, "explicit_placement", False):
                    w_mat = attach_prefix @ get_node_world(idx)
                elif is_chr:
                    # Three CryEngine .chr layouts exist across the 343 vehicles:
                    # 1. Vehicle-space 0xCCCC000B node (Boxer door_skinned, suspension, tread, cannonbase_skinned):
                    #    vertices are local to the .chr node; place by 0xCCCC000B matrix.
                    # 2. Vehicle-space skeleton root with 0xCCCC000B at origin (BMP-2M / BTR-82A door_skinned,
                    #    WPB-Anders / BM-Oplot aps_skinned): vertices & bones sit in vehicle-world coords; keep Identity.
                    # 3. Local-origin reusable / hinged .chr (antenna_short, sideskirt01..10, Merkava/M2Bradley/
                    #    Kurganets/ZBD-04A door_skinned): place by attach_prefix (ignore <5cm CryEngine noise).
                    chr_mat = part_cry_gltf.get(nlow)
                    has_explicit_cdf_attach = (
                        part.attach_transform is not None
                        and not np.allclose(
                            _cry_mat_to_gltf(_mat4_from_list(part.attach_transform)),
                            np.eye(4),
                            atol=1e-4,
                        )
                    )
                    chr_has_pose = chr_mat is not None and (
                        float(np.linalg.norm(chr_mat[:3, 3])) > 0.05
                        or float(np.max(np.abs(_rot_only_3x3(chr_mat) - np.eye(3)))) > 1e-3
                    )
                    prims_out = gltf_meshes[out_mesh_idx]["primitives"]
                    raw_min_z = 0.0
                    raw_ctr_cry = np.zeros(3, dtype=np.float64)
                    if prims_out and "POSITION" in prims_out[0]["attributes"]:
                        mn_g = np.min([gltf_accessors[pr["attributes"]["POSITION"]]["min"] for pr in prims_out], axis=0)
                        mx_g = np.max([gltf_accessors[pr["attributes"]["POSITION"]]["max"] for pr in prims_out], axis=0)
                        raw_cmin, raw_cmax = _transform_aabb_cry(mn_g, mx_g, get_node_world(idx))
                        raw_min_z = float(raw_cmin[2])
                        raw_ctr_cry = 0.5 * (raw_cmin + raw_cmax)
                    parent_is_nonroot = (
                        str(part.parent_node or "root").lower() != "root"
                        and float(np.linalg.norm(attach_prefix[:3, 3])) > 0.1
                    )
                    is_local_hinge_chr = (
                        parent_is_nonroot
                        and (raw_min_z < 0.0 or float(np.linalg.norm(raw_ctr_cry)) < 0.8)
                        and not (raw_min_z > 0.3 or abs(float(raw_ctr_cry[1])) > 1.0)
                    )
                    if has_explicit_cdf_attach:
                        w_mat = attach_prefix @ get_node_world(idx)
                    elif chr_has_pose:
                        w_mat = chr_mat
                    elif has_chr_file and skin_info is not None and skin_info[4] > 0.05:
                        w_mat = (attach_prefix @ get_node_world(idx)) if is_local_hinge_chr else get_node_world(idx)
                    elif not has_chr_file and skin_info is not None and float(np.linalg.norm(skin_info[2][:3, 3])) > 0.05:
                        w_mat = (attach_prefix @ get_node_world(idx)) if is_local_hinge_chr else skin_info[2]
                    else:
                        w_mat = attach_prefix @ get_node_world(idx)
                elif is_cgf:
                    root_idx = idx
                    while root_idx in parent_of:
                        root_idx = parent_of[root_idx]
                    m_root = get_node_world(root_idx)
                    w_cgf = get_node_world(idx)
                    rel_w = _resolve_cgf_relative_transform(
                        m_root=m_root,
                        w_cgf=w_cgf,
                        cga_local=parent_cga_local_gltf,
                        attach_prefix=attach_prefix,
                    )
                    att_eff = attach_prefix
                    prims_out = gltf_meshes[out_mesh_idx]["primitives"]
                    if prims_out and "POSITION" in prims_out[0]["attributes"] and not getattr(part, "explicit_placement", False):
                        mn_list = [gltf_accessors[pr["attributes"]["POSITION"]]["min"] for pr in prims_out]
                        mx_list = [gltf_accessors[pr["attributes"]["POSITION"]]["max"] for pr in prims_out]
                        mn_g = np.min(np.array(mn_list, dtype=np.float64), axis=0)
                        mx_g = np.max(np.array(mx_list, dtype=np.float64), axis=0)
                        if _is_unreset_cgf_translation(hull_cry_bounds, mn_g, mx_g, m_root, rel_w, attach_prefix):
                            rel_w = rel_w.copy()
                            rel_w[:3, 3] = 0.0
                        elif _is_prebaked_world_cgf_attach(
                            hull_cry_bounds,
                            mn_g,
                            mx_g,
                            m_root,
                            rel_w,
                            attach_prefix,
                            part_id=str(part.part_id),
                            parent_node=str(part.parent_node or ""),
                        ):
                            att_eff = attach_prefix.copy()
                            att_eff[:3, 3] = 0.0
                    w_mat = att_eff @ rel_w
                else:
                    w_mat = attach_prefix @ get_node_world(idx)

                if surface_rows is not None:
                    for emitted in gltf_meshes[out_mesh_idx]["primitives"]:
                        if "_surface" not in emitted or emitted["mode"] != 4:
                            continue
                        pi, key, xyz, texcoords, indices, normals = emitted["_surface"]
                        alpha = getattr(mat_specs.get(key), "alpha_mode", None)
                        surface_rows.append(dict(part=part, node=idx, mesh=mesh_idx, prim=pi,
                                                 alpha_mode=alpha,
                                                 node_name=nlow, normals=normals, basis=w_mat[:3, :3],
                                                 key=key, uv=texcoords, indices=indices.reshape(-1, 3),
                                                 xyz=xyz @ w_mat[:3, :3].T + w_mat[:3, 3]))
                    continue

                gltf_nodes.append(
                    {
                        "name": f"{part.part_id}:{nname}" if nname else part.part_id,
                        "mesh": out_mesh_idx,
                        "matrix": [float(x) for x in w_mat.T.ravel()],
                    }
                )
                total_nodes += 1

        if surface_rows is not None:
            return {"surface_groups": len(surface_rows)}

        root_gltf: dict[str, Any] = {
            "asset": {"version": "2.0", "generator": "AW_Extractor_PreviewBuilder"},
            "scene": 0,
            "scenes": [{"name": "Preview", "nodes": list(range(len(gltf_nodes)))}],
            "nodes": gltf_nodes,
            "meshes": gltf_meshes,
            "materials": gltf_materials,
            "textures": gltf_textures,
            "images": gltf_images,
            "samplers": gltf_samplers,
            "accessors": gltf_accessors,
            "bufferViews": gltf_buffer_views,
            "buffers": [{"byteLength": bin_len}],
        }
        extensions = sorted({key for material in gltf_materials for key in material.get("extensions", {})})
        if extensions:
            root_gltf["extensionsUsed"] = extensions
        # Remove empty top-level arrays disallowed by strict glTF 2.0 validators
        for k in ("materials", "textures", "images", "samplers", "accessors", "bufferViews", "meshes", "nodes"):
            if not root_gltf[k]:
                del root_gltf[k]
        if bin_len == 0:
            del root_gltf["buffers"]

        json_bytes = _pad4(json.dumps(root_gltf, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), b" ")
        bin_bytes = b"".join(bin_chunks)
        has_bin = len(bin_bytes) > 0
        total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_bytes) if has_bin else 0)

        out_glb_path.parent.mkdir(parents=True, exist_ok=True)
        with out_glb_path.open("wb") as fh:
            fh.write(struct.pack("<III", _GLTF_MAGIC, _GLTF_VERSION, total_len))
            fh.write(struct.pack("<II", len(json_bytes), _CHUNK_JSON))
            fh.write(json_bytes)
            if has_bin:
                fh.write(struct.pack("<II", len(bin_bytes), _CHUNK_BIN))
                fh.write(bin_bytes)

        return {
            "mode": mode,
            "nodes": total_nodes,
            "meshes": len(gltf_meshes),
            "materials": len(gltf_materials),
            "textures": len(gltf_textures),
            "triangles": total_tris,
            "glb_bytes": out_glb_path.stat().st_size,
        }

    def build_preview(
        self,
        vehicle_record: dict[str, Any],
        mode: str = "intact",
        skin_tag: str = "__default__",
        module_tags: Sequence[str] | None = None,
        force_rebuild: bool = False,
        progress_cb: ProgressCallback | None = None,
        include_collision_proxies: bool = True,
    ) -> PreviewResult:
        def emit(stage: str, pct: int, msg: str) -> None:
            if progress_cb:
                progress_cb(stage, max(0, min(100, int(pct))), msg)

        vehicle_tag = str(vehicle_record.get("vehicle_tag") or "vehicle")
        cache_key = self.make_cache_key(vehicle_tag, mode, skin_tag, module_tags,
                                        include_collision_proxies, vehicle_record=vehicle_record)
        if not force_rebuild:
            cached_path = self.get_cached(cache_key)
            if cached_path is not None:
                emit("done", 100, "命中预览缓存")
                return PreviewResult(
                    cache_key=cache_key,
                    glb_path=cached_path,
                    cached=True,
                    stats={"cached": True, "glb_bytes": cached_path.stat().st_size},
                    warnings=[],
                )

        self.previews_dir.mkdir(parents=True, exist_ok=True)
        # Keep room for original PAK member names (some skin MTLs are long).
        # Cache identity belongs to the final GLB; a unique short work path
        # avoids hitting Windows MAX_PATH during source extraction.
        work_dir = self.work_root / f"prev_{uuid.uuid4().hex[:12]}"
        source_dir = work_dir / "source"
        tex_dir = work_dir / "textures"
        geo_dir = work_dir / "geometry"
        source_dir.mkdir(parents=True, exist_ok=True)
        tex_dir.mkdir(parents=True, exist_ok=True)
        geo_dir.mkdir(parents=True, exist_ok=True)

        out_glb_path = self.previews_dir / f"{cache_key}.glb"
        tmp_glb_path = work_dir / f"{cache_key}.glb"
        warnings: list[str] = []

        try:
            emit("resolve", 10, f"解析 {vehicle_tag} ({mode}) 预览配置...")
            asset_plan = self.asset_resolver.resolve(
                vehicle_record=vehicle_record,
                mode=mode,
                skin_tag=skin_tag or "__default__",
                module_tags=list(module_tags or []),
            )
            warnings.extend(getattr(asset_plan, "warnings", []) or [])

            emit("pak_extract", 25, "解包预览所需资源...")
            self._extract_plan_sources(asset_plan, source_dir, warnings)

            if mode == "armor":
                emit("armor_physics", 55, "提取装甲物理判定网格...")
                cga_nodes: list[dict[str, Any]] = []
                main_rel = normalize_virtual_path(getattr(asset_plan, "main_model_path", "") or "")
                if main_rel:
                    main_local = source_dir / main_rel
                    if main_local.is_file():
                        try:
                            cga_nodes = self.geometry_converter.parse_cga_nodes(main_local)
                        except Exception as exc:
                            warnings.append(f"CGA 节点解析失败: {exc}")
                geo_stub = GeometryConvertResult(parts=[], recoil_clips=[], cga_nodes=cga_nodes)
                armor_res = self.armor_extractor.extract(
                    asset_plan=asset_plan,
                    source_dir=source_dir,
                    geometry_result=geo_stub,
                    include_collision_proxies=include_collision_proxies,
                )
                warnings.extend(getattr(armor_res, "warnings", []) or [])
                emit("export_glb", 85, "生成装甲预览 GLB...")
                self.armor_extractor.export_armor_glb(armor_res, tmp_glb_path)
                stats = dict(getattr(armor_res, "stats", {}) or {})
                stats["glb_bytes"] = tmp_glb_path.stat().st_size
            elif mode == "wreck":
                emit("wreck_pipeline", 50, "构建战损几何与贴图...")
                wreck_manifest = self.wreck_pipeline.prepare(
                    asset_plan=asset_plan,
                    source_dir=source_dir,
                    work_dir=geo_dir,
                    textures_out_dir=tex_dir,
                    pak_repo=self.pak_repo,
                    geometry_converter=self.geometry_converter,
                    texture_pipeline=self.texture_pipeline,
                    preview_max_res=self.DEFAULT_PREVIEW_MAX_RES,
                )
                warnings.extend(getattr(wreck_manifest, "warnings", []) or [])
                emit("export_glb", 85, "合并战损预览 GLB...")
                stats = self._assemble_pbr_glb(
                    geometry_result=wreck_manifest.geometry_result,
                    texture_result=wreck_manifest.texture_result,
                    mode="wreck",
                    out_glb_path=tmp_glb_path,
                    warnings=warnings,
                )
            else:
                emit("texture_pipeline", 45, "处理预览 PBR 贴图...")
                tex_res = self.texture_pipeline.process_materials(
                    asset_plan=asset_plan,
                    source_dir=source_dir,
                    textures_out_dir=tex_dir,
                    preview_max_res=self.DEFAULT_PREVIEW_MAX_RES,
                )
                warnings.extend(getattr(tex_res, "warnings", []) or [])
                emit("geometry_converter", 68, "转换预览几何...")
                geo_res = self.geometry_converter.convert_assets(
                    asset_plan=asset_plan,
                    source_dir=source_dir,
                    work_dir=geo_dir,
                    mtl_slot_map=getattr(tex_res, "mtl_slot_map", None),
                )
                from .wreck_surfaces import reconcile_static_surfaces
                reconcile_static_surfaces(vehicle_tag, geo_res, tex_res, geo_dir, mode="intact")
                warnings.extend(getattr(geo_res, "warnings", []) or [])
                emit("export_glb", 85, "合并整车预览 GLB...")
                stats = self._assemble_pbr_glb(
                    geometry_result=geo_res,
                    texture_result=tex_res,
                    mode="intact",
                    out_glb_path=tmp_glb_path,
                    warnings=warnings,
                )

            if not tmp_glb_path.is_file():
                raise RuntimeError(f"Preview GLB was not generated: {tmp_glb_path}")
            shutil.move(str(tmp_glb_path), str(out_glb_path))
            emit("done", 100, "预览 GLB 构建完成")
            return PreviewResult(
                cache_key=cache_key,
                glb_path=out_glb_path,
                cached=False,
                stats=stats,
                warnings=list(dict.fromkeys(str(w) for w in warnings if w)),
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
