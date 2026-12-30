"""Generic CryEngine MeshPhysicsData (0xCCCC0018 / 0x800) armor geometry extractor & GLB exporter."""

from __future__ import annotations

import json
import math
import re
import struct
import xml.etree.ElementTree as ET
from collections import Counter
from itertools import permutations
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from .asset_resolver import ARMOR_ONLY_BINDINGS, uses_type99a_socket_space
from .material_xml import parse_material_xml
from .armor_wheel_sections import WHEEL_SECTION_VEHICLES, split_wheel_sections, wheel_container

if TYPE_CHECKING:
    from .asset_resolver import ResolvedAssetPlan
    from .geometry_converter import GeometryConvertResult

_CHUNK_MESH = 0xCCCC0000
_CHUNK_NODE = 0xCCCC000B
_CHUNK_MTL_NAME = 0xCCCC0014
_CHUNK_MESH_PHYSICS = 0xCCCC0018

# The generic name "Proxy" is also used by these local streams. Each was
# checked against the assembled main model. Do not generalise to all sight
# files: several rigs already embed identical physical meshes in their CGA.
_LOCAL_PROXY_SURFACES = {
    ("objects/vehicles/mbt/t-64bv/t-64bv_cannon.cgf", "g_cannon"): "03 | 炮管",
    ("objects/vehicles/afv/bmp-1am-basurmanin/bmp-1am-basurmanin_sight_commander.cgf", "sight_commander"): "07 | 外部模块与观察装置",
    ("objects/vehicles/afv/bmp-1am-basurmanin/bmp-1am-basurmanin_sight_gunner.cgf", "sight_gunner"): "07 | 外部模块与观察装置",
    ("objects/vehicles/mbt/t-64bv-2022-2023/t-64bv-2022-2023_cannon.cgf", "g_cannon"): "03 | 炮管",
    ("objects/vehicles/td/qn-506/qn-506_cannon_30mm.cgf", "g_cannon_30mm"): "03 | 炮管",
    ("objects/vehicles/afv/boxercrv/boxercrv_cannon02.cgf", "g_cannon02"): "03 | 炮管",
    ("objects/vehicles/afv/ebrc-jaguar/jaguar_cannon02.cgf", "g_cannon02"): "03 | 炮管",
    ("objects/vehicles/afv/ebrc-jaguar/jaguar_cannon02_stand.cgf", "g_cannon02_stand"): "07 | 外部模块与观察装置",
    ("objects/vehicles/afv/lynxskyranger/lynxskyranger_sight_commander.cgf", "g_sight_commander"): "07 | 外部模块与观察装置",
    ("objects/vehicles/afv/lynxskyranger/lynxskyranger_sight_gunner.cgf", "g_sight_gunner"): "07 | 外部模块与观察装置",
    ("objects/vehicles/afv/bmp-2m/bmp-2m_sight_commander.cgf", "sight_commander"): "07 | 外部模块与观察装置",
    # 55 individual components in the selected companion file, distinct
    # from the CGA collision hull. Preserve its original material metadata.
    ("objects/vehicles/mbt/object292/object292_nodest_hull.cgf", "$physics_proxy_g_nodest_hull"): "01 | 车体",
}

_GLB_MAGIC = 0x46546C67
_GLB_JSON_CHUNK = 0x4E4F534A
_GLB_BIN_CHUNK = 0x004E4942

_IDENTITY_4X4: list[float] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]

_GENERIC_COLLISION_NODES: frozenset[str] = frozenset(
    {
        "hull_vehicle_proxy",
        "hull_proxy",
        "hull_turret_proxy",
        "tread_left_hitbox",
        "tread_right_hitbox",
    }
)


@dataclass
class ArmorMeshSpec:
    """Extracted armor/physics sub-mesh in metric vehicle space (Z-up)."""

    name: str
    collection_group: str
    source_asset: str
    physics_chunk_id: int
    shape_type: int  # 0=OBB Box, 1=Trimesh, 2=Sphere, 5=Cylinder
    vertices: list[list[float]]
    faces: list[list[int]]
    source_material: str
    source_surface_type: str
    thickness_mm: str = "UNVERIFIED"
    is_collision_proxy: bool = False
    visible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ArmorExtractionResult:
    """Complete armor extraction result for a vehicle."""

    vehicle_tag: str
    meshes: list[ArmorMeshSpec]
    collections: list[str]
    stats: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_tag": self.vehicle_tag,
            "meshes": [m.to_dict() for m in self.meshes],
            "collections": list(self.collections),
            "stats": dict(self.stats),
            "warnings": list(self.warnings),
        }


def _norm_vp(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("/").lower()


def _decode_cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()


def _display_assembly(data, ver, chunks, offset, count, frame):
    """Read exact unphysicalized LOD0 triangles for a named display component."""
    def stream(kind):
        cid = struct.unpack_from("<i", data, offset + 28 + kind*4)[0]
        typ, _, start, size = chunks[cid]
        pos = _chunk_data_offset(ver, start)
        _, stream_type, n, stride = struct.unpack_from("<4I", data, pos)
        if (typ != 0xCCCC0016 or stream_type != kind or not n
                or pos + 24 + n*stride > start + size):
            raise ValueError("Unexpected display component stream")
        return pos+24,n,stride
    p,n,w = stream(0)
    q,indices,step = stream(5)
    if w not in (8,12,16) or step not in (2,4) or indices != 3*count:
        raise ValueError("Unexpected display component topology")
    verts = [_transform_point(frame, struct.unpack_from("<3e" if w==8 else "<3f", data, p+j*w))
             for j in range(n)]
    faces = [struct.unpack_from("<3H" if step==2 else "<3I", data, q+j*step)
             for j in range(0,indices,3)]
    if any(max(tri)>=n for tri in faces):
        raise ValueError("Invalid display component index")
    return verts, faces


def _mat4_mul(a: Sequence[float], b: Sequence[float]) -> list[float]:
    out = [0.0] * 16
    for r in range(4):
        r4 = r * 4
        a0, a1, a2, a3 = a[r4], a[r4 + 1], a[r4 + 2], a[r4 + 3]
        for c in range(4):
            out[r4 + c] = a0 * b[c] + a1 * b[4 + c] + a2 * b[8 + c] + a3 * b[12 + c]
    return out


def _mat4_inv_rigid_or_affine(m: Sequence[float]) -> list[float]:
    """Invert a 4x4 affine matrix (row-major)."""
    a = [
        [float(m[0]), float(m[1]), float(m[2]), float(m[3]), 1.0, 0.0, 0.0, 0.0],
        [float(m[4]), float(m[5]), float(m[6]), float(m[7]), 0.0, 1.0, 0.0, 0.0],
        [float(m[8]), float(m[9]), float(m[10]), float(m[11]), 0.0, 0.0, 1.0, 0.0],
        [float(m[12]), float(m[13]), float(m[14]), float(m[15]), 0.0, 0.0, 0.0, 1.0],
    ]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return list(_IDENTITY_4X4)
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
        inv_p = 1.0 / a[col][col]
        for j in range(col, 8):
            a[col][j] *= inv_p
        for r in range(4):
            if r != col and abs(a[r][col]) > 1e-15:
                f = a[r][col]
                for j in range(col, 8):
                    a[r][j] -= f * a[col][j]
    return [val for row in a for val in row[4:]]


def _transform_point(m: Sequence[float], p: Sequence[float]) -> list[float]:
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    return [
        m[0] * x + m[1] * y + m[2] * z + m[3],
        m[4] * x + m[5] * y + m[6] * z + m[7],
        m[8] * x + m[9] * y + m[10] * z + m[11],
    ]


def _is_identity(m: Sequence[float], tol: float = 1e-6) -> bool:
    return all(abs(a - b) <= tol for a, b in zip(m, _IDENTITY_4X4))


_I3: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def _rot_only_3x3(m: Sequence[float]) -> list[float]:
    """Return column-normalized 3x3 rotation matrix (9 row-major floats) from 4x4 m."""
    cols = [
        [float(m[0]), float(m[4]), float(m[8])],
        [float(m[1]), float(m[5]), float(m[9])],
        [float(m[2]), float(m[6]), float(m[10])],
    ]
    for col in cols:
        n = math.sqrt(col[0] * col[0] + col[1] * col[1] + col[2] * col[2])
        if n > 1e-8:
            col[0] /= n
            col[1] /= n
            col[2] /= n
    return [
        cols[0][0], cols[1][0], cols[2][0],
        cols[0][1], cols[1][1], cols[2][1],
        cols[0][2], cols[1][2], cols[2][2],
    ]


def _orthonormalize_rigid(m: Sequence[float]) -> list[float]:
    """Strip 3dsMax CGA dummy/bone scale while preserving translation and rotation."""
    r = _rot_only_3x3(m)
    return [
        r[0], r[1], r[2], float(m[3]),
        r[3], r[4], r[5], float(m[7]),
        r[6], r[7], r[8], float(m[11]),
        0.0, 0.0, 0.0, 1.0,
    ]


def _mat3_to_mat4(r9: Sequence[float], t3: Sequence[float] = (0.0, 0.0, 0.0)) -> list[float]:
    return [
        float(r9[0]), float(r9[1]), float(r9[2]), float(t3[0]),
        float(r9[3]), float(r9[4]), float(r9[5]), float(t3[1]),
        float(r9[6]), float(r9[7]), float(r9[8]), float(t3[2]),
        0.0, 0.0, 0.0, 1.0,
    ]


def _mat3_max_diff(a9: Sequence[float], b9: Sequence[float]) -> float:
    return max(abs(float(x) - float(y)) for x, y in zip(a9, b9))


def _vec3_norm(v: Sequence[float]) -> float:
    return math.sqrt(float(v[0]) ** 2 + float(v[1]) ** 2 + float(v[2]) ** 2)


def _vec3_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt((float(a[0]) - float(b[0])) ** 2 + (float(a[1]) - float(b[1])) ** 2 + (float(a[2]) - float(b[2])) ** 2)


def _transform_aabb_cry(
    mn: Sequence[float],
    mx: Sequence[float],
    m: Sequence[float],
) -> tuple[list[float], list[float]]:
    out_min = [float("inf"), float("inf"), float("inf")]
    out_max = [float("-inf"), float("-inf"), float("-inf")]
    for x in (mn[0], mx[0]):
        for y in (mn[1], mx[1]):
            for z in (mn[2], mx[2]):
                p = _transform_point(m, (x, y, z))
                for k in range(3):
                    if p[k] < out_min[k]:
                        out_min[k] = p[k]
                    if p[k] > out_max[k]:
                        out_max[k] = p[k]
    return out_min, out_max


def _resolve_cgf_relative_transform_cry(
    m_root: Sequence[float],
    w_cgf: Sequence[float],
    cga_local: Sequence[float] | None,
    attach_prefix: Sequence[float],
) -> list[float]:
    """Resolve Pattern A/B/C CGF root replacement relative to attach_prefix in CryEngine Z-up space."""
    r_root = _rot_only_3x3(m_root)
    r_wcgf = _rot_only_3x3(w_cgf)
    if _mat3_max_diff(r_root, _I3) <= 1e-3:
        return list(w_cgf)

    r_att = _rot_only_3x3(attach_prefix)
    r_cga = _rot_only_3x3(cga_local) if cga_local is not None else list(_I3)
    cga_non_id = cga_local is not None and _mat3_max_diff(r_cga, _I3) > 1e-3
    att_non_id = _mat3_max_diff(r_att, _I3) > 1e-3

    # When neither CGA parent nor attach_prefix carries rotation, CGF root rotation is the part's own pose.
    if not cga_non_id and not att_non_id:
        return list(w_cgf)

    err_root_cga = _mat3_max_diff(r_root, r_cga)
    err_root_att = _mat3_max_diff(r_root, r_att)
    err_w_cga = _mat3_max_diff(r_wcgf, r_cga)
    err_w_att = _mat3_max_diff(r_wcgf, r_att)

    min_root_err = min(err_root_cga if cga_non_id else 9.0, err_root_att if att_non_id else 9.0)
    min_w_err = min(err_w_cga if cga_non_id else 9.0, err_w_att if att_non_id else 9.0)

    # Pattern B: internal root@child chain combines to match CGA_local/attach (Boxer-CRV, Leopard2, Type98).
    if min_w_err < 0.08 and min_w_err + 1e-3 < min_root_err:
        cancel_r = r_cga if (cga_non_id and (not att_non_id or err_w_cga <= err_w_att)) else r_att
        r_cancel = _mat3_to_mat4(cancel_r)
        return _mat4_mul(_mat4_inv_rigid_or_affine(r_cancel), w_cgf)

    # Pattern A/C: cancel ONLY m_root's rotation at unit scale + duplicated translation (e.g. Type96 era01..06).
    cancel_t = [float(m_root[3]), float(m_root[7]), float(m_root[11])]
    w_t = [float(w_cgf[3]), float(w_cgf[7]), float(w_cgf[11])]
    att_t = [float(attach_prefix[3]), float(attach_prefix[7]), float(attach_prefix[11])]
    cga_t = [float(cga_local[3]), float(cga_local[7]), float(cga_local[11])] if cga_local is not None else [0.0, 0.0, 0.0]
    if (cga_local is not None and _vec3_norm(cga_t) > 0.2 and _vec3_dist(w_t, cga_t) < 0.08) or (
        _vec3_norm(att_t) > 0.2 and _vec3_dist(w_t, att_t) < 0.08
    ):
        cancel_t = list(w_t)
    r_root_only = _mat3_to_mat4(r_root, cancel_t)
    return _mat4_mul(_mat4_inv_rigid_or_affine(r_root_only), w_cgf)


def _is_unreset_cgf_translation_cry(
    hull_cry_bounds: tuple[list[float], list[float]] | None,
    raw_min: Sequence[float],
    raw_max: Sequence[float],
    m_root: Sequence[float],
    w_cgf: Sequence[float],
    attach_prefix: Sequence[float],
) -> bool:
    """Detect unreset 3dsMax node translations on R==I CGFs (e.g. K1A1 spacedstock)."""
    if hull_cry_bounds is None:
        return False
    if _vec3_norm((attach_prefix[3], attach_prefix[7], attach_prefix[11])) > 1e-3:
        return False
    if _mat3_max_diff(_rot_only_3x3(m_root), _I3) > 1e-2:
        return False
    if _mat3_max_diff(_rot_only_3x3(w_cgf), _I3) > 1e-2:
        return False
    if _vec3_norm((w_cgf[3], w_cgf[7], w_cgf[11])) <= 0.30:
        return False

    h_min, h_max = hull_cry_bounds
    w_zero = list(w_cgf)
    w_zero[3] = w_zero[7] = w_zero[11] = 0.0
    p_min, p_max = _transform_aabb_cry(raw_min, raw_max, _mat4_mul(attach_prefix, w_zero))
    fits_hull = (
        p_min[2] >= h_min[2] - 0.10
        and p_min[0] >= h_min[0] - 0.20
        and p_max[0] <= h_max[0] + 0.20
        and p_min[1] >= h_min[1] - 0.20
        and p_max[1] <= h_max[1] + 0.20
    )
    if not fits_hull:
        return False

    aft_min, aft_max = _transform_aabb_cry(raw_min, raw_max, _mat4_mul(attach_prefix, w_cgf))
    return bool(
        (aft_min[2] < 0.05 and p_min[2] > 0.20)
        or aft_min[2] < h_min[2] - 0.15
        or aft_min[0] < h_min[0] - 0.40
        or aft_max[0] > h_max[0] + 0.40
        or aft_min[1] < h_min[1] - 0.40
        or aft_max[1] > h_max[1] + 0.40
    )


def _is_prebaked_world_cgf_attach_cry(
    hull_cry_bounds: tuple[list[float], list[float]] | None,
    raw_min: Sequence[float],
    raw_max: Sequence[float],
    m_root: Sequence[float],
    rel_w: Sequence[float],
    attach_prefix: Sequence[float],
    part_id: str = "",
    parent_node: str = "",
) -> bool:
    """Detect CGFs whose vertices are pre-baked in vehicle-world coords while attached to non-zero CGA node."""
    if hull_cry_bounds is None:
        return False
    if _vec3_norm((attach_prefix[3], attach_prefix[7], attach_prefix[11])) <= 0.5:
        return False
    if _mat3_max_diff(_rot_only_3x3(m_root), _I3) > 1e-2:
        return False
    if _mat3_max_diff(_rot_only_3x3(rel_w), _I3) > 1e-2:
        return False

    h_min, h_max = hull_cry_bounds
    p_min, p_max = _transform_aabb_cry(raw_min, raw_max, rel_w)
    raw_in_range = (
        p_min[2] > 0.85
        and p_max[2] <= 3.20
        and p_min[0] >= h_min[0] - 0.50
        and p_max[0] <= h_max[0] + 0.50
        and p_min[1] >= h_min[1] - 0.50
        and p_max[1] <= h_max[1] + 0.50
    )
    if not raw_in_range:
        return False

    aft_min, aft_max = _transform_aabb_cry(raw_min, raw_max, _mat4_mul(attach_prefix, rel_w))
    is_hull_or_noeffect = "_hull" in part_id.lower() or parent_node.lower().startswith(("hull", "noeffect"))
    is_sym_x_displaced = (
        abs(p_min[0] + p_max[0]) < 0.15
        and abs(attach_prefix[3]) > 0.25
        and p_max[2] <= h_max[2] + 0.25
        and aft_min[2] > h_max[2] + 1.00
    )
    return bool(
        aft_max[2] > max(float(h_max[2]), 2.5) + 1.0
        or (is_hull_or_noeffect and p_max[2] <= h_max[2] + 0.25 and aft_min[2] > h_max[2] + 0.50)
        or is_sym_x_displaced
        or aft_max[1] > h_max[1] + 1.50
        or aft_min[1] < h_min[1] - 1.50
        or aft_max[0] > h_max[0] + 1.00
        or aft_min[0] < h_min[0] - 1.00
    )


def _read_cry_chunks(data: bytes) -> tuple[int, dict[int, tuple[int, int, int, int]]]:
    """Parse CryEngine chunk directory. Returns (file_ver, {chunk_id: (ctype, cver, coff, csize)})."""
    if len(data) < 20:
        raise ValueError("CryEngine file too short")
    sig4 = data[:4]
    chunks: dict[int, tuple[int, int, int, int]] = {}
    if sig4 == b"CrCh":
        file_ver, num_chunks, table_offset = struct.unpack_from("<III", data, 4)
        for i in range(num_chunks):
            off = table_offset + i * 16
            if off + 16 > len(data):
                break
            ctype_lo, cver, cid, csize, coff = struct.unpack_from("<HHiII", data, off)
            chunks[cid] = (ctype_lo + 0xCCCBF000, cver, coff, csize)
        return file_ver, chunks

    if data[:7] == b"CryTek\x00":
        _ftype, file_ver, table_offset = struct.unpack_from("<III", data, 8)
        if table_offset + 4 > len(data):
            raise ValueError("Invalid CryTek chunk table offset")
        num_chunks = struct.unpack_from("<I", data, table_offset)[0]
        raw_list: list[tuple[int, int, int, int, int]] = []
        if file_ver == 0x744:
            max_possible = max(0, (len(data) - (table_offset + 4)) // 16)
            count = min(num_chunks, max_possible)
            for i in range(count):
                off = table_offset + 4 + i * 16
                ctype, cver, coff, cid = struct.unpack_from("<IIIi", data, off)
                raw_list.append((ctype, cver, coff, cid, 0))
            for i in range(len(raw_list)):
                ctype, cver, coff, cid, _ = raw_list[i]
                next_off = raw_list[i + 1][2] if i + 1 < len(raw_list) else table_offset
                chunks[cid] = (ctype, cver, coff, max(0, next_off - coff))
        else:
            for i in range(num_chunks):
                off = table_offset + 4 + i * 20
                if off + 20 > len(data):
                    break
                ctype, cver, coff, cid, csize = struct.unpack_from("<IIIiI", data, off)
                chunks[cid] = (ctype, cver, coff, csize)
        return file_ver, chunks

    raise ValueError(f"Unsupported CryEngine file header: {data[:8]!r}")


def _chunk_data_offset(file_ver: int, coff: int) -> int:
    return coff + (16 if file_ver in (0x744, 0x745) else 0)


def _parse_cry_nodes(
    data: bytes,
    file_ver: int,
    chunks: dict[int, tuple[int, int, int, int]],
) -> dict[int, dict[str, Any]]:
    """Parse 0xCCCC000B Node chunks and compute world matrices (meters)."""
    nodes: dict[int, dict[str, Any]] = {}
    for cid, (ctype, cver, coff, _csize) in chunks.items():
        if ctype != _CHUNK_NODE or cver not in (0x823, 0x824):
            continue
        doff = _chunk_data_offset(file_ver, coff)
        if doff + 148 > len(data):
            continue
        name = _decode_cstr(data[doff : doff + 64]) or f"node_{cid}"
        obj_id, parent_id, _num_children, mat_id = struct.unpack_from("<4i", data, doff + 64)
        m = list(struct.unpack_from("<16f", data, doff + 84))
        local_mat = [
            float(m[0]), float(m[4]), float(m[8]), float(m[12]) * 0.01,
            float(m[1]), float(m[5]), float(m[9]), float(m[13]) * 0.01,
            float(m[2]), float(m[6]), float(m[10]), float(m[14]) * 0.01,
            0.0, 0.0, 0.0, 1.0,
        ]
        nodes[cid] = {
            "chunk_id": cid,
            "name": name,
            "name_lower": name.lower(),
            "object_id": obj_id,
            "parent_id": parent_id,
            "mat_id": mat_id,
            "local": local_mat,
        }

    def compute_world(cid: int, visiting: set[int]) -> list[float]:
        nd = nodes[cid]
        if "world" in nd:
            return nd["world"]
        pid = nd["parent_id"]
        if pid in nodes and pid != cid and pid not in visiting:
            visiting.add(cid)
            pw = compute_world(pid, visiting)
            visiting.remove(cid)
            w = _mat4_mul(pw, nd["local"])
        else:
            w = list(nd["local"])
        nd["world"] = w
        return w

    for cid in nodes:
        compute_world(cid, set())
    return nodes


def _rotation_matrix_from_z(axis: Sequence[float]) -> list[float]:
    """Return 3x3 row-major rotation aligning +Z (0,0,1) onto axis."""
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
    length = math.sqrt(ax * ax + ay * ay + az * az)
    if length < 1e-12:
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    ax /= length
    ay /= length
    az /= length
    if az > 0.999999:
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    if az < -0.999999:
        return [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]
    # Rodrigues' formula for v = (0,0,1) x (ax,ay,az) = (-ay, ax, 0)
    vx, vy = -ay, ax
    s2 = vx * vx + vy * vy
    k = (1.0 - az) / s2
    return [
        1.0 - k * vy * vy, k * vx * vy, ax,
        k * vx * vy, 1.0 - k * vx * vx, ay,
        -ax, -ay, az,
    ]


def _make_box_primitive(
    rot3_col_major_raw: Sequence[float],
    center: Sequence[float],
    half_extents: Sequence[float],
) -> tuple[list[list[float]], list[list[int]]]:
    # CryEngine serialized 3x3 matrix is transposed relative to row-major vertex transform.
    r00, r10, r20, r01, r11, r21, r02, r12, r22 = [float(v) for v in rot3_col_major_raw]
    cx, cy, cz = (float(c) for c in center)
    ex, ey, ez = (float(e) for e in half_extents)
    corners = [
        (-ex, -ey, -ez),
        (ex, -ey, -ez),
        (ex, ey, -ez),
        (-ex, ey, -ez),
        (-ex, -ey, ez),
        (ex, -ey, ez),
        (ex, ey, ez),
        (-ex, ey, ez),
    ]
    verts: list[list[float]] = []
    for lx, ly, lz in corners:
        verts.append(
            [
                r00 * lx + r01 * ly + r02 * lz + cx,
                r10 * lx + r11 * ly + r12 * lz + cy,
                r20 * lx + r21 * ly + r22 * lz + cz,
            ]
        )
    faces = [
        [0, 3, 2], [0, 2, 1],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ]
    return verts, faces


def _make_cylinder_primitive(
    center: Sequence[float],
    axis: Sequence[float],
    radius: float,
    half_height: float,
    segments: int = 32,
) -> tuple[list[list[float]], list[list[int]]]:
    rot = _rotation_matrix_from_z(axis)
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = rot
    cx, cy, cz = (float(c) for c in center)
    verts: list[list[float]] = []
    for z_sign in (-1.0, 1.0):
        lz = z_sign * half_height
        for i in range(segments):
            ang = i * (2.0 * math.pi / segments)
            lx = radius * math.cos(ang)
            ly = radius * math.sin(ang)
            verts.append(
                [
                    r00 * lx + r01 * ly + r02 * lz + cx,
                    r10 * lx + r11 * ly + r12 * lz + cy,
                    r20 * lx + r21 * ly + r22 * lz + cz,
                ]
            )
    faces: list[list[int]] = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([i, j, j + segments])
        faces.append([i, j + segments, i + segments])
    for i in range(1, segments - 1):
        faces.append([0, i + 1, i])
        faces.append([segments, segments + i, segments + i + 1])
    return verts, faces


def _make_sphere_primitive(
    center: Sequence[float],
    radius: float,
    rings: int = 12,
    sectors: int = 24,
) -> tuple[list[list[float]], list[list[int]]]:
    cx, cy, cz = (float(c) for c in center)
    verts: list[list[float]] = [[cx, cy, cz + radius]]
    for r in range(1, rings):
        phi = math.pi * r / rings
        sp, cp = math.sin(phi), math.cos(phi)
        for s in range(sectors):
            theta = 2.0 * math.pi * s / sectors
            verts.append(
                [
                    cx + radius * sp * math.cos(theta),
                    cy + radius * sp * math.sin(theta),
                    cz + radius * cp,
                ]
            )
    south_idx = len(verts)
    verts.append([cx, cy, cz - radius])
    faces: list[list[int]] = []
    for s in range(sectors):
        s_next = (s + 1) % sectors
        faces.append([0, 1 + s, 1 + s_next])
    for r in range(rings - 2):
        row0 = 1 + r * sectors
        row1 = 1 + (r + 1) * sectors
        for s in range(sectors):
            s_next = (s + 1) % sectors
            faces.append([row0 + s, row1 + s, row1 + s_next])
            faces.append([row0 + s, row1 + s_next, row0 + s_next])
    last_row = 1 + (rings - 2) * sectors
    for s in range(sectors):
        s_next = (s + 1) % sectors
        faces.append([last_row + s, south_idx, last_row + s_next])
    return verts, faces


class ArmorPhysicsExtractor:
    """Generic extractor for CryEngine 0xCCCC0018/0x800 armor & physics shapes."""

    @staticmethod
    def _resolve_case_path(base_dir: Path, virtual_path: str) -> Path | None:
        norm = _norm_vp(virtual_path)
        if not norm:
            return None
        candidate = base_dir / norm
        if candidate.exists():
            return candidate
        cur = base_dir
        for part in norm.split("/"):
            if not part:
                continue
            nxt = cur / part
            if nxt.exists():
                cur = nxt
                continue
            if not cur.is_dir():
                return None
            match = next((p for p in cur.iterdir() if p.name.lower() == part), None)
            if match is None:
                return None
            cur = match
        return cur if cur.exists() else None

    def _resolve_mtl_submaterials(
        self,
        mtl_name_raw: str,
        asset_vp: str,
        source_dir: Path,
        asset_root: str,
        palette_overrides: dict[str, str],
        warnings: list[str],
        selected_materials: Sequence[str] = (),
    ) -> list[tuple[str, str]]:
        """Resolve MtlName string to ordered list of (Name, SurfaceType) sub-materials."""
        if not mtl_name_raw:
            return []
        raw_norm = _norm_vp(mtl_name_raw)
        if not raw_norm.endswith(".mtl"):
            raw_norm_mtl = f"{raw_norm}.mtl"
        else:
            raw_norm_mtl = raw_norm

        asset_parent = Path(_norm_vp(asset_vp)).parent.as_posix()
        candidates: list[str] = []
        # Exact embedded spelling defects. A global basename fallback for
        # "spaced_armor" picks an unrelated, shorter table on Object 292.
        aliases = {
            ("objects/vehicles/lt/xm1302_lv", "xm1302_lvspaced_armor.mtl"): "xm1302_lv_spaced_armor.mtl",
            ("objects/vehicles/mbt/object292", "spaced_armor.mtl"): "object292_spaced_armor.mtl",
        }
        local_name = aliases.get((asset_parent, raw_norm_mtl), Path(raw_norm_mtl).name)
        if raw_norm_mtl in palette_overrides:
            candidates.append(_norm_vp(palette_overrides[raw_norm_mtl]))
        if "/" not in raw_norm_mtl and asset_parent:
            local = f"{asset_parent}/{local_name}"
            # Bare Cry MtlName chunks refer to the containing directory.
            candidates.extend((palette_overrides.get(local, local), local))
        if "/" in raw_norm_mtl:
            candidates.append(raw_norm_mtl)
        if asset_parent and asset_parent != ".":
            candidates.append(f"{asset_parent}/{Path(raw_norm_mtl).name}")
        if asset_root:
            candidates.append(f"{_norm_vp(asset_root)}/{Path(raw_norm_mtl).name}")
        candidates.append(raw_norm_mtl)
        # The resolver has already collected the explicitly referenced
        # shared tables. A bare Cry name can refer to one of those tables
        # (e.g. Centauro-2_Hull). Never search other vehicle directories.
        if "/" not in raw_norm_mtl:
            matches = {p for p in selected_materials if Path(p).name == raw_norm_mtl}
            if len(matches) == 1:
                candidates.extend(matches)

        mtl_file: Path | None = None
        for cand in candidates:
            hit = self._resolve_case_path(source_dir, cand)
            if hit and hit.is_file():
                mtl_file = hit
                break

        if mtl_file is None:
            warnings.append(f"Armor MTL not found for {asset_vp}: {mtl_name_raw}")
            return []

        try:
            root = parse_material_xml(mtl_file.read_bytes())
        except ET.ParseError as exc:
            warnings.append(f"Failed to parse armor MTL {mtl_file.name}: {exc}")
            return []

        sub_mats = root.findall("./SubMaterials/Material")
        mats = sub_mats if sub_mats else [root]
        return [
            ((m.get("Name") or f"Material_{i}").strip(), (m.get("SurfaceType") or "").strip())
            for i, m in enumerate(mats)
        ]

    @staticmethod
    def _infer_anchor_candidates(source_vp: str) -> list[str]:
        """Infer likely 0x823 anchor bone names from a vehicle attachment filename."""
        stem = Path(_norm_vp(source_vp)).stem
        candidates: list[str] = []

        if "nodest_hull" in stem:
            candidates.extend(["hull_nodest", "hull"])
        elif "nodest_turret02" in stem:
            candidates.extend(["turret02_nodest", "turret02", "turret_nodest", "turret"])
        elif "nodest_turret" in stem:
            candidates.extend(["turret_nodest", "turret"])
        elif "nodest_cannon02" in stem:
            candidates.extend(["cannon02_nodest", "cannon02", "cannonbase02"])
        elif "nodest_cannonbase" in stem:
            candidates.extend(["cannonbase_nodest", "cannonbase"])

        if "aps_turret" in stem:
            candidates.extend(["turret_aps", "turret"])
        elif "aps_hull" in stem:
            candidates.extend(["hull_aps", "hull"])
        elif re.search(r"(?:^|_)aps(?:_|$)", stem):
            candidates.extend(["turret_aps", "hull_aps", "turret", "hull"])

        if "atgm" in stem:
            candidates.extend(["cannon_atgm", "cannonbase02", "cannonbase"])

        era_m = re.search(r"era(\d+)_(hull|turret)", stem)
        if era_m:
            num, loc = era_m.group(1), era_m.group(2)
            candidates.extend([f"{loc}_armor_era{num}", f"{loc}_armor_era{int(num):02d}", loc])

        cage_m = re.search(r"cage(\d*)_(hull|turret|cannonbase)", stem)
        if cage_m:
            num = cage_m.group(1) or "01"
            loc = cage_m.group(2)
            candidates.extend([f"{loc}_armor_cage{num}", f"{loc}_armor_cage01", f"{loc}_armor_cage", loc])

        spaced_m = re.search(r"spaced(?:stock|armor)?(\d*)_(hull|turret|cannonbase)", stem)
        if spaced_m:
            num = spaced_m.group(1) or "01"
            loc = spaced_m.group(2)
            candidates.extend(
                [
                    f"{loc}_armor_spaced_stock{num}",
                    f"{loc}_armor_spaced_stock01",
                    f"{loc}_armor_spaced{num}",
                    loc,
                ]
            )

        app_m = re.search(r"applique(\d*)_(hull|turret|cannonbase)", stem)
        if app_m:
            num = app_m.group(1) or "01"
            loc = app_m.group(2)
            candidates.extend([f"{loc}_armor_applique{num}", f"{loc}_applique{num}", loc])

        if "turret" in stem:
            candidates.append("turret")
        if "cannonbase" in stem:
            candidates.append("cannonbase")
        if "cannon" in stem and "cannonbase" not in stem:
            candidates.append("cannon")
        if "hull" in stem:
            candidates.append("hull")
        return candidates

    @staticmethod
    def _classify_mesh(
        source_vp: str,
        node_name: str,
        mat_name: str,
        surf_type: str,
        include_collision_proxies: bool,
    ) -> tuple[str, bool, bool]:
        """Classify physics mesh into (collection_group, is_collision_proxy, visible)."""
        node_low = node_name.lower()
        mat_low = mat_name.lower()
        surf_low = surf_type.lower()
        src_low = _norm_vp(source_vp)

        local_group = _LOCAL_PROXY_SURFACES.get((src_low, node_low))
        if local_group and mat_low == "proxy" and surf_low == "mat_vehicle_armor":
            return local_group, False, True

        # Generic vehicle collision envelopes (not armor surfaces, not internal modules).
        is_generic_envelope = (
            node_low in _GENERIC_COLLISION_NODES
            or node_low.endswith("_hitbox")
            or (mat_low == "proxy" and surf_low in ("mat_vehicle_armor", "mat_default", ""))
        )

        # Explicit armor/external markers (Proxy Armor is genuine armor, never generic proxy).
        is_armor_or_ext = (
            "proxy armor" in mat_low
            or "era" in surf_low
            or "cage" in surf_low
            or "spaced" in surf_low
            or "nodest" in src_low
            or "aps" in src_low
            or "aps" in surf_low
            or node_low.startswith(("wheel", "sight_"))
        )

        # Internal modules (e.g. ammorack, autoloader, engine, gastank, turretring, fueltank, crew).
        is_internal = (
            not is_armor_or_ext
            and not is_generic_envelope
            and (
                "internal" in mat_low
                or "internal" in surf_low
                or node_low.startswith(
                    (
                        "ammorack",
                        "autoloader",
                        "engine",
                        "gastank",
                        "fueltank",
                        "turretring",
                        "transmission",
                        "radio",
                        "crew_",
                    )
                )
            )
        )

        if is_generic_envelope:
            group_09 = "09 | 碰撞与内部模块" if include_collision_proxies else "09 | 内部模块"
            # In v3 mode, hull_vehicle_proxy is kept hidden so the inner armor layout remains visible.
            visible = node_low not in {"hull_vehicle_proxy", "hull_vehicle_proxy_a"}
            return group_09, True, visible

        if not is_armor_or_ext or is_internal:
            group_09 = "09 | 碰撞与内部模块" if include_collision_proxies else "09 | 内部模块"
            return group_09, False, True

        if "nodest" in src_low or node_low.startswith("sight_") or "aps" in src_low or "aps" in surf_low:
            return "07 | 外部模块与观察装置", False, True
        if node_low.startswith("wheel"):
            return "08 | 轮组", False, True
        if "era" in src_low or "era" in surf_low:
            return "06 | ERA反应装甲", False, True
        if "cage" in src_low or "cage" in surf_low:
            return "05 | 格栅装甲", False, True
        if "spaced" in src_low or "spaced" in surf_low or "applique" in src_low:
            return "04 | 附加与间隙装甲", False, True
        if "cannon" in src_low or ("cannon" in node_low and "cannonbase" not in node_low):
            return "03 | 炮管", False, True
        if "turret" in src_low or "turret" in node_low:
            return "02 | 炮塔", False, True
        return "01 | 车体", False, True

    def _parse_physics_chunk(
        self,
        data: bytes,
        doff: int,
        csize: int,
        coff: int,
        asset_vp: str,
        pid: int,
        warnings: list[str],
    ) -> tuple[int, list[list[float]], list[list[int]], list[int]] | None:
        """Decode MeshPhysicsData (0xCCCC0018 / 0x800) primitive type 0/1/2/5."""
        chunk_end = min(len(data), coff + csize) if csize > 0 else len(data)
        if doff + 96 > chunk_end:
            warnings.append(f"Truncated physics chunk {pid} in {asset_vp}")
            return None

        typ = struct.unpack_from("<I", data, doff + 92)[0]
        prim_mat_id = struct.unpack_from("<I", data, doff + 80)[0]

        if typ == 1:
            if doff + 112 > chunk_end:
                warnings.append(f"Truncated trimesh physics chunk {pid} in {asset_vp}")
                return None
            nv, nf = struct.unpack_from("<2I", data, doff + 96)
            if nv == 0 or nf == 0:
                return None
            p = doff + 112
            if p >= chunk_end:
                return None
            has_vtx_map = data[p]
            p += 1 + (2 * nv if has_vtx_map else 0)
            if p >= chunk_end:
                warnings.append(f"Physics chunk {pid} vtx_map overflow in {asset_vp}")
                return None
            has_foreign_idx = data[p]
            p += 1 + (2 * nf if has_foreign_idx else 0)
            verts_end = p + nv * 12
            faces_end = verts_end + nf * 6
            if faces_end > chunk_end:
                warnings.append(f"Physics chunk {pid} vertex/face buffer overflow in {asset_vp}")
                return None

            verts = [list(struct.unpack_from("<3f", data, p + i * 12)) for i in range(nv)]
            faces = [list(struct.unpack_from("<3H", data, verts_end + i * 6)) for i in range(nf)]
            if faces_end < chunk_end:
                has_mat = data[faces_end]
                ids_off = faces_end + 1
                if has_mat and ids_off + nf <= chunk_end:
                    ids = list(data[ids_off : ids_off + nf])
                else:
                    ids = [0] * nf
            else:
                ids = [0] * nf
            return typ, verts, faces, ids

        if typ == 0:
            if doff + 96 + 64 > chunk_end:
                warnings.append(f"Truncated box physics chunk {pid} in {asset_vp}")
                return None
            a = struct.unpack_from("<9fI6f", data, doff + 96)
            ext = a[13:16]
            if min(ext) <= 0.0:
                warnings.append(f"Degenerate box physics chunk {pid} in {asset_vp}: ext={ext}")
                return None
            verts, faces = _make_box_primitive(a[:9], a[10:13], ext)
            ids = [int(prim_mat_id)] * len(faces)
            return typ, verts, faces, ids

        if typ == 5:
            if doff + 96 + 32 > chunk_end:
                warnings.append(f"Truncated cylinder physics chunk {pid} in {asset_vp}")
                return None
            a = struct.unpack_from("<8f", data, doff + 96)
            center = a[0:3]
            axis = a[3:6]
            radius, hh = float(a[6]), float(a[7])
            # Cross-check against trailing serialized OBB (expected half-extents: radius, radius, hh).
            if doff + 132 + 64 <= chunk_end:
                cyl_obb = struct.unpack_from("<9fI6f", data, doff + 132)
                ox, oy, oz = cyl_obb[13:16]
                if abs(ox - oy) < 1e-4 and abs(ox - hh) < 1e-4 and abs(oz - radius) < 1e-4 and abs(radius - hh) > 1e-4:
                    warnings.append(
                        f"Swapped cylinder radius/half-height corrected via OBB in {asset_vp} chunk {pid}"
                    )
                    radius, hh = hh, radius
            if radius <= 0.0 or hh <= 0.0:
                warnings.append(f"Degenerate cylinder chunk {pid} in {asset_vp}: r={radius}, hh={hh}")
                return None
            verts, faces = _make_cylinder_primitive(center, axis, radius, hh, segments=32)
            ids = [int(prim_mat_id)] * len(faces)
            return typ, verts, faces, ids

        if typ == 2:
            if doff + 96 + 16 > chunk_end:
                return None
            cx, cy, cz, radius = struct.unpack_from("<4f", data, doff + 96)
            if radius <= 0.0:
                return None
            verts, faces = _make_sphere_primitive((cx, cy, cz), radius)
            ids = [int(prim_mat_id)] * len(faces)
            return typ, verts, faces, ids

        warnings.append(f"Unsupported physics primitive type {typ} in {asset_vp} chunk {pid}")
        return None

    @staticmethod
    def _m8_ghd_overlap(meshes: list[ArmorMeshSpec]) -> tuple[list[ArmorMeshSpec], list[str]]:
        """Keep the M8 base GHD and the unique remainder of its third overlay."""
        def eligible(m, filename, size):
            return (m.source_asset.lower() == "objects/vehicles/lt/m8/" + filename
                    and m.source_material == "GHD" and m.source_surface_type == "mat_ghd"
                    and not m.is_collision_proxy and m.shape_type == 1 and len(m.faces) == size)

        bases = [m for m in meshes if eligible(m, "m8_nodest_turret_m8.cgf", 894)]
        overlays = [m for m in meshes if eligible(m, "m8_nodest_applique03_turret_m8.cgf", 516)]
        if len(bases) != 1 or len(overlays) != 1 or bases[0].visible != overlays[0].visible:
            return meshes, []

        def oriented(mesh, face):
            points = tuple(tuple(mesh.vertices[i]) for i in face)
            return min(points[k:] + points[:k] for k in range(3))

        base, overlay = bases[0], overlays[0]
        pool = Counter(oriented(base, face) for face in base.faces)
        kept = []
        for face in overlay.faces:
            key = oriented(overlay, face)
            if pool[key]:
                pool[key] -= 1
            else:
                kept.append(face)
        # Only this audited, exactly coincident, same-winding subset.
        if len(overlay.faces) - len(kept) != 120:
            return meshes, []
        indices = sorted({idx for face in kept for idx in face})
        remap = {idx: n for n, idx in enumerate(indices)}
        trimmed = replace(overlay, vertices=[overlay.vertices[i] for i in indices],
                          faces=[[remap[i] for i in face] for face in kept])
        return ([trimmed if m is overlay else m for m in meshes],
                [f"{Path(overlay.source_asset).name} / {overlay.name} (120)"])

    @staticmethod
    def _verified_same_layer_subsets(
        vehicle_tag: str, meshes: list[ArmorMeshSpec],
    ) -> tuple[list[ArmorMeshSpec], list[str]]:
        """Trim measured, same-facing subsets within the same authored surface."""
        # Retained file, face count, overlaid file, face count, intersection.
        rules = {
            "K21-XC-8_Hull01": (
                ("k21-xc8_nodest01_hull.cgf", 192, "k21-xc8_nodest03_hull.cgf", 48, 48),
                ("k21-xc8_nodest01_hull.cgf", 192, "k21-xc8_nodest04_hull.cgf", 40, 40),
            ),
            "Object292_Hull01": (
                ("object292_nodest_turret.cgf", 1222, "object292_aps_soft.cgf", 186, 87),
                ("object292_nodest_turret.cgf", 1222, "object292_aps_hard.cgf", 1774, 87),
            ),
            "Type99B_Hull01": (
                ("ztz99b_nodest_hull.cgf", 1991, "ztz99b_spacedstock01_hull.cgf", 636, 172),
            ),
            "Object187_Hull01": (
                ("object187_nodest01_turret.cgf", 184, "object187_nodest_turret.cgf", 52, 28),
            ),
            "M1134_Hull01": (
                ("m1134_nodest_hull.cgf", 146, "m1134_nodest_applique01_hull.cgf", 148, 72),
            ),
            "BTR-82A_Hull01": (
                ("btr-82a_applique01_hull.cgf", 1330, "btr-82a_cage_hull.cgf", 1030, 306),
            ),
            "Wiesel1-HOT_Hull01": (
                ("wiesel1tow_nodest_hull_hot.cgf", 162, "wiesel1tow_spacedstock01_hull.cgf", 108, 108),
            ),
            "Leopard1_Hull01": (
                ("leopard1_nodest_turret_leopard1.cgf", 1532,
                 "leopard1_nodest_turret_applique01_leopard1.cgf", 1532, 853),
            ),
            **{tag: (
                ("object155_nodest_hull.cgf", 1016, "object155_nodest02_hull.cgf", 1005, 98),
                *(("object155_spacedstock01_hull.cgf", n, "object155_spacedstock02_hull.cgf", n, n, slot)
                  for slot, n in ((2, 84), (3, 12), (4, 52))),
            ) for tag in ("T-55_Hull01", "T-55-Enigma_Hull01")},
            "FV4201_Hull01": (
                ("chieftainmk5_nodest_turret_chieftain.cgf", 358,
                 "chieftainmk5_nodest_turret_applique_chieftain.cgf", 302, 227),
            ),
            "FV4201-Mk2_Hull01": (
                ("chieftainmk5_nodest_turret_chieftain.cgf", 358,
                 "chieftainmk5_nodest_turret_applique_chieftain.cgf", 302, 227),
            ),
            "FV4201-Mk6-Promo_Hull01": (
                ("chieftainmk5_nodest_turret_chieftain.cgf", 358,
                 "chieftainmk5_nodest_turret_applique_chieftain.cgf", 302, 227),
            ),
            "FV4201-Mk11_Hull01": (
                ("chieftainmk11_nodest_turret_chieftainmk11.cgf", 664,
                 "chieftainmk11_nodest_turret_applique_chieftainmk11.cgf", 70, 70),
            ),
            "AMX-13-DCA_Hull01": tuple(
                ("amx-13-dca_spacedstock01_turret.cgf", n,
                 "amx-13-dca_spacedstock02_turret.cgf", n, overlap, slot)
                for slot, n, overlap in ((2, 68, 68), (3, 24, 18), (4, 40, 40), (5, 134, 134))
            ),
            **{tag: tuple(
                ("type96_applique_turret.cgf", n, "type96_spacedstock01_turret.cgf", n, overlap, slot)
                for slot, n, overlap in ((2, 62, 62), (3, 34, 34), (12, 63, 47),
                                         (13, 14, 14), (14, 10, 10), (15, 18, 10))
            ) for tag in ("Type96_Hull01", "Type96A_Hull01")},
        }.get(vehicle_tag, ())
        layer = (("Proxy Armor 01", "mat_BTR-82A_spaced_group1")
                 if vehicle_tag == "BTR-82A_Hull01" else ("GHD", "mat_ghd"))
        def find(filename, n, expected_layer):
            return [m for m in meshes if Path(m.source_asset).name == filename
                    and m.visible and not m.is_collision_proxy and m.shape_type == 1
                    and (m.source_material, m.source_surface_type) == expected_layer
                    and len(m.faces) == n]

        def corners(m, face):
            return tuple(tuple(m.vertices[k]) for k in face)

        removed = []
        for owner, count, other, n, expected, *specific_slot in rules:
            if specific_slot:
                # The assembly with the upgrade keeps some distinct stock
                # faces even in the same layer. Require the exact slot too.
                slot, = specific_slot
                family = vehicle_tag.removesuffix("_Hull01")
                layer = (f"Proxy Armor {slot:02d}", f"mat_{family}_turret_spaced_group{slot}")
                if vehicle_tag in {"T-55_Hull01", "T-55-Enigma_Hull01"}:
                    layer = (f"Proxy Armor {slot:02d}", f"mat_{family}_spaced_group{slot}")
            base, overlay = find(owner, count, layer), find(other, n, layer)
            if len(base) != 1 or len(overlay) != 1:
                continue
            keep, extra = base[0], overlay[0]
            # The 292 hard variant uses another parent frame, introducing
            # < 0.17 micrometres of coordinate error. Match all corners
            # including winding, allowing cyclic shifts but no reflection.
            tol = {"object292_aps_hard.cgf": 2e-7, "btr-82a_cage_hull.cgf": 4e-9,
                   "object155_nodest02_hull.cgf": 1e-7,
                   "chieftainmk5_nodest_turret_applique_chieftain.cgf": 5.4e-7,
                   "type96_spacedstock01_turret.cgf": 2e-7}.get(other, 0.0)
            pool = [corners(keep, f) for f in keep.faces]
            buckets = {}
            for j, tri in enumerate(pool):
                buckets.setdefault(round(min(p[0] for p in tri) * 1e5), []).append(j)
            used, rest = set(), []
            for f in extra.faces:
                tri = corners(extra, f)
                key = round(min(p[0] for p in tri) * 1e5)
                matches = (j for b in (key, key-1, key+1) for j in buckets.get(b, ()) if j not in used)
                match = next((j for j in matches if any(
                    all(abs(x-y) <= tol for i, p in enumerate(tri)
                        for x, y in zip(p, pool[j][(i+step) % 3])) for step in range(3))), None)
                if match is None:
                    rest.append(f)
                else:
                    used.add(match)
            if len(used) != expected:
                continue
            removed.append(f"{other} / {extra.name} ({expected})")
            if not rest:
                meshes = [m for m in meshes if m is not extra]
                continue
            indices = sorted({i for face in rest for i in face})
            remap = {v: j for j, v in enumerate(indices)}
            trimmed = replace(extra, vertices=[extra.vertices[i] for i in indices],
                              faces=[[remap[i] for i in f] for f in rest])
            meshes = [trimmed if m is extra else m for m in meshes]
        return meshes, removed

    @staticmethod
    def _unique_authored_surfaces(
        vehicle_tag: str, meshes: list[ArmorMeshSpec],
    ) -> tuple[list[ArmorMeshSpec], list[str]]:
        """Remove proven redundant surfaces in vehicle space.

        Adjacent panels often share a few triangles. Even fully coincident
        internal, GHD and outer layers can be independent records. Never do
        general position welding. Partial masks require exact source pairs.
        """
        if vehicle_tag in {"M8_Hull01", "M8-BTN_Hull01"}:
            return ArmorPhysicsExtractor._m8_ghd_overlap(meshes)
        if vehicle_tag in {"K21-XC-8_Hull01", "Object292_Hull01", "Type99B_Hull01",
                           "M1134_Hull01", "BTR-82A_Hull01", "Object187_Hull01",
                           "Wiesel1-HOT_Hull01", "Type96A_Hull01", "Type96_Hull01",
                           "FV4201_Hull01", "FV4201-Mk11_Hull01", "FV4201-Mk6-Promo_Hull01",
                           "Leopard1_Hull01", "T-55_Hull01", "T-55-Enigma_Hull01",
                           "AMX-13-DCA_Hull01", "FV4201-Mk2_Hull01"}:
            return ArmorPhysicsExtractor._verified_same_layer_subsets(vehicle_tag, meshes)
        # (candidate source, retained source) within the active assembly.
        rules = {
            "Challenger2-140_Hull01": ("challenger2b-140_spacedstock03_hull.cgf",
                                        "challenger2b-140_applique01_hull.cgf"),
            "Leopard2A7-140_Hull01": ("leopard2a7_nodest_applique01_turret_leopard2a7-140.cgf",
                                       "leopard2a7_nodest_turret_leopard2a7-140.cgf"),
            "Leclerc-Termi_Hull01": ("leclerc--t4-140.cga", "leclerc--t4-140.cga"),
            "Leclerc-AZUR_Hull01": ("leclerc--leclerc.cga", "leclerc--leclerc.cga"),
            "Leclerc-T40_Hull01": ("leclerc--t40.cga", "leclerc--t40.cga"),
        }
        pair = rules.get(vehicle_tag)
        # These two families have independent NoEffect records embedded
        # again, with the same GHD material, in the NoDest surface.
        bundled = {
            "CV90120-Ghost_Hull01": ({"cv90120_turret_machinegun.cgf"}, "cv90120_turret_cv90120-t ghost.cgf"),
            "TOS-1M_Hull01": ({"tos-1m_cannonbase_sensor.cgf"}, "tos-1m_nodest_cannonbase.cgf"),
            "Type10_Hull01": ({f"type10_noeffect{i:02d}_turret_type10.cgf" for i in range(1, 7)},
                              "type10_nodest_turret_type10.cgf"),
        }.get(vehicle_tag)
        if not pair and not bundled:
            return meshes, []

        def contained(m: ArmorMeshSpec, ref: ArmorMeshSpec) -> bool:
            # Decimal rounding splits equal points across a cell boundary.
            # Match all three corners and consume each face only once. The
            # Ghost uses two coordinate frames for the same 152 faces. Its
            # rounded exporter values can also change the sorted vertex order.
            ghost = vehicle_tag == "CV90120-Ghost_Hull01"
            tol = 2e-6 if ghost else 1e-6
            def faces(mesh: ArmorMeshSpec):
                return [tuple(sorted(tuple(mesh.vertices[i]) for i in tri)) for tri in mesh.faces]

            pool = faces(ref)
            for tri in faces(m):
                for j, other in enumerate(pool):
                    if abs(tri[0][0] - other[0][0]) > tol:
                        continue
                    if any(all(abs(x-y) <= tol for a,b in zip(tri,corners)
                               for x,y in zip(a,b))
                           for corners in (permutations(other) if ghost else (other,))):
                        pool.pop(j)
                        break
                else:
                    return False
            return True

        def triangles(mesh: ArmorMeshSpec) -> Counter:
            points = [tuple(round(value, 6) for value in point) for point in mesh.vertices]
            return Counter(tuple(sorted(points[i] for i in face)) for face in mesh.faces)

        kept: list[ArmorMeshSpec] = []
        removed: list[str] = []
        for m in meshes:
            if vehicle_tag == "Leclerc-T40_Hull01":
                # T40 uses the same node *name* twice. Compare with retained
                # instances only to avoid eliminating both copies.
                if (m.name.startswith("ammorack |") and m.faces and not m.is_collision_proxy
                        and Path(m.source_asset).name == "leclerc--t40.cga"
                        and any(ref.name == m.name and ref.source_asset == m.source_asset
                                and not ref.is_collision_proxy and ref.visible == m.visible
                                and ref.source_material == m.source_material
                                and ref.source_surface_type == m.source_surface_type
                                and len(ref.faces) == len(m.faces) and contained(m, ref)
                                for ref in kept)):
                    removed.append(f"leclerc--t40.cga / {m.name} ({len(m.faces)})")
                else:
                    kept.append(m)
                continue
            if bundled:
                candidates, owner = bundled
                if (Path(m.source_asset).name in candidates and m.faces and not m.is_collision_proxy
                        and ((vehicle_tag == "CV90120-Ghost_Hull01"
                              and m.source_material.lower().startswith("proxy armor ")
                              and m.source_surface_type.lower().startswith("mat_cv90120-ghost_turret_group"))
                             or (m.source_material == "GHD" and m.source_surface_type == "mat_ghd"))
                        and any(Path(ref.source_asset).name == owner and ref.visible == m.visible
                                and not ref.is_collision_proxy and ref.source_material == m.source_material
                                and ref.source_surface_type == m.source_surface_type
                                and contained(m, ref) for ref in meshes)):
                    removed.append(f"{Path(m.source_asset).name} / {m.name} ({len(m.faces)})")
                else:
                    kept.append(m)
                continue
            assert pair is not None
            if (Path(m.source_asset).name != pair[0] or m.is_collision_proxy or not m.faces
                    or (pair[0] == pair[1] and not m.name.startswith("ammorack |"))):
                kept.append(m)
                continue
            other = Counter()
            for ref in meshes:
                if (ref is m or ref.is_collision_proxy or Path(ref.source_asset).name != pair[1]
                        or ref.visible != m.visible):
                    continue
                if pair[0] == pair[1] and not ref.name.startswith("ammorack01 |"):
                    continue
                if (not m.source_surface_type or m.source_surface_type != ref.source_surface_type
                        or m.source_material != ref.source_material):
                    continue
                other.update(triangles(ref))
            if other and not (triangles(m) - other):
                removed.append(f"{pair[0]} / {m.name} ({len(m.faces)})")
            else:
                kept.append(m)
        return kept, removed

    def extract(
        self,
        asset_plan: ResolvedAssetPlan,
        source_dir: Path,
        geometry_result: GeometryConvertResult | None = None,
        include_collision_proxies: bool = True,
    ) -> ArmorExtractionResult:
        """Parse MeshPhysicsData 0xCCCC0018/0x800 across all armor & nodest assets."""
        source_dir = Path(source_dir)
        warnings: list[str] = []
        vehicle_tag = str(getattr(asset_plan, "vehicle_tag", "vehicle"))
        separate_wheels = vehicle_tag.removesuffix("_Hull01") in WHEEL_SECTION_VEHICLES
        asset_root = str(getattr(asset_plan, "asset_root", "") or "")
        main_norm = _norm_vp(str(getattr(asset_plan, "main_model_path", "") or ""))
        selected_materials = tuple(_norm_vp(p) for p in getattr(asset_plan, "material_files", ()) or ())
        palette_overrides = {
            _norm_vp(k): _norm_vp(v)
            for k, v in (getattr(asset_plan, "palette_overrides", {}) or {}).items()
        }

        excluded = {
            _norm_vp(str(item.get("path", "")))
            for item in (getattr(asset_plan, "excluded_assets", []) or [])
            if item.get("path")
        }

        # Build main CGA anchor lookup (node_name_lower -> orthonormalized world/local 4x4 meters).
        anchors: dict[str, list[float]] = {}
        anchor_locals: dict[str, list[float]] = {}
        if geometry_result is not None:
            for nd in getattr(geometry_result, "cga_nodes", []) or []:
                nm = str(nd.get("name_lower") or nd.get("name") or "").lower()
                wmat = nd.get("world_matrix")
                lmat = nd.get("local_matrix")
                if nm and isinstance(wmat, list) and len(wmat) == 16:
                    anchors[nm] = _orthonormalize_rigid([float(x) for x in wmat])
                if nm and isinstance(lmat, list) and len(lmat) == 16:
                    anchor_locals[nm] = _orthonormalize_rigid([float(x) for x in lmat])

        if main_norm:
            main_file = self._resolve_case_path(source_dir, main_norm)
            if main_file and main_file.is_file():
                try:
                    m_data = main_file.read_bytes()
                    m_ver, m_chunks = _read_cry_chunks(m_data)
                    m_nodes = _parse_cry_nodes(m_data, m_ver, m_chunks)
                    for nd in m_nodes.values():
                        anchors.setdefault(nd["name_lower"], _orthonormalize_rigid(nd["world"]))
                        anchor_locals.setdefault(nd["name_lower"], _orthonormalize_rigid(nd["local"]))
                except Exception as exc:
                    warnings.append(f"Failed to parse anchors from {main_norm}: {exc}")

        # Map each source asset to one or more attachment specs (parent_node, transform_matrix, part_id).
        part_bindings: dict[str, list[tuple[str, list[float] | None, str]]] = {}
        for part in getattr(asset_plan, "parts", []) or []:
            sp = _norm_vp(str(getattr(part, "source_path", "") or ""))
            if not sp or sp in excluded:
                continue
            if not getattr(part, "visible", True):
                continue
            pnode = str(getattr(part, "parent_node", "") or "")
            pid_str = str(getattr(part, "part_id", "") or Path(sp).stem)
            tmat = getattr(part, "transform_matrix", None)
            part_bindings.setdefault(sp, []).append(
                (pnode, [float(x) for x in tmat] if tmat is not None else None, pid_str)
            )

        boxer_root = "objects/vehicles/afv/boxertracked/boxertracked_cannon"
        hybrid = (vehicle_tag == "Boxer-Tracked_Hull01" and boxer_root + "05.cgf" in part_bindings)
        for vp in getattr(asset_plan, "physics_sources", []) or ():
            norm = _norm_vp(str(vp))
            socket = ARMOR_ONLY_BINDINGS.get((vehicle_tag, Path(norm).name))
            if hybrid and norm == boxer_root + "03.cgf":
                socket = "cannon02"
            if socket and socket in anchors and norm not in excluded:
                part_bindings.setdefault(norm, [(socket, None, Path(norm).stem)])

        # Ordered list of physics source files (main_norm always first to establish hull_cry_bounds).
        display_parts = {
            "Object287_Hull01": {f"missile0{i}.cgf": (f"missle0{i}", faces)
                                 for i,faces in enumerate((1034,180,259,158),1)},
            "C13-TUA_Hull01": {
                "c13-tua_misslemount.cgf": ("g_mount",1422),
                "c13-tua_missile01_turret_c13-tua.cgf": ("g_missile01_turret_c13-tua",110),
                "c13-tua_missile02_turret_c13-tua.cgf": ("g_missile02_turret_c13-tua",110),
                "c13-tua_hatch01.cgf": ("g_hatch01",128),
                "door_skinned.chr": ("door_skinned",582),
            },
        }.get(vehicle_tag, {})
        ordered_sources: list[str] = []
        seen_src: set[str] = set()

        def add_source(vp: str) -> None:
            norm = _norm_vp(vp)
            if not norm or norm in excluded or norm in seen_src:
                return
            if not norm.endswith((".cga", ".cgf")) and Path(norm).name not in display_parts:
                return
            seen_src.add(norm)
            ordered_sources.append(norm)

        if main_norm:
            add_source(main_norm)
        for phys_vp in getattr(asset_plan, "physics_sources", []) or []:
            add_source(str(phys_vp))
        for sp in part_bindings:
            add_source(sp)

        meshes: list[ArmorMeshSpec] = []
        mtl_cache: dict[tuple[str, str], list[tuple[str, str]]] = {}
        hull_cry_bounds: tuple[list[float], list[float]] | None = None
        hull_min_acc = [float("inf"), float("inf"), float("inf")]
        hull_max_acc = [float("-inf"), float("-inf"), float("-inf")]

        for src_vp in ordered_sources:
            src_file = self._resolve_case_path(source_dir, src_vp)
            if src_file is None or not src_file.is_file():
                warnings.append(f"Missing armor physics source file: {src_vp}")
                continue
            try:
                data = src_file.read_bytes()
                file_ver, chunks = _read_cry_chunks(data)
            except Exception as exc:
                warnings.append(f"Failed to read CryEngine chunks in {src_vp}: {exc}")
                continue

            nodes = _parse_cry_nodes(data, file_ver, chunks)
            if not nodes:
                continue

            mtl_chunks: dict[int, str] = {}
            first_mtl = ""
            for cid, (ctype, _cver, coff, _csize) in chunks.items():
                if ctype == _CHUNK_MTL_NAME:
                    doff = _chunk_data_offset(file_ver, coff)
                    if doff + 128 <= len(data):
                        mname = _decode_cstr(data[doff : doff + 128])
                        mtl_chunks[cid] = mname
                        if not first_mtl and mname:
                            first_mtl = mname

            is_main = src_vp == main_norm
            is_cgf = src_vp.endswith(".cgf")

            if is_main:
                # Main CGA keeps identity attach_prefix and no root replacement.
                placement_list: list[tuple[str, list[float], list[float] | None, str]] = [
                    ("root", list(_IDENTITY_4X4), None, Path(src_vp).stem)
                ]
            else:
                bindings = part_bindings.get(src_vp)
                placement_list = []
                if bindings:
                    for pnode, tmat, pid_str in bindings:
                        pl = pnode.lower()
                        anchor_mat = anchors.get(pl)
                        cga_loc = anchor_locals.get(pl)
                        if tmat is not None and not _is_identity(tmat, tol=1e-4):
                            # CryEngine .cdf Position/Rotation are vehicle-world transforms.
                            attach_prefix = _orthonormalize_rigid(tmat)
                        elif anchor_mat is not None:
                            attach_prefix = anchor_mat
                        else:
                            inferred_key = next(
                                (c for c in self._infer_anchor_candidates(src_vp) if c in anchors),
                                None,
                            )
                            if inferred_key is not None:
                                attach_prefix = anchors[inferred_key]
                                cga_loc = anchor_locals.get(inferred_key)
                            else:
                                attach_prefix = list(_IDENTITY_4X4)
                                if pl not in ("", "root"):
                                    warnings.append(f"Anchor '{pnode}' not found for {src_vp}; using identity")
                        placement_list.append((pnode or "attachment", attach_prefix, cga_loc, pid_str))
                else:
                    inferred_key = next(
                        (c for c in self._infer_anchor_candidates(src_vp) if c in anchors),
                        None,
                    )
                    if inferred_key is None:
                        warnings.append(f"No anchor matched for physics source {src_vp}; using identity")
                        attach_prefix = list(_IDENTITY_4X4)
                        cga_loc = None
                    else:
                        attach_prefix = anchors[inferred_key]
                        cga_loc = anchor_locals.get(inferred_key)
                    placement_list.append(("inferred", attach_prefix, cga_loc, Path(src_vp).stem))

            for inst_idx, (pnode_label, attach_prefix, parent_cga_local, pid_str) in enumerate(placement_list):
                seen_phys: set[tuple[int, int]] = set()
                for nd in nodes.values():
                    if "$lod" in nd["name_lower"]:
                        continue
                    obj_id = nd["object_id"]
                    if obj_id not in chunks:
                        continue
                    mc_type, mc_ver, mc_off, _mc_size = chunks[obj_id]
                    if mc_type != _CHUNK_MESH or mc_ver not in (0x800, 0x801):
                        continue
                    m_doff = _chunk_data_offset(file_ver, mc_off)
                    if m_doff + 108 > len(data):
                        continue
                    phy_ids = struct.unpack_from("<4I", data, m_doff + 92)
                    # These sockets have no matching physicalized surface. Include
                    # the original visible piece separately without claiming thickness.
                    expected = display_parts.get(Path(src_vp).name)
                    if expected and nd["name_lower"] == expected[0] and not any(phy_ids):
                        frame = attach_prefix
                        if expected[0] == "missle03":
                            frame = _mat4_mul(frame, nd["world"])
                        verts, faces = _display_assembly(data, file_ver, chunks, m_doff, expected[1], frame)
                        meshes.append(ArmorMeshSpec(
                            name=nd["name"] + " | Display only", collection_group="06 | 外形补件（非装甲）",
                            source_asset=src_vp, physics_chunk_id=-1, shape_type=1,
                            vertices=verts, faces=faces, source_material="Display only",
                            source_surface_type="", thickness_mm="UNVERIFIED", is_collision_proxy=False,
                            visible=True))
                    if is_main and nd["name_lower"] == "hull" and m_doff + 132 <= len(data):
                        bx0, by0, bz0, bx1, by1, bz1 = struct.unpack_from("<6f", data, m_doff + 108)
                        if bx0 < bx1 and by0 < by1 and bz0 < bz1:
                            hb_min, hb_max = _transform_aabb_cry(
                                (bx0, by0, bz0), (bx1, by1, bz1), nd["world"]
                            )
                            for k in range(3):
                                if hb_min[k] < hull_min_acc[k]:
                                    hull_min_acc[k] = hb_min[k]
                                if hb_max[k] > hull_max_acc[k]:
                                    hull_max_acc[k] = hb_max[k]

                    # Render-only nodes can have authoring placeholders. A
                    # material table is needed only for an actual physics chunk.
                    if not any(pid and pid in chunks and chunks[pid][:2] == (_CHUNK_MESH_PHYSICS, 0x800)
                               for pid in phy_ids):
                        continue
                    mtl_raw = mtl_chunks.get(nd["mat_id"], first_mtl)
                    local_proxy_role = ""
                    # These tables are referenced by the main CGA only. The
                    # 29-slot T-90A spelling has the same indices as the CDF
                    # hull table. The two-entry placeholders on the other
                    # two bodies are local proxy IDs, not hull slots 0/1.
                    if (is_main and vehicle_tag in {"T-90A_Hull01", "Type96B_Hull01", "PTZ-89_Hull01"}
                            and mtl_raw.lower() in {"t-90a_hull", "material #190", "material #191",
                                                   "material #409", "material #368"}
                            and not (source_dir / Path(src_vp).parent / (mtl_raw.lower() + ".mtl")).is_file()):
                        if (vehicle_tag == "T-90A_Hull01" and mtl_raw.lower() == "t-90a_hull"
                                and src_vp == "objects/vehicles/mbt/t-90/t-90--t-90a.cga"):
                            mtl_raw = "t-90_hull"
                        elif (vehicle_tag == "Type96B_Hull01" and mtl_raw == "Material #190"
                              and nd["name_lower"] == "hull_proxy"
                              and src_vp == "objects/vehicles/mbt/type96b/type96b--96b.cga"):
                            mtl_raw, local_proxy_role = "type96b_hull", "Proxy"
                        elif (vehicle_tag == "PTZ-89_Hull01"
                              and src_vp == "objects/vehicles/td/type89chinese/type89chinese--hull.cga"):
                            local_proxy_role = {
                                ("Material #191", "hull_proxy"): "Proxy",
                                ("Material #409", "tread_left_hitbox"): "Proxy Wheels",
                                ("Material #368", "tread_right_hitbox"): "Proxy Wheels",
                            }.get((mtl_raw, nd["name_lower"]), "")
                            if local_proxy_role:
                                mtl_raw = "type89chinese_hull"
                    if (vehicle_tag == "Leclerc-AZUR_Hull01"
                            and src_vp == "objects/vehicles/mbt/leclerc/leclerc--leclerc.cga"
                            and nd["name"].lower() == "proxy_a" and mtl_raw == "Material #135"):
                        # This placeholder references hull slot 10, Proxy.
                        # The T40 layout names the same envelope explicitly.
                        mtl_raw = "leclerc_hull"
                    if (vehicle_tag == "PT-76_Hull01"
                            and src_vp == "objects/vehicles/lt/pt-76/pt-76_turret_pt-76.cgf"
                            and nd["name_lower"] == "g_turret_pt-76" and mtl_raw == "Material #218"):
                        mtl_raw = "PT-76_Turret_PT-76"
                    cache_key = (src_vp, mtl_raw)
                    if cache_key not in mtl_cache:
                        mtl_cache[cache_key] = self._resolve_mtl_submaterials(
                            mtl_raw, src_vp, source_dir, asset_root, palette_overrides, warnings,
                            selected_materials,
                        )
                    sub_mats = mtl_cache[cache_key]
                    if local_proxy_role:
                        # Match the body's named proxy material. Keep local
                        # face IDs and geometry; do not invent armour groups.
                        proxy_slots = [r for r in sub_mats if r[0] == local_proxy_role]
                        sub_mats = proxy_slots * 2 if len(proxy_slots) == 1 else []
                        if not sub_mats:
                            warnings.append(f"Unresolved local proxy role {local_proxy_role} in {src_vp}")

                    if is_cgf and not is_main:
                        root_nd = nd
                        seen_anc = {nd["chunk_id"]}
                        while root_nd["parent_id"] in nodes and root_nd["parent_id"] not in seen_anc:
                            root_nd = nodes[root_nd["parent_id"]]
                            seen_anc.add(root_nd["chunk_id"])
                        m_root = root_nd["world"]
                        w_cgf = nd["world"]
                        # Same duplicate 0.5 m as the visible CGF. The unit
                        # rotation early return below otherwise keeps it twice.
                        if (vehicle_tag == "Boxer-Tracked_Hull01" and pnode_label == "cannon02"
                                and src_vp in {boxer_root + s for s in ("03.cgf", "04.cgf", "05.cgf")}
                                and parent_cga_local and abs(w_cgf[7] - 0.5) < 1e-4
                                and abs(parent_cga_local[7] - w_cgf[7]) < 1e-4):
                            w_cgf = list(w_cgf)
                            w_cgf[7] = 0.0
                        if uses_type99a_socket_space(vehicle_tag, src_vp, nd["name_lower"], nd["local"]):
                            # Same source node as the visible primary mesh.
                            w_cgf = m_root
                        base_rel_w = _resolve_cgf_relative_transform_cry(
                            m_root=m_root,
                            w_cgf=w_cgf,
                            cga_local=parent_cga_local,
                            attach_prefix=attach_prefix,
                        )
                    else:
                        m_root = list(_IDENTITY_4X4)
                        base_rel_w = nd["world"]

                    for pid in phy_ids:
                        if not pid or (nd["chunk_id"], pid) in seen_phys or pid not in chunks:
                            continue
                        pt, pv, po, ps = chunks[pid]
                        if pt != _CHUNK_MESH_PHYSICS or pv != 0x800:
                            continue
                        seen_phys.add((nd["chunk_id"], pid))

                        parsed = self._parse_physics_chunk(
                            data, _chunk_data_offset(file_ver, po), ps, po, src_vp, pid, warnings
                        )
                        if parsed is None:
                            continue
                        shape_type, raw_verts, raw_faces, face_mat_ids = parsed
                        if not raw_verts:
                            continue

                        if is_cgf and not is_main:
                            raw_min = [min(v[k] for v in raw_verts) for k in range(3)]
                            raw_max = [max(v[k] for v in raw_verts) for k in range(3)]
                            rel_w = list(base_rel_w)
                            att_eff = list(attach_prefix)
                            if _is_unreset_cgf_translation_cry(
                                hull_cry_bounds, raw_min, raw_max, m_root, rel_w, attach_prefix
                            ):
                                rel_w[3] = rel_w[7] = rel_w[11] = 0.0
                            elif _is_prebaked_world_cgf_attach_cry(
                                hull_cry_bounds,
                                raw_min,
                                raw_max,
                                m_root,
                                rel_w,
                                attach_prefix,
                                part_id=pid_str,
                                parent_node=pnode_label,
                            ):
                                att_eff[3] = att_eff[7] = att_eff[11] = 0.0
                            world_xform = _mat4_mul(att_eff, rel_w)
                        else:
                            world_xform = _mat4_mul(attach_prefix, base_rel_w)

                        for mi in sorted(set(face_mat_ids)):
                            if 0 <= mi < len(sub_mats):
                                mat_name, surf_type = sub_mats[mi]
                            else:
                                mat_name, surf_type = f"Material_{mi}", ""

                            group, is_proxy, visible = self._classify_mesh(
                                src_vp, nd["name"], mat_name, surf_type, include_collision_proxies
                            )
                            if is_proxy and not include_collision_proxies and not (
                                is_main and separate_wheels and wheel_container(nd["name_lower"])
                            ):
                                continue

                            sub_faces = [f for f, k in zip(raw_faces, face_mat_ids) if k == mi]
                            if hybrid and src_vp == boxer_root + "03.cgf":
                                # Both racks are present in 03. Never replace
                                # the different 646-face right rack from 05.
                                left = [f for f in sub_faces if all(raw_verts[j][0] < 0 for j in f)]
                                if len(sub_faces) != 376 or len(left) != 188:
                                    raise ValueError("Unexpected Boxer hybrid donor physics")
                                sub_faces = left
                            if not sub_faces:
                                continue
                            used_verts = sorted({vi for f in sub_faces for vi in f})
                            if max(used_verts) >= len(raw_verts):
                                warnings.append(f"Vertex index out of range in {src_vp} chunk {pid}")
                                continue
                            remap = {old_i: new_i for new_i, old_i in enumerate(used_verts)}
                            xformed_verts = [_transform_point(world_xform, raw_verts[old_i]) for old_i in used_verts]
                            remapped_faces = [[remap[f[0]], remap[f[1]], remap[f[2]]] for f in sub_faces]
                            if pid_str == "aps_hard" and "challenger2b-140/" in src_vp:
                                from .challenger_mounts import rear_mount, fit_physics
                                mount = rear_mount(vehicle_tag, main_norm, src_vp, data)
                                if mount:
                                    xformed_verts = fit_physics(xformed_verts, remapped_faces, mount)

                            if is_main and not is_proxy and nd["name_lower"] == "hull":
                                for vx, vy, vz in xformed_verts:
                                    if vx < hull_min_acc[0]: hull_min_acc[0] = vx
                                    if vy < hull_min_acc[1]: hull_min_acc[1] = vy
                                    if vz < hull_min_acc[2]: hull_min_acc[2] = vz
                                    if vx > hull_max_acc[0]: hull_max_acc[0] = vx
                                    if vy > hull_max_acc[1]: hull_max_acc[1] = vy
                                    if vz > hull_max_acc[2]: hull_max_acc[2] = vz

                            suffix = f"#{inst_idx + 1}" if len(placement_list) > 1 else ""
                            mesh_name = f"{nd['name']}{suffix} | {mat_name}"
                            meshes.append(
                                ArmorMeshSpec(
                                    name=mesh_name,
                                    collection_group=group,
                                    source_asset=src_vp,
                                    physics_chunk_id=pid,
                                    shape_type=shape_type,
                                    vertices=xformed_verts,
                                    faces=remapped_faces,
                                    source_material=mat_name,
                                    source_surface_type=surf_type,
                                    thickness_mm="UNVERIFIED",
                                    is_collision_proxy=is_proxy,
                                    visible=visible,
                                )
                            )

            if is_main:
                if hull_min_acc[0] == float("inf"):
                    for m in meshes:
                        if m.source_asset == src_vp and not m.is_collision_proxy and m.collection_group == "01 | 车体":
                            for vx, vy, vz in m.vertices:
                                if vx < hull_min_acc[0]: hull_min_acc[0] = vx
                                if vy < hull_min_acc[1]: hull_min_acc[1] = vy
                                if vz < hull_min_acc[2]: hull_min_acc[2] = vz
                                if vx > hull_max_acc[0]: hull_max_acc[0] = vx
                                if vy > hull_max_acc[1]: hull_max_acc[1] = vy
                                if vz > hull_max_acc[2]: hull_max_acc[2] = vz
                if hull_min_acc[0] != float("inf"):
                    hull_cry_bounds = (list(hull_min_acc), list(hull_max_acc))

        if separate_wheels:
            meshes = split_wheel_sections(meshes, main_norm)
            if not include_collision_proxies:
                meshes = [m for m in meshes if not m.is_collision_proxy]
        meshes, duplicate_surfaces = self._unique_authored_surfaces(vehicle_tag, meshes)
        collections = sorted({m.collection_group for m in meshes})
        by_shape: dict[str, int] = {}
        by_collection: dict[str, int] = {}
        for m in meshes:
            by_shape[str(m.shape_type)] = by_shape.get(str(m.shape_type), 0) + 1
            by_collection[m.collection_group] = by_collection.get(m.collection_group, 0) + 1

        stats = {
            "mesh_count": len(meshes),
            "visible_mesh_count": sum(1 for m in meshes if m.visible),
            "vertex_count": sum(len(m.vertices) for m in meshes),
            "face_count": sum(len(m.faces) for m in meshes),
            "collision_proxy_count": sum(1 for m in meshes if m.is_collision_proxy),
            "by_shape_type": by_shape,
            "by_collection": by_collection,
            "redundant_surfaces": duplicate_surfaces,
        }

        return ArmorExtractionResult(
            vehicle_tag=vehicle_tag,
            meshes=meshes,
            collections=collections,
            stats=stats,
            warnings=list(dict.fromkeys(warnings)),
        )

    def export_armor_glb(
        self,
        armor_result: ArmorExtractionResult,
        out_glb_path: Path,
    ) -> Path:
        """Pure-Python GLB 2.0 exporter for browser Three.js preview (Y-up, flat-shaded white)."""
        out_glb_path = Path(out_glb_path)
        out_glb_path.parent.mkdir(parents=True, exist_ok=True)

        bin_buf = bytearray()
        buffer_views: list[dict[str, Any]] = []
        accessors: list[dict[str, Any]] = []
        gltf_meshes: list[dict[str, Any]] = []
        gltf_nodes: list[dict[str, Any]] = []
        group_children: dict[str, list[int]] = {}

        def pad4(buf: bytearray, fill: int = 0) -> None:
            rem = len(buf) % 4
            if rem:
                buf.extend(bytes([fill]) * (4 - rem))

        for spec in armor_result.meshes:
            # Skip hidden outer collision envelopes (e.g. hull_vehicle_proxy) so Three.js doesn't occlude the tank.
            if not spec.visible or not spec.faces or not spec.vertices:
                continue

            # Expand to flat-shaded triangles in glTF Y-up space: (x, y, z)_cry -> (x, z, -y)_gltf.
            pos_bytes = bytearray()
            nrm_bytes = bytearray()
            idx_bytes = bytearray()
            min_xyz = [float("inf"), float("inf"), float("inf")]
            max_xyz = [float("-inf"), float("-inf"), float("-inf")]

            vert_cursor = 0
            verts = spec.vertices
            for f in spec.faces:
                i0, i1, i2 = f[0], f[1], f[2]
                p0c, p1c, p2c = verts[i0], verts[i1], verts[i2]
                p0 = (float(p0c[0]), float(p0c[2]), -float(p0c[1]))
                p1 = (float(p1c[0]), float(p1c[2]), -float(p1c[1]))
                p2 = (float(p2c[0]), float(p2c[2]), -float(p2c[1]))

                ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                nx = uy * vz - uz * vy
                ny = uz * vx - ux * vz
                nz = ux * vy - uy * vx
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                if nl > 1e-12:
                    nx, ny, nz = nx / nl, ny / nl, nz / nl
                else:
                    nx, ny, nz = 0.0, 1.0, 0.0

                for px, py, pz in (p0, p1, p2):
                    pos_bytes.extend(struct.pack("<3f", px, py, pz))
                    nrm_bytes.extend(struct.pack("<3f", nx, ny, nz))
                    if px < min_xyz[0]:
                        min_xyz[0] = px
                    if py < min_xyz[1]:
                        min_xyz[1] = py
                    if pz < min_xyz[2]:
                        min_xyz[2] = pz
                    if px > max_xyz[0]:
                        max_xyz[0] = px
                    if py > max_xyz[1]:
                        max_xyz[1] = py
                    if pz > max_xyz[2]:
                        max_xyz[2] = pz

                idx_bytes.extend(struct.pack("<3I", vert_cursor, vert_cursor + 1, vert_cursor + 2))
                vert_cursor += 3

            if vert_cursor == 0:
                continue

            pad4(bin_buf)
            pos_bv_idx = len(buffer_views)
            buffer_views.append(
                {
                    "buffer": 0,
                    "byteOffset": len(bin_buf),
                    "byteLength": len(pos_bytes),
                    "target": 34962,  # ARRAY_BUFFER
                }
            )
            bin_buf.extend(pos_bytes)

            pad4(bin_buf)
            nrm_bv_idx = len(buffer_views)
            buffer_views.append(
                {
                    "buffer": 0,
                    "byteOffset": len(bin_buf),
                    "byteLength": len(nrm_bytes),
                    "target": 34962,
                }
            )
            bin_buf.extend(nrm_bytes)

            pad4(bin_buf)
            idx_bv_idx = len(buffer_views)
            buffer_views.append(
                {
                    "buffer": 0,
                    "byteOffset": len(bin_buf),
                    "byteLength": len(idx_bytes),
                    "target": 34963,  # ELEMENT_ARRAY_BUFFER
                }
            )
            bin_buf.extend(idx_bytes)

            pos_acc_idx = len(accessors)
            accessors.append(
                {
                    "bufferView": pos_bv_idx,
                    "byteOffset": 0,
                    "componentType": 5126,  # FLOAT
                    "count": vert_cursor,
                    "type": "VEC3",
                    "min": min_xyz,
                    "max": max_xyz,
                }
            )
            nrm_acc_idx = len(accessors)
            accessors.append(
                {
                    "bufferView": nrm_bv_idx,
                    "byteOffset": 0,
                    "componentType": 5126,
                    "count": vert_cursor,
                    "type": "VEC3",
                }
            )
            idx_acc_idx = len(accessors)
            accessors.append(
                {
                    "bufferView": idx_bv_idx,
                    "byteOffset": 0,
                    "componentType": 5125,  # UNSIGNED_INT
                    "count": vert_cursor,
                    "type": "SCALAR",
                }
            )

            mesh_idx = len(gltf_meshes)
            gltf_meshes.append(
                {
                    "name": spec.name,
                    "primitives": [
                        {
                            "attributes": {"POSITION": pos_acc_idx, "NORMAL": nrm_acc_idx},
                            "indices": idx_acc_idx,
                            "material": 0,
                            "mode": 4,
                        }
                    ],
                }
            )

            node_idx = len(gltf_nodes)
            gltf_nodes.append(
                {
                    "name": spec.name,
                    "mesh": mesh_idx,
                    "extras": {
                        "collection_group": spec.collection_group,
                        "source_asset": spec.source_asset,
                        "physics_chunk_id": spec.physics_chunk_id,
                        "source_material": spec.source_material,
                        "source_surface_type": spec.source_surface_type,
                        "thickness_mm": spec.thickness_mm,
                        "is_collision_proxy": bool(spec.is_collision_proxy),
                    },
                }
            )
            group_children.setdefault(spec.collection_group, []).append(node_idx)

        root_children: list[int] = []
        for grp in sorted(group_children):
            grp_node_idx = len(gltf_nodes)
            gltf_nodes.append({"name": grp, "children": group_children[grp]})
            root_children.append(grp_node_idx)

        pad4(bin_buf)
        gltf_json: dict[str, Any] = {
            "asset": {
                "version": "2.0",
                "generator": "AW-Extractor ArmorPhysicsExtractor",
            },
            "scene": 0,
            "scenes": [{"name": f"{armor_result.vehicle_tag} | Armor Layout", "nodes": root_children}],
            "nodes": gltf_nodes,
            "meshes": gltf_meshes,
            "materials": [
                {
                    "name": "Armor_White",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.7,
                    },
                    "doubleSided": True,
                }
            ],
            "buffers": [{"byteLength": len(bin_buf)}],
            "bufferViews": buffer_views,
            "accessors": accessors,
        }

        json_bytes = bytearray(json.dumps(gltf_json, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        pad4(json_bytes, fill=0x20)

        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
        header = struct.pack("<III", _GLB_MAGIC, 2, total_len)
        json_hdr = struct.pack("<II", len(json_bytes), _GLB_JSON_CHUNK)
        bin_hdr = struct.pack("<II", len(bin_buf), _GLB_BIN_CHUNK)
        out_glb_path.write_bytes(header + json_hdr + bytes(json_bytes) + bin_hdr + bytes(bin_buf))
        return out_glb_path
