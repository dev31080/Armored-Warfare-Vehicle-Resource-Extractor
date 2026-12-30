from __future__ import annotations

import json
import math
import posixpath
import re
import shutil
import struct
import subprocess
import xml.etree.ElementTree as ET
import zlib
from .material_xml import normalize_material_xml, complete_source_slots
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Sequence

if TYPE_CHECKING:
    from core.asset_resolver import AttachmentSpec, ResolvedAssetPlan


# Minimal valid 4x4 DXT5 DDS (144 bytes) used to make cgf-converter.exe export TEXCOORD_0 UVs.
DUMMY_DXT5_DDS: bytes = (
    b"DDS |\x00\x00\x00\x07\x10\x08\x00\x04\x00\x00\x00\x04\x00\x00\x00"
    b"\x1c\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    b"\x00\x00\x00\x00\x00\x00\x00\x00 \x00\x00\x00\x04\x00\x00\x00"
    b"DXT5 \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    b"\x00\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    b"\x00\x00\x00\x00\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff"
    b"\xff\xff\xff\xff\x00\x00\x00\x00"
)

_GLB_MAGIC = 0x46546C67  # "glTF"
_GLB_JSON_CHUNK = 0x4E4F534A  # "JSON"

_CHUNK_MESH = 0xCCCC0000
_CHUNK_NODE = 0xCCCC000B
_CHUNK_TIMING = 0xCCCC000E
_CHUNK_CONTROLLER = 0xCCCC000D
_CHUNK_MTL_NAME = 0xCCCC0014
_CHUNK_MESH_DATA_STREAM = 0xCCCC0016
_CHUNK_BONE_NAME_LIST = 0xCCCC0005
_CHUNK_COMPILED_BONES = 0xACDC0000
_CHUNK_SPEED_INFO = 0xAAFC0002

_LOD12_RE = re.compile(r"(?i)(?:^|\$|_)LOD[12](?:_|\b)")
_LOD3_RE = re.compile(r"(?i)(?:^|\$|_)LOD3(?:_|\b)")
_SPECIAL_ANM_STEM_RE = re.compile(
    r"(?i)(?:turret_(?:left_|right_|both_)?(?:down|up)|"
    r"atgm[-_]?(?:reload|fire)|reload(?:long|med|short)?|"
    r"camera[-_]?rise|headlight|launcher[-_]?(?:down|up)|_aps$|cutscene|export)"
)
_IDENTITY_4X4 = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]


@dataclass
class ConvertedPart:
    part_id: str
    source_path: str                 # PAK 虚拟路径
    glb_path: Path                   # 清理空 mesh 引用后的 .glb 路径
    parent_node: str
    attach_transform: list[float] | None  # 4x4 行主序矩阵（米）
    material_slots: list[str]        # 按子材质槽顺序对应的 material_key（若已传入 mtl_slot_map）
    category: str
    has_skinning: bool = False
    visible: bool = True
    material_override_slots: list[str] = field(default_factory=list)
    explicit_placement: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["glb_path"] = str(self.glb_path)
        return d


@dataclass
class RecoilClipSpec:
    target_node: str                 # 如 "cannon"
    fps: float
    start_frame: int
    end_frame: int
    keyframes: list[dict[str, Any]]  # source frames may include fractional ticks
    source_anm: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DoorBoneTrack:
    bone_name: str                   # 目标骨骼/节点名（优先匹配 .chr/.cga 骨骼名）
    controller_id: int | None = None # CryEngine ControllerID（CRC32）
    keyframes: list[dict[str, Any]] = field(default_factory=list)
    # CryEngine bone-local rest-relative deltas:
    # [{"frame": int, "location_m": [x, y, z] | None, "rotation_xyzw": [x, y, z, w] | None}]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DoorAnimationClip:
    clip_name: str                   # 如 "door_open" / "door_close" / "Rear_Door_Open"
    source_caf: str                  # PAK 虚拟路径（.caf/.anm）
    target_part_id: str | None = None  # 对应 ConvertedPart.part_id（如 "animated01"）
    fps: float = 30.0
    start_frame: int = 0
    end_frame: int = 0
    tracks: list[DoorBoneTrack] = field(default_factory=list)
    action_kind: str = "door"        # 动作类别："door"/"radar"/"aps"/"aim"/"anped"/"wings"/"deathray"/"smokecaps"/"cannon_skinned"/"turret_fold"/"atgm_reload"/"atgm_fire"/"launcher_deploy"/"camera_rise"/"headlight"/"special"
    source_kind: str = "caf"         # 数据来源："caf" | "anm"

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_name": self.clip_name,
            "source_caf": self.source_caf,
            "target_part_id": self.target_part_id,
            "fps": self.fps,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "tracks": [t.to_dict() for t in self.tracks],
            "action_kind": self.action_kind,
            "source_kind": self.source_kind,
        }


@dataclass
class GeometryConvertResult:
    parts: list[ConvertedPart]
    recoil_clips: list[RecoilClipSpec]
    cga_nodes: list[dict[str, Any]]  # 解析出的 0x823 节点层级与世界/局部矩阵（米）
    warnings: list[str] = field(default_factory=list)
    door_clips: list[DoorAnimationClip] = field(default_factory=list)
    chr_clips: list[DoorAnimationClip] = field(default_factory=list)
    special_clips: list[DoorAnimationClip] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parts": [p.to_dict() for p in self.parts],
            "recoil_clips": [c.to_dict() for c in self.recoil_clips],
            "cga_nodes": list(self.cga_nodes),
            "warnings": list(self.warnings),
            "door_clips": [c.to_dict() for c in self.door_clips],
            "chr_clips": [c.to_dict() for c in self.chr_clips],
            "special_clips": [c.to_dict() for c in self.special_clips],
        }


def normalize_virtual_path(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("/").lower()


def resolve_material_override_slots(
    material_hint: str | None,
    mtl_slot_map: dict[str, list[str]] | None,
    part_id: str = "",
) -> list[str]:
    """Resolve a CDF material hint to its converted MTL slots.

    CDF material references may omit the ``.mtl`` suffix, while the texture
    pipeline indexes slot lists by the concrete MTL path. Keep exact matching
    first, then try the canonical extensionless-reference form.
    """
    if not material_hint or not mtl_slot_map:
        return []

    key = normalize_virtual_path(material_hint)
    normalized_slots = {
        normalize_virtual_path(path): slots
        for path, slots in mtl_slot_map.items()
    }
    # A shared cloth mesh may have a different design on each socket.
    # This key is local to the converted instance, never a PAK path.
    if part_id:
        instance = f"{key}#{part_id.lower()}"
        if instance in normalized_slots:
            return list(normalized_slots[instance])
    if key in normalized_slots:
        return list(normalized_slots[key])
    if not Path(key).suffix:
        return list(normalized_slots.get(f"{key}.mtl", []))
    return []


def _mat4_mul(a: Sequence[float], b: Sequence[float]) -> list[float]:
    out = [0.0] * 16
    for r in range(4):
        r4 = r * 4
        a0, a1, a2, a3 = a[r4], a[r4 + 1], a[r4 + 2], a[r4 + 3]
        for c in range(4):
            out[r4 + c] = a0 * b[c] + a1 * b[4 + c] + a2 * b[8 + c] + a3 * b[12 + c]
    return out


def _quat_pos_to_mat4(rot_wxyz: Sequence[float], pos_xyz: Sequence[float]) -> list[float]:
    w, x, y, z = (float(v) for v in rot_wxyz)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm > 1e-12:
        inv = 1.0 / norm
        w, x, y, z = w * inv, x * inv, y * inv, z * inv
    else:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    px, py, pz = (float(v) for v in pos_xyz)
    return [
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), px,
        2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), py,
        2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), pz,
        0.0, 0.0, 0.0, 1.0,
    ]


def _read_cry_chunks(data: bytes) -> tuple[int, list[tuple[int, int, int, int, int]]]:
    """Return (file_version, [(chunk_type, version, offset, chunk_id, size), ...])."""
    if len(data) < 20:
        raise ValueError("CryEngine file too short")
    sig4 = data[:4]
    if sig4 == b"CrCh":
        file_ver, num_chunks, table_offset = struct.unpack_from("<III", data, 4)
        chunks: list[tuple[int, int, int, int, int]] = []
        for i in range(num_chunks):
            off = table_offset + i * 16
            if off + 16 > len(data):
                break
            ctype_lo, cver, cid, csize, coff = struct.unpack_from("<HHiII", data, off)
            chunks.append((ctype_lo + 0xCCCBF000, cver, coff, cid, csize))
        return file_ver, chunks

    if data[:7] == b"CryTek\x00":
        _ftype, file_ver, table_offset = struct.unpack_from("<III", data, 8)
        if table_offset + 4 > len(data):
            raise ValueError("Invalid CryTek chunk table offset")
        num_chunks = struct.unpack_from("<I", data, table_offset)[0]
        chunks = []
        if file_ver == 0x744:
            max_possible = max(0, (len(data) - (table_offset + 4)) // 16)
            count = min(num_chunks, max_possible) if num_chunks <= max_possible else max_possible
            for i in range(count):
                off = table_offset + 4 + i * 16
                ctype, cver, coff, cid = struct.unpack_from("<IIIi", data, off)
                chunks.append((ctype, cver, coff, cid, 0))
            for i in range(len(chunks) - 1):
                ctype, cver, coff, cid, _ = chunks[i]
                next_off = chunks[i + 1][2]
                chunks[i] = (ctype, cver, coff, cid, max(0, next_off - coff))
            if chunks:
                ctype, cver, coff, cid, _ = chunks[-1]
                chunks[-1] = (ctype, cver, coff, cid, max(0, table_offset - coff))
        else:
            for i in range(num_chunks):
                off = table_offset + 4 + i * 20
                if off + 20 > len(data):
                    break
                ctype, cver, coff, cid, csize = struct.unpack_from("<IIIiI", data, off)
                chunks.append((ctype, cver, coff, cid, csize))
        return file_ver, chunks

    raise ValueError(f"Unsupported CryEngine file header: {data[:8]!r}")


def _chunk_data_offset(file_ver: int, chunk_offset: int) -> int:
    return chunk_offset + (16 if file_ver in (0x744, 0x745) else 0)


def _decode_cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def _cry_bone_crc32(name: str) -> int:
    return zlib.crc32(name.lower().encode("utf-8", errors="replace")) & 0xFFFFFFFF


def _quat_conj_wxyz(q: Sequence[float]) -> tuple[float, float, float, float]:
    return (float(q[0]), -float(q[1]), -float(q[2]), -float(q[3]))


def _quat_norm_wxyz(q: Sequence[float]) -> tuple[float, float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / n
    return (w * inv, x * inv, y * inv, z * inv)


def _quat_mul_wxyz(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float, float]:
    aw, ax, ay, az = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bw, bx, by, bz = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_slerp_wxyz(
    a: Sequence[float], b: Sequence[float], t: float
) -> tuple[float, float, float, float]:
    aw, ax, ay, az = _quat_norm_wxyz(a)
    bw, bx, by, bz = _quat_norm_wxyz(b)
    dot = aw * bw + ax * bx + ay * by + az * bz
    if dot < 0.0:
        bw, bx, by, bz = -bw, -bx, -by, -bz
        dot = -dot
    if dot > 0.9995:
        return _quat_norm_wxyz((
            aw + t * (bw - aw),
            ax + t * (bx - ax),
            ay + t * (by - ay),
            az + t * (bz - az),
        ))
    theta0 = math.acos(min(1.0, max(-1.0, dot)))
    theta = theta0 * t
    sin_theta = math.sin(theta)
    sin_theta0 = math.sin(theta0)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta0
    s1 = sin_theta / sin_theta0
    return _quat_norm_wxyz((
        s0 * aw + s1 * bw,
        s0 * ax + s1 * bx,
        s0 * ay + s1 * by,
        s0 * az + s1 * bz,
    ))


def _quat_rotate_vec(q_wxyz: Sequence[float], v: Sequence[float]) -> list[float]:
    w, x, y, z = _quat_norm_wxyz(q_wxyz)
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    ]


def _mat3x4_to_mat4(m: Sequence[float]) -> list[float]:
    return [
        float(m[0]), float(m[1]), float(m[2]), float(m[3]),
        float(m[4]), float(m[5]), float(m[6]), float(m[7]),
        float(m[8]), float(m[9]), float(m[10]), float(m[11]),
        0.0, 0.0, 0.0, 1.0,
    ]


def _mat4_inv_rigid(m: Sequence[float]) -> list[float]:
    r00, r01, r02, tx = m[0], m[1], m[2], m[3]
    r10, r11, r12, ty = m[4], m[5], m[6], m[7]
    r20, r21, r22, tz = m[8], m[9], m[10], m[11]
    itx = -(r00 * tx + r10 * ty + r20 * tz)
    ity = -(r01 * tx + r11 * ty + r21 * tz)
    itz = -(r02 * tx + r12 * ty + r22 * tz)
    return [
        r00, r10, r20, itx,
        r01, r11, r21, ity,
        r02, r12, r22, itz,
        0.0, 0.0, 0.0, 1.0,
    ]


def _rot_mat4_to_quat_wxyz(m: Sequence[float]) -> tuple[float, float, float, float]:
    m00, m01, m02 = m[0], m[1], m[2]
    m10, m11, m12 = m[4], m[5], m[6]
    m20, m21, m22 = m[8], m[9], m[10]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return _quat_norm_wxyz((w, x, y, z))


def _decode_log_quat_wxyz(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < 1e-6:
        return (1.0, 0.0, 0.0, 0.0)
    s = math.sin(theta) / theta
    return _quat_norm_wxyz((math.cos(theta), rx * s, ry * s, rz * s))


def _decode_small_tree_quat_wxyz(
    val: int, bits_per_comp: tuple[int, int, int], max_vals: tuple[float, float, float], rng: float
) -> tuple[float, float, float, float]:
    total_bits = sum(bits_per_comp)
    max_idx = (val >> total_bits) & 0x3
    shift = 0
    comp = [0.0, 0.0, 0.0, 0.0]
    sq = 0.0
    t_idx = 0
    for i in range(4):
        if i == max_idx:
            continue
        nb = bits_per_comp[t_idx]
        mv = max_vals[t_idx]
        mask = (1 << nb) - 1
        packed = (val >> shift) & mask
        comp[i] = packed / mv - rng
        sq += comp[i] * comp[i]
        shift += nb
        t_idx += 1
    comp[max_idx] = math.sqrt(max(0.0, 1.0 - sq))
    # comp is [X, Y, Z, W]
    return _quat_norm_wxyz((comp[3], comp[0], comp[1], comp[2]))


def _patch_work_cry_bonenamelist_headers(cry_path: Path) -> bool:
    """In work_dir copies only, repair CryTek v0x745 files whose 0xCCCC0005 BoneNameList
    chunk omits the 16-byte local chunk header expected by cgf-converter.exe."""
    raw = bytearray(cry_path.read_bytes())
    if len(raw) < 20 or raw[:7] != b"CryTek\x00":
        return False
    _ftype, fver, table_off = struct.unpack_from("<III", raw, 8)
    if fver != 0x745 or table_off + 4 > len(raw):
        return False
    num_chunks = struct.unpack_from("<I", raw, table_off)[0]
    expected_sig = struct.pack("<I", _CHUNK_BONE_NAME_LIST)
    modified = False
    for i in range(num_chunks):
        entry_off = table_off + 4 + i * 20
        if entry_off + 20 > len(raw):
            break
        ctype, cver, coff, cid, csize = struct.unpack_from("<IIIiI", raw, entry_off)
        if ctype != _CHUNK_BONE_NAME_LIST or cver != 0x745 or csize == 0:
            continue
        if coff + csize > len(raw):
            continue
        if raw[coff : coff + 4] != expected_sig:
            new_off = len(raw)
            body = bytes(raw[coff : coff + csize])
            raw.extend(struct.pack("<IIIi", ctype, cver, new_off, cid))
            raw.extend(body)
            struct.pack_into("<IIIiI", raw, entry_off, ctype, cver, new_off, cid, 16 + csize)
            modified = True
    if modified:
        cry_path.write_bytes(bytes(raw))
    return modified


def _read_cry_mtl_names_from_bytes(data: bytes) -> list[str]:
    """Read valid embedded material names from 0xCCCC0014 MtlName chunks."""
    if len(data) < 20:
        return []
    file_ver, chunks = _read_cry_chunks(data)
    out: list[str] = []
    for ctype, _cver, coff, _cid, _csize in chunks:
        if ctype != _CHUNK_MTL_NAME:
            continue
        doff = _chunk_data_offset(file_ver, coff)
        if doff < 0 or doff >= len(data):
            continue
        name = _decode_cstr(data[doff : min(len(data), doff + 128)]).strip()
        if not name or any(ord(ch) < 32 for ch in name):
            continue
        if name not in out:
            out.append(name)
    return out


def _has_cry_uv_stream_from_bytes(data: bytes) -> bool:
    """Return True if a CryEngine .cga/.cgf/.chr contains a non-empty TEXCOORD stream (type=2)."""
    if len(data) < 20:
        return False
    file_ver, chunks = _read_cry_chunks(data)
    for ctype, _cver, coff, _cid, _csize in chunks:
        if ctype != _CHUNK_MESH_DATA_STREAM:
            continue
        doff = _chunk_data_offset(file_ver, coff)
        if doff + 12 > len(data):
            continue
        _nflags, stream_type, count = struct.unpack_from("<3I", data, doff)
        if stream_type == 2 and count > 0:
            return True
    return False


def _is_recoil_anm_path(path: str) -> bool:
    """Return True if an .anm path represents a barrel recoil curve (not a special animation)."""
    stem = Path(normalize_virtual_path(path)).stem.lower()
    if "recoil" in stem:
        return True
    return not bool(_SPECIAL_ANM_STEM_RE.search(stem))


def _classify_action_kind(
    path_or_stem: str,
    clip_name: str = "",
    explicit_kind: str | None = None,
    *,
    is_anm: bool = False,
) -> str:
    """Infer normalized action_kind for .chrparams/.caf or special .anm animations."""
    if explicit_kind:
        ek = str(explicit_kind).strip().lower()
        if ek:
            return ek
    token = f"{normalize_virtual_path(path_or_stem)} {clip_name.strip().lower()}"
    if is_anm:
        if re.search(r"turret_(?:left_|right_|both_)?(?:down|up)", token):
            return "turret_fold"
        if "reload" in token:
            return "atgm_reload"
        if "atgm-fire" in token or "atgm_fire" in token:
            return "atgm_fire"
        if "launcher" in token:
            return "launcher_deploy"
        if "camera-rise" in token or "camera_rise" in token:
            return "camera_rise"
        if "headlight" in token:
            return "headlight"
        if "_aps" in token or " hull_aps" in token:
            return "aps"
        return "special"

    for key, kind in (
        ("deathray", "deathray"),
        ("smokecap", "smokecaps"),
        ("anped", "anped"),
        ("wings", "wings"),
        ("clock", "clock"),
        ("radar", "radar"),
        ("th4_animparts", "radar"),
        ("aps", "aps"),
        ("aim_skinned", "aim"),
        ("/aim", "aim"),
        ("saw_skinned", "saw"),
        ("saw_", "saw"),
        ("cannon_skinned", "cannon_skinned"),
        ("crew", "crew"),
        ("infantry/", "crew"),
        ("door", "door"),
        ("ramp", "door"),
        ("hatch", "door"),
        ("gate", "door"),
    ):
        if key in token:
            return kind
    return "special"


def _write_stub_mtl(dest_mtl: Path, slot_keys: Sequence[str]) -> None:
    """Write a minimal dummy.dds CryEngine .mtl XML with exact SubMaterial names."""
    new_root = ET.Element("Material")
    sm_el = ET.SubElement(new_root, "SubMaterials")
    for slot_key in slot_keys:
        nm = ET.SubElement(
            sm_el,
            "Material",
            Name=slot_key,
            Shader="Illum",
            MtlFlags="0",
            Diffuse="0.5,0.5,0.5",
            Specular="0,0,0",
            Opacity="1",
        )
        tx = ET.SubElement(nm, "Textures")
        ET.SubElement(tx, "Texture", Map="Diffuse", File="dummy.dds")
    dest_mtl.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(new_root).write(dest_mtl, encoding="utf-8")


def _canonical_mtl_stem(stem: str) -> str:
    s = re.sub(r"[-_\s]+", "", stem.lower())
    s = s.replace("spacedarmor", "spaced").replace("spacestock", "spaced")
    return s


def _match_effective_mtl_for_geometry(
    raw_mtl_name: str,
    part_sp: str,
    effective_slots: dict[str, list[str]],
    prefer_damaged: bool = False,
) -> str | None:
    """Match an embedded 0xCCCC0014 MtlName to an active entry in effective_slots."""
    if not effective_slots:
        return None
    raw_stem = Path(raw_mtl_name.replace("\\", "/")).stem.lower().strip()
    raw_canon = _canonical_mtl_stem(raw_stem)
    sp_low = part_sp.lower()
    sp_name = Path(sp_low).name

    all_cands = sorted(effective_slots.keys())
    veh_cands = [c for c in all_cands if "vehicles_common/" not in c] or all_cands
    mode_cands = [c for c in veh_cands if ("_damaged" in Path(c).stem.lower()) == prefer_damaged] or veh_cands

    # 1. Exact stem match
    for pool in (mode_cands, veh_cands, all_cands):
        for c in pool:
            if Path(c).stem.lower() == raw_stem:
                return c

    # 2. Canonical stem match (ignoring '-'/'_' and spacedarmor/spaced_armor variation)
    if raw_canon:
        for pool in (mode_cands, veh_cands, all_cands):
            for c in pool:
                if _canonical_mtl_stem(Path(c).stem) == raw_canon:
                    return c

    # 3. Role-based heuristic (treads/suspensions -> hull MTL with Tracks/Wheels; spaced/aps/era -> spaced_armor; etc.)
    is_tread_or_susp = sp_name.startswith(("tread_", "suspension_"))
    role_text = f"{raw_stem} {sp_name}"

    def _pick_by_predicate(pred: Any) -> str | None:
        for pool in (mode_cands, veh_cands):
            hits = [c for c in pool if pred(c)]
            if hits:
                # Prefer root or base override over unrelated files
                hits.sort(key=lambda p: (0 if "/base/" in p else 1, len(p)))
                return hits[0]
        return None

    if is_tread_or_susp or raw_stem.endswith("_hull") or "hull" in raw_stem:
        hit = _pick_by_predicate(
            lambda c: "hull" in Path(c).stem.lower()
            and "spaced" not in Path(c).stem.lower()
            and any("track" in k.lower() or "wheel" in k.lower() for k in effective_slots.get(c, []))
        )
        if hit:
            return hit
        hit = _pick_by_predicate(lambda c: "hull" in Path(c).stem.lower() and "spaced" not in Path(c).stem.lower())
        if hit:
            return hit

    if any(tok in role_text for tok in ("spaced", "aps", "era", "cage", "applique", "sideskirt", "smoke", "detach", "nodest", "noeffect")):
        if "turret" in role_text:
            hit = _pick_by_predicate(
                lambda c: ("spaced" in Path(c).stem.lower() or "applique" in Path(c).stem.lower())
                and "turret" in Path(c).stem.lower()
            )
            if hit:
                return hit
        hit = _pick_by_predicate(lambda c: "spaced" in Path(c).stem.lower() or "applique" in Path(c).stem.lower())
        if hit:
            return hit

    if "turret" in role_text:
        hit = _pick_by_predicate(lambda c: "turret" in Path(c).stem.lower() and "spaced" not in Path(c).stem.lower())
        if hit:
            return hit

    if "cannon" in role_text or "gun" in role_text or "barrel" in role_text:
        hit = _pick_by_predicate(lambda c: "cannon" in Path(c).stem.lower() and "spaced" not in Path(c).stem.lower())
        if hit:
            return hit

    # 4. Fallback for placeholder MtlNames (e.g. "1_default", "Material #218")
    hit = _pick_by_predicate(lambda c: "hull" in Path(c).stem.lower())
    return hit or mode_cands[0]


def _parse_anm_timing(
    data: bytes,
    file_ver: int,
    chunks: Sequence[tuple[int, int, int, int, int]],
) -> tuple[float, int, int, int] | None:
    """Decode CryEngine 0xCCCC000E Timing chunk -> (fps, ticks_per_frame, start_frame, end_frame)."""
    timing_chunk = next((c for c in chunks if c[0] == _CHUNK_TIMING), None)
    if timing_chunk is None:
        return None
    t_ver = timing_chunk[1]
    t_doff = _chunk_data_offset(file_ver, timing_chunk[2])
    if t_ver == 0x918 and t_doff + 48 <= len(data):
        secs_per_tick, ticks_per_frame, _rname, start_frame, end_frame, _ = struct.unpack_from(
            "<fi32siii", data, t_doff
        )
    elif t_ver == 0x919 and t_doff + 12 <= len(data):
        _, ticks_per_sec, _num_sub = struct.unpack_from("<ifi", data, t_doff)
        secs_per_tick = (1.0 / ticks_per_sec) if ticks_per_sec > 0 else (1.0 / 4800.0)
        ticks_per_frame = 1
        start_frame, end_frame = 0, 0
    else:
        return None

    if secs_per_tick <= 0 or ticks_per_frame <= 0:
        return None
    fps = 1.0 / (secs_per_tick * ticks_per_frame)
    if fps <= 0:
        fps = 30.0
    return (fps, ticks_per_frame, start_frame, end_frame)


def _decode_anm_ctrl_stream(
    data: bytes,
    file_ver: int,
    ctrl_chunk: tuple[int, int, int, int, int],
    channel: Literal["pos", "rot", "scl"],
) -> tuple[list[int], list[Any]]:
    """Decode a CryEngine .anm Controller chunk (0x826 or 0x827) for pos (cm), rot (active wxyz), or scl."""
    c_ver = ctrl_chunk[1]
    c_off = ctrl_chunk[2]
    c_doff = _chunk_data_offset(file_ver, c_off)
    ticks: list[int] = []
    vals: list[Any] = []

    if c_ver == 0x826 and c_doff + 16 <= len(data):
        kind, count, _flags, _cid = struct.unpack_from("<4I", data, c_doff)
        if count <= 0:
            return ticks, vals
        stride = 40 if kind in (6, 10) else (36 if kind in (9, 11) else 0)
        if stride == 0:
            return ticks, vals
        # 0x826 / kind 10 stores incremental axis-angle rotations. The first
        # key establishes the absolute orientation; subsequent keys accumulate.
        # Treating every key as absolute doubles lift angles when a +a rest key
        # is followed by -a to return the mechanism to zero.
        q_acc = (1.0, 0.0, 0.0, 0.0)
        for i in range(count):
            koff = c_doff + 16 + stride * i
            if koff + stride > len(data):
                break
            if channel in ("pos", "scl"):
                if stride == 36:
                    tick, x, y, z, *_tcb = struct.unpack_from("<i8f", data, koff)
                else:
                    tick, x, y, z, *_tcb = struct.unpack_from("<i9f", data, koff)
                ticks.append(tick)
                vals.append([x, y, z])
            else:  # channel == "rot"
                if kind == 10:
                    # CryTCBAngleKey: axis (x, y, z) + angle_rad -> CryEngine row-vector quat -> active column-vector
                    tick, ax, ay, az, ang, *_tcb = struct.unpack_from("<i9f", data, koff)
                    half = 0.5 * ang
                    sn = math.sin(half)
                    axis_len = math.sqrt(ax * ax + ay * ay + az * az)
                    q_step = ((math.cos(half), sn * ax / axis_len, sn * ay / axis_len, sn * az / axis_len)
                              if axis_len > 1e-8 else (1.0, 0.0, 0.0, 0.0))
                    q_acc = _quat_norm_wxyz(_quat_mul_wxyz(q_acc, q_step))
                    ticks.append(tick)
                    vals.append(_quat_conj_wxyz(q_acc))
                elif kind == 6:
                    tick, qx, qy, qz, qw, *_tcb = struct.unpack_from("<i9f", data, koff)
                    ticks.append(tick)
                    vals.append(_quat_conj_wxyz(_quat_norm_wxyz((qw, qx, qy, qz))))
                elif kind == 9:
                    tick, rx_d, ry_d, rz_d, *_tcb = struct.unpack_from("<i8f", data, koff)
                    rx, ry, rz = math.radians(rx_d) * 0.5, math.radians(ry_d) * 0.5, math.radians(rz_d) * 0.5
                    qx = (math.cos(rx), math.sin(rx), 0.0, 0.0)
                    qy = (math.cos(ry), 0.0, math.sin(ry), 0.0)
                    qz = (math.cos(rz), 0.0, 0.0, math.sin(rz))
                    q_cry = _quat_norm_wxyz(_quat_mul_wxyz(qz, _quat_mul_wxyz(qy, qx)))
                    ticks.append(tick)
                    vals.append(_quat_conj_wxyz(q_cry))
    elif c_ver == 0x827 and c_off + 8 <= len(data):
        count, _cid = struct.unpack_from("<II", data, c_off)
        if count <= 0:
            return ticks, vals
        for i in range(count):
            koff = c_off + 8 + 28 * i
            if koff + 28 > len(data):
                break
            tick, px, py, pz, rx, ry, rz = struct.unpack_from("<i6f", data, koff)
            ticks.append(tick)
            if channel == "pos":
                vals.append([px, py, pz])
            elif channel == "rot":
                vals.append(_quat_conj_wxyz(_decode_log_quat_wxyz(rx, ry, rz)))
            else:
                vals.append([1.0, 1.0, 1.0])
    return ticks, vals


def _rot_mat3_to_quat_xyzw(r: list[list[float]]) -> list[float]:
    """Convert a proper 3x3 column-vector rotation matrix to normalized [x, y, z, w]."""
    r00, r01, r02 = r[0]
    r10, r11, r12 = r[1]
    r20, r21, r22 = r[2]
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + tr))
        qw = 0.25 * s
        qx = (r21 - r12) / s
        qy = (r02 - r20) / s
        qz = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r00 - r11 - r22))
        qw = (r21 - r12) / s
        qx = 0.25 * s
        qy = (r01 + r10) / s
        qz = (r02 + r20) / s
    elif r11 > r22:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r11 - r00 - r22))
        qw = (r02 - r20) / s
        qx = (r01 + r10) / s
        qy = 0.25 * s
        qz = (r12 + r21) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + r22 - r00 - r11))
        qw = (r10 - r01) / s
        qx = (r02 + r20) / s
        qy = (r12 + r21) / s
        qz = 0.25 * s
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm > 1e-12:
        inv = 1.0 / norm
        qx, qy, qz, qw = qx * inv, qy * inv, qz * inv, qw * inv
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    return [qx, qy, qz, qw]


def _cry_mat4_to_gltf_trs(local_matrix: Sequence[float]) -> dict[str, Any]:
    """Convert row-major CryEngine Z-up meter 4x4 matrix to glTF Y-up TRS (or column-major matrix)."""
    m = local_matrix
    # Similarity transform C @ M @ C^T mapping Cry (x, y, z) -> glTF (x, z, -y)
    g = [
        [float(m[0]), float(m[2]), -float(m[1]), float(m[3])],
        [float(m[8]), float(m[10]), -float(m[9]), float(m[11])],
        [-float(m[4]), -float(m[6]), float(m[5]), -float(m[7])],
        [0.0, 0.0, 0.0, 1.0],
    ]
    c0 = (g[0][0], g[1][0], g[2][0])
    c1 = (g[0][1], g[1][1], g[2][1])
    c2 = (g[0][2], g[1][2], g[2][2])
    sx = math.sqrt(c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2])
    sy = math.sqrt(c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2])
    sz = math.sqrt(c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2])
    det = (
        c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
        - c1[0] * (c0[1] * c2[2] - c0[2] * c2[1])
        + c2[0] * (c0[1] * c1[2] - c0[2] * c1[1])
    )
    if sx > 1e-8 and sy > 1e-8 and sz > 1e-8 and det > 0.0:
        r0 = (c0[0] / sx, c0[1] / sx, c0[2] / sx)
        r1 = (c1[0] / sy, c1[1] / sy, c1[2] / sy)
        r2 = (c2[0] / sz, c2[1] / sz, c2[2] / sz)
        ortho_err = max(
            abs(r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2]),
            abs(r0[0] * r2[0] + r0[1] * r2[1] + r0[2] * r2[2]),
            abs(r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2]),
        )
        if ortho_err < 1e-3:
            out: dict[str, Any] = {}
            tx, ty, tz = g[0][3], g[1][3], g[2][3]
            if abs(tx) > 1e-6 or abs(ty) > 1e-6 or abs(tz) > 1e-6:
                out["translation"] = [round(tx, 7), round(ty, 7), round(tz, 7)]
            rmat = [
                [r0[0], r1[0], r2[0]],
                [r0[1], r1[1], r2[1]],
                [r0[2], r1[2], r2[2]],
            ]
            qx, qy, qz, qw = _rot_mat3_to_quat_xyzw(rmat)
            if abs(qw) < 0.9999999:
                out["rotation"] = [round(qx, 7), round(qy, 7), round(qz, 7), round(qw, 7)]
            if abs(sx - 1.0) > 1e-5 or abs(sy - 1.0) > 1e-5 or abs(sz - 1.0) > 1e-5:
                out["scale"] = [round(sx, 7), round(sy, 7), round(sz, 7)]
            return out

    return {
        "matrix": [
            round(g[0][0], 7), round(g[1][0], 7), round(g[2][0], 7), 0.0,
            round(g[0][1], 7), round(g[1][1], 7), round(g[2][1], 7), 0.0,
            round(g[0][2], 7), round(g[1][2], 7), round(g[2][2], 7), 0.0,
            round(g[0][3], 7), round(g[1][3], 7), round(g[2][3], 7), 1.0,
        ]
    }


def _collapse_embt_wreck_lattice(gltf: dict[str, Any], binary: bytes) -> None:
    """Keep source nodes, but draw a static EMBT grid only once if its
    sibling instances have the very same transforms and attribute streams.
    """
    if gltf.get("skins") or gltf.get("animations"):
        return
    nodes = gltf.get("nodes", [])
    parents = {i: p for p, node in enumerate(nodes) for i in node.get("children", [])}
    expected = {f"g_hull_lattice00{i}" for i in range(6, 10)}
    seen: set[tuple[Any, ...]] = set()

    def stream(index: int) -> tuple[Any, ...] | None:
        acc = gltf["accessors"][index]
        if "sparse" in acc or "bufferView" not in acc:
            return None
        view = gltf["bufferViews"][acc["bufferView"]]
        if view.get("buffer", 0) != 0:
            return None
        start = view.get("byteOffset", 0)
        end = start + view["byteLength"]
        if not 0 <= start < end <= len(binary):
            return None
        return (acc["componentType"], acc["count"], acc["type"], acc.get("normalized", False),
                acc.get("byteOffset", 0), view.get("byteStride"), binary[start:end])

    for i, node in enumerate(nodes):
        if (node.get("name", "").lower() not in expected or "mesh" not in node
                or i not in parents or node.get("children")):
            continue
        mesh = gltf["meshes"][node["mesh"]]
        if len(mesh.get("primitives", [])) != 1:
            continue
        prim = mesh["primitives"][0]
        if (set(prim) - {"indices", "material", "attributes", "mode"}
                or "indices" not in prim or "material" not in prim
                or set(prim.get("attributes", {})) != {"POSITION", "NORMAL", "TEXCOORD_0"}):
            continue
        streams = tuple(stream(k) for k in [prim["indices"], *[prim["attributes"][attr]
                         for attr in ("POSITION", "NORMAL", "TEXCOORD_0")]])
        if None in streams:
            continue
        transform = json.dumps({k: v for k, v in node.items() if k not in {"name", "mesh"}}, sort_keys=True)
        key = (parents[i], transform, prim.get("mode", 4), prim["material"], streams)
        if key in seen:
            del node["mesh"]
        else:
            seen.add(key)


def _normalize_wreck_lod_children(
    nodes: list[dict[str, Any]], cry_nodes: Sequence[dict[str, Any]] | None, source: str,
) -> None:
    """Use the normal hidden-LOD path for the two unprefixed KF51 wreck levels."""
    if source != "objects/vehicles/mbt/kf51-panther/kf51-panther--kf51-panther_damaged.cga":
        return
    # Both source and converted hierarchy must bind this level to the actual
    # primary mesh. A loose similarly named mesh may be the sole visible copy.
    parent = "hull_damaged"
    levels = {
        str(node.get("name", "")).lower() for node in cry_nodes or ()
        if str(node.get("parent_name", "")).lower() == parent
    } & {"lod3_hull_damaged", "lod4_hull_damaged"}
    for root in nodes:
        if str(root.get("name", "")).lower() != parent or root.get("mesh") is None:
            continue
        for i in root.get("children", ()):
            if not isinstance(i, int) or not 0 <= i < len(nodes):
                continue
            child = nodes[i]
            name = str(child.get("name", ""))
            if name.lower() in levels and child.get("mesh") is not None:
                # Conversion has already used the original name for its TRS.
                # Preview skips $lod; Blender keeps $lod3 hidden and drops $lod4.
                child["name"] = "$" + name


def _restore_lava_colors(gltf: dict, raw: bytes, bin_start: int, source: bytes) -> bytes:
    """Transfer the S7TH Illum slot's vertex multipliers from its original CGF.

    The converter splits subsets by index but keeps a shared, unsliced vertex
    stream. Check both UVs and indices before assigning a color to any vertex.
    """
    import numpy as np

    chunks = {cid: off for _, _, off, cid, _ in _read_cry_chunks(source)[1]}
    candidates = []
    for off in chunks.values():
        if struct.unpack_from("<2I", source, off) != (0xCCCC0000, 0x800):
            continue
        h = struct.unpack_from("<17I", source, off)
        if not (h[9] and h[13] and h[14] and h[16]):
            continue
        sub = chunks[h[9]]
        for i in range(h[8]):
            start, count, _, _, slot = struct.unpack_from("<5I", source, sub + 32 + 36*i)
            if slot != 2:
                continue
            uv, col, idx = (chunks[h[j]] for j in (13, 14, 16))
            for p, kind, length, stride in ((uv, 2, h[6], 8), (col, 3, h[6], 4), (idx, 5, h[7], 2)):
                if struct.unpack_from("<3I", source, p + 20) != (kind, length, stride):
                    raise ValueError("Unexpected S7TH CGF stream layout")
            indices = np.frombuffer(source, "<u2", count, idx + 40 + start*2)
            candidates.append((source[uv+40:uv+40+h[6]*8], indices, col+40))

    def array(index, kind, width):
        acc = gltf["accessors"][index]
        view = gltf["bufferViews"][acc["bufferView"]]
        if acc["type"] != kind or view.get("byteStride", width) != width:
            raise ValueError("Unexpected S7TH glTF accessor layout")
        begin = bin_start + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return raw[begin:begin + width*acc["count"]]

    if candidates and struct.unpack_from("<I", raw, bin_start-4)[0] != 0x004E4942:
        raise ValueError("Expected binary buffer for S7TH colors")
    data = bytearray(raw[bin_start:])
    restored = 0
    for mesh in gltf["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if "TEXCOORD_0" not in attrs or "indices" not in prim:
                continue
            acc = gltf["accessors"][prim["indices"]]
            matches = [(uv, ix, c) for uv, ix, c in candidates if len(ix) == acc["count"]]
            if not matches:
                continue
            uv = array(attrs["TEXCOORD_0"], "VEC2", 8)
            width = {5123:2, 5125:4}[acc["componentType"]]
            ids = np.frombuffer(array(prim["indices"], "SCALAR", width), f"<u{width}")
            for original, ref, color in matches:
                if original != uv or not np.array_equal(ids, ref):
                    continue
                n = len(uv) // 8
                rgba = np.frombuffer(source, "u1", 4*n, color).astype("<f4") / 255.0
                view = len(gltf["bufferViews"])
                gltf["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=rgba.nbytes, target=34962))
                data.extend(rgba.tobytes())
                attrs["COLOR_0"] = len(gltf["accessors"])
                gltf["accessors"].append(dict(bufferView=view, componentType=5126, count=n, type="VEC4"))
                restored += 1
                break
    if not restored:
        raise ValueError("No matching S7TH lava subset for vertex colors")
    gltf["buffers"][0]["byteLength"] = len(data)
    return raw[:bin_start-8] + struct.pack("<II", len(data), 0x004E4942) + data


def fix_glb_file(
    glb_path: Path,
    strip_lod12: bool = True,
    mark_lod3_hidden: bool = True,
    cry_nodes: Sequence[dict[str, Any]] | None = None,
    wreck_source: str = "",
    intact_source: str = "",
    rear_mount_fit: tuple[float, int, bool] | None = None,
    lava_source: bytes | None = None,
) -> dict[str, Any]:
    """Clean null/empty mesh references in a GLB 2.0 file, filter LOD nodes,
    and optionally restore exact 0x823 node TRS (compensating cgf-converter Decompose bugs).

    Returns summary metadata including extracted material names and skinning flag.
    """
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"GLB file too small: {glb_path}")
    magic, version, _total_len = struct.unpack_from("<III", raw, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError(f"Invalid GLB header in {glb_path}")
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != _GLB_JSON_CHUNK:
        raise ValueError(f"Expected GLB JSON chunk in {glb_path}")

    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])

    removed_mesh_indices: set[int] = set()
    lod12_stripped: list[str] = []
    lod3_marked: list[str] = []

    for node in nodes:
        name = str(node.get("name") or "")
        if strip_lod12 and _LOD12_RE.search(name):
            if "mesh" in node:
                removed_mesh_indices.add(int(node["mesh"]))
                del node["mesh"]
            lod12_stripped.append(name)
        elif mark_lod3_hidden and _LOD3_RE.search(name):
            extras = node.setdefault("extras", {})
            if isinstance(extras, dict):
                extras["lod"] = 3
                extras["visible"] = False
                extras["hidden"] = True
            lod3_marked.append(name)
        elif name.lower().startswith("icosphere"):
            extras = node.setdefault("extras", {})
            if isinstance(extras, dict):
                extras["converter_helper"] = True
                extras["visible"] = False

    # Keep meshes that are non-empty and still referenced if LOD1/2 stripped.
    referenced_meshes = {
        int(nd["mesh"])
        for nd in nodes
        if "mesh" in nd and nd["mesh"] is not None
    }
    valid_old_indices: list[int] = []
    for idx, mesh in enumerate(meshes):
        if not mesh or not mesh.get("primitives"):
            continue
        if idx in removed_mesh_indices and idx not in referenced_meshes:
            continue
        valid_old_indices.append(idx)

    index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(valid_old_indices)}
    gltf["meshes"] = [meshes[i] for i in valid_old_indices]

    for node in nodes:
        if "mesh" in node:
            old_idx = node["mesh"]
            if old_idx in index_map:
                node["mesh"] = index_map[old_idx]
            else:
                del node["mesh"]

    has_skinning = bool(gltf.get("skins")) or any(nd.get("skin") is not None for nd in nodes)
    if cry_nodes and not has_skinning:
        # cgf-converter.exe drops 0x823 translations and transposes rotations via Decompose();
        # restore authoritative CryEngine 0x823 local transforms into glTF Y-up TRS.
        glb_parent: dict[int, int] = {}
        for p_idx, p_nd in enumerate(nodes):
            for ch_idx in p_nd.get("children") or []:
                glb_parent[int(ch_idx)] = p_idx

        pair_queues: dict[tuple[str, str], list[dict[str, Any]]] = {}
        cry_queues: dict[str, list[dict[str, Any]]] = {}
        for cn in cry_nodes:
            nlow = str(cn.get("name_lower") or str(cn.get("name", "")).lower())
            plow = str(cn.get("parent_name") or "").lower()
            if nlow:
                pair_queues.setdefault((nlow, plow), []).append(cn)
                cry_queues.setdefault(nlow, []).append(cn)

        for idx, node in enumerate(nodes):
            nlow = str(node.get("name") or "").lower()
            if not nlow:
                continue
            p_idx = glb_parent.get(idx)
            plow = str(nodes[p_idx].get("name") or "").lower() if p_idx is not None else ""
            q = pair_queues.get((nlow, plow)) or cry_queues.get(nlow)
            if not q:
                continue
            cn = q.pop(0) if len(q) > 1 else q[0]
            local_matrix = cn["local_matrix"]
            # The Pz 87 mesh and its companion already share the socket axis
            # (the ring centres agree to <0.1 mm). The CGF helper adds a
            # 20-degree tilt. Match that exact root basis, never a mesh child.
            if (intact_source == "objects/vehicles/mbt/leopard2/leopard2_cannonbase_leopard2_pz87.cgf"
                    and nlow == "leopard2_cannonbase_leopard2_pz87"
                    and p_idx is None and not cn.get("parent_name") and "mesh" not in node
                    and all(abs(a - b) < 1e-5 for a, b in zip(local_matrix, (
                        1., 0., 0., 0., 0., 0.93969262, -0.34202014, 0.,
                        0., 0.34202014, 0.93969262, 0., 0., 0., 0., 1.,
                    ), strict=True))):
                node.setdefault("extras", {})["source_mesh_local_matrix"] = list(local_matrix)
                node["extras"]["assembly_frame"] = "pz87_socket"
                local_matrix = list(_IDENTITY_4X4)
            # These six single-panel assets store their render and physics
            # vertices in the CGA socket frame. Their top edges are already
            # coplanar there. Reapplying the Max mesh-node offset tilts the
            # entire row a second time. Keep the CGA/root basis unchanged;
            # normalize only this verified primary mesh, not the file parser.
            source_name = str(cn.get("source_file", "")).lower()
            if cn.get("use_type99a_socket_space") and "mesh" in node:
                node.setdefault("extras", {})["source_mesh_local_matrix"] = list(local_matrix)
                node["extras"]["assembly_frame"] = "type99a_primary_mesh_socket"
                local_matrix = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]
            if (wreck_source == "objects/vehicles/lt/pl-01/pl-01_th4_cannonbase_damaged.cgf"
                    and nlow == "g_th4_cannonbase_damaged" and "mesh" in node
                    and all(abs(local_matrix[j] - 0.720455408) < 1e-5 for j in (0, 5))):
                # All 8,718 remaining faces have the original XYZ+UV corners.
                # Undo just the duplicate XY scale, keeping the wreck material
                # and its other transforms (including the parent socket).
                node.setdefault("extras", {})["source_mesh_local_matrix"] = list(local_matrix)
                node["extras"]["assembly_frame"] = "pl01_th4_damaged_socket"
                local_matrix = list(local_matrix)
                local_matrix[0] = local_matrix[5] = 1.0
            # The five damaged KF51 panels already join edge to edge in
            # vehicle space. All five have the same stray authoring offset.
            if (wreck_source.startswith("objects/vehicles/mbt/kf51-panther/")
                    and re.fullmatch(r"kf51-panther_era(?:2[6-9]|30)_hull_damaged\.cgf", source_name)
                    and nlow == "g_" + source_name[13:18] + "_hull_armor_damaged"
                    and "mesh" in node
                    and all(abs(local_matrix[j] - x) < 0.0001 for j, x in
                            ((3, 1.733396), (7, 3.572888), (11, -1.554187)))):
                node.setdefault("extras", {})["source_mesh_local_matrix"] = list(local_matrix)
                node["extras"]["assembly_frame"] = "kf51_damaged_hull_space"
                local_matrix = list(local_matrix)
                local_matrix[3] = local_matrix[7] = local_matrix[11] = 0.0
            if (source_name in {f"type99a_era{i:02d}_turret.cgf" for i in range(12, 18)}
                    and nlow == "g_" + source_name.removeprefix("type99a_").removesuffix(".cgf")):
                node.setdefault("extras", {})["source_mesh_local_matrix"] = list(local_matrix)
                node["extras"]["assembly_frame"] = "type99a_era_primary_mesh_socket"
                local_matrix = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]
            # These skin meshes are authored in the selected CGA socket frame.
            # DFSV's extra graphic-node translation moves vehicle-space rails
            # below ground; Bradley repeats the socket's 90/15 degree rotation.
            # Only normalize the verified render node, keeping its source
            # matrix for diagnosis and leaving the actual CGA anchor intact.
            skin_socket_meshes = {
                ("teledynedfsv_hull_bp4.cgf", "g_bp4_hull"),
                ("hull_skin_m3a2_cavalry_fighting.cgf", "hull_skin_m3a2_cavalry_fighting"),
            }
            if (source_name, nlow) in skin_socket_meshes and "mesh" in node:
                node.setdefault("extras", {})["source_mesh_local_matrix"] = list(local_matrix)
                node["extras"]["assembly_frame"] = "skin_primary_mesh_socket"
                local_matrix = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]
            trs = _cry_mat4_to_gltf_trs(local_matrix)
            for k in ("matrix", "translation", "rotation", "scale"):
                node.pop(k, None)
            node.update(trs)

    _normalize_wreck_lod_children(nodes, cry_nodes, wreck_source)
    if lava_source is not None:
        raw = _restore_lava_colors(gltf, raw, 28 + json_len, lava_source)
    if rear_mount_fit:
        from .challenger_mounts import fit_visible
        raw = fit_visible(gltf, raw, 28 + json_len, rear_mount_fit)
    if wreck_source == "objects/vehicles/mbt/embt/embt_lattice.cgf":
        binary_header = 20 + json_len
        if len(raw) >= binary_header + 8:
            byte_count, chunk_type = struct.unpack_from("<II", raw, binary_header)
            if chunk_type == 0x004E4942:
                _collapse_embt_wreck_lattice(gltf, raw[binary_header + 8:binary_header + 8 + byte_count])

    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(json_bytes)) % 4
    if pad:
        json_bytes += b" " * pad
    tail = raw[20 + json_len :]
    new_total_len = 20 + len(json_bytes) + len(tail)
    out_bytes = (
        struct.pack("<III", _GLB_MAGIC, 2, new_total_len)
        + struct.pack("<II", len(json_bytes), _GLB_JSON_CHUNK)
        + json_bytes
        + tail
    )
    glb_path.write_bytes(out_bytes)

    material_names = [str(m.get("name") or "") for m in gltf.get("materials", [])]
    has_uv = any(
        "TEXCOORD_0" in (prim.get("attributes") or {})
        for m in gltf.get("meshes", [])
        for prim in m.get("primitives", [])
    )
    return {
        "material_names": material_names,
        "has_skinning": has_skinning,
        "has_uv": has_uv,
        "mesh_count": len(gltf["meshes"]),
        "lod12_stripped": lod12_stripped,
        "lod3_marked": lod3_marked,
    }


class GeometryConverter:
    """Wrapper around cgf-converter.exe plus CryEngine CGA/CGF/CHR/CDF/ANM parsers."""

    def __init__(self, cgf_converter_exe: str | Path, timeout_sec: int = 180) -> None:
        self.cgf_converter_exe = Path(cgf_converter_exe).resolve()
        self.timeout_sec = int(timeout_sec)

    @staticmethod
    def parse_cga_nodes(cga_or_cgf_path: Path, *, data: bytes | None = None) -> list[dict[str, Any]]:
        """Parse 0x823/0x824 Node chunks into row-major 4x4 meter matrices & hierarchy."""
        path = Path(cga_or_cgf_path)
        data = path.read_bytes() if data is None else data
        file_ver, chunks = _read_cry_chunks(data)

        raw_nodes: list[dict[str, Any]] = []
        by_chunk_id: dict[int, dict[str, Any]] = {}

        for ctype, cver, coff, cid, _csize in chunks:
            if ctype != _CHUNK_NODE:
                continue
            if cver not in (0x823, 0x824):
                continue
            doff = _chunk_data_offset(file_ver, coff)
            if doff + 204 > len(data):
                continue

            name = _decode_cstr(data[doff : doff + 64]) or "unknown"
            object_node_id, parent_id, _num_children, material_id, _skip = struct.unpack_from(
                "<5i", data, doff + 64
            )
            m = list(struct.unpack_from("<16f", data, doff + 84))
            # Legacy node matrix convention: row-vector basis, cm translation.
            local_matrix = [
                float(m[0]), float(m[4]), float(m[8]), float(m[12]) * 0.01,
                float(m[1]), float(m[5]), float(m[9]), float(m[13]) * 0.01,
                float(m[2]), float(m[6]), float(m[10]), float(m[14]) * 0.01,
                0.0, 0.0, 0.0, 1.0,
            ]
            pos_cm = list(struct.unpack_from("<3f", data, doff + 148))
            rot_xyzw = list(struct.unpack_from("<4f", data, doff + 160))
            scale = list(struct.unpack_from("<3f", data, doff + 176))
            pos_ctrl_id, rot_ctrl_id, scl_ctrl_id = struct.unpack_from("<3i", data, doff + 188)

            entry = {
                "name": name,
                "name_lower": name.lower(),
                "chunk_id": cid,
                "object_node_id": object_node_id,
                "parent_id": parent_id,
                "parent_name": None,
                "material_id": material_id,
                "local_matrix": local_matrix,
                "world_matrix": list(local_matrix),
                "position_m": [local_matrix[3], local_matrix[7], local_matrix[11]],
                "world_position_m": [local_matrix[3], local_matrix[7], local_matrix[11]],
                "pos_cm": pos_cm,
                "rot_xyzw": rot_xyzw,
                "scale": scale,
                "pos_ctrl_id": pos_ctrl_id,
                "rot_ctrl_id": rot_ctrl_id,
                "scl_ctrl_id": scl_ctrl_id,
                "source_file": path.name,
            }
            raw_nodes.append(entry)
            by_chunk_id[cid] = entry

        # This source CGA has an elevated authoring pose: turret Z=3.6545245 m,
        # while its CDF places antenna03 at Z=2.105768 m. The antenna's local
        # transform independently recovers the assembled turret pivot. The
        # matching cannonbase CHR agrees within its 3.068 mm mesh offset.
        # Restrict correction to the verified file/value; retain raw evidence.
        if path.name.lower() == "t-72a--t-72a.cga":
            turret = next((n for n in raw_nodes if n["name_lower"] == "turret"), None)
            antenna = next((n for n in raw_nodes if n["name_lower"] == "antenna03"), None)
            if (turret and antenna and antenna["parent_id"] == turret["chunk_id"]
                    and abs(turret["local_matrix"][11] - 3.6545245361328127) < 1e-6):
                tm = turret["local_matrix"]
                ap = antenna["position_m"]
                turret["source_local_matrix"] = list(tm)
                tm[11] = 2.105768 - sum(tm[8 + i] * ap[i] for i in range(3))
                turret["position_m"] = [tm[3], tm[7], tm[11]]
                turret["assembly_frame"] = "t72a_cdf_antenna_bind_height"

        # The wreck repeats axle 5 at wheel 3. Its intact axle and the
        # opposite wheel 11 agree. Correct the local bind before deriving
        # the world matrices consumed by preview and Blender.
        if path.name.lower() == "centurion-mk11--centurion-mk11_damaged.cga":
            rims = {n["name_lower"]: n for n in raw_nodes}
            trio = [rims.get(f"wheel{i}_rim") for i in (3, 5, 11)]
            if all(trio) and len({n["parent_id"] for n in trio}) == 1:
                left, other, right = (n["local_matrix"] for n in trio)
                if (max(abs(a-b) for a,b in zip(left, other)) < 2e-6
                        and abs(left[3]+right[3]) < 2e-6 and abs(left[11]-right[11]) < 2e-6
                        and abs(left[7]+0.502409) < 2e-5 and abs(right[7]-1.34125) < 2e-5):
                    trio[0]["source_local_matrix"] = list(left)
                    left[7] = right[7]
                    trio[0]["position_m"] = [left[3],left[7],left[11]]
                    trio[0]["assembly_frame"] = "centurion_damage_axle_3"
        world_cache: dict[int, list[float]] = {}

        def compute_world(cid: int, visiting: set[int]) -> list[float]:
            if cid in world_cache:
                return world_cache[cid]
            node = by_chunk_id[cid]
            pid = node["parent_id"]
            if pid in by_chunk_id and pid != cid and pid not in visiting:
                visiting.add(cid)
                parent_w = compute_world(pid, visiting)
                visiting.remove(cid)
                wmat = _mat4_mul(parent_w, node["local_matrix"])
            else:
                wmat = list(node["local_matrix"])
            world_cache[cid] = wmat
            return wmat

        for node in raw_nodes:
            pid = node["parent_id"]
            if pid in by_chunk_id:
                node["parent_name"] = by_chunk_id[pid]["name"]
            wmat = compute_world(node["chunk_id"], set())
            node["world_matrix"] = wmat
            node["world_position_m"] = [wmat[3], wmat[7], wmat[11]]

        return raw_nodes

    def parse_recoil_anm(self, anm_path: Path) -> RecoilClipSpec | None:
        """Parse CryEngine .anm recoil position controller (0x826 TBC3 / 0x827 CryKeyPQLog)."""
        clips = self.parse_recoil_tracks(anm_path)
        return clips[0] if clips else None

    def parse_recoil_tracks(self, anm_path: Path) -> list[RecoilClipSpec]:
        """Keep the legacy primary track and independently moving numbered barrels."""
        path = Path(anm_path)
        data = path.read_bytes()
        file_ver, chunks = _read_cry_chunks(data)

        timing = _parse_anm_timing(data, file_ver, chunks)
        if timing is None:
            return []

        node_chunks = [c for c in chunks if c[0] == _CHUNK_NODE and c[1] in (0x823, 0x824)]
        candidates: list[tuple[str, int]] = []

        for _ctype, _cver, coff, _cid, _csize in node_chunks:
            doff = _chunk_data_offset(file_ver, coff)
            if doff + 200 > len(data):
                continue
            name = _decode_cstr(data[doff : doff + 64]) or "unknown"
            pos_ctrl_id = struct.unpack_from("<i", data, doff + 188)[0]
            if pos_ctrl_id < 0:
                continue
            candidates.append((name, pos_ctrl_id))

        clips = []
        for name, ctrl in sorted(candidates, key=lambda pair: pair[0].lower() != "cannon"):
            # Koschei has an independently keyed muzzle helper, a sibling
            # of the needle rather than its child.
            muzzle = (name.lower() == "cannon02out"
                      and path.name.lower() == "t-14armata--t-14armatakoschey_autocannon_recoil.anm")
            if clips and not muzzle and not re.fullmatch(r"cannon\d+", name, re.I):
                continue
            clip = self._recoil_controller(data, file_ver, chunks, timing, name, ctrl)
            if clip and (not clips or any(abs(k["location_m"][1]) > 1e-6 for k in clip.keyframes)):
                clips.append(clip)
        return clips

    @staticmethod
    def _recoil_controller(data, file_ver, chunks, timing, target_node, pos_ctrl_id) -> RecoilClipSpec | None:
        fps, ticks_per_frame, start_frame, end_frame = timing

        ctrl_chunk = next((c for c in chunks if c[3] == pos_ctrl_id and c[0] == _CHUNK_CONTROLLER), None)
        if ctrl_chunk is None:
            ctrl_chunk = next((c for c in chunks if c[3] == pos_ctrl_id), None)
        if ctrl_chunk is None:
            return None

        ticks, pos_cms = _decode_anm_ctrl_stream(data, file_ver, ctrl_chunk, "pos")
        if not ticks:
            return None

        base_cm = pos_cms[0]
        keyframes: list[dict[str, Any]] = []
        for tick, pos_cm in zip(ticks, pos_cms):
            rel_frames = (tick - start_frame * ticks_per_frame) / ticks_per_frame
            frame = 1.0 + rel_frames
            loc_m = [round((v - b) * 0.01, 6) for v, b in zip(pos_cm, base_cm)]
            keyframes.append({"frame": frame, "location_m": loc_m})

        rel_end = max(1, int(round(1.0 + max(0, end_frame - start_frame))))
        if end_frame > start_frame and keyframes[-1]["frame"] < rel_end:
            keyframes.append({"frame": rel_end, "location_m": [0.0, 0.0, 0.0]})

        clip_start = min(k["frame"] for k in keyframes)
        clip_end = max(rel_end, max(k["frame"] for k in keyframes))
        return RecoilClipSpec(
            target_node=target_node,
            fps=round(fps, 4),
            start_frame=clip_start,
            end_frame=clip_end,
            keyframes=keyframes,
        )

    def parse_special_anm(
        self,
        anm_path: Path,
        clip_name: str | None = None,
        source_anm: str | None = None,
        action_kind: str | None = None,
        cga_nodes: Sequence[dict[str, Any]] | None = None,
    ) -> DoorAnimationClip | None:
        """Parse multi-node CryEngine .anm special animation (pos/rot/scl controllers) into rest-relative tracks."""
        path = Path(anm_path)
        data = path.read_bytes()
        file_ver, chunks = _read_cry_chunks(data)

        timing = _parse_anm_timing(data, file_ver, chunks)
        if timing is None:
            return None
        fps, ticks_per_frame, start_frame, end_frame = timing

        ctrl_by_cid: dict[int, tuple[int, int, int, int, int]] = {}
        for ch in chunks:
            if ch[0] == _CHUNK_CONTROLLER:
                ctrl_by_cid[ch[3]] = ch

        cga_map: dict[str, dict[str, Any]] = {}
        for cn in cga_nodes or []:
            nl = str(cn.get("name_lower") or str(cn.get("name") or "").lower()).strip()
            if nl and nl not in cga_map:
                cga_map[nl] = cn

        def _interp_vec(times: list[float], vals: list[list[float]], t: float) -> list[float]:
            if len(vals) == 1 or t <= times[0]:
                return list(vals[0])
            if t >= times[-1]:
                return list(vals[-1])
            for i in range(len(times) - 1):
                t0, t1 = times[i], times[i + 1]
                if t0 <= t <= t1:
                    if t1 <= t0 + 1e-8:
                        return list(vals[i])
                    a = (t - t0) / (t1 - t0)
                    return [vals[i][k] + a * (vals[i + 1][k] - vals[i][k]) for k in range(3)]
            return list(vals[-1])

        def _interp_rot(
            times: list[float], vals: list[tuple[float, float, float, float]], t: float
        ) -> tuple[float, float, float, float]:
            if len(vals) == 1 or t <= times[0]:
                return vals[0]
            if t >= times[-1]:
                return vals[-1]
            for i in range(len(times) - 1):
                t0, t1 = times[i], times[i + 1]
                if t0 <= t <= t1:
                    if t1 <= t0 + 1e-8:
                        return vals[i]
                    return _quat_slerp_wxyz(vals[i], vals[i + 1], (t - t0) / (t1 - t0))
            return vals[-1]

        tracks: list[DoorBoneTrack] = []
        for ctype, cver, coff, cid, _csize in chunks:
            if ctype != _CHUNK_NODE or cver not in (0x823, 0x824):
                continue
            doff = _chunk_data_offset(file_ver, coff)
            if doff + 200 > len(data):
                continue
            name = _decode_cstr(data[doff : doff + 64]) or "unknown"
            pos_cm = list(struct.unpack_from("<3f", data, doff + 148))
            rot_xyzw = list(struct.unpack_from("<4f", data, doff + 160))
            scl_node = list(struct.unpack_from("<3f", data, doff + 176))
            pos_cid, rot_cid, scl_cid = struct.unpack_from("<3i", data, doff + 188)
            if pos_cid < 0 and rot_cid < 0 and scl_cid < 0:
                continue

            pos_times: list[float] = []
            pos_vals: list[list[float]] = []
            if pos_cid in ctrl_by_cid:
                ptk, pvs = _decode_anm_ctrl_stream(data, file_ver, ctrl_by_cid[pos_cid], "pos")
                pos_times = [float(tk) for tk in ptk]
                pos_vals = [[v[0] * 0.01, v[1] * 0.01, v[2] * 0.01] for v in pvs]

            rot_times: list[float] = []
            rot_vals: list[tuple[float, float, float, float]] = []
            if rot_cid in ctrl_by_cid:
                rtk, rvs = _decode_anm_ctrl_stream(data, file_ver, ctrl_by_cid[rot_cid], "rot")
                rot_times = [float(tk) for tk in rtk]
                rot_vals = list(rvs)

            scl_times: list[float] = []
            scl_vals: list[list[float]] = []
            if scl_cid in ctrl_by_cid:
                stk, svs = _decode_anm_ctrl_stream(data, file_ver, ctrl_by_cid[scl_cid], "scl")
                scl_times = [float(tk) for tk in stk]
                scl_vals = list(svs)

            all_t = sorted({*pos_times, *rot_times, *scl_times})
            if not all_t:
                continue

            cn = cga_map.get(name.lower())
            if cn is not None:
                rest_pos = list(cn["position_m"])
                rq = cn["rot_xyzw"]
                rest_q = _quat_norm_wxyz((rq[3], -rq[0], -rq[1], -rq[2]))
                rest_scl = list(cn.get("scale") or [1.0, 1.0, 1.0])
            else:
                rest_pos = pos_vals[0] if pos_vals else [v * 0.01 for v in pos_cm]
                rest_q = (
                    rot_vals[0]
                    if rot_vals
                    else _quat_norm_wxyz((rot_xyzw[3], -rot_xyzw[0], -rot_xyzw[1], -rot_xyzw[2]))
                )
                rest_scl = scl_vals[0] if scl_vals else scl_node

            rest_q_conj = _quat_conj_wxyz(rest_q)
            has_non_unit_scl = any(
                any(abs(sv[k] / (rest_scl[k] if abs(rest_scl[k]) > 1e-6 else 1.0) - 1.0) > 1e-4 for k in range(3))
                for sv in scl_vals
            )

            keyframes: list[dict[str, Any]] = []
            prev_frame: int | None = None
            base_tick = start_frame * ticks_per_frame
            for t in all_t:
                frame = int(round(1.0 + (t - base_tick) / ticks_per_frame))
                if prev_frame is not None and frame == prev_frame:
                    keyframes.pop()
                prev_frame = frame

                loc_delta: list[float] | None = None
                if pos_vals and pos_times:
                    p_abs = _interp_vec(pos_times, pos_vals, t)
                    diff = [p_abs[k] - rest_pos[k] for k in range(3)]
                    loc_delta = [round(v, 6) for v in _quat_rotate_vec(rest_q_conj, diff)]

                rot_delta_xyzw: list[float] | None = None
                if rot_vals and rot_times:
                    q_abs = _interp_rot(rot_times, rot_vals, t)
                    dq = _quat_norm_wxyz(_quat_mul_wxyz(rest_q_conj, q_abs))
                    rot_delta_xyzw = [round(dq[1], 6), round(dq[2], 6), round(dq[3], 6), round(dq[0], 6)]

                kf_entry: dict[str, Any] = {
                    "frame": frame,
                    "location_m": loc_delta,
                    "rotation_xyzw": rot_delta_xyzw,
                }
                if has_non_unit_scl and scl_vals and scl_times:
                    s_abs = _interp_vec(scl_times, scl_vals, t)
                    kf_entry["scale"] = [
                        round(s_abs[k] / (rest_scl[k] if abs(rest_scl[k]) > 1e-6 else 1.0), 6)
                        for k in range(3)
                    ]
                keyframes.append(kf_entry)

            tracks.append(
                DoorBoneTrack(
                    bone_name=name,
                    controller_id=cid,
                    keyframes=keyframes,
                )
            )

        if not tracks:
            return None

        src_virt = source_anm or normalize_virtual_path(path.name)
        cname = clip_name or path.stem
        kind = _classify_action_kind(src_virt, cname, action_kind, is_anm=True)
        rel_end = max(1, int(round(1.0 + max(0, end_frame - start_frame))))
        clip_start = min(k["frame"] for tr in tracks for k in tr.keyframes)
        clip_end = max(rel_end, max(k["frame"] for tr in tracks for k in tr.keyframes))
        return DoorAnimationClip(
            clip_name=cname,
            source_caf=src_virt,
            target_part_id=None,
            fps=round(fps, 4),
            start_frame=clip_start,
            end_frame=clip_end,
            tracks=tracks,
            action_kind=kind,
            source_kind="anm",
        )

    def parse_chr_bones(self, chr_path: Path) -> dict[int, dict[str, Any]]:
        """Parse CompiledBones (0xACDC0000 v0x800/v0x801) from a .chr file."""
        path = Path(chr_path)
        data = path.read_bytes()
        file_ver, chunks = _read_cry_chunks(data)
        cb = next(
            (c for c in chunks if c[0] == _CHUNK_COMPILED_BONES and c[1] in (0x800, 0x801)),
            None,
        )
        if cb is None:
            return {}

        cver = cb[1]
        doff = _chunk_data_offset(file_ver, cb[2]) + 32
        stride = 584 if cver == 0x800 else 324
        avail = max(0, min(len(data), cb[2] + cb[4]) - doff) if cb[4] > 0 else max(0, len(data) - doff)
        num_bones = avail // stride

        raw_bones: list[dict[str, Any]] = []
        for i in range(num_bones):
            bo = doff + i * stride
            if bo + stride > len(data):
                break
            ctrl_id = struct.unpack_from("<I", data, bo)[0]
            if cver == 0x800:
                wmat3x4 = struct.unpack_from("<12f", data, bo + 264)
                bname = _decode_cstr(data[bo + 312 : bo + 568]) or f"bone_{i}"
                off_parent = struct.unpack_from("<i", data, bo + 572)[0]
            else:
                bname = _decode_cstr(data[bo + 48 : bo + 96]) or f"bone_{i}"
                off_parent = struct.unpack_from("<i", data, bo + 96)[0]
                wmat3x4 = struct.unpack_from("<12f", data, bo + 108)
            raw_bones.append(
                {
                    "index": i,
                    "name": bname,
                    "controller_id": ctrl_id,
                    "offset_parent": off_parent,
                    "world_mat4": _mat3x4_to_mat4(wmat3x4),
                }
            )

        out: dict[int, dict[str, Any]] = {}
        for b in raw_bones:
            i = b["index"]
            op = b["offset_parent"]
            p_idx = i + op
            if op != 0 and 0 <= p_idx < len(raw_bones):
                p_inv = _mat4_inv_rigid(raw_bones[p_idx]["world_mat4"])
                lmat = _mat4_mul(p_inv, b["world_mat4"])
            else:
                lmat = b["world_mat4"]
            info = {
                "name": b["name"],
                "controller_id": b["controller_id"],
                "local_pos_m": [lmat[3], lmat[7], lmat[11]],
                "local_quat_wxyz": _rot_mat4_to_quat_wxyz(lmat),
            }
            out[b["controller_id"]] = info
            crc = _cry_bone_crc32(b["name"])
            out.setdefault(crc, info)
        return out

    def parse_chrparams(self, chrparams_path: Path) -> dict[str, str]:
        """Parse CryEngine .chrparams XML -> {anim_name: normalized_caf_virtual_path}."""
        path = Path(chrparams_path)
        if not path.is_file():
            return {}
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            return {}

        base_dir = ""
        anims: dict[str, str] = {}
        for anim in root.findall(".//AnimationList/Animation"):
            name = (anim.get("name") or "").strip()
            apath = (anim.get("path") or "").strip()
            if not name or not apath:
                continue
            if name == "#filepath":
                base_dir = normalize_virtual_path(apath).rstrip("/")
                continue
            if name.startswith("$"):
                continue
            p_norm = normalize_virtual_path(apath)
            if "*" in p_norm:
                continue
            if base_dir and not p_norm.startswith("animations/"):
                full = posixpath.normpath(f"{base_dir}/{p_norm}").lstrip("/")
            else:
                full = posixpath.normpath(p_norm).lstrip("/")
            anims[name] = full
        return anims

    def parse_door_caf(
        self,
        caf_path: Path,
        clip_name: str | None = None,
        source_caf: str | None = None,
        target_part_id: str | None = None,
        chr_bones: dict[int, dict[str, Any]] | None = None,
        action_kind: str | None = None,
        source_kind: str = "caf",
    ) -> DoorAnimationClip | None:
        """Decode CryEngine .caf (0x827 CryKeyPQLog or 0x829 compressed) bone animations
        into rest-relative CryEngine bone-local keyframes."""
        path = Path(caf_path)
        data = path.read_bytes()
        file_ver, chunks = _read_cry_chunks(data)

        fps = 30.0
        ticks_per_frame = 1
        start_frame = 0
        end_frame = 0
        has_timing = False

        timing_chunk = next((c for c in chunks if c[0] == _CHUNK_TIMING), None)
        if timing_chunk is not None:
            t_ver = timing_chunk[1]
            t_doff = _chunk_data_offset(file_ver, timing_chunk[2])
            if t_ver == 0x918 and t_doff + 48 <= len(data):
                secs_per_tick, tpf, _rn, sframe, eframe, _ = struct.unpack_from(
                    "<fi32siii", data, t_doff
                )
                if secs_per_tick > 0 and tpf > 0:
                    fps = 1.0 / (secs_per_tick * tpf)
                    ticks_per_frame = tpf
                    start_frame = sframe
                    end_frame = eframe
                    has_timing = True
            elif t_ver == 0x919 and t_doff + 12 <= len(data):
                _, tps, _ = struct.unpack_from("<ifi", data, t_doff)
                if tps > 0:
                    fps = float(tps)
                    has_timing = True

        if not has_timing:
            sp_chunk = next((c for c in chunks if c[0] == _CHUNK_SPEED_INFO), None)
            if sp_chunk is not None:
                sp_doff = _chunk_data_offset(file_ver, sp_chunk[2])
                if sp_doff + 16 <= len(data):
                    sample_sec = struct.unpack_from("<f", data, sp_doff + 12)[0]
                    if 0.001 < sample_sec < 1.0:
                        fps = 1.0 / sample_sec

        # Map CRC32 -> bone name from BoneNameList (0xCCCC0005) & optional CompiledBones
        crc_to_name: dict[int, str] = {}
        if chr_bones:
            for cid, binfo in chr_bones.items():
                crc_to_name[cid] = str(binfo["name"])

        bn_chunk = next((c for c in chunks if c[0] == _CHUNK_BONE_NAME_LIST), None)
        if bn_chunk is not None:
            # 0x745 BoneNameList often omits the 16B local chunk header.
            bno = bn_chunk[2]
            cnt = struct.unpack_from("<i", data, bno)[0] if bno + 4 <= len(data) else 0
            if cnt <= 0 or cnt > 512:
                bno = _chunk_data_offset(file_ver, bn_chunk[2])
                cnt = struct.unpack_from("<i", data, bno)[0] if bno + 4 <= len(data) else 0
            pos = bno + 4
            limit = min(len(data), bn_chunk[2] + bn_chunk[4]) if bn_chunk[4] > 0 else len(data)
            for _ in range(max(0, min(cnt, 512))):
                end = data.find(b"\x00", pos, limit)
                if end < 0:
                    break
                bname = data[pos:end].decode("utf-8", errors="replace")
                if bname:
                    crc_to_name.setdefault(_cry_bone_crc32(bname), bname)
                pos = end + 1

        def _read_times(offset: int, count: int, fmt: int) -> tuple[list[float], int]:
            times: list[float] = []
            cur = offset
            for _ in range(count):
                if fmt in (0, 3):
                    times.append(float(struct.unpack_from("<f", data, cur)[0]))
                    cur += 4
                elif fmt in (1, 4, 6):
                    times.append(float(struct.unpack_from("<H", data, cur)[0]))
                    cur += 2
                elif fmt in (2, 5):
                    times.append(float(data[cur]))
                    cur += 1
                else:
                    times.append(float(struct.unpack_from("<f", data, cur)[0]))
                    cur += 4
            return times, cur

        def _sample_pos(times: list[float], vals: list[list[float]], t: float) -> list[float]:
            if len(vals) == 1 or t <= times[0]:
                return list(vals[0])
            if t >= times[-1]:
                return list(vals[-1])
            for i in range(len(times) - 1):
                t0, t1 = times[i], times[i + 1]
                if t0 <= t <= t1:
                    if t1 <= t0 + 1e-8:
                        return list(vals[i])
                    alpha = (t - t0) / (t1 - t0)
                    return [a + alpha * (b - a) for a, b in zip(vals[i], vals[i + 1])]
            return list(vals[-1])

        def _sample_rot(
            times: list[float], vals: list[tuple[float, float, float, float]], t: float
        ) -> tuple[float, float, float, float]:
            if len(vals) == 1 or t <= times[0]:
                return vals[0]
            if t >= times[-1]:
                return vals[-1]
            for i in range(len(times) - 1):
                t0, t1 = times[i], times[i + 1]
                if t0 <= t <= t1:
                    if t1 <= t0 + 1e-8:
                        return vals[i]
                    return _quat_slerp_wxyz(vals[i], vals[i + 1], (t - t0) / (t1 - t0))
            return vals[-1]

        tracks: list[DoorBoneTrack] = []
        raw_min_frame: float | None = None
        raw_max_frame: float | None = None

        for ctype, cver, coff, _cid_hdr, _csize in chunks:
            if ctype != _CHUNK_CONTROLLER:
                continue

            ctrl_id: int
            pos_times: list[float] = []
            pos_vals: list[list[float]] = []
            rot_times: list[float] = []
            rot_vals: list[tuple[float, float, float, float]] = []

            if cver == 0x827 and coff + 8 <= len(data):
                num_keys, ctrl_id = struct.unpack_from("<II", data, coff)
                if num_keys == 0:
                    continue
                for i in range(num_keys):
                    koff = coff + 8 + i * 28
                    if koff + 28 > len(data):
                        break
                    tick, px, py, pz, rx, ry, rz = struct.unpack_from("<i6f", data, koff)
                    f_num = tick / ticks_per_frame
                    pos_times.append(f_num)
                    rot_times.append(f_num)
                    pos_vals.append([px * 0.01, py * 0.01, pz * 0.01])
                    # Conjugate CryEngine row-vector quaternion to active column-vector quaternion.
                    rot_vals.append(_quat_conj_wxyz(_decode_log_quat_wxyz(rx, ry, rz)))
            elif cver == 0x829:
                doff = _chunk_data_offset(file_ver, coff)
                if doff + 16 > len(data):
                    continue
                ctrl_id, nrot, npos, rf, rtf, pf, pki, ptf, aligned, _pad = struct.unpack_from(
                    "<IHHBBBBBBH", data, doff
                )
                cur = doff + 16
                if nrot > 0:
                    for _ in range(nrot):
                        if rf == 1:
                            qx, qy, qz, qw = struct.unpack_from("<4f", data, cur)
                            q_cry = _quat_norm_wxyz((qw, qx, qy, qz))
                            cur += 16
                        elif rf == 3:
                            sx, sy, sz = struct.unpack_from("<3h", data, cur)
                            x, y, z = sx / 32767.0, sy / 32767.0, sz / 32767.0
                            w = math.sqrt(max(0.0, 1.0 - (x * x + y * y + z * z)))
                            q_cry = _quat_norm_wxyz((w, x, y, z))
                            cur += 6
                        elif rf == 4:
                            v32 = struct.unpack_from("<I", data, cur)[0]
                            q_cry = _decode_small_tree_quat_wxyz(
                                v32, (10, 10, 10), (723.0, 723.0, 723.0), 0.707106781186
                            )
                            cur += 4
                        elif rf == 5:
                            m1, m2, m3 = struct.unpack_from("<3H", data, cur)
                            v64 = (m3 << 32) | (m2 << 16) | m1
                            q_cry = _decode_small_tree_quat_wxyz(
                                v64, (15, 15, 15), (23170.0, 23170.0, 23170.0), 0.707106781186
                            )
                            cur += 6
                        elif rf == 6:
                            m1, m2 = struct.unpack_from("<2I", data, cur)
                            v64 = (m2 << 32) | m1
                            q_cry = _decode_small_tree_quat_wxyz(
                                v64, (20, 20, 20), (741454.0, 741454.0, 741454.0), 0.707106781186
                            )
                            cur += 8
                        elif rf == 8:
                            m1, m2 = struct.unpack_from("<2I", data, cur)
                            v64 = (m2 << 32) | m1
                            q_cry = _decode_small_tree_quat_wxyz(
                                v64, (21, 21, 20), (1482909.0, 1482909.0, 741454.0), 0.707106781186
                            )
                            cur += 8
                        else:
                            q_cry = (1.0, 0.0, 0.0, 0.0)
                        # Compressed CAF rotations are active bone-local quats,
                        # in the same convention as CHR bind rotations.
                        # Conjugating turns a bind-matching wing key into an
                        # erroneous ~150 degree rest-relative rotation.
                        rot_vals.append(q_cry)
                    if aligned and (cur % 4):
                        cur += 4 - (cur % 4)
                    rot_times, cur = _read_times(cur, nrot, rtf)
                    if aligned and (cur % 4):
                        cur += 4 - (cur % 4)
                if npos > 0:
                    for _ in range(npos):
                        if pf in (0, 2) and cur + 12 <= len(data):
                            px, py, pz = struct.unpack_from("<3f", data, cur)
                            pos_vals.append([px, py, pz])
                            cur += 12
                        else:
                            pos_vals.append([0.0, 0.0, 0.0])
                    if aligned and (cur % 4):
                        cur += 4 - (cur % 4)
                    if pki != 0:
                        pos_times, cur = _read_times(cur, npos, ptf)
                    else:
                        pos_times = list(rot_times)
            else:
                continue

            all_t = sorted({*rot_times, *pos_times})
            if not all_t:
                continue

            if not has_timing:
                t_lo, t_hi = all_t[0], all_t[-1]
                raw_min_frame = t_lo if raw_min_frame is None else min(raw_min_frame, t_lo)
                raw_max_frame = t_hi if raw_max_frame is None else max(raw_max_frame, t_hi)

            bone_info = chr_bones.get(ctrl_id) if chr_bones else None
            bone_name = crc_to_name.get(ctrl_id) or (bone_info["name"] if bone_info else f"bone_0x{ctrl_id:08x}")
            rest_pos = (
                bone_info["local_pos_m"]
                if bone_info
                else (pos_vals[0] if pos_vals else [0.0, 0.0, 0.0])
            )
            rest_q = (
                bone_info["local_quat_wxyz"]
                if bone_info
                else (rot_vals[0] if rot_vals else (1.0, 0.0, 0.0, 0.0))
            )
            rest_q_conj = _quat_conj_wxyz(rest_q)
            base_origin = start_frame if has_timing else int(round(all_t[0]))

            keyframes: list[dict[str, Any]] = []
            prev_frame: int | None = None
            for t in all_t:
                frame = 1 + int(round(t - base_origin))
                if prev_frame is not None and frame == prev_frame:
                    # Prefer exact latest sample when sub-frame keys collapse onto same integer frame
                    keyframes.pop()
                prev_frame = frame

                loc_delta: list[float] | None = None
                if pos_vals and pos_times:
                    p_abs = _sample_pos(pos_times, pos_vals, t)
                    diff = [p_abs[k] - rest_pos[k] for k in range(3)]
                    loc_delta = [round(v, 6) for v in _quat_rotate_vec(rest_q_conj, diff)]

                rot_delta_xyzw: list[float] | None = None
                if rot_vals and rot_times:
                    q_abs = _sample_rot(rot_times, rot_vals, t)
                    dq = _quat_norm_wxyz(_quat_mul_wxyz(rest_q_conj, q_abs))
                    rot_delta_xyzw = [round(dq[1], 6), round(dq[2], 6), round(dq[3], 6), round(dq[0], 6)]

                keyframes.append(
                    {
                        "frame": frame,
                        "location_m": loc_delta,
                        "rotation_xyzw": rot_delta_xyzw,
                    }
                )

            tracks.append(
                DoorBoneTrack(
                    bone_name=bone_name,
                    controller_id=ctrl_id,
                    keyframes=keyframes,
                )
            )

        if not tracks:
            return None

        clip_start = min(k["frame"] for tr in tracks for k in tr.keyframes)
        if has_timing and end_frame >= start_frame:
            clip_end = max(1 + (end_frame - start_frame), max(k["frame"] for tr in tracks for k in tr.keyframes))
        else:
            clip_end = max(k["frame"] for tr in tracks for k in tr.keyframes)

        src_virt = source_caf or normalize_virtual_path(path.name)
        cname = clip_name or path.stem
        kind = _classify_action_kind(src_virt, cname, action_kind, is_anm=False)
        return DoorAnimationClip(
            clip_name=cname,
            source_caf=src_virt,
            target_part_id=target_part_id,
            fps=round(fps, 4),
            start_frame=clip_start,
            end_frame=clip_end,
            tracks=tracks,
            action_kind=kind,
            source_kind=source_kind,
        )

    def parse_cdf_attachments(
        self,
        cdf_path: Path,
        source_dir: Path,
        _visited: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Parse a CryEngine .cdf file and resolve Attachment Binding targets."""
        if not cdf_path.exists():
            return []
        visited = _visited if _visited is not None else set()
        key = str(cdf_path.resolve()).lower()
        if key in visited:
            return []
        visited.add(key)

        try:
            root = ET.parse(cdf_path).getroot()
        except ET.ParseError:
            return []

        results: list[dict[str, Any]] = []
        for att in root.findall("./AttachmentList/Attachment"):
            binding_raw = (att.get("Binding") or "").strip()
            if not binding_raw:
                continue
            binding_norm = normalize_virtual_path(binding_raw)
            bone_name = (att.get("BoneName") or att.get("AName") or "root").strip()
            pos_str = (att.get("Position") or "0,0,0").split(",")
            rot_str = (att.get("Rotation") or "1,0,0,0").split(",")
            pos = [float(x) for x in pos_str[:3]] if len(pos_str) >= 3 else [0.0, 0.0, 0.0]
            rot = [float(x) for x in rot_str[:4]] if len(rot_str) >= 4 else [1.0, 0.0, 0.0, 0.0]
            mat = _quat_pos_to_mat4(rot, pos)

            model_path = binding_norm
            material_hint = ""
            child_atts: list[dict[str, Any]] = []
            if binding_norm.endswith(".cdf"):
                child_cdf = self._resolve_case_path(source_dir, binding_norm)
                if child_cdf and child_cdf.exists():
                    try:
                        child_root = ET.parse(child_cdf).getroot()
                        model_el = child_root.find("Model")
                        if model_el is not None and model_el.get("File"):
                            model_path = normalize_virtual_path(model_el.get("File", ""))
                            material_hint = normalize_virtual_path(model_el.get("Material", ""))
                    except ET.ParseError:
                        pass
                    child_atts = self.parse_cdf_attachments(child_cdf, source_dir, _visited=visited)

            part_id = (att.get("AName") or bone_name).strip()
            results.append(
                {
                    "part_id": part_id,
                    "binding_path": binding_norm,
                    "source_path": model_path,
                    "material_hint": material_hint,
                    "parent_node": bone_name,
                    "attach_transform": mat,
                }
            )
            for ca in child_atts:
                cascaded = _mat4_mul(mat, ca["attach_transform"])
                results.append(
                    {
                        "part_id": f"{part_id}_{ca['part_id']}",
                        "binding_path": ca["binding_path"],
                        "source_path": ca["source_path"],
                        "material_hint": ca["material_hint"],
                        "parent_node": bone_name,
                        "attach_transform": cascaded,
                    }
                )
        return results

    def _resolve_case_path(self, base_dir: Path, virtual_path: str) -> Path | None:
        norm = normalize_virtual_path(virtual_path)
        candidate = base_dir / norm
        if candidate.exists():
            return candidate
        # Case-insensitive fallback scan along path segments if needed on unusual filesystems.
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

    def _prepare_work_materials(
        self,
        source_dir: Path,
        work_dir: Path,
        material_files: Sequence[str],
        mtl_slot_map: dict[str, list[str]] | None,
        warnings: list[str],
        palette_overrides: dict[str, str] | None = None,
        geometry_files: Sequence[tuple[str, Path]] | None = None,
        prefer_damaged: bool = False,
        restore_skin: bool = False,
    ) -> dict[str, list[str]]:
        """Write dummy.dds and rewrite active .mtl files + MtlName mirrors into work_dir."""
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "dummy.dds").write_bytes(DUMMY_DXT5_DDS)

        norm_slot_map: dict[str, list[str]] = {}
        if mtl_slot_map:
            for k, v in mtl_slot_map.items():
                if ".mtl#skin_flag" in k:
                    continue  # per-part overrides, not source material aliases
                norm_slot_map[normalize_virtual_path(k)] = list(v)

        norm_overrides: dict[str, str] = {}
        for orig_k, eff_v in (palette_overrides or {}).items():
            on = normalize_virtual_path(str(orig_k))
            en = normalize_virtual_path(str(eff_v))
            if on.endswith(".mtl") and en.endswith(".mtl") and on != en:
                norm_overrides[on] = en
        # Resolve chained overrides safely
        for on in list(norm_overrides.keys()):
            cur = norm_overrides[on]
            seen_chain = {on}
            while cur in norm_overrides and cur not in seen_chain:
                seen_chain.add(cur)
                cur = norm_overrides[cur]
            norm_overrides[on] = cur

        overridden_bases = set(norm_overrides.keys())
        active_list: list[str] = []
        active_set: set[str] = set()
        for m in material_files:
            nm = normalize_virtual_path(m)
            if not nm or nm in active_set:
                continue
            if nm in norm_overrides and self._resolve_case_path(source_dir, norm_overrides[nm]) is not None:
                continue
            active_set.add(nm)
            active_list.append(nm)

        for k in sorted(norm_slot_map.keys()):
            if k not in active_set and k not in overridden_bases:
                active_set.add(k)
                active_list.append(k)

        active_basenames = {Path(m).name.lower() for m in active_list}
        if source_dir.exists():
            for p in sorted(source_dir.rglob("*.mtl")):
                rel = p.relative_to(source_dir).as_posix().lower()
                if rel in active_set or rel in overridden_bases:
                    continue
                # Prevent overridden/stale root .mtl files from colliding with active base/skin .mtl files
                if active_list and Path(rel).name.lower() in active_basenames:
                    continue
                active_set.add(rel)
                active_list.append(rel)

        effective_slots: dict[str, list[str]] = {}
        for rel_mtl in active_list:
            src_mtl = self._resolve_case_path(source_dir, rel_mtl)
            if src_mtl is None or not src_mtl.is_file():
                continue
            try:
                def read_source_mtl(vp):
                    path = self._resolve_case_path(source_dir, vp)
                    return path.read_bytes() if path is not None and path.is_file() else None
                orig = complete_source_slots(normalize_material_xml(ET.parse(src_mtl).getroot()),
                                             rel_mtl, read_source_mtl, restore_skin=restore_skin)
            except ET.ParseError as exc:
                warnings.append(f"Failed to parse MTL {rel_mtl}: {exc}")
                continue

            sub_mats = orig.findall("./SubMaterials/Material")
            mats = sub_mats if sub_mats else [orig]

            provided_keys = norm_slot_map.get(rel_mtl)
            keys: list[str] = []
            for idx, m in enumerate(mats):
                orig_name = (m.get("Name") or f"Material_{idx}").strip()
                if provided_keys and idx < len(provided_keys):
                    slot_key = provided_keys[idx]
                elif provided_keys is not None:
                    safe_name = re.sub(r"\s+", "_", orig_name)
                    slot_key = f"{src_mtl.stem}__{idx}__{safe_name}"
                    warnings.append(
                        f"MTL {rel_mtl} slot {idx} missing from mtl_slot_map; using fallback key {slot_key}"
                    )
                else:
                    slot_key = orig_name
                keys.append(slot_key)

            _write_stub_mtl(work_dir / rel_mtl, keys)
            effective_slots[rel_mtl] = keys

        # Mirror overridden base .mtl paths using active target slot keys (never reading stale source XML)
        for orig_vp, eff_vp in sorted(norm_overrides.items()):
            eff_keys = effective_slots.get(eff_vp) or norm_slot_map.get(eff_vp) or norm_slot_map.get(orig_vp)
            if eff_keys and orig_vp not in effective_slots:
                _write_stub_mtl(work_dir / orig_vp, eff_keys)
                effective_slots[orig_vp] = list(eff_keys)

        # Mirror missing 0xCCCC0014 embedded MtlName targets alongside each geometry file so cgf-converter preserves TEXCOORD_0
        for sp, work_in in geometry_files or []:
            if not work_in.is_file():
                continue
            try:
                raw_names = _read_cry_mtl_names_from_bytes(work_in.read_bytes())
            except Exception:
                continue
            try:
                part_rel_dir = work_in.parent.relative_to(work_dir)
            except ValueError:
                continue
            for raw_mn in raw_names:
                mn_clean = raw_mn.strip().replace("\\", "/").lstrip("/")
                if not mn_clean:
                    continue
                if "/" in mn_clean:
                    target_rel = normalize_virtual_path(mn_clean)
                    if not target_rel.endswith(".mtl"):
                        target_rel += ".mtl"
                else:
                    target_rel = normalize_virtual_path((part_rel_dir / f"{mn_clean}.mtl").as_posix())
                if target_rel in effective_slots or (work_dir / target_rel).is_file():
                    continue
                matched_src = norm_overrides.get(target_rel)
                if not matched_src or matched_src not in effective_slots:
                    matched_src = _match_effective_mtl_for_geometry(
                        mn_clean,
                        sp,
                        effective_slots,
                        prefer_damaged=prefer_damaged,
                    )
                if matched_src and matched_src in effective_slots:
                    keys = list(effective_slots[matched_src])
                    _write_stub_mtl(work_dir / target_rel, keys)
                    effective_slots[target_rel] = keys

        return effective_slots

    def convert_file(
        self,
        src_path: Path,
        work_dir: Path,
        rel_path: str,
        output_format: Literal["glb", "dae"] = "glb",
    ) -> Path:
        """Convert a single .cga/.cgf/.chr file into work_dir as .glb (with fix_glb) or .dae."""
        norm_rel = normalize_virtual_path(rel_path)
        work_input = work_dir / norm_rel
        work_input.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, work_input)
        _patch_work_cry_bonenamelist_headers(work_input)

        self._run_cgf_converter_batch([work_input], work_dir, output_format=output_format)
        out_path = work_input.with_suffix(f".{output_format}")
        if not out_path.exists():
            raise RuntimeError(f"cgf-converter did not produce {out_path}")
        if output_format == "glb":
            cry_nodes = (
                self.parse_cga_nodes(work_input)
                if work_input.suffix.lower() in (".cgf", ".cga")
                else None
            )
            fix_glb_file(out_path, cry_nodes=cry_nodes)
        return out_path

    def _run_cgf_converter_batch(
        self,
        work_inputs: Sequence[Path],
        work_dir: Path,
        output_format: Literal["glb", "dae"] = "glb",
    ) -> list[str]:
        if not work_inputs:
            return []
        if not self.cgf_converter_exe.exists():
            raise FileNotFoundError(f"cgf-converter.exe not found: {self.cgf_converter_exe}")

        fmt_flag = "-glb" if output_format == "glb" else "-dae"
        warnings: list[str] = []

        # Chunk inputs to stay well under Windows command-line length limit (8191 chars).
        batches: list[list[Path]] = []
        cur_batch: list[Path] = []
        cur_len = len(str(self.cgf_converter_exe)) + len(str(work_dir)) + 64
        for inp in work_inputs:
            s_len = len(str(inp)) + 4
            if cur_batch and (cur_len + s_len > 6500 or len(cur_batch) >= 25):
                batches.append(cur_batch)
                cur_batch = []
                cur_len = len(str(self.cgf_converter_exe)) + len(str(work_dir)) + 64
            cur_batch.append(inp)
            cur_len += s_len
        if cur_batch:
            batches.append(cur_batch)

        def convert(inputs: list[Path]) -> bool:
            try:
                proc = subprocess.run(
                    [str(self.cgf_converter_exe), *map(str, inputs), fmt_flag,
                     "-objectdir", str(work_dir), "-mt", "1"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=self.timeout_sec, check=False,
                )
            except subprocess.TimeoutExpired:
                if output_format != "glb":
                    raise
                warnings.append(f"cgf-converter timed out on a batch of {len(inputs)} files")
                return False
            if proc.returncode:
                tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                warnings.append(f"cgf-converter batch exited with code {proc.returncode}: {tail}")
            return proc.returncode == 0

        def complete(source: Path) -> bool:
            # A crashed batch can leave a short file with a valid magic number.
            result = source.with_suffix(".glb")
            try:
                with result.open("rb") as stream:
                    magic, version, length = struct.unpack("<4sII", stream.read(12))
                return magic == b"glTF" and version == 2 and length >= 20 and length == result.stat().st_size
            except (OSError, struct.error):
                return False

        for batch in batches:
            convert(batch)
            if output_format != "glb":
                continue
            # Keep the valid siblings. One bounded retry in smaller groups
            # isolates native process failures without redoing the whole job.
            pending = [p for p in batch if not complete(p)]
            if pending:
                for first in range(0, len(pending), 5):
                    retry = pending[first:first + 5]
                    ok = convert(retry)
                    # A zero-exit helper with no mesh may legitimately emit
                    # nothing. Never accept a truncated file or failed retry.
                    broken = [p.name for p in retry if not complete(p) and
                              (not ok or p.with_suffix(".glb").exists())]
                    if broken:
                        raise RuntimeError("模型重试后仍未完整转换：" + ", ".join(broken))
                recovered = sum(complete(p) for p in pending)
                warnings.append(f"cgf-converter GLB retry recovered {recovered}/{len(pending)} files")
        return warnings

    def convert_assets(
        self,
        asset_plan: ResolvedAssetPlan,
        source_dir: Path,
        work_dir: Path,
        mtl_slot_map: dict[str, list[str]] | None = None,
    ) -> GeometryConvertResult:
        """Prepare dummy DDS/MTLs, batch-convert geometry via cgf-converter -glb, fix GLBs,
        parse 0x823 nodes, filter LOD1/2 (mark LOD3 hidden), exclude excluded_assets, and parse .anm."""
        source_dir = Path(source_dir)
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        warnings: list[str] = []

        excluded_paths: dict[str, str] = {}
        for item in getattr(asset_plan, "excluded_assets", []) or []:
            p = normalize_virtual_path(str(item.get("path", "")))
            if p:
                excluded_paths[p] = str(item.get("reason", "excluded"))

        # Collect requested parts, ensuring main_model_path is included if not already in parts.
        plan_parts = list(getattr(asset_plan, "parts", []) or [])
        main_norm = normalize_virtual_path(getattr(asset_plan, "main_model_path", "") or "")
        part_dicts: list[dict[str, Any]] = []
        has_main = False

        for spec in plan_parts:
            sp = normalize_virtual_path(getattr(spec, "source_path", ""))
            if not sp:
                continue
            if sp in excluded_paths:
                warnings.append(f"Excluded geometry skipped: {sp} ({excluded_paths[sp]})")
                continue
            cat = str(getattr(spec, "category", "attachment"))
            if sp == main_norm or cat == "main":
                has_main = True
            tmat = getattr(spec, "transform_matrix", None)
            part_dicts.append(
                {
                    "part_id": str(getattr(spec, "part_id", Path(sp).stem)),
                    "source_path": sp,
                    "parent_node": str(getattr(spec, "parent_node", "root") or "root"),
                    "attach_transform": list(tmat) if tmat is not None else None,
                    "category": cat,
                    "visible": bool(getattr(spec, "visible", True)),
                    "material_hint": normalize_virtual_path(getattr(spec, "material_hint", None) or ""),
                    "explicit_placement": bool(getattr(spec, "explicit_placement", False)),
                }
            )

        if main_norm and not has_main and main_norm not in excluded_paths:
            part_dicts.insert(
                0,
                {
                    "part_id": Path(main_norm).stem,
                    "source_path": main_norm,
                    "parent_node": "root",
                    "attach_transform": None,
                    "category": "main",
                    "visible": True,
                },
            )

        # Parse CDF attachments to enrich missing attach_transform (without re-adding replaced/excluded assets).
        cdf_rel = getattr(asset_plan, "cdf_path", None)
        if cdf_rel:
            cdf_file = self._resolve_case_path(source_dir, str(cdf_rel))
            if cdf_file and cdf_file.is_file():
                cdf_atts = self.parse_cdf_attachments(cdf_file, source_dir)
                cdf_lookup = {
                    (normalize_virtual_path(a["source_path"]), a["parent_node"].lower()): a
                    for a in cdf_atts
                }
                cdf_by_id = {
                    (a["part_id"].lower(), a["parent_node"].lower()): a
                    for a in cdf_atts
                }
                existing_keys = {
                    (p["source_path"], p["parent_node"].lower()) for p in part_dicts
                }
                existing_slots = {
                    (p["part_id"].lower(), p["parent_node"].lower()) for p in part_dicts
                }
                # Mark only the exact antenna instance replaced by a static
                # flag. The same CHR can still be needed at another socket.
                # Without this, a directly bound CDF antenna (Desert Rat) is
                # added again whenever that other socket supplies the file.
                if getattr(asset_plan, "mode", "") == "intact":
                    for p in part_dicts:
                        pole = re.fullmatch(r"skin_flag([12])_pole", p["part_id"].lower())
                        if (pole and p["visible"] and p["source_path"].startswith(
                                "objects/vehicles/vehicles_common/flags/flag")):
                            mount = "antenna0" + pole.group(1)
                            if p["parent_node"].lower() == mount:
                                existing_slots.add((mount, mount))
                for p in part_dicts:
                    if p["attach_transform"] is None:
                        hit = cdf_lookup.get((p["source_path"], p["parent_node"].lower())) or cdf_by_id.get(
                            (p["part_id"].lower(), p["parent_node"].lower())
                        )
                        if hit:
                            p["attach_transform"] = hit["attach_transform"]
                excluded_instances = {
                    tuple(entry) for entry in (getattr(asset_plan, "excluded_cdf_instances", None) or ())
                }
                for a in cdf_atts:
                    sp = normalize_virtual_path(a["source_path"])
                    if sp in excluded_paths:
                        continue
                    key = (sp, a["parent_node"].lower())
                    slot_key = (a["part_id"].lower(), a["parent_node"].lower())
                    if (sp, *slot_key) in excluded_instances:
                        continue
                    if key not in existing_keys and slot_key not in existing_slots and sp.endswith((".cgf", ".cga", ".chr")):
                        src_hit = self._resolve_case_path(source_dir, sp)
                        if src_hit and src_hit.is_file():
                            part_dicts.append(
                                {
                                    "part_id": a["part_id"],
                                    "source_path": sp,
                                    "parent_node": a["parent_node"],
                                    "attach_transform": a["attach_transform"],
                                    "category": "attachment",
                                    "visible": True,
                                }
                            )
                            existing_keys.add(key)
                            existing_slots.add(slot_key)

        # Copy unique geometry files to work_dir and convert in batches.
        unique_sources: dict[str, Path] = {}
        for p in part_dicts:
            sp = p["source_path"]
            if sp in unique_sources:
                continue
            src_file = self._resolve_case_path(source_dir, sp)
            if src_file is None or not src_file.is_file():
                warnings.append(f"Missing source geometry file: {sp}")
                continue
            work_in = work_dir / sp
            work_in.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, work_in)
            _patch_work_cry_bonenamelist_headers(work_in)
            # Copy paired .skin file if a .chr references external skin data in source_dir.
            if src_file.suffix.lower() == ".chr":
                skin_file = src_file.with_suffix(".skin")
                if skin_file.is_file():
                    shutil.copy2(skin_file, work_in.with_suffix(".skin"))
            unique_sources[sp] = work_in

        # Prepare work_dir stub MTLs AFTER geometry copies so we can honor palette_overrides
        # and mirror any missing 0xCCCC0014 embedded MtlName targets to preserve TEXCOORD_0.
        self._prepare_work_materials(
            source_dir=source_dir,
            work_dir=work_dir,
            material_files=getattr(asset_plan, "material_files", []) or [],
            mtl_slot_map=mtl_slot_map,
            warnings=warnings,
            palette_overrides=getattr(asset_plan, "palette_overrides", None),
            geometry_files=list(unique_sources.items()),
            prefer_damaged=(str(getattr(asset_plan, "mode", "")).lower() == "wreck"),
            restore_skin=(getattr(asset_plan, "mode", "") == "intact"),
        )

        # Group by (parent_dir, stem) so same-stem multi-extension inputs
        # (e.g. foo.cgf + foo.chr) run in separate rounds and never overwrite
        # each other's <stem>.glb output.
        stem_groups: dict[tuple[str, str], list[tuple[str, Path]]] = {}
        for sp, work_in in unique_sources.items():
            skey = (str(work_in.parent).lower(), work_in.stem.lower())
            stem_groups.setdefault(skey, []).append((sp, work_in))

        # Repair GLBs once per unique source path (preserving distinct __<ext>.glb on stem collisions).
        glb_info_cache: dict[str, tuple[Path, dict[str, Any]]] = {}
        max_rounds = max((len(g) for g in stem_groups.values()), default=0)
        for round_idx in range(max_rounds):
            round_items: list[tuple[str, Path, bool]] = []
            for g in stem_groups.values():
                if round_idx < len(g):
                    sp, work_in = g[round_idx]
                    has_collision = len(g) > 1
                    if has_collision:
                        raw_glb = work_in.with_suffix(".glb")
                        if raw_glb.exists():
                            raw_glb.unlink()
                    round_items.append((sp, work_in, has_collision))

            warnings.extend(
                self._run_cgf_converter_batch(
                    [work_in for _, work_in, _ in round_items],
                    work_dir,
                    output_format="glb",
                )
            )

            for sp, work_in, has_collision in round_items:
                raw_glb = work_in.with_suffix(".glb")
                if has_collision:
                    ext_tag = work_in.suffix.lstrip(".").lower() or f"r{round_idx}"
                    target_glb = work_in.with_name(f"{work_in.stem}__{ext_tag}.glb")
                    if target_glb.exists():
                        target_glb.unlink()
                    if raw_glb.is_file():
                        raw_glb.replace(target_glb)
                    glb_path = target_glb
                else:
                    glb_path = raw_glb

                if not glb_path.is_file():
                    warnings.append(f"Conversion failed (no GLB produced): {sp}")
                    continue
                try:
                    cry_nodes = (
                        self.parse_cga_nodes(work_in)
                        if work_in.suffix.lower() in (".cgf", ".cga")
                        else None
                    )
                    if cry_nodes and getattr(asset_plan, "vehicle_tag", "") == "Type99A_Hull01":
                        from .asset_resolver import uses_type99a_socket_space
                        for cn in cry_nodes:
                            if uses_type99a_socket_space(asset_plan.vehicle_tag, sp,
                                                        cn["name_lower"], cn["local_matrix"]):
                                cn["use_type99a_socket_space"] = True
                    mount = None
                    if "_aps" in sp and "challenger2b-140/" in sp:
                        from .challenger_mounts import rear_mount
                        mount = rear_mount(getattr(asset_plan, "vehicle_tag", ""), main_norm,
                                           sp, work_in.read_bytes())
                    lava_source = None
                    if (asset_plan.vehicle_tag == "Leclerc-Termi_Hull01"
                            and asset_plan.mode == "intact" and asset_plan.skin_tag == "Leclerc-Termi_S7TH_Skin_Bundle"
                            and Path(sp).name in {"leclerct4_hull_wraith.cgf", "leclerct4_turret_wraith.cgf",
                                                  "leclerc_era07_hull_hull_wraith.cgf", "leclerc_era14_hull_wraith.cgf",
                                                  "leclerc_era15_hull_hull_wraith.cgf"}):
                        lava_source = work_in.read_bytes()
                    info = fix_glb_file(
                        glb_path,
                        lava_source=lava_source,
                        rear_mount_fit=mount,
                        strip_lod12=True,
                        mark_lod3_hidden=True,
                        cry_nodes=cry_nodes,
                        wreck_source=sp if getattr(asset_plan, "mode", "") == "wreck" else "",
                        intact_source=sp if getattr(asset_plan, "mode", "") == "intact" else "",
                    )
                    if info.get("mesh_count", 0) > 0 and not info.get("has_uv"):
                        try:
                            if _has_cry_uv_stream_from_bytes(work_in.read_bytes()):
                                warnings.append(f"TEXCOORD_0 lost during conversion: {sp}")
                        except Exception:
                            pass
                    glb_info_cache[sp] = (glb_path, info)
                except Exception as exc:
                    warnings.append(f"GLB repair failed for {sp}: {exc}")

        if main_norm and main_norm in unique_sources and main_norm not in glb_info_cache:
            raise RuntimeError(f"主模型转换失败，无法生成完整预览或导出：{main_norm}")

        converted_parts: list[ConvertedPart] = []
        for p in part_dicts:
            sp = p["source_path"]
            if sp not in glb_info_cache:
                continue
            glb_path, info = glb_info_cache[sp]
            converted_parts.append(
                ConvertedPart(
                    part_id=p["part_id"],
                    source_path=sp,
                    glb_path=glb_path,
                    parent_node=p["parent_node"],
                    attach_transform=p["attach_transform"],
                    material_slots=info["material_names"],
                    category=p["category"],
                    has_skinning=bool(info["has_skinning"] or sp.endswith(".chr")),
                    visible=p["visible"],
                    material_override_slots=resolve_material_override_slots(
                        p.get("material_hint", ""), mtl_slot_map, p["part_id"]
                    ),
                    explicit_placement=p.get("explicit_placement", False),
                )
            )

        # Parse 0x823 nodes from main model.
        cga_nodes: list[dict[str, Any]] = []
        if main_norm:
            main_src = self._resolve_case_path(source_dir, main_norm)
            if main_src and main_src.is_file():
                try:
                    cga_nodes = self.parse_cga_nodes(main_src)
                except Exception as exc:
                    warnings.append(f"Failed to parse CGA nodes from {main_norm}: {exc}")

        # Parse .anm recoil curves (strictly separated from special .anm animations).
        recoil_clips: list[RecoilClipSpec] = []
        raw_recoil_anims = getattr(asset_plan, "recoil_animations", None)
        if raw_recoil_anims is not None:
            recoil_candidates = [normalize_virtual_path(str(a)) for a in raw_recoil_anims if a]
        else:
            recoil_candidates = [
                normalize_virtual_path(str(a))
                for a in (getattr(asset_plan, "animation_files", []) or [])
                if normalize_virtual_path(str(a)).endswith(".anm") and _is_recoil_anm_path(str(a))
            ]

        seen_recoil: set[str] = set()
        for norm_anim in recoil_candidates:
            if not norm_anim.endswith(".anm") or norm_anim in seen_recoil:
                continue
            seen_recoil.add(norm_anim)
            anim_file = self._resolve_case_path(source_dir, norm_anim)
            if anim_file is None or not anim_file.is_file():
                warnings.append(f"Missing animation file: {norm_anim}")
                continue
            try:
                for clip in self.parse_recoil_tracks(anim_file):
                    clip.source_anm = norm_anim
                    recoil_clips.append(clip)
            except Exception as exc:
                warnings.append(f"Failed to parse ANM {norm_anim}: {exc}")

        # Parse special multi-node/rotation/scale .anm animations cleanly into rest-relative tracks.
        special_clips: list[DoorAnimationClip] = []
        special_specs: list[tuple[str, str | None, str | None]] = []
        raw_special_anims = getattr(asset_plan, "special_animations", None)
        if raw_special_anims is not None:
            for item in raw_special_anims:
                if isinstance(item, dict):
                    vp = normalize_virtual_path(str(item.get("path") or ""))
                    if vp.endswith(".anm"):
                        special_specs.append((vp, item.get("name"), item.get("kind")))
                elif item:
                    vp = normalize_virtual_path(str(item))
                    if vp.endswith(".anm"):
                        special_specs.append((vp, None, None))
        else:
            for anim_rel in getattr(asset_plan, "animation_files", []) or []:
                vp = normalize_virtual_path(str(anim_rel))
                if vp.endswith(".anm") and not _is_recoil_anm_path(vp):
                    special_specs.append((vp, None, None))

        seen_special: set[str] = set()
        for norm_anm, sp_name, sp_kind in special_specs:
            if norm_anm in seen_special:
                continue
            seen_special.add(norm_anm)
            anm_file = self._resolve_case_path(source_dir, norm_anm)
            if anm_file is None or not anm_file.is_file():
                continue
            try:
                sclip = self.parse_special_anm(
                    anm_file,
                    clip_name=sp_name or anm_file.stem,
                    source_anm=norm_anm,
                    action_kind=sp_kind,
                    cga_nodes=cga_nodes,
                )
                if sclip is not None:
                    special_clips.append(sclip)
            except Exception as exc:
                warnings.append(f"Failed to parse special ANM {norm_anm}: {exc}")

        # Parse ALL .chrparams + .caf bone animations (doors, radars, APS, AIM, wings, deathray, etc.).
        chr_clips: list[DoorAnimationClip] = []
        chr_bones_cache: dict[str, dict[int, dict[str, Any]]] = {}

        def _get_chr_bones(chr_vp: str | None) -> dict[int, dict[str, Any]] | None:
            if not chr_vp:
                return None
            nvp = normalize_virtual_path(chr_vp)
            if nvp in chr_bones_cache:
                return chr_bones_cache[nvp]
            chr_file = self._resolve_case_path(source_dir, nvp)
            if chr_file is None or not chr_file.is_file():
                return None
            try:
                bones = self.parse_chr_bones(chr_file)
            except Exception:
                bones = {}
            chr_bones_cache[nvp] = bones
            return bones

        chr_parts = [p for p in converted_parts if p.source_path.endswith(".chr")]
        parsed_caf_keys: set[tuple[str, str, str]] = set()
        caf_tasks: list[tuple[str, str | None, str | None, str | None, str | None]] = []

        # 1. Explicit chr_animations + backward-compatible door_animations entries from AssetResolver
        combined_chr_entries: list[tuple[dict[str, Any], str | None]] = []
        for entry in getattr(asset_plan, "chr_animations", []) or []:
            if isinstance(entry, dict):
                combined_chr_entries.append((entry, entry.get("action_kind") or entry.get("category")))
        for entry in getattr(asset_plan, "door_animations", []) or []:
            if isinstance(entry, dict):
                combined_chr_entries.append((entry, entry.get("action_kind") or "door"))

        for entry, explicit_kind in combined_chr_entries:
            part_id = entry.get("part_id")
            chr_vp = normalize_virtual_path(str(entry.get("chr_path") or "")) or None
            chrparams_vp = normalize_virtual_path(str(entry.get("chrparams_path") or "")) or None

            name_by_caf: dict[str, str] = {}
            if chrparams_vp:
                cp_file = self._resolve_case_path(source_dir, chrparams_vp)
                if cp_file and cp_file.is_file():
                    for aname, caf_vp in self.parse_chrparams(cp_file).items():
                        name_by_caf[caf_vp] = aname

            caf_candidates: list[tuple[str | None, str]] = []
            if entry.get("caf_open"):
                caf_candidates.append(("door_open", normalize_virtual_path(str(entry["caf_open"]))))
            if entry.get("caf_close"):
                caf_candidates.append(("door_close", normalize_virtual_path(str(entry["caf_close"]))))
            for cf in entry.get("caf_files") or []:
                norm_cf = normalize_virtual_path(str(cf))
                caf_candidates.append((name_by_caf.get(norm_cf), norm_cf))
            if not caf_candidates and name_by_caf:
                for caf_vp, aname in name_by_caf.items():
                    if caf_vp.endswith(".caf"):
                        caf_candidates.append((aname, caf_vp))

            for cname, norm_cf in caf_candidates:
                if norm_cf:
                    eff_kind = _classify_action_kind(
                        chrparams_vp or chr_vp or norm_cf,
                        cname or "",
                        explicit_kind,
                        is_anm=False,
                    )
                    caf_tasks.append((norm_cf, cname or name_by_caf.get(norm_cf), chr_vp, part_id, eff_kind))

        # 2. .chrparams in animation_files or paired alongside converted .chr parts
        anim_norm_set = [normalize_virtual_path(str(a)) for a in (getattr(asset_plan, "animation_files", []) or [])]
        chrparams_list = [a for a in anim_norm_set if a.endswith(".chrparams")]
        for cp_part in chr_parts:
            paired_cp = str(Path(cp_part.source_path).with_suffix(".chrparams").as_posix())
            if paired_cp not in chrparams_list and self._resolve_case_path(source_dir, paired_cp):
                chrparams_list.append(paired_cp)

        for cp_vp in chrparams_list:
            cp_file = self._resolve_case_path(source_dir, cp_vp)
            if cp_file is None or not cp_file.is_file():
                continue
            cp_stem = Path(cp_vp).stem.lower()
            matched_part = next(
                (p for p in chr_parts if Path(p.source_path).stem.lower() == cp_stem),
                None,
            )
            chr_vp = matched_part.source_path if matched_part else None
            pid = matched_part.part_id if matched_part else None
            for aname, caf_vp in self.parse_chrparams(cp_file).items():
                if caf_vp.endswith(".caf"):
                    eff_kind = _classify_action_kind(cp_vp, aname, None, is_anm=False)
                    caf_tasks.append((caf_vp, aname, chr_vp, pid, eff_kind))

        # 3. Any standalone .caf directly listed in animation_files
        # A TH4 CAF already resolved through the CHR has its bind pose and
        # socket. Parsing it again without a part creates a second animation.
        bound_th4 = {path for path, _, chr_path, pid, _ in caf_tasks
                     if pid and str(chr_path).lower().endswith("/th4_animparts_skinned.chr")}
        door_chr = next((p for p in chr_parts if "door" in p.source_path or p.part_id.lower().startswith("animated")), None)
        for anim_vp in anim_norm_set:
            if anim_vp.endswith(".caf") and anim_vp not in bound_th4:
                caf_kind = _classify_action_kind(anim_vp, Path(anim_vp).stem, None, is_anm=False)
                matched_chr = door_chr if caf_kind == "door" else next(
                    (p for p in chr_parts if caf_kind in p.source_path.lower()), None
                )
                caf_tasks.append(
                    (
                        anim_vp,
                        Path(anim_vp).stem,
                        matched_chr.source_path if matched_chr else None,
                        matched_chr.part_id if matched_chr else None,
                        caf_kind,
                    )
                )

        for caf_vp, cname, chr_vp, pid, eff_kind in caf_tasks:
            dedup_key = (caf_vp, str(pid or ""), str(cname or ""))
            if dedup_key in parsed_caf_keys:
                continue
            caf_file = self._resolve_case_path(source_dir, caf_vp)
            if caf_file is None or not caf_file.is_file():
                continue
            parsed_caf_keys.add(dedup_key)
            try:
                bones = _get_chr_bones(chr_vp)
                dclip = self.parse_door_caf(
                    caf_file,
                    clip_name=cname or caf_file.stem,
                    source_caf=caf_vp,
                    target_part_id=pid,
                    chr_bones=bones,
                    action_kind=eff_kind,
                    source_kind="caf",
                )
                if dclip is not None:
                    chr_clips.append(dclip)
            except Exception as exc:
                warnings.append(f"Failed to parse CAF {caf_vp}: {exc}")

        door_clips = [*chr_clips, *special_clips]

        return GeometryConvertResult(
            parts=converted_parts,
            recoil_clips=recoil_clips,
            cga_nodes=cga_nodes,
            warnings=warnings,
            door_clips=door_clips,
            chr_clips=chr_clips,
            special_clips=special_clips,
        )
