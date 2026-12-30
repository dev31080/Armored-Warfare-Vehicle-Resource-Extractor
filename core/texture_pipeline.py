"""Generic CryEngine/Armored Warfare texture & material baking pipeline.

Implements:
- CryEngine split DDS mipmap reassembly (.dds.0..N and attached alpha .dds.0a..Na)
- DXGI / BC / R8_UNORM / cubemap decoding with EIF_SRGBRead (dwReserved1 & 0x800) tracking
- awr11.dll verified AT_LayeredPaint synthesis:
  - Per-channel normalization (Albedo / Surface / Normals) with GlobalAlpha & AdditiveBlending
  - Dirt special branch (GlobalAlpha=1, AlbedoAlpha=7; dynamic dirt=0 clean garage default)
  - Detail library 0-11 (including 10=MetSand01, 11=Damaged)
  - CAMO_AS_COLOR + CamoWeight + CamoTiling/Rotation/Offset
  - HAS_EMISSIVE exp2(8 * exponent) - 1 emission strength map
- Illum (opaque periscopes, ALPHAGLOW + TexMod UV scroll, decals) and Glass (Glass_Transparent thin sheet)
- §3.10.1 final texture baking: DiffuseMultiplier and layer paint baked into BaseColor;
  only BaseColor + AO (+ Metallic, Roughness, Alpha, Normal, optional Emission) exported.
"""

from __future__ import annotations

from collections import OrderedDict
from .material_xml import parse_material_xml, complete_source_slots, resolve_enigma_smoke_maps
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from .asset_resolver import ResolvedAssetPlan
    from .pak_reader import PakRepository

try:
    import cv2  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional fast path
    cv2 = None  # type: ignore[assignment]

try:
    import texture2ddecoder  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional fallback
    texture2ddecoder = None  # type: ignore[assignment]


EIF_SRGB_READ = 0x800
CRYENGINE_DIFFUSE_MULT_REF = 0.15728073
_WRECK_DAMAGED_TEX = "textures/layered_lib/damaged01.dds"
_WRECK_CHARRED_LINEAR = np.array([0.038, 0.038, 0.036], dtype=np.float32)
_DARK_MTL_SRGB_MAX_THRESHOLD = 68.0
_UNIFY_PAINT_SRGB_DIST_THRESHOLD = 18.0
_MIN_INTACT_DIFFUSE_MULT_RATIO = 0.25
_NATIVE_RULES_PATH = Path(__file__).resolve().parents[1] / "data" / "native_rules_343.json"
_VARIANT_BASE_DIR_RE = re.compile(r"/materials/[^/]+/base/")
_NATIVE_RULES_CACHE: dict[str, Any] | None = None
_ALTAY_BRONZE_LAYER_PATH = "objects/vehicles/mbt/altay/materials/altay-azuregoldcamo/patina.mtl"


def _is_altay_bronze(plan: ResolvedAssetPlan) -> bool:
    return (getattr(plan, "vehicle_tag", "") == "Altay_Hull01"
            and getattr(plan, "skin_tag", "") == "Altay_AzureGold_Skin_Bundle"
            and getattr(plan, "mode", "") == "intact")

DEFAULT_DETAIL_LIB: dict[int, dict[str, str]] = {
    0: {"name": "wot01", "diffuse_path": "textures/layered_lib/wot01.dds", "normal_path": "textures/layered_lib/wot01_nm.dds"},
    1: {"name": "wot02", "diffuse_path": "textures/layered_lib/wot02.dds", "normal_path": "textures/layered_lib/wot02_nm.dds"},
    2: {"name": "wot03", "diffuse_path": "textures/layered_lib/wot03.dds", "normal_path": "textures/layered_lib/wot03_nm.dds"},
    3: {"name": "wot04", "diffuse_path": "textures/layered_lib/wot04.dds", "normal_path": "textures/layered_lib/wot04_nm.dds"},
    4: {"name": "viking01", "diffuse_path": "textures/layered_lib/viking01.dds", "normal_path": "textures/layered_lib/viking01_nm.dds"},
    5: {"name": "leather", "diffuse_path": "textures/layered_lib/leather.dds", "normal_path": "textures/layered_lib/leather_nm.dds"},
    6: {"name": "snow", "diffuse_path": "textures/layered_lib/snow.dds", "normal_path": "textures/layered_lib/snow_nm.dds"},
    7: {"name": "dirt", "diffuse_path": "textures/layered_lib/dirt.dds", "normal_path": "textures/layered_lib/dirt_nm.dds"},
    8: {"name": "bumpedmetal", "diffuse_path": "textures/layered_lib/bumpedmetal.dds", "normal_path": "textures/layered_lib/bumpedmetal_nm.dds"},
    9: {"name": "leather2", "diffuse_path": "textures/layered_lib/leather2.dds", "normal_path": "textures/layered_lib/leather2_nm.dds"},
    10: {"name": "metsand01", "diffuse_path": "textures/layered_lib/metsand01.dds", "normal_path": "textures/layered_lib/metsand01_nm.dds"},
    11: {"name": "damaged", "diffuse_path": "textures/layered_lib/damaged.dds", "normal_path": "textures/layered_lib/damaged_nm.dds"},
}

_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_VEHICLE_ROOT_RE = re.compile(r"^(objects/vehicles/[^/]+/[^/]+)/(.*)$")


@dataclass
class ProcessedMaterialSpec:
    key: str
    source_mtl: str
    slot_index: int
    material_name: str
    shader: str
    textures: dict[str, str]
    colorspaces: dict[str, str]
    ao_strength: float
    alpha_mode: Literal["OPAQUE", "CLIP", "BLEND", "THIN_SHEET"]
    alpha_threshold: float = 0.5
    double_sided: bool = False
    tint_cloudiness: float | None = None
    uv_scroll: dict[str, Any] | None = None
    emission_strength: float = 0.0
    scalar_defaults: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TexturePipelineResult:
    materials: dict[str, ProcessedMaterialSpec]
    mtl_slot_map: dict[str, list[str]]
    output_dir: Path
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "materials": {k: v.to_dict() for k, v in self.materials.items()},
            "mtl_slot_map": dict(self.mtl_slot_map),
            "output_dir": str(self.output_dir),
            "warnings": list(self.warnings),
        }


def _a8_volume_atlas(data: bytes) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Lossless top-mip A8 DDS volume -> wrap-padded vertical slice atlas."""
    if len(data) < 128 or data[:4] != b"DDS ":
        raise ValueError("Not a DDS volume")
    height, width = struct.unpack_from("<II", data, 12)
    depth = struct.unpack_from("<I", data, 24)[0]
    bits = struct.unpack_from("<I", data, 88)[0]
    alpha_mask = struct.unpack_from("<I", data, 104)[0]
    if not (width and height and depth and bits == 8 and alpha_mask == 255 and data[84:88] == bytes(4)):
        raise ValueError("Unsupported source volume; expected uncompressed A8")
    count = width * height * depth
    if len(data) < 128 + count:
        raise ValueError("Truncated A8 volume")
    volume = np.frombuffer(data, dtype=np.uint8, count=count, offset=128).reshape(depth,height,width)
    atlas = np.concatenate([np.pad(layer,1,mode="wrap") for layer in volume],axis=0)
    return atlas.astype(np.float32) / 255.0, (width,height,depth)


def _srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    return np.where(
        arr <= 0.04045,
        arr / 12.92,
        np.power(np.maximum(arr + 0.055, 0.0) / 1.055, 2.4),
    ).astype(np.float32)


def _linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    return np.where(
        arr <= 0.0031308,
        arr * 12.92,
        1.055 * np.power(np.maximum(arr, 0.0), 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def _parse_vec3(raw: str | None, default: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    if not raw:
        return np.array(default, dtype=np.float32)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) < 3:
        vals = [float(p) for p in parts] + list(default[len(parts):])
        return np.array(vals[:3], dtype=np.float32)
    try:
        return np.array([float(parts[0]), float(parts[1]), float(parts[2])], dtype=np.float32)
    except ValueError:
        return np.array(default, dtype=np.float32)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _coating_f0(layer: ET.Element) -> float | None:
    """Select dielectric paint where 1-gloss is narrower than the source lobe."""
    pp = layer.find("PublicParams")
    if (pp is None or _safe_float(pp.get("GlobalAlbedoWeight")) <= 0.0
            or _safe_float(pp.get("CamoWeight")) <= 0.0
            or _safe_float(pp.get("ColoredSpec")) != 0.0):
        return None
    g = min(1.0, _safe_float(layer.get("Shininess")) / 255.0)
    if g <= 0.0 or (1.0 - g) ** 4 >= 2.0 / (2.0 ** (10.0 * g + 1.0) + 2.0):
        return None
    # Use the same linear Specular luminance estimate as Source Reflection.
    spec = _parse_vec3(layer.get("Specular"), (0.0, 0.0, 0.0))
    f0 = float(np.dot(spec, [0.2126, 0.7152, 0.0722])) * _safe_float(pp.get("FresnelBias"))
    return f0 if 0.0 < f0 < 0.04 else None


def _coating_gloss(gloss, ao):
    """Approximate the angular width of common.cfib PhysicalBRDF for GGX.

    Normalized Blinn uses exp2(10*Gloss+1). Match its normal-incidence
    distribution peak to GGX alpha = perceptual roughness squared. The
    reflection strength stays independent, including in occluded areas.
    """
    power = np.exp2(10.0 * np.clip(gloss, 0.0, 1.0) * ao + 1.0)
    return np.minimum(gloss, 1.0 - (2.0 / (power + 2.0)) ** 0.25)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _is_two_sided(mat_el: ET.Element) -> bool:
    # Cry MaterialFlags.TwoSided = 0x02. 0x04 means Additive and must
    # not change which sides of a mesh the preview renderer draws.
    raw = (mat_el.get("MtlFlags") or "").strip()
    if raw.lower().startswith("0x"):
        try:
            return bool(int(raw, 16) & 0x02)
        except ValueError:
            return False
    return bool(_safe_int(raw) & 0x02)


def _sanitize_name(text: str) -> str:
    cleaned = _INVALID_FILENAME_CHARS.sub("_", text.strip())
    return cleaned or "material"


def _texture_filename(key: str, channel: str, output_dir: Path) -> str:
    """Build a stable texture filename that stays within Windows path limits."""
    suffix = f"_{channel}.png"
    folder = str(Path(output_dir).resolve())
    max_name = 240 - len(folder) - 1
    if max_name < len(suffix) + 9:
        raise ValueError(f"Texture output directory is too long: {folder}")
    stem = key
    if len(stem) + len(suffix) > max_name:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
        prefix_len = max_name - len(suffix) - len(digest) - 1
        stem = f"{key[:prefix_len]}_{digest}"
    return f"{stem}{suffix}"


def _norm_virtual(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("/").lower()


def _to_dds_virtual(path: str) -> str:
    norm = _norm_virtual(path)
    if not norm:
        return ""
    base, ext = os.path.splitext(norm)
    if ext in (".tif", ".tiff", ".tga", ".png", ".bmp", ".jpg", ".jpeg"):
        return base + ".dds"
    return norm


def _resize_rgba(arr: np.ndarray, size: tuple[int, int], nearest: bool = False) -> np.ndarray:
    """Resize float32 [H, W, C] array to (width, height)."""
    w, h = int(size[0]), int(size[1])
    if arr.shape[1] == w and arr.shape[0] == h:
        return arr
    if cv2 is not None:
        interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        resized = cv2.resize(arr, (w, h), interpolation=interp)
        return np.asarray(resized, dtype=np.float32)
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    if arr.ndim == 2:
        u8 = np.uint8(np.clip(arr, 0.0, 1.0) * 255.0 + 0.5)
        im = Image.fromarray(u8, mode="L").resize((w, h), resample)
        return np.asarray(im, dtype=np.float32) / 255.0
    channels = arr.shape[2]
    if channels == 4 and not nearest:
        out = np.empty((h, w, 4), dtype=np.float32)
        for c in range(4):
            ch_im = Image.fromarray(np.ascontiguousarray(arr[:, :, c], dtype=np.float32), mode="F")
            out[:, :, c] = np.asarray(ch_im.resize((w, h), resample), dtype=np.float32)
        return out
    u8 = np.uint8(np.clip(arr, 0.0, 1.0) * 255.0 + 0.5)
    mode = "RGBA" if channels == 4 else ("RGB" if channels == 3 else "L")
    im = Image.fromarray(u8, mode=mode).resize((w, h), resample)
    return np.asarray(im, dtype=np.float32) / 255.0


def _pad_wrap_1px(tex: np.ndarray) -> np.ndarray:
    if tex.ndim == 2:
        return np.ascontiguousarray(np.pad(tex, ((1, 1), (1, 1)), mode="wrap"), dtype=np.float32)
    return np.ascontiguousarray(np.pad(tex, ((1, 1), (1, 1), (0, 0)), mode="wrap"), dtype=np.float32)


def _sample_bilinear_wrapped(
    tex: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    tex_padded: np.ndarray | None = None,
) -> np.ndarray:
    """Bilinear wrapped sampling on [H, W] or [H, W, C] float32 array for normalized coords in [0, 1)."""
    th, tw = tex.shape[0], tex.shape[1]
    if cv2 is not None:
        pad = tex_padded if tex_padded is not None else _pad_wrap_1px(tex)
        map_x = ((xx * tw - 0.5) % tw + 1.0).astype(np.float32)
        map_y = ((yy * th - 0.5) % th + 1.0).astype(np.float32)
        out = cv2.remap(pad, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.asarray(out, dtype=np.float32)
    px = xx * tw - 0.5
    py = yy * th - 0.5
    ix = np.floor(px).astype(np.int32)
    iy = np.floor(py).astype(np.int32)
    fx = px - ix
    fy = py - iy
    if tex.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
    x0 = ix % tw
    x1 = (ix + 1) % tw
    y0 = iy % th
    y1 = (iy + 1) % th
    return (
        (tex[y0, x0] * (1.0 - fx) + tex[y0, x1] * fx) * (1.0 - fy)
        + (tex[y1, x0] * (1.0 - fx) + tex[y1, x1] * fx) * fy
    ).astype(np.float32)


def _save_png(path: Path, arr: np.ndarray, compress_level: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2 and arr.dtype == np.uint16:
        Image.fromarray(arr).save(path, format="PNG", compress_level=compress_level)
        return
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        u8 = np.uint8(np.clip(a, 0.0, 1.0) * 255.0 + 0.5)
        Image.fromarray(u8, mode="L").save(path, format="PNG", compress_level=compress_level)
    elif a.shape[2] == 3:
        u8 = np.uint8(np.clip(a, 0.0, 1.0) * 255.0 + 0.5)
        Image.fromarray(u8, mode="RGB").save(path, format="PNG", compress_level=compress_level)
    elif a.shape[2] == 4:
        u8 = np.uint8(np.clip(a, 0.0, 1.0) * 255.0 + 0.5)
        Image.fromarray(u8, mode="RGBA").save(path, format="PNG", compress_level=compress_level)
    else:
        u8 = np.uint8(np.clip(a[:, :, 0], 0.0, 1.0) * 255.0 + 0.5)
        Image.fromarray(u8, mode="L").save(path, format="PNG", compress_level=compress_level)


def _save_png_batch(tasks: list[tuple[Path, np.ndarray, int]]) -> None:
    if len(tasks) <= 1:
        for p, a, cl in tasks:
            _save_png(p, a, compress_level=cl)
        return
    with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as pool:
        futs = [pool.submit(_save_png, p, a, cl) for p, a, cl in tasks]
        for fut in futs:
            fut.result()


def _scaled_size(size: tuple[int, int], max_res: int | None) -> tuple[int, int]:
    w, h = int(size[0]), int(size[1])
    if max_res is None or max_res <= 0 or max(w, h) <= max_res:
        return (max(1, w), max(1, h))
    scale = max_res / float(max(w, h))
    return (max(1, int(round(w * scale))), max(1, int(round(h * scale))))


def _parse_palettes_xml(raw_text: str) -> ET.Element:
    # <!--> ... <--> is a valid XML comment. Some files use these between
    # palettes as well as before editor metadata. Splitting on the first
    # opener silently discarded every palette in four Koschei resources.
    try:
        return ET.fromstring(raw_text.strip())
    except ET.ParseError:
        # Preserve the legacy fallback for malformed editor trailers.
        pass
    head = raw_text.split("<!-->")[0].strip()
    if "<Palettes" in head and "</Palettes>" not in head:
        head = head + "</Palettes>"
    return ET.fromstring(head)


def _compute_dx_normal_with_detail(base_normal_rgba: np.ndarray, dn_xy: np.ndarray | None = None) -> np.ndarray:
    """Reconstruct Z from DirectX XY normal, blend optional detail XY, flip Y for Blender/glTF."""
    nx = base_normal_rgba[:, :, 0] * 2.0 - 1.0
    ny = base_normal_rgba[:, :, 1] * 2.0 - 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - nx * nx - ny * ny))
    if dn_xy is not None:
        dx = dn_xy[:, :, 0]
        dy = dn_xy[:, :, 1]
        scale = np.sqrt(np.maximum(1e-6, 1.0 - np.minimum(1.0, dx * dx + dy * dy)))
        nx = nx * scale + dx
        ny = ny * scale + dy
        nz = nz * scale
        inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
        nx *= inv_len
        ny *= inv_len
        nz *= inv_len
    out = np.empty((nx.shape[0], nx.shape[1], 3), dtype=np.float32)
    out[:, :, 0] = np.clip(nx * 0.5 + 0.5, 0.0, 1.0)
    out[:, :, 1] = np.clip(-ny * 0.5 + 0.5, 0.0, 1.0)
    out[:, :, 2] = np.clip(nz * 0.5 + 0.5, 0.0, 1.0)
    return out


class TexturePipeline:
    """Generic texture & material pipeline for Armored Warfare vehicles."""

    def __init__(
        self,
        pak_repo: PakRepository,
        detail_lib_meta: dict[str, Any] | None = None,
    ) -> None:
        self._pak_repo = pak_repo
        self._detail_lib = self._build_detail_lib(detail_lib_meta)
        self._regional_dds: dict[str, bytes] = {}
        self._detail_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._dds_cache: OrderedDict[tuple[str, bool], tuple[np.ndarray, dict[str, Any]]] = OrderedDict()
        self._dds_resized_cache: OrderedDict[tuple[str, tuple[int, int] | None, bool, bool], tuple[np.ndarray, dict[str, Any]]] = OrderedDict()
        self._xml_cache: dict[tuple[str, bool], ET.Element] = {}
        self._palettes_cache: dict[str, ET.Element] = {}
        self._cache_active: bool = False

    @staticmethod
    def _build_detail_lib(detail_lib_meta: dict[str, Any] | None) -> dict[int, dict[str, str]]:
        lib = {idx: dict(info) for idx, info in DEFAULT_DETAIL_LIB.items()}
        if not detail_lib_meta:
            return lib
        items: list[tuple[int, dict[str, Any]]] = []
        if isinstance(detail_lib_meta, list):
            for i, entry in enumerate(detail_lib_meta):
                if isinstance(entry, dict):
                    items.append((_safe_int(entry.get("index", i), i), entry))
        elif isinstance(detail_lib_meta, dict):
            for k, entry in detail_lib_meta.items():
                if isinstance(entry, dict):
                    items.append((_safe_int(entry.get("index", k), -1), entry))
        for idx, entry in items:
            if idx < 0:
                continue
            merged = dict(lib.get(idx, {}))
            if entry.get("name"):
                merged["name"] = str(entry["name"])
            if entry.get("diffuse_path"):
                merged["diffuse_path"] = _to_dds_virtual(str(entry["diffuse_path"]))
            if entry.get("normal_path"):
                merged["normal_path"] = _to_dds_virtual(str(entry["normal_path"]))
            lib[idx] = merged
        return lib

    def _read_virtual_bytes(self, virtual_path: str, source_dir: Path | None = None) -> bytes | None:
        norm = _norm_virtual(virtual_path)
        if not norm:
            return None
        if source_dir is not None:
            local = source_dir / norm
            if local.is_file():
                return local.read_bytes()
        if self._pak_repo is not None and self._pak_repo.exists(norm):
            return self._pak_repo.read_bytes(norm)
        return None

    def _exists_virtual(self, virtual_path: str, source_dir: Path | None = None) -> bool:
        norm = _norm_virtual(virtual_path)
        if not norm:
            return False
        if norm in self._regional_dds:
            return True
        if source_dir is not None and (source_dir / norm).is_file():
            return True
        return self._pak_repo is not None and self._pak_repo.exists(norm)

    def merge_dds_streams(self, dds_virtual_path: str, source_dir: Path | None = None) -> bytes:
        """Merge DDS header and split mipmaps (.dds.0..N) into a complete DDS byte stream."""
        base_dds = _to_dds_virtual(dds_virtual_path)
        if not base_dds:
            raise FileNotFoundError(f"Empty DDS virtual path: {dds_virtual_path!r}")
        if base_dds in self._regional_dds:
            return self._regional_dds[base_dds]

        mip0_tail_path = base_dds + ".0"
        tail_bytes = self._read_virtual_bytes(mip0_tail_path, source_dir=source_dir)
        if tail_bytes is not None:
            if tail_bytes[:4] != b"DDS ":
                raise ValueError(f"Invalid DDS header in split stream: {mip0_tail_path}")
            head_len = 148 if len(tail_bytes) >= 148 and tail_bytes[84:88] == b"DX10" else 128
            parts: list[bytes] = []
            for idx in range(1, 16):
                part_bytes = self._read_virtual_bytes(f"{base_dds}.{idx}", source_dir=source_dir)
                if part_bytes is not None:
                    parts.append(part_bytes)
            return tail_bytes[:head_len] + b"".join(reversed(parts)) + tail_bytes[head_len:]

        whole = self._read_virtual_bytes(base_dds, source_dir=source_dir)
        if whole is not None:
            if whole[:4] != b"DDS ":
                raise ValueError(f"Invalid DDS magic in {base_dds}")
            return whole
        raise FileNotFoundError(f"DDS not found in source_dir or PAK: {base_dds}")

    def merge_dds_alpha_stream(self, dds_virtual_path: str, source_dir: Path | None = None) -> bytes | None:
        """Merge split CryEngine attached alpha DDS (.dds.0a..Na) if present."""
        base_dds = _to_dds_virtual(dds_virtual_path)
        if not base_dds or base_dds in self._regional_dds:
            return None
        tail_path = base_dds + ".0a"
        tail_bytes = self._read_virtual_bytes(tail_path, source_dir=source_dir)
        if tail_bytes is None:
            return None
        if tail_bytes[:4] != b"DDS ":
            return None
        head_len = 148 if len(tail_bytes) >= 148 and tail_bytes[84:88] == b"DX10" else 128
        parts: list[bytes] = []
        for idx in range(1, 16):
            part_bytes = self._read_virtual_bytes(f"{base_dds}.{idx}a", source_dir=source_dir)
            if part_bytes is not None:
                parts.append(part_bytes)
        return tail_bytes[:head_len] + b"".join(reversed(parts)) + tail_bytes[head_len:]

    def decode_dds_rgba(self, dds_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:
        """Decode DDS bytes (DXT/BC/DX10/R8_UNORM/uncompressed) to float32 [H, W, 4] and metadata."""
        if len(dds_bytes) < 128 or dds_bytes[:4] != b"DDS ":
            raise ValueError("Invalid DDS buffer (missing DDS magic or truncated header)")

        height, width = struct.unpack_from("<II", dds_bytes, 12)
        mipmap_count = struct.unpack_from("<I", dds_bytes, 28)[0]
        dw_reserved1 = struct.unpack_from("<I", dds_bytes, 36)[0]
        pf_flags, fourcc, bpp, rmask, gmask, bmask, amask = struct.unpack_from("<I4s5I", dds_bytes, 80)
        caps2 = struct.unpack_from("<I", dds_bytes, 112)[0]
        is_cubemap = bool(caps2 & 0x200)
        dxgi_format = struct.unpack_from("<I", dds_bytes, 128)[0] if fourcc == b"DX10" and len(dds_bytes) >= 148 else None
        is_srgb = bool(dw_reserved1 & EIF_SRGB_READ) or (dxgi_format in (29, 72, 75, 78, 91, 99))

        meta: dict[str, Any] = {
            "width": int(width),
            "height": int(height),
            "mipmap_count": int(mipmap_count),
            "dwReserved1": int(dw_reserved1),
            "is_srgb": is_srgb,
            "fourcc": fourcc.decode("ascii", errors="replace"),
            "dxgi_format": dxgi_format,
            "bpp": int(bpp),
            "is_cubemap": is_cubemap,
            "cry_tag": dds_bytes[124:128].hex(),
        }

        data_offset = 148 if dxgi_format is not None else 128

        # 1. DXGI_FORMAT_R8_UNORM (61) - LayerIndices palette ID map
        if dxgi_format == 61:
            expected = width * height
            payload = dds_bytes[data_offset : data_offset + expected]
            if len(payload) < expected:
                raise ValueError(f"Truncated DXGI R8_UNORM payload: {len(payload)} < {expected}")
            gray = np.frombuffer(payload, dtype=np.uint8).reshape(height, width).astype(np.float32) / 255.0
            rgba = np.empty((height, width, 4), dtype=np.float32)
            rgba[:, :, 0] = gray
            rgba[:, :, 1] = gray
            rgba[:, :, 2] = gray
            rgba[:, :, 3] = 1.0
            return rgba, meta

        # 2. DXGI_FORMAT_R8G8_UNORM (49)
        if dxgi_format == 49:
            expected = width * height * 2
            payload = dds_bytes[data_offset : data_offset + expected]
            rg = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 2).astype(np.float32) / 255.0
            rgba = np.zeros((height, width, 4), dtype=np.float32)
            rgba[:, :, :2] = rg
            rgba[:, :, 3] = 1.0
            return rgba, meta

        # 3. DXGI_FORMAT_B8G8R8A8_UNORM / SRGB (87, 91)
        if dxgi_format in (87, 91):
            expected = width * height * 4
            payload = dds_bytes[data_offset : data_offset + expected]
            bgra = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 4).astype(np.float32) / 255.0
            rgba = bgra[:, :, [2, 1, 0, 3]].copy()
            return rgba, meta

        # 4. Uncompressed 32-bit RGBA/BGRA (non-cubemap)
        if fourcc == b"\x00\x00\x00\x00" and bpp == 32 and not is_cubemap and len(dds_bytes) >= data_offset + width * height * 4:
            raw = np.frombuffer(dds_bytes[data_offset : data_offset + width * height * 4], dtype=np.uint32).reshape(height, width)
            chans = []
            for mask in (rmask, gmask, bmask, amask):
                if mask:
                    shift = (mask & -mask).bit_length() - 1
                    max_val = float(mask >> shift)
                    chans.append(((raw & mask) >> shift).astype(np.float32) / max(max_val, 1.0))
                else:
                    chans.append(np.ones((height, width), dtype=np.float32))
            return np.stack(chans, axis=-1).astype(np.float32), meta

        # 5. Pillow native DDS decoder (handles DXT1/3/5, ATI1/2, BC4/5/6H/7, R8G8B8A8)
        try:
            im = Image.open(io.BytesIO(dds_bytes))
            im.load()
            rgba_im = im.convert("RGBA")
            arr = np.asarray(rgba_im, dtype=np.float32) / 255.0
            return arr, meta
        except Exception as pil_err:
            # 6. Optional texture2ddecoder fallback for uncommon BC payloads
            if texture2ddecoder is not None:
                payload = dds_bytes[data_offset:]
                decoded: bytes | None = None
                if fourcc == b"DXT1" or dxgi_format in (70, 71, 72):
                    decoded = texture2ddecoder.decode_bc1(payload, width, height)
                elif fourcc == b"DXT3" or dxgi_format in (73, 74, 75):
                    decoded = texture2ddecoder.decode_bc3(payload, width, height)
                elif fourcc == b"DXT5" or dxgi_format in (76, 77, 78):
                    decoded = texture2ddecoder.decode_bc3(payload, width, height)
                elif fourcc in (b"ATI1", b"BC4U", b"BC4S") or dxgi_format in (79, 80, 81):
                    decoded = texture2ddecoder.decode_bc4(payload, width, height)
                elif fourcc in (b"ATI2", b"BC5U", b"BC5S") or dxgi_format in (82, 83, 84):
                    decoded = texture2ddecoder.decode_bc5(payload, width, height)
                elif dxgi_format in (94, 95, 96):
                    decoded = texture2ddecoder.decode_bc6(payload, width, height)
                elif dxgi_format in (97, 98, 99):
                    decoded = texture2ddecoder.decode_bc7(payload, width, height)
                if decoded is not None:
                    # texture2ddecoder returns BGRA bytes
                    bgra = np.frombuffer(decoded, dtype=np.uint8).reshape(height, width, 4).astype(np.float32) / 255.0
                    return bgra[:, :, [2, 1, 0, 3]].copy(), meta
            raise ValueError(f"Unsupported DDS format (fourcc={fourcc!r}, dxgi={dxgi_format}): {pil_err}") from pil_err

    @staticmethod
    def _decode_cubemap_to_equirect(dds_bytes: bytes, out_w: int = 1024, out_h: int = 512) -> np.ndarray | None:
        if len(dds_bytes) < 128 or dds_bytes[:4] != b"DDS ":
            return None
        height, width = struct.unpack_from("<II", dds_bytes, 12)
        fourcc, bpp, rmask, gmask, bmask, amask = struct.unpack_from("<4s5I", dds_bytes, 84)
        if fourcc != b"\x00\x00\x00\x00" or bpp != 32:
            return None
        face_bytes = width * height * 4
        if len(dds_bytes) < 128 + 6 * face_bytes:
            return None
        raw = np.frombuffer(dds_bytes[128 : 128 + 6 * face_bytes], dtype=np.uint32).reshape(6, height, width)
        faces = []
        for mask in (rmask, gmask, bmask, amask):
            if mask:
                shift = (mask & -mask).bit_length() - 1
                faces.append(((raw & mask) >> shift).astype(np.float32) / float(mask >> shift))
            else:
                faces.append(np.ones(raw.shape, dtype=np.float32))
        cube = np.stack(faces, axis=-1).astype(np.float32)

        u = (np.arange(out_w, dtype=np.float32) + 0.5) / out_w
        v = (np.arange(out_h, dtype=np.float32) + 0.5) / out_h
        lon = (u * 2.0 - 1.0) * math.pi
        lat = (0.5 - v) * math.pi
        x = np.cos(lat)[:, None] * np.cos(lon)[None, :]
        y = np.cos(lat)[:, None] * np.sin(lon)[None, :]
        z = np.broadcast_to(np.sin(lat)[:, None], x.shape)
        axes = np.stack([x, y, z], axis=-1)
        major = np.argmax(np.abs(axes), axis=-1)
        out = np.zeros((out_h, out_w, 4), dtype=np.float32)
        for f in range(6):
            axis = f // 2
            positive = (f % 2) == 0
            sel = (major == axis) & ((axes[:, :, axis] >= 0) == positive)
            if not np.any(sel):
                continue
            den = np.abs(axes[:, :, axis]) + 1e-12
            if f == 0:
                sc, tc = -z, -y
            elif f == 1:
                sc, tc = z, -y
            elif f == 2:
                sc, tc = x, z
            elif f == 3:
                sc, tc = x, -z
            elif f == 4:
                sc, tc = x, -y
            else:
                sc, tc = -x, -y
            ix = np.clip(((sc / den + 1.0) * 0.5 * width).astype(np.int32), 0, width - 1)
            iy = np.clip(((tc / den + 1.0) * 0.5 * height).astype(np.int32), 0, height - 1)
            out[sel] = cube[f, iy[sel], ix[sel]]
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def _resolve_asset_virtual_path(
        self,
        raw_path: str,
        asset_plan: ResolvedAssetPlan,
        source_dir: Path,
        as_dds: bool = True,
    ) -> str:
        norm = _to_dds_virtual(raw_path) if as_dds else _norm_virtual(raw_path)
        if not norm:
            return ""
        overrides = getattr(asset_plan, "palette_overrides", None) or {}
        if norm in overrides:
            norm = _to_dds_virtual(overrides[norm]) if as_dds else _norm_virtual(overrides[norm])
        raw_norm = _norm_virtual(raw_path)
        if raw_norm in overrides:
            norm = _to_dds_virtual(overrides[raw_norm]) if as_dds else _norm_virtual(overrides[raw_norm])

        candidates = [norm]
        # Preserve the historical wreck lookup. In intact Bronze the declared
        # path is missing; another folder's patina is not a declared override.
        if norm == _ALTAY_BRONZE_LAYER_PATH and not _is_altay_bronze(asset_plan):
            candidates.append("objects/vehicles/mbt/altay/materials/skin_altay_azuregold/patina.mtl")
        # BP11 MTL uses cannon-1 while its authored split DDS is cannon_1.
        # Restrict this spelling alias to this skin and retain existence checks.
        if re.fullmatch(r"objects/vehicles/td/lav-300/textures/skin lav-300 v-300 bp11/lav-300_cannon-[123]\.dds", norm):
            candidates.append(norm.replace("_cannon-", "_cannon_"))
        asset_root = _norm_virtual(getattr(asset_plan, "asset_root", "") or "")
        if asset_root:
            m = _VEHICLE_ROOT_RE.match(norm)
            if m and m.group(1) != asset_root:
                candidates.append(f"{asset_root}/{m.group(2)}")
        if as_dds:
            for cand in list(candidates):
                candidates.append(cand + ".0")

        for cand in candidates:
            base_cand = cand[:-2] if cand.endswith(".0") else cand
            if self._exists_virtual(cand, source_dir=source_dir):
                return base_cand
        return norm

    def _load_dds_array(
        self,
        virtual_path: str,
        source_dir: Path,
        size: tuple[int, int] | None = None,
        apply_srgb_decode: bool = False,
        nearest: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        norm_vp = _to_dds_virtual(virtual_path)
        if self._cache_active:
            rkey = (norm_vp, size, apply_srgb_decode, nearest)
            cached_r = self._dds_resized_cache.get(rkey)
            if cached_r is not None:
                self._dds_resized_cache.move_to_end(rkey)
                return cached_r

            bkey = (norm_vp, apply_srgb_decode)
            cached_b = self._dds_cache.get(bkey)
            if cached_b is not None:
                self._dds_cache.move_to_end(bkey)
                arr, meta = cached_b
                if size is not None and (arr.shape[1], arr.shape[0]) != size:
                    arr_r = _resize_rgba(arr, size, nearest=nearest)
                else:
                    arr_r = arr
                self._dds_resized_cache[rkey] = (arr_r, meta)
                while len(self._dds_resized_cache) > 18:
                    self._dds_resized_cache.popitem(last=False)
                return arr_r, meta

        dds_bytes = self.merge_dds_streams(virtual_path, source_dir=source_dir)
        arr, meta = self.decode_dds_rgba(dds_bytes)

        alpha_bytes = self.merge_dds_alpha_stream(virtual_path, source_dir=source_dir)
        if alpha_bytes is not None:
            alpha_arr, _ = self.decode_dds_rgba(alpha_bytes)
            if alpha_arr.shape[:2] != arr.shape[:2]:
                alpha_arr = _resize_rgba(alpha_arr, (arr.shape[1], arr.shape[0]), nearest=nearest)
            arr = arr.copy()
            arr[:, :, 3] = alpha_arr[:, :, 0]
            meta["has_attached_alpha"] = True

        if apply_srgb_decode and meta.get("is_srgb"):
            arr = arr.copy()
            arr[:, :, :3] = _srgb_to_linear(arr[:, :, :3])

        if self._cache_active:
            bkey = (norm_vp, apply_srgb_decode)
            self._dds_cache[bkey] = (arr, meta)
            while len(self._dds_cache) > 14:
                self._dds_cache.popitem(last=False)

        if size is not None and (arr.shape[1], arr.shape[0]) != size:
            arr_out = _resize_rgba(arr, size, nearest=nearest)
        else:
            arr_out = arr

        if self._cache_active:
            rkey = (norm_vp, size, apply_srgb_decode, nearest)
            self._dds_resized_cache[rkey] = (arr_out, meta)
            while len(self._dds_resized_cache) > 18:
                self._dds_resized_cache.popitem(last=False)
        return arr_out, meta

    @staticmethod
    def _source_detail_scale(
        mtl_path: str, mask: str, params: dict[str, str], source_size: tuple[int, int],
    ) -> tuple[float, float] | None:
        """Verified Titan AUTO_DET_TILING branch. Apply before preview resampling."""
        if ("/kornet-em/materials/skin_kornetem_hightech/" not in mtl_path
                or "%AUTO_DET_TILING" not in mask or "AutoTilingMultiplier" not in params
                or min(source_size) <= 0):
            return None
        # awr11 2cb6c7..2cb6f1: dimension * multiplier / 4096.
        # 2cbd63..2cbd90 and 2cbde1..2cbe0a choose this IN PLACE OF the
        # per-layer TilingX/YMultiplier for both surface and normal samplers.
        scale = _safe_float(params["AutoTilingMultiplier"], 0.0) / 4096.0
        return (source_size[0] * scale, source_size[1] * scale) if scale > 0.0 else None

    def _get_detail_texture(self, idx: int, normal: bool, source_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
        if idx < 0:
            return None
        cache_key = f"{idx}_{'nm' if normal else 'df'}"
        if cache_key in self._detail_cache:
            return self._detail_cache[cache_key]

        entry = self._detail_lib.get(idx)
        candidates: list[str] = []
        if entry:
            key = "normal_path" if normal else "diffuse_path"
            if entry.get(key):
                candidates.append(entry[key])
        default_entry = DEFAULT_DETAIL_LIB.get(idx)
        if default_entry:
            key = "normal_path" if normal else "diffuse_path"
            if default_entry.get(key) and default_entry[key] not in candidates:
                candidates.append(default_entry[key])

        for cand in candidates:
            try:
                arr, _ = self._load_dds_array(cand, source_dir=source_dir, apply_srgb_decode=False)
                sliced = np.ascontiguousarray(arr[:, :, :2] if normal else arr[:, :, 0], dtype=np.float32)
                padded = _pad_wrap_1px(sliced)
                pair = (sliced, padded)
                self._detail_cache[cache_key] = pair
                return pair
            except FileNotFoundError:
                continue
            except Exception:
                continue
        return None

    def _sample_detail_coords(
        self,
        idx: int,
        normal: bool,
        u_coords: np.ndarray,
        v_coords: np.ndarray,
        tiling: tuple[float, float],
        rot_deg: float,
        source_dir: Path,
    ) -> np.ndarray | None:
        pair = self._get_detail_texture(idx, normal=normal, source_dir=source_dir)
        if pair is None:
            return None
        tex, pad = pair
        th, tw = tex.shape[0], tex.shape[1]
        if abs(rot_deg) < 1e-6:
            # Separable 1D bilinear interpolation along Y then X (no 2D map_x/map_y allocation)
            px = ((u_coords * float(tiling[0])) % 1.0) * tw - 0.5
            py = ((v_coords * float(tiling[1])) % 1.0) * th - 0.5
            ix0 = np.floor(px).astype(np.int32)
            iy0 = np.floor(py).astype(np.int32)
            fx = (px - ix0).astype(np.float32)
            fy = (py - iy0).astype(np.float32)
            ix0 %= tw
            ix1 = (ix0 + 1) % tw
            iy0 %= th
            iy1 = (iy0 + 1) % th
            if tex.ndim == 2:
                row = tex[iy0] * (1.0 - fy[:, None]) + tex[iy1] * fy[:, None]
                return (row[:, ix0] * (1.0 - fx[None, :]) + row[:, ix1] * fx[None, :]).astype(np.float32)
            row = tex[iy0] * (1.0 - fy[:, None, None]) + tex[iy1] * fy[:, None, None]
            return (row[:, ix0] * (1.0 - fx[None, :, None]) + row[:, ix1] * fx[None, :, None]).astype(np.float32)

        theta = math.radians(rot_deg)
        cs = math.cos(theta)
        sn = math.sin(theta)
        x = u_coords[None, :] * float(tiling[0])
        y = v_coords[:, None] * float(tiling[1])
        xx = (cs * x - sn * y) % 1.0
        yy = (sn * x + cs * y) % 1.0
        return _sample_bilinear_wrapped(tex, xx, yy, tex_padded=pad)

    def _sample_camo_stripe(
        self,
        camo_rgb_or_rgba: np.ndarray,
        camo_pad: np.ndarray | None,
        u_coords: np.ndarray,
        v_coords: np.ndarray,
        pp: dict[str, str],
    ) -> np.ndarray:
        tu = _safe_float(pp.get("CamoTilingU"), 1.0)
        tv = _safe_float(pp.get("CamoTilingV"), 1.0)
        rot = math.radians(_safe_float(pp.get("CamoRotation"), 0.0))
        u_off = _safe_float(pp.get("CamoUOffset"), 0.0)
        v_off = _safe_float(pp.get("CamoVOffset"), 0.0)
        cs = math.cos(rot)
        sn = math.sin(rot)
        u = (u_coords + 0.5) * tu
        v = (v_coords + 0.5) * tv
        xx = (u[None, :] * cs - v[:, None] * sn + u_off) % 1.0
        yy = (v[:, None] * cs + u[None, :] * sn + v_off) % 1.0
        return _sample_bilinear_wrapped(camo_rgb_or_rgba, xx, yy, tex_padded=camo_pad)

    @staticmethod
    def _extract_texmod_scroll(mat_el: ET.Element) -> dict[str, Any] | None:
        for tex_el in mat_el.findall("./Textures/Texture"):
            mod = tex_el.find("TexMod")
            if mod is None:
                continue
            p = mod.attrib
            u_type = _safe_int(p.get("TexMod_UOscillatorType"), 0)
            v_type = _safe_int(p.get("TexMod_VOscillatorType"), 0)
            if u_type != 2 and v_type != 2:
                continue
            u_rate = _safe_float(p.get("TexMod_UOscillatorRate"), 0.0)
            v_rate = _safe_float(p.get("TexMod_VOscillatorRate"), 0.0)
            u_amp = _safe_float(p.get("TexMod_UOscillatorAmplitude"), 1.0)
            v_amp = _safe_float(p.get("TexMod_VOscillatorAmplitude"), 1.0)
            u_phase = _safe_float(p.get("TexMod_UOscillatorPhase"), 0.0)
            v_phase = _safe_float(p.get("TexMod_VOscillatorPhase"), 0.0)
            return {
                "target": "Mapping",
                "u_type": u_type,
                "v_type": v_type,
                "u_rate": u_rate,
                "v_rate": v_rate,
                "u_amplitude": u_amp,
                "v_amplitude": v_amp,
                "u_phase": u_phase,
                "v_phase": v_phase,
                "u_speed": u_rate * u_amp if u_type == 2 else 0.0,
                "v_speed": v_rate * v_amp if v_type == 2 else 0.0,
            }
        return None

    def _load_material_xml(self, virtual_path: str, source_dir: Path, *,
                           restore_skin: bool = False) -> ET.Element | None:
        norm_vp = _norm_virtual(virtual_path)
        cache_key = (norm_vp, restore_skin)
        if self._cache_active and cache_key in self._xml_cache:
            return self._xml_cache[cache_key]
        raw = self._read_virtual_bytes(norm_vp, source_dir=source_dir)
        if raw is None:
            return None
        text = raw.decode("utf-8", errors="ignore")
        try:
            el = complete_source_slots(parse_material_xml(text), norm_vp,
                lambda vp: self._read_virtual_bytes(vp, source_dir=source_dir),
                restore_skin=restore_skin)
            resolve_enigma_smoke_maps(el, norm_vp, lambda p: self._exists_virtual(p, source_dir))
            if self._cache_active:
                self._xml_cache[cache_key] = el
            return el
        except ET.ParseError:
            return None

    @staticmethod
    def _wilk_shared_wheel_chart(asset_plan: ResolvedAssetPlan, mtl: str, slot: int,
                                 palette: str, tx: dict[str, str]) -> bool:
        wheels = "objects/vehicles/td/wilkxc-8/textures/new/wheels/"
        return (
            getattr(asset_plan, "mode", "") == "intact"
            and getattr(asset_plan, "vehicle_tag", "") == "Wilk-XC-8_Hull01"
            and getattr(asset_plan, "skin_tag", "") == "Wilk-XC-8_S7TH_Skin_Bundle"
            and mtl == "objects/vehicles/td/wilkxc-8/materials/skin_wilk-xc-8_s7th/wilk_hull_skin_wilk-xc-8_s7th.mtl"
            and slot == 2 and palette == wheels + "id.xml"
            and tx.get("LayerIndices") == wheels + "id.dds"
            and tx.get("LayerWeights") == wheels + "w.dds"
            and tx.get("Diffuse") == wheels + "ao_d.dds"
            and tx.get("Bumpmap") == wheels + "normal_ddn.dds"
            and tx.get("Custom") == "objects/vehicles/td/wilkxc-8/textures/new/mummy_wheels/camo.dds"
        )

    def _xk3_wheel_layers(self, plan, mtl: str, slot: int, chart: str, lc: ET.Element,
                          tx: dict[str, str], source_dir: Path) -> dict[str, dict[str, str]]:
        """Reconstruct only the two empty XK3 wheel slots on their own atlas."""
        root = "objects/vehicles/mbt/xk3/"
        wheels = root + "textures/wheels/"
        if (slot != 2 or getattr(plan, "mode", "") != "intact"
                or getattr(plan, "vehicle_tag", "") != "XK3_Hull01"
                or chart != root + "textures/new/wheels/id.xml"
                or lc.find("Layers") is None or len(lc.find("Layers"))
                or self._exists_virtual(chart, source_dir=source_dir)):
            return {}
        variants = {
            root + "xk3_hull.mtl": "objects/vehicles/textures_universal/camo_paint/camo_textures/black_mask.dds",
            root + "materials/skin_xk3_tigerclaws/xk3_hull_skin_xk3_tigerclaws.mtl":
                root + "textures/skin_tigerclaws/xk3_wheels_basecolor.dds",
        }
        if (mtl not in variants or tx.get("Custom") != variants[mtl]
                or tx.get("LayerIndices") != wheels + "id.dds" or tx.get("LayerWeights") != wheels + "w.dds"
                or tx.get("Diffuse") != wheels + "ao.dds" or tx.get("Bumpmap") != wheels + "normal.dds"):
            return {}
        # The damaged slot confirms the atlas path only. Never use burnt paint
        # or the other parts' weights, damage maps or UV configuration here.
        palette = wheels + "id.xml"
        if not self._exists_virtual(palette, source_dir=source_dir):
            return {}
        try:
            xml = _parse_palettes_xml(self._read_virtual_bytes(palette, source_dir=source_dir).decode("utf-8"))
        except (ValueError, ET.ParseError, OSError):
            return {}
        layout = {p.get("id"): tuple(c.get("name", "").removesuffix(".tga") for c in p)
                  for p in xml.findall("Palette")}
        if layout != {"1": ("Dirt", "Rust", "Scratch", "BasePaint", "base_00FF00"),
                      "2": ("Dirt", "Rust", "Scratch", "RubberScratch", "base_00FFFF")}:
            return {}
        # Wheel ID 1 matches this hull's palette 4. ID 2 covers the road
        # wheel rims only. Use the rubber material pair named in XK3's NERA
        # MTL, without importing its unrelated chart or numeric settings.
        layers = {}
        for path, index, expected in (
            (mtl, 0, {"BasePaint": "basepaint_01", "Dirt": "dirt_03", "Rust": "rust",
                      "Scratch": "scratch_01", "base_00FF00": "paint_cast_01"}),
            (root + "xk3_nera.mtl", 2, {"RubberScratch": "rubberscratch_01", "base_00FFFF": "rubberraw_01"}),
        ):
            source = self._load_material_xml(path, source_dir)
            slots = source.findall("SubMaterials/Material") if source is not None else []
            if len(slots) <= index:
                return {}
            refs = {item.find("LayerKey").get("Val"): _norm_virtual(item.find("Material").get("Val", ""))
                    for item in slots[index].findall("LayeredConfig/Layers/Item")
                    if item.find("LayerKey") is not None and item.find("Material") is not None}
            for key, name in expected.items():
                ref = "materials/at_materials/" + name
                if refs.get(key) != ref or not self._exists_virtual(ref + ".mtl", source_dir=source_dir):
                    return {}
                layers[key] = {"Material": ref}
        return layers

    def _object640_shared_layers(self, plan, mtl: str, slot: int, chart: str,
                                 tx: dict[str, str], source_dir: Path) -> dict[str, str]:
        """Use only layer paths shared by the live turret and the same 444-face mesh.

        The older APS slot references a missing layer for two different masks.
        The UV islands use palette 2. Never copy the alternate skin's weights,
        albedo, pattern or the other (unused here) palette regions.
        """
        if (getattr(plan, "vehicle_tag", "") != "Object640-NoSkin_Hull01"
                or getattr(plan, "mode", "") != "intact" or slot != 4):
            return {}
        base = "objects/vehicles/mbt/object640/"
        suffix = "materials/skin_object640_cybertech/"
        family = {
            "__default__": ("", ""),
            "Object640-NoSkin_CyberTech_Skin_Bundle": (suffix, "_skin_object640_cybertech"),
        }.get(getattr(plan, "skin_tag", "") or "__default__")
        if family is None:
            return {}
        directory, variant = family
        turret = base + directory + "object640_turret_object640" + variant + ".mtl"
        atlas = base + "textures/new/turret/"
        maps = {"Diffuse": "ao_d", "Bumpmap": "normal_ddn", "LayerIndices": "id", "LayerWeights": "w"}
        if (mtl != base + directory + "object640_spaced_armor" + variant + ".mtl"
                or chart != atlas + "id.xml" or turret not in plan.material_files
                or any(tx.get(kind) != atlas + stem + ".dds" for kind, stem in maps.items())):
            return {}
        sibling = base + "materials/skin_object640_be/object640_spaced_armor_skin_object640_be.mtl"
        shared = {"Scratch": "materials/at_materials/scratch_01", "Seams": "materials/at_materials/paint_cast_01"}
        for path, idx in ((turret, 1), (sibling, 4)):
            root = self._load_material_xml(path, source_dir)
            slots = root.findall("SubMaterials/Material") if root is not None else []
            if len(slots) <= idx or slots[idx].get("Name") != "Turret":
                return {}
            xml = slots[idx]
            pal = xml.find("LayeredConfig/File")
            refs = {el.get("Map"): _norm_virtual(el.get("File", "")) for el in xml.findall("Textures/Texture")}
            if (pal is None or _norm_virtual(pal.get("Val", "")) != chart
                    or any(refs.get(kind) != atlas + stem + ".tif" for kind, stem in maps.items())):
                return {}
            layers = {item.find("LayerKey").get("Val"): _norm_virtual(item.find("Material").get("Val", ""))
                      for item in xml.findall("LayeredConfig/Layers/Item")
                      if item.find("LayerKey") is not None and item.find("Material") is not None}
            shared = {k: v for k, v in shared.items() if layers.get(k) == v}
        return shared

    def _sphinx_shared_palette_entry(
        self, palettes: list[ET.Element], source_dir: Path,
    ) -> tuple[ET.Element, dict[str, str]] | None:
        """Read the one missing entry from the same mesh's original ID chart.

        Do not edit the cached skin palettes: another material references the
        same file, but its UVs do not use this region.
        """
        if [p.get("id") for p in palettes] != ["1", "2", "3"]:
            return None
        base = "objects/vehicles/afv/sphinx/"
        stock = self._load_material_xml(base + "sphinx_turret_sphinx.mtl", source_dir)
        slots = stock.findall("SubMaterials/Material") if stock is not None else []
        if len(slots) <= 1 or slots[1].get("Name") != "Turret":
            return None
        chart = base + "textures/new/turret/id"
        file_el = slots[1].find("LayeredConfig/File")
        indices = slots[1].find("Textures/Texture[@Map='LayerIndices']")
        if (file_el is None or _norm_virtual(file_el.get("Val", "")) != chart + ".xml"
                or indices is None or _norm_virtual(indices.get("File", "")) != chart + ".tif"):
            return None
        raw = self._read_virtual_bytes(chart + ".xml", source_dir=source_dir)
        if not raw:
            return None
        try:
            original = _parse_palettes_xml(raw.decode("utf-8", errors="ignore")).findall("Palette")
        except ET.ParseError:
            return None
        if [p.get("id") for p in original] != ["1", "2", "3", "4"]:
            return None
        def layers(node: ET.Element) -> list[tuple[str, str]]:
            return [(el.tag, el.get("name", "")) for el in node]
        if (any(layers(a) != layers(b) for a, b in zip(palettes, original))
                or layers(original[3]) != [("Layer", "Dirt.tga"), ("BaseLayer", "Rubber")]):
            return None
        for item in slots[1].findall("LayeredConfig/Layers/Item"):
            attrs = {child.tag: child.get("Val", "") for child in item}
            if (attrs.get("LayerKey") == "Rubber"
                    and attrs.get("Material") == "materials/at_materials/rubberraw_01"
                    and self._load_material_xml(attrs["Material"] + ".mtl", source_dir) is not None):
                return original[3], attrs
        return None

    def _collect_textures_map(
        self,
        mat_el: ET.Element,
        asset_plan: ResolvedAssetPlan,
        source_dir: Path,
    ) -> dict[str, str]:
        tx: dict[str, str] = {}
        for tex_el in mat_el.findall("./Textures/Texture"):
            slot_map = tex_el.get("Map")
            raw_file = tex_el.get("File")
            if not slot_map or not raw_file:
                continue
            resolved = self._resolve_asset_virtual_path(raw_file, asset_plan, source_dir, as_dds=True)
            if resolved:
                tx[slot_map] = resolved
        return tx

    @staticmethod
    def _clone_material_spec(
        src_spec: ProcessedMaterialSpec,
        new_key: str,
        new_mtl_path: str,
        new_slot_idx: int,
        new_mat_name: str,
        textures_out_dir: Path,
    ) -> ProcessedMaterialSpec:
        new_textures: dict[str, str] = {}
        for slot, old_path_str in src_spec.textures.items():
            old_p = Path(old_path_str)
            suffix = old_p.name[len(src_spec.key):] if old_p.name.startswith(src_spec.key) else ("_" + old_p.name)
            new_p = (textures_out_dir / f"{new_key}{suffix}").resolve()
            if old_p.is_file():
                shutil.copyfile(old_p, new_p)
            new_textures[slot] = str(new_p)
        return ProcessedMaterialSpec(
            key=new_key,
            source_mtl=new_mtl_path,
            slot_index=new_slot_idx,
            material_name=new_mat_name,
            shader=src_spec.shader,
            textures=new_textures,
            colorspaces=dict(src_spec.colorspaces),
            ao_strength=src_spec.ao_strength,
            alpha_mode=src_spec.alpha_mode,
            alpha_threshold=src_spec.alpha_threshold,
            double_sided=src_spec.double_sided,
            tint_cloudiness=src_spec.tint_cloudiness,
            uv_scroll=dict(src_spec.uv_scroll) if src_spec.uv_scroll else None,
            emission_strength=src_spec.emission_strength,
            scalar_defaults=dict(src_spec.scalar_defaults),
            notes=list(src_spec.notes) + [f"Reused identical bake from {src_spec.key}"],
        )

    @staticmethod
    def _parse_color_to_linear(raw: Any) -> np.ndarray | None:
        """Normalize [0..255] sRGB, [0..1] sRGB, or {R,G,B} dict into linear float32 RGB."""
        if raw is None:
            return None
        vals: list[float] | None = None
        is_u8_int = False
        if isinstance(raw, dict):
            r = raw.get("R", raw.get("r"))
            g = raw.get("G", raw.get("g"))
            b = raw.get("B", raw.get("b"))
            if r is not None and g is not None and b is not None:
                try:
                    fr, fg, fb = float(r), float(g), float(b)
                    vals = [fr, fg, fb]
                    is_u8_int = True
                except (TypeError, ValueError):
                    return None
        elif isinstance(raw, (list, tuple)) and len(raw) >= 3:
            try:
                is_u8_int = all(isinstance(x, int) and not isinstance(x, bool) for x in raw[:3])
                vals = [float(raw[0]), float(raw[1]), float(raw[2])]
            except (TypeError, ValueError):
                return None
        elif isinstance(raw, str) and raw.strip():
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            if len(parts) >= 3:
                try:
                    vals = [float(parts[0]), float(parts[1]), float(parts[2])]
                except ValueError:
                    return None
        if vals is None:
            return None
        arr = np.asarray(vals, dtype=np.float32)
        if is_u8_int or float(arr.max()) > 1.0:
            arr = arr / np.float32(255.0)
        return _srgb_to_linear(np.clip(arr, 0.0, 1.0))

    @staticmethod
    def _is_cosmetic_protected_slot(mat_name: str) -> bool:
        """Return True for non-armor prop/glass/rubber/track slots that should keep own paint."""
        nl = mat_name.lower()
        return any(
            kw in nl
            for kw in (
                "gear",
                "seat",
                "decal",
                "glass",
                "lamp",
                "light",
                "rubber",
                "wood",
                "rope",
                "interior",
                "tread",
                "track",
                "belt",
                "ammo",
                "bullet",
                "proxy",
                "gunheat",
                "barrelheat",
                "exhaust",
                "optic",
                "periscope",
                "lens",
            )
        )

    @classmethod
    def _is_paint_unify_excluded_slot(cls, mat_name: str) -> bool:
        """Return True for slots whose material diffuse must not be unified to hull paint."""
        if cls._is_cosmetic_protected_slot(mat_name):
            return True
        nl = mat_name.lower()
        return any(
            kw in nl
            for kw in (
                "wire",
                "cable",
                "chain",
                "chrome",
                "brass",
                "copper",
                "fire",
                "rotators",
                "stripes",
                "emissive",
                "glow",
            )
        )

    @staticmethod
    def _is_wreck_mode(asset_plan: ResolvedAssetPlan) -> bool:
        return str(getattr(asset_plan, "mode", "intact") or "intact").strip().lower() == "wreck"

    @staticmethod
    def _load_native_rules() -> dict[str, Any]:
        """Load per-vehicle native base paint metadata from bundled data JSON (cached)."""
        global _NATIVE_RULES_CACHE
        if _NATIVE_RULES_CACHE is None:
            try:
                if _NATIVE_RULES_PATH.is_file():
                    raw = json.loads(_NATIVE_RULES_PATH.read_text(encoding="utf-8"))
                    _NATIVE_RULES_CACHE = raw.get("vehicles", {}) if isinstance(raw, dict) else {}
                else:
                    _NATIVE_RULES_CACHE = {}
            except Exception:
                _NATIVE_RULES_CACHE = {}
        return _NATIVE_RULES_CACHE

    @staticmethod
    def _is_universal_or_skin_mtl(mtl_path: str) -> bool:
        mtl_norm = _norm_virtual(mtl_path)
        stem_low = Path(mtl_norm).stem.lower()
        return (
            "vehicles_common/" in mtl_norm
            or "universalprops/" in mtl_norm
            or "textures_universal/" in mtl_norm
            or "/materials/skin_" in mtl_norm
            or "/ampv-30_lv/" in mtl_norm
            or "_damaged" in mtl_norm
            or stem_low.endswith("damaged")
            or "_bp" in stem_low
        )

    def _compute_vehicle_ref_paint(
        self,
        asset_plan: ResolvedAssetPlan,
        source_dir: Path,
    ) -> dict[str, Any] | None:
        """No implicit vehicle-wide tint exists in TransformAlbedoExp.

        MatDifColor belongs to each material slot. A bright Hull/Guns slot,
        a shared paint-library material, or BasePaintColor metadata without an
        enabled override is not a source-backed substitute for that slot.
        Explicit selected cosmetic overrides are applied separately. Retain
        the existing vehicle-variant/base material propagation for variants
        whose own MTLs have already been selected by the asset resolver.
        """
        if self._is_wreck_mode(asset_plan):
            return None
        for vp in getattr(asset_plan, 'material_files', []) or []:
            if not _VARIANT_BASE_DIR_RE.search(_norm_virtual(vp)):
                continue
            root = self._load_material_xml(vp, source_dir=source_dir)
            if root is None:
                continue
            for mat in root.findall('./SubMaterials/Material') or [root]:
                if not re.match(r'^(hull|body|chassis)(?:$|[_ .-])', mat.get('Name',''), re.I):
                    continue
                if mat.get('Shader','').lower() not in ('at_layeredpaint','oei_custompaint'):
                    continue
                color = self._authored_material_color(mat)
                return {'source':'variant_base', 'lin':color,
                        'srgb_255':_linear_to_srgb(color)*np.float32(255), 'has_variant_base':True}
        return None

    def _should_unify_slot_paint(
        self,
        mtl_path: str,
        mat_name: str,
        cur_dif_lin: np.ndarray,
        ref_paint_info: dict[str, Any] | None,
        ovr_info: dict[str, Any] | None,
    ) -> bool:
        """Only propagate an already selected variant's paint to shared parts."""
        if ref_paint_info is None or ref_paint_info.get('source') != 'variant_base':
            return False
        if self._is_paint_unify_excluded_slot(mat_name) or self._is_universal_or_skin_mtl(mtl_path):
            return False
        if ovr_info is not None and not ovr_info['skip_slot'] and ovr_info['base_paint_lin'] is not None:
            return False
        if _VARIANT_BASE_DIR_RE.search(_norm_virtual(mtl_path)):
            return False
        current = _linear_to_srgb(np.clip(cur_dif_lin,0,1))*np.float32(255)
        return float(np.linalg.norm(current-ref_paint_info['srgb_255'])) >= 8.0

    @staticmethod
    def _authored_material_color(mat_el: ET.Element) -> np.ndarray:
        """TransformAlbedoExp: lerp(MatDifColor.rgb, BaseColor.rgb, BaseColor.a).

        BaseColor defaults to float4(0,0,0,0) in AT_LayeredPaint. An RGB-only
        MTL attribute does not establish an alpha=1 runtime GDE override.
        """
        diffuse = _parse_vec3(mat_el.get("Diffuse"), (0.3, 0.25, 0.15))
        pp_el = mat_el.find("PublicParams")
        raw = pp_el.get("BaseColor", "") if pp_el is not None else ""
        try:
            values = [float(v.strip()) for v in raw.split(",")]
        except ValueError:
            values = []
        if len(values) == 4 and all(math.isfinite(x) for x in values):
            base = np.array(values[:3], dtype=np.float32)
            return diffuse + (base - diffuse) * np.float32(values[3])
        return diffuse

    @staticmethod
    def _surface_detail_factor(detail: np.ndarray, contribution: float, flags: str) -> np.ndarray:
        """AT_LayeredPaint GetSurfaceDetails, for both contrast permutations."""
        center = 1.0 if 'FIX_LAYERS_CONTRAST' in flags else 0.5
        return 1.0 + (detail - center) * contribution

    def _apply_wreck_detail11_to_standard(
        self,
        paint_lin: np.ndarray,
        norm_arr: np.ndarray,
        source_dir: Path,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Blend Detail 11 (damaged/burnt) into non-layered standard materials on wrecks."""
        h, w = paint_lin.shape[:2]
        u_full = (np.arange(w, dtype=np.float32) + 0.5) / w - 0.5
        v_full = (np.arange(h, dtype=np.float32) + 0.5) / h - 0.5
        dt11 = self._sample_detail_coords(11, False, u_full, v_full, (4.0, 4.0), 0.0, source_dir)
        if dt11 is not None:
            paint_lin = np.clip(paint_lin * (1.0 + (dt11[:, :, None] - 1.0) * 0.60), 0.0, 1.0)
        nt11 = self._sample_detail_coords(11, True, u_full, v_full, (4.0, 4.0), 0.0, source_dir)
        if nt11 is not None:
            n_xy = (nt11 * 2.0 - 1.0) * 0.55
            norm_out = norm_arr.copy()
            norm_out[:, :, 0] = np.clip(norm_out[:, :, 0] + n_xy[:, :, 0] * 0.5, 0.0, 1.0)
            norm_out[:, :, 1] = np.clip(norm_out[:, :, 1] + n_xy[:, :, 1] * 0.5, 0.0, 1.0)
            return paint_lin, norm_out
        return paint_lin, norm_arr

    def _extract_cosmetic_override(
        self,
        asset_plan: ResolvedAssetPlan,
        mtl_path: str,
        mat_name: str,
        source_dir: Path,
    ) -> dict[str, Any] | None:
        if self._is_wreck_mode(asset_plan):
            return None
        raw_ovr = getattr(asset_plan, "cosmetic_override", None)
        if not isinstance(raw_ovr, dict) or not raw_ovr:
            return None

        mtl_norm = _norm_virtual(mtl_path)
        is_skin_mtl = ("/materials/skin_" in mtl_norm) or ("/ampv-30_lv/" in mtl_norm)
        skip_slot = self._is_cosmetic_protected_slot(mat_name)
        if (mat_name == "Rubber_Turret" and "t72b3_turret_skin_t72b3_" in mtl_norm
                and getattr(asset_plan, "skin_tag", "") in {
                    f"T-72B3-NoSkin_{color}_Skin_Bundle" for color in ("Simple", "Blue", "Green")}):
            # This material uses the same turret chart and CamoMask2 as
            # the surrounding steel. Its name alone must not block paint.
            skip_slot = False

        base_paint_lin = self._parse_color_to_linear(
            raw_ovr.get("base_paint_rgb") if raw_ovr.get("base_paint_rgb") is not None else raw_ovr.get("paint_rgb")
        )
        pat_raw = raw_ovr.get("pattern_dds") or raw_ovr.get("camo_pattern_dds") or ""
        pattern_vp = (
            self._resolve_asset_virtual_path(str(pat_raw), asset_plan, source_dir, as_dds=True)
            if pat_raw
            else ""
        )

        camo_colors_lin: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        raw_cc = raw_ovr.get("camo_colors")
        if isinstance(raw_cc, dict):
            c1 = self._parse_color_to_linear(raw_cc.get("Color1") or raw_cc.get("color1") or raw_cc.get("1"))
            c2 = self._parse_color_to_linear(raw_cc.get("Color2") or raw_cc.get("color2") or raw_cc.get("2"))
            c3 = self._parse_color_to_linear(raw_cc.get("Color3") or raw_cc.get("color3") or raw_cc.get("3"))
            if c1 is not None and c2 is not None and c3 is not None:
                camo_colors_lin = (c1, c2, c3)
        elif isinstance(raw_cc, (list, tuple)) and len(raw_cc) >= 3:
            c1 = self._parse_color_to_linear(raw_cc[0])
            c2 = self._parse_color_to_linear(raw_cc[1])
            c3 = self._parse_color_to_linear(raw_cc[2])
            if c1 is not None and c2 is not None and c3 is not None:
                camo_colors_lin = (c1, c2, c3)

        raw_cas = raw_ovr.get("camo_as_color")
        camo_as_color: bool | None = None
        if isinstance(raw_cas, bool):
            camo_as_color = raw_cas
        elif raw_cas in (0, 1, "0", "1", "true", "false", "True", "False"):
            camo_as_color = str(raw_cas).lower() in ("1", "true")

        # These bundles specify a paint and a null camouflage mask. Their
        # retained stock MTLs use OEI_CAMO_LAYER, so interpreting that mask
        # as a full-colour hull atlas paints every exposed attachment black.
        # Preserve the explicit paint and any atlas authored by the slot.
        if (not is_skin_mtl and base_paint_lin is not None and camo_as_color
                and pattern_vp == "objects/vehicles/textures_universal/camo_paint/camo_textures/black_mask.dds"
                and raw_ovr.get("skin_tag") in {
                    "Ajax_Desert-Ajax_VD2024_Skin_Bundle",
                    "Challenger2-140_Honey-Badger_BP12_Skin_Bundle",
                }):
            pattern_vp = ""

        raw_til = raw_ovr.get("camo_tiling")
        camo_tiling: tuple[float, float] | None = None
        camo_rot_ovr = raw_ovr.get("camo_rotation")
        if isinstance(raw_til, dict):
            tu = _safe_float(raw_til.get("u", raw_til.get("U")), 1.0)
            tv = _safe_float(raw_til.get("v", raw_til.get("V")), 1.0)
            camo_tiling = (tu, tv)
        elif isinstance(raw_til, (list, tuple)) and len(raw_til) >= 2:
            camo_tiling = (_safe_float(raw_til[0], 1.0), _safe_float(raw_til[1], 1.0))
            if camo_rot_ovr is None and len(raw_til) >= 3:
                camo_rot_ovr = raw_til[2]

        return {
            "is_skin_mtl": is_skin_mtl,
            "skip_slot": skip_slot,
            "base_paint_lin": base_paint_lin,
            "pattern_vp": pattern_vp,
            "camo_colors_lin": camo_colors_lin,
            "camo_as_color": camo_as_color,
            "camo_tiling": camo_tiling,
            "camo_rotation": camo_rot_ovr,
            "camo_u_offset": raw_ovr.get("camo_u_offset"),
            "camo_v_offset": raw_ovr.get("camo_v_offset"),
        }

    @staticmethod
    def _resolve_camo_config(
        tx: dict[str, str],
        pp_main: dict[str, str],
        str_mask: str,
        ovr_info: dict[str, Any] | None,
        is_wreck: bool = False,
        is_protected_slot: bool = False,
        damaged_fallback_vp: str = "",
    ) -> tuple[str, str, tuple[np.ndarray, np.ndarray, np.ndarray] | None, dict[str, str]]:
        """Determine effective camo mode ('none'|'cas'|'3color'), texture path, 3 colors, and UV params."""
        has_cas_flag = "CAMO_AS_COLOR" in str_mask
        has_oei_flag = "OEI_CAMO_LAYER" in str_mask
        custom_vp = tx.get("Custom", "")
        is_black_mask = (not custom_vp) or ("black_mask" in custom_vp)

        c1 = _parse_vec3(pp_main.get("CamoColor1"), (0.0, 0.0, 0.0))
        c2 = _parse_vec3(pp_main.get("CamoColor2"), (0.0, 0.0, 0.0))
        c3 = _parse_vec3(pp_main.get("CamoColor3"), (0.0, 0.0, 0.0))
        camo_pp = dict(pp_main)

        if is_wreck and not is_protected_slot:
            if custom_vp and "damaged" in custom_vp.lower():
                return "cas", custom_vp, None, camo_pp
            if damaged_fallback_vp:
                return "cas", damaged_fallback_vp, None, camo_pp
            return "none", "", None, camo_pp

        # A model-specific CAMO_AS_COLOR atlas is authored in this material's
        # own UV layout. Skin attachment MTLs can live beside the CGFs (BP5),
        # not only in materials/skin_*. A vehicle's Hull pattern must never
        # replace the cannon/accessory atlas or its HAS_EMISSIVE alpha mask.
        if (has_cas_flag and not is_black_mask
                and custom_vp.startswith("objects/vehicles/")
                and "textures_universal/" not in custom_vp):
            return "cas", custom_vp, None, camo_pp

        if ovr_info is not None and not ovr_info["skip_slot"]:
            pat_vp = ovr_info["pattern_vp"] or ""
            is_universal_pat = "textures_universal/camo_paint/" in pat_vp

            def _apply_ovr_uv(pp_out: dict[str, str]) -> None:
                if ovr_info["camo_tiling"] is not None:
                    tu_ovr, tv_ovr = ovr_info["camo_tiling"]
                    # Preserve non-1.0 MTL CamoTilingU/V when cosmetic_overrides carries [1.0, 1.0] placeholder
                    if abs(tu_ovr - 1.0) > 1e-4 or abs(tv_ovr - 1.0) > 1e-4 or "CamoTilingU" not in pp_out:
                        pp_out["CamoTilingU"] = str(tu_ovr)
                        pp_out["CamoTilingV"] = str(tv_ovr)
                else:
                    pp_out.setdefault("CamoTilingU", "3")
                    pp_out.setdefault("CamoTilingV", "3")
                if ovr_info["camo_rotation"] is not None:
                    pp_out["CamoRotation"] = str(ovr_info["camo_rotation"])
                if ovr_info["camo_u_offset"] is not None:
                    pp_out["CamoUOffset"] = str(ovr_info["camo_u_offset"])
                if ovr_info["camo_v_offset"] is not None:
                    pp_out["CamoVOffset"] = str(ovr_info["camo_v_offset"])

            if not ovr_info["is_skin_mtl"] and pat_vp:
                camo_mode = "cas" if bool(ovr_info["camo_as_color"]) else "3color"
                if camo_mode == "3color" and ovr_info["camo_colors_lin"] is not None:
                    c1, c2, c3 = ovr_info["camo_colors_lin"]
                _apply_ovr_uv(camo_pp)
                return camo_mode, pat_vp, (c1, c2, c3) if camo_mode == "3color" else None, camo_pp

            if ovr_info["is_skin_mtl"] and (not is_black_mask) and has_oei_flag and not has_cas_flag:
                if ovr_info["camo_colors_lin"] is not None:
                    c1, c2, c3 = ovr_info["camo_colors_lin"]
                return "3color", custom_vp, (c1, c2, c3), camo_pp

            # Skin MTL secondary slot with placeholder black_mask.tif (e.g. M1A2C Hades TUSK [ERA]):
            # inject tileable universal camo_paint pattern + CamoColors so ERA matches hull/turret camo.
            if ovr_info["is_skin_mtl"] and is_black_mask and is_universal_pat and (has_oei_flag or has_cas_flag):
                _apply_ovr_uv(camo_pp)
                if ovr_info["camo_colors_lin"] is not None:
                    c1, c2, c3 = ovr_info["camo_colors_lin"]
                    return "3color", pat_vp, (c1, c2, c3), camo_pp
                return "cas", pat_vp, None, camo_pp

        if not is_black_mask:
            if has_cas_flag:
                return "cas", custom_vp, None, camo_pp
            if has_oei_flag:
                return "3color", custom_vp, (c1, c2, c3), camo_pp

        return "none", "", None, camo_pp

    @staticmethod
    def _apply_three_color_camo_terms(
        camo_sub: np.ndarray,
        camo_colors_3: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (keep_factor (H,W,1), additive_color (H,W,3)) for sequential lerp CamoColor1/2/3."""
        c1, c2, c3 = camo_colors_3
        r = np.clip(camo_sub[:, :, 0], 0.0, 1.0)
        g = np.clip(camo_sub[:, :, 1], 0.0, 1.0)
        b = np.clip(camo_sub[:, :, 2], 0.0, 1.0)
        one_minus_g = 1.0 - g
        one_minus_b = 1.0 - b
        keep = ((1.0 - r) * one_minus_g * one_minus_b)[:, :, None]
        w1 = (r * one_minus_g * one_minus_b)[:, :, None]
        w2 = (g * one_minus_b)[:, :, None]
        w3 = b[:, :, None]
        color_term = (
            w1 * c1[None, None, :]
            + w2 * c2[None, None, :]
            + w3 * c3[None, None, :]
        )
        return keep.astype(np.float32), color_term.astype(np.float32)

    def _compute_layered_signature(
        self,
        mat_el: ET.Element,
        pal_path: str,
        tx: dict[str, str],
        preview_max_res: int | None,
        cosmetic_sig: Any = None,
    ) -> str:
        pp_main = mat_el.find("PublicParams")
        pp_items = sorted(pp_main.attrib.items()) if pp_main is not None else []
        lc = mat_el.find("LayeredConfig")
        layer_items = []
        if lc is not None:
            for item_el in lc.findall("./Layers/Item"):
                layer_items.append(tuple((c.tag, c.get("Val", "")) for c in item_el))
        payload = {
            "shader": "AT_LayeredPaint",
            "diffuse": mat_el.get("Diffuse", ""),
            "mask": mat_el.get("StringGenMask", ""),
            "alpha_test": mat_el.get("AlphaTest", ""),
            "flags": mat_el.get("MtlFlags", ""),
            "pp": pp_items,
            "pal": pal_path,
            "tx": sorted(tx.items()),
            "layers": layer_items,
            "max_res": preview_max_res,
            "cosmetic": cosmetic_sig,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _ch2_fender_mask(data: bytes, width: int, height: int) -> np.ndarray | None:
        """Project the two front lips, excluding the other Gear UV islands."""
        from PIL import ImageDraw, ImageFilter
        from .geometry_converter import _read_cry_chunks, _chunk_data_offset
        if hashlib.sha256(data).hexdigest() != "894abc893380aa2d1b03c39cc5a120c86105b25da4dcafedc48a031be06d8af8":
            return None
        ver, chunks = _read_cry_chunks(data)
        streams = {cid: _chunk_data_offset(ver, off) + 24
                   for kind, _, off, cid, _ in chunks if kind == 0xCCCC0016}
        # LOD0: 1696 Cage triangles, followed by 4544 Gear triangles.
        uv = np.frombuffer(data, "<f4", 7124 * 2, offset=streams[69]).reshape(-1, 2)
        gear = np.frombuffer(data, "<u2", 4544 * 3, offset=streams[70] + 1696 * 6).reshape(-1, 3)
        lips = slice(3120, 3240)  # source islands at Y > 3.35 m, 60 faces per side
        pixels = uv * (width, height)
        def islands(faces):
            img = Image.new("L", (width, height))
            draw = ImageDraw.Draw(img)
            for tri in pixels[faces]:
                draw.polygon(list(map(tuple, tri)), fill=255)
            return img.filter(ImageFilter.MaxFilter(3))
        target = islands(gear[lips])
        other = islands(np.concatenate((gear[:lips.start], gear[lips.stop:])))
        return (np.asarray(target) != 0) & (np.asarray(other) == 0)

    def _process_layered_material(
        self,
        key: str,
        mtl_path: str,
        slot_idx: int,
        mat_name: str,
        mat_el: ET.Element,
        asset_plan: ResolvedAssetPlan,
        source_dir: Path,
        textures_out_dir: Path,
        preview_max_res: int | None,
        compress_level: int,
        warnings: list[str],
        bake_cache: dict[str, ProcessedMaterialSpec] | None = None,
        ref_paint_info: dict[str, Any] | None = None,
    ) -> ProcessedMaterialSpec | None:
        # M108 damaged slot 0 points to the M108AP decal + turret ID
        # atlas. Hull triangles retain the hull UVs in both states.
        m108_hull = (getattr(asset_plan, "vehicle_tag", "") == "M108_Hull01"
                     and self._is_wreck_mode(asset_plan) and slot_idx == 0
                     and _norm_virtual(mtl_path).endswith("/m108_hull_damaged.mtl"))
        if m108_hull:
            clean = self._load_material_xml("objects/vehicles/spg/m108/m108_hull.mtl", source_dir)
            if clean is not None:
                mat_el = clean.findall("./SubMaterials/Material")[0]
        lc = mat_el.find("LayeredConfig")
        if lc is None or lc.find("File") is None:
            return None

        pal_raw = lc.find("File").get("Val") or ""
        pal_path = self._resolve_asset_virtual_path(pal_raw, asset_plan, source_dir, as_dds=False)
        if "simplefillmat" in pal_path:
            return None

        tx = self._collect_textures_map(mat_el, asset_plan, source_dir)
        # The roof is in Hull, not Hull_applique2. Keep the latter's
        # declared black mask. Hull's BC1 weight stream has EIF_SRGBRead;
        # decode its RGB before filtering, leaving the alpha channel alone.
        roof = "objects/vehicles/afv/ampv-30_lv/textures/hull/hull_"
        reaper_roof = (
            getattr(asset_plan, "vehicle_tag", "") == "AMPV-30-Reaper-LV_Hull01"
            and not self._is_wreck_mode(asset_plan) and slot_idx == 0
            and _norm_virtual(mtl_path) == "objects/vehicles/afv/ampv-30_lv/ampv-30_lv_hull.mtl"
            and pal_path == roof + "id.xml" and tx.get("LayerIndices") == roof + "id.dds"
            and tx.get("LayerWeights") == roof + "w.dds" and tx.get("Diffuse") == roof + "ao_d.dds"
            and tx.get("Custom") == roof + "color.dds"
            and "%CAMO_AS_COLOR" in mat_el.get("StringGenMask", ""))
        # These lamps have complete palettes and an emissive Custom atlas,
        # but no packed AO image. Use the Custom chart for the resolution.
        mmev_lens = (
            getattr(asset_plan, "vehicle_tag", "") == "MMEV_Hull01"
            and not self._is_wreck_mode(asset_plan) and slot_idx == 2
            and "Diffuse" not in tx
            and pal_path == "objects/vehicles/textures_universal/glass/vehicle_glass_cyber/id.xml"
            and tx.get("LayerWeights") == pal_path.removesuffix("id.xml") + "w.dds"
            and tx.get("LayerIndices") == pal_path.removesuffix(".xml") + ".dds"
            and (Path(mtl_path).name, tx.get("Custom")) in {
                ("m1128_turret_mmev_skin_mmev_s05-atlanticfrontier.mtl",
                 "objects/vehicles/td/m1128/textures/new/hull_mmev/glass_lights_atlas_d.dds"),
                ("m1128_turret_mmev_skin_mmev_th04-reward.mtl",
                 "objects/vehicles/td/m1128/textures/new/hull_mmev/glass_lights_atlas_th4.dds"),
            }
            and "%HAS_EMISSIVE" in mat_el.get("StringGenMask", "")
            and "%CAMO_AS_COLOR" in mat_el.get("StringGenMask", "")
        )
        zubr_flasher = "objects/vehicles/td/zubr/textures/new/flasher/"
        zubr_lens = (
            getattr(asset_plan, "vehicle_tag", "") == "ZUBR-PSP_Hull01"
            and getattr(asset_plan, "skin_tag", "") == "ZUBR-PSP_NGoR_Skin_Bundle"
            and not self._is_wreck_mode(asset_plan) and slot_idx == 1
            and Path(mtl_path).name == "zubr_spaced_armor_skin_zubr-psp_ngor.mtl"
            and "Diffuse" not in tx and pal_path == zubr_flasher + "id.xml"
            and tx.get("Custom") == zubr_flasher + "flasher_1.dds"
            and tx.get("LayerIndices") == zubr_flasher + "id.dds"
            and tx.get("LayerWeights") == zubr_flasher + "w.dds"
            and "%HAS_EMISSIVE" in mat_el.get("StringGenMask", "")
            and "%CAMO_AS_COLOR" in mat_el.get("StringGenMask", "")
        )
        # Both XM1A3 skins share the lamp palette but have different light
        # atlases. Without DIFFUSE_EXISTS the shader uses unit coverage;
        # Custom alpha drives emission, not surface transparency.
        xm_lamp_root = "objects/vehicles/mbt/m1a2/textures/new/hull/"
        xm_lens = (
            getattr(asset_plan, "vehicle_tag", "") == "XM1A3_Hull01"
            and not self._is_wreck_mode(asset_plan) and slot_idx == 6
            and mat_name == "Glass_Transparent" and "Diffuse" not in tx
            and pal_path == xm_lamp_root + "id_glass_light_s05.xml"
            and tx.get("LayerIndices") == xm_lamp_root + "id_glass_light_s05.dds"
            and tx.get("LayerWeights") == xm_lamp_root + "w_glass_light_s05.dds"
            and (getattr(asset_plan, "skin_tag", ""), Path(mtl_path).name, tx.get("Custom")) in {
                ("XM1A3_S05-AtlanticFrontier_Skin_Bundle", "m1a2_hull_skin_xm1a3_s05-atlanticfrontier.mtl",
                 xm_lamp_root + "light_hull_s05.dds"),
                ("XM1A3_TH04-Reward_Skin_Bundle", "m1a2_hull_skin_xm1a3_th04-reward.mtl",
                 xm_lamp_root + "light_hull_th4.dds"),
            }
            and "%HAS_EMISSIVE" in mat_el.get("StringGenMask", "")
            and "%CAMO_AS_COLOR" in mat_el.get("StringGenMask", "")
            and "%DIFFUSE_EXISTS" not in mat_el.get("StringGenMask", "")
        )
        unpacked_lens = mmev_lens or zubr_lens or xm_lens
        if "LayerIndices" not in tx or ("Diffuse" not in tx and not unpacked_lens):
            return None

        # Explicit per-atlas normal substitutions only. Check the split
        # mip stream as well. Never replace an available skin normal.
        bump = tx.get("Bumpmap")
        normal_alias = {
            ("T249_Hull01", 8, "objects/vehicles/afv/t249/textures/new/gunslinger/gsmokers/guns_normal.dds",
             "objects/vehicles/td/fv438/textures/new/hull/id.dds"):
                "objects/vehicles/afv/t249/textures/new/gunslinger/gsmokers/normal_ddn.dds",
            ("PL-01_Hull01", 2, "objects/vehicles/lt/pl-01/textures/skins/cn2024/wheels/wheels_normal_ddn.dds",
             "objects/vehicles/lt/pl-01/textures/new/wheels/id.dds"):
                "objects/vehicles/lt/pl-01/textures/new/wheels/normal_ddn.dds",
            ("T-90M-Proryv_Hull01", 1, "objects/vehicles/mbt/t-90m/textures/era_hull_applique/n.dds",
             "objects/vehicles/mbt/t-90m/textures/era_hull_applique/id.dds"):
                "objects/vehicles/mbt/t-90m/textures/era_hull_applique/n_ddn.dds",
        }.get((getattr(asset_plan, "vehicle_tag", ""), slot_idx, bump, tx["LayerIndices"]))
        if (normal_alias and bump
                and not any(self._exists_virtual(bump + s, source_dir=source_dir) for s in ("", ".0"))
                and any(self._exists_virtual(normal_alias + s, source_dir=source_dir) for s in ("", ".0"))):
            tx["Bumpmap"] = normal_alias

        is_wreck = self._is_wreck_mode(asset_plan)
        is_protected_slot = self._is_cosmetic_protected_slot(mat_name)
        mtl_norm = _norm_virtual(mtl_path)
        from .vehicle_fitments import skin_charts
        vehicle = getattr(asset_plan, "vehicle_tag", "")
        skin = getattr(asset_plan, "skin_tag", "") or ""
        chart_override = skin_charts(vehicle, skin).get(slot_idx) if not is_wreck else None
        if chart_override and (
                ("kto-rosomak_spaced_armor_skin_" in mtl_norm and mat_name in {"ERA", "Applique"})
                or ("vn-17_spaced_skin_" in mtl_norm and mat_name == "Render 1")):
            tx["Custom"] = chart_override
        iron_cross = (chart_override and vehicle == "Kampfpanzer70_Hull01"
                      and Path(mtl_norm).name == "mbt-70-german_turret_mbt-70-german.mtl")
        is_damaged_mtl = ("_damaged" in mtl_norm) or Path(mtl_norm).stem.lower().endswith("damaged")
        if m108_hull:
            tx["Custom"] = _WRECK_DAMAGED_TEX
        if is_wreck and is_damaged_mtl and tx.get("Custom") == _WRECK_DAMAGED_TEX:
            # Only the missing geometry channels. Keep the damaged material's
            # palette, layer weights, Custom mask and shader parameters.
            chart = {
                ("Bulsae-6_Hull01", "bulsae-6_hull_damaged.mtl", 3): "td/bulsae-6/textures/cloth_hangar",
                ("T-80BVM_Hull01", "t-80bvm_hull_damaged.mtl", 2): "mbt/t-80bvm/textures/wheels",
                ("T-80BVM_Hull01", "t-80bvm_hull_damaged.mtl", 5): "mbt/t-80bvm/textures/hull",
            }.get((getattr(asset_plan, "vehicle_tag", ""), Path(mtl_norm).name, slot_idx))
            if chart:
                prefix = f"objects/vehicles/{chart}/"
                if (tx["LayerIndices"] == prefix + "id.dds" and tx.get("LayerWeights") == prefix + "w.dds"
                        and pal_path == prefix + "id.xml"):
                    for channel, missing, replacement in (
                        ("Diffuse", "ao_damaged.dds" if slot_idx == 3 else "ao_d.dds", "ao.dds"),
                        ("Bumpmap", "normal_ddn.dds", "normal.dds"),
                    ):
                        if (tx.get(channel) == prefix + missing
                                and not any(self._exists_virtual(prefix + missing + s, source_dir=source_dir)
                                            for s in ("", ".0"))
                                and any(self._exists_virtual(prefix + replacement + s, source_dir=source_dir)
                                        for s in ("", ".0"))):
                            tx[channel] = prefix + replacement
        rooikat_optic = (is_wreck and mtl_norm.endswith("/rooikat76_turret_damaged.mtl") and slot_idx == 8)
        if rooikat_optic:
            # The worn paint is stored as split DDS streams. Copy the
            # neighbour's actual Custom, not just its UV parameters.
            table = self._load_material_xml(mtl_norm, source_dir=source_dir)
            turret = table.findall("./SubMaterials/Material")[1]
            damaged = turret.find("./Textures/Texture[@Map='Custom']")
            if damaged is not None and _to_dds_virtual(damaged.get("File", "")) == _WRECK_DAMAGED_TEX:
                tx["Custom"] = _WRECK_DAMAGED_TEX
        damaged_fallback_vp = (
            _WRECK_DAMAGED_TEX
            if (is_wreck and (not is_protected_slot) and self._exists_virtual(_WRECK_DAMAGED_TEX, source_dir=source_dir))
            else ""
        )

        ovr_info = self._extract_cosmetic_override(asset_plan, mtl_path, mat_name, source_dir)
        if (vehicle == "Leopard2A4Revo_Hull01" and "GUD18" in skin
                and mtl_norm.endswith("/leopard2/leopard2_cannon_l44.mtl")):
            ovr_info = None
        raw_base_paint = self._authored_material_color(mat_el)
        effective_base_paint = raw_base_paint
        paint_unified = False
        paint_origin = None
        if is_wreck and not is_protected_slot:
            effective_base_paint = np.clip(np.minimum(raw_base_paint, _WRECK_CHARRED_LINEAR), 0.025, None).astype(np.float32)
        elif ovr_info is not None and not ovr_info["skip_slot"] and ovr_info["base_paint_lin"] is not None:
            effective_base_paint = ovr_info["base_paint_lin"]
        elif self._should_unify_slot_paint(mtl_path, mat_name, raw_base_paint, ref_paint_info, ovr_info):
            assert ref_paint_info is not None
            effective_base_paint = ref_paint_info["lin"]
            paint_unified = True

        # The host supplies paint, the actual gun/launcher supplies UVs.
        host_paint = None
        if (vehicle == "VickersMk7_Hull01" and not is_wreck and skin == "__default__"
                and slot_idx == 4 and mtl_norm.endswith("/leopard2a5_cannon_l44.mtl")):
            host_paint = "objects/vehicles/mbt/vickersmk7/vickersmk7_cannon.mtl"
        if (vehicle == "ST1_Hull01" and slot_idx in {0, 2}
                and Path(mtl_norm).name in {"zbl-09_hull.mtl", "zbl-09_hull_damaged.mtl"}):
            host_paint = "objects/vehicles/td/zbl-09/st1_hull.mtl"
        if host_paint:
            host = self._load_material_xml(host_paint, source_dir)
            if host is not None:
                effective_base_paint = self._authored_material_color(host.findall("./SubMaterials/Material")[slot_idx])
                if is_wreck:
                    # Respect the same charred ceiling without flattening the hull hue.
                    effective_base_paint *= min(1., float(np.min(_WRECK_CHARRED_LINEAR /
                                                                  np.maximum(effective_base_paint, 1e-6))))
                paint_origin = f"{Path(host_paint).name} slot {slot_idx}"
                paint_unified = True
        if (vehicle == "ZUBR-PSP_Hull01" and not is_wreck and skin == "__default__"
                and mat_name in {"Hull", "Turret", "Cannon"}
                and Path(mtl_norm).name in {"wwowilk_cannon_105mm.mtl", "wwowilk_turret_ct-cv.mtl",
                                            "m1134_turret.mtl", "zubr_cannon.mtl"}):
            host = self._load_material_xml("objects/vehicles/td/zubr/zubr_hull.mtl", source_dir=source_dir)
            if host is not None:
                effective_base_paint = self._authored_material_color(host.findall("./SubMaterials/Material")[0])
                paint_origin = "zubr_hull.mtl slot 0"
                paint_unified = True
        # These independent skirt/cage UV sets have no Bee or Sentinel
        # overlay. Use the modal authored paint from the adjacent chart.
        # Never project a hull design onto a different UV set.
        sibling = None
        if not is_wreck and tx.get("Custom", "").endswith("/black_mask.dds"):
            if (vehicle == "M1128Stryker_Hull01" and (slot_idx, mat_name) == (13, "Cage")
                    and ("BadBee" in skin or "S05-AtlanticFrontier" in skin)):
                sibling = "objects/vehicles/td/m1128/textures/new/era/era_" + ("bee" if "BadBee" in skin else "s05") + ".dds"
            if (vehicle == "M2Bradley_Hull01" and "S05-AtlanticFrontier" in skin
                    and (slot_idx, mat_name) in {(5, "SideSkirts"), (16, "Applique")}):
                sibling = "objects/vehicles/afv/m2bradley/textures/new/hull/hull_05.dds"
        if sibling:
            source, _ = self._load_dds_array(sibling, source_dir=source_dir, size=(256, 256), nearest=True)
            pixels = np.rint(source[:,:,:3].reshape(-1,3) * 255).astype(np.uint8)
            colors, counts = np.unique(pixels[pixels.any(axis=1)], axis=0, return_counts=True)
            if len(colors):
                effective_base_paint = _srgb_to_linear(colors[counts.argmax()].astype(np.float32)/255)
                paint_origin = sibling
                paint_unified = True

        # The APS geometry uses the 140 family's UV charts, but both stock
        # fittings belong to the Challenger 2 turret. Read just the paint
        # from the host's APS slot; its legacy textures do not fit these UVs.
        host_aps_paint = False
        if (not is_wreck and (slot_idx, mat_name) in {(4, "APS"), (10, "Render 3")}
                and mtl_norm == "objects/vehicles/mbt/challenger2b-140/materials/challenger2/base/challenger2b-140_spaced_armor.mtl"
                and getattr(asset_plan, "vehicle_tag", "") in {"Challenger2_Hull01", "Challenger2-BTN_Hull01"}
                and getattr(asset_plan, "skin_tag", "") == "__default__" and ovr_info is None):
            host = "objects/vehicles/mbt/challenger2/challenger2_spaced_armor.mtl"
            if host in asset_plan.material_files:
                host_xml = self._load_material_xml(host, source_dir=source_dir)
                slots = host_xml.findall("./SubMaterials/Material") if host_xml is not None else []
                if len(slots) > 4 and slots[4].get("Name") == "APS" and slots[4].get("Diffuse"):
                    effective_base_paint = self._authored_material_color(slots[4])
                    host_aps_paint = True

        cosmetic_sig: dict[str, Any] | None = None
        if host_aps_paint:
            cosmetic_sig = {"host_aps_paint": effective_base_paint.tolist()}
        if ovr_info is not None and not ovr_info["skip_slot"]:
            cosmetic_sig = {
                "is_skin_mtl": ovr_info["is_skin_mtl"],
                "base_paint": ovr_info["base_paint_lin"].tolist() if ovr_info["base_paint_lin"] is not None else None,
                "pattern_vp": ovr_info["pattern_vp"],
                "camo_colors": [c.tolist() for c in ovr_info["camo_colors_lin"]] if ovr_info["camo_colors_lin"] is not None else None,
                "camo_as_color": ovr_info["camo_as_color"],
                "camo_tiling": list(ovr_info["camo_tiling"]) if ovr_info["camo_tiling"] is not None else None,
            }
        if is_wreck or paint_unified:
            cosmetic_sig = dict(cosmetic_sig) if cosmetic_sig is not None else {}
            if is_wreck:
                cosmetic_sig["wreck"] = {
                    "protected": is_protected_slot,
                    "damaged_mtl": is_damaged_mtl,
                    "damaged_fallback": damaged_fallback_vp,
                    "base_paint": effective_base_paint.tolist(),
                }
            if paint_unified:
                cosmetic_sig["unified_paint"] = effective_base_paint.tolist()

        btn_skin = (not is_wreck and getattr(asset_plan, "vehicle_tag", "") == "Challenger2-BTN_Hull01"
                    and getattr(asset_plan, "skin_tag", "") == "Challenger2-BTN_Skin_Camo"
                    and tx.get("Custom", "").endswith("/black_mask.dds"))
        btn_aps = (btn_skin and (slot_idx, mat_name) in {(4, "APS"), (10, "Render 3")}
                   and mtl_norm == "objects/vehicles/mbt/challenger2b-140/materials/skin_challenger2-btn_btn-camo/challenger2b-140_spaced_armor_skin_challenger2-btn_btn-camo.mtl")
        fender_source = None
        if (btn_skin and ovr_info and (slot_idx, mat_name) == (1, "Gear")
                and mtl_norm == "objects/vehicles/mbt/challenger2/materials/skin_challenger2-btn_btn-camo/challenger2_spaced_armor_skin_challenger2-btn_btn-camo.mtl"
                and pal_path == "objects/vehicles/mbt/challenger2/textures/new/detachparts/id.xml"):
            table = self._load_material_xml(mtl_norm, source_dir=source_dir)
            slots = table.findall("./SubMaterials/Material") if table is not None else []
            if (len(slots) > 3 and slots[3].get("Name") == "ERA"
                    and ovr_info["pattern_vp"].endswith("/camo_btn.dds")):
                fender_source = self._read_virtual_bytes(
                    "objects/vehicles/mbt/challenger2/challenger2_detachparts_hull.cgf", source_dir)
                fender_paint = self._authored_material_color(slots[3])
                cosmetic_sig = dict(cosmetic_sig or {}, ch2_fenders=hashlib.sha256(fender_source or b"").hexdigest(),
                                    paint=fender_paint.tolist(), pattern=ovr_info["pattern_vp"])
        if btn_aps:
            cosmetic_sig = dict(cosmetic_sig or {}, ch2_mask=True)
        # Targeted source-reflection rollout: other accepted vehicles retain
        # their existing PBR conversion until separately validated.
        obsidian_surface = (
            vehicle == "ZTZ-20_Hull01" and skin == "ZTZ-20_ObsidianBlade_Skin_Bundle"
            and asset_plan.mode == "intact"
            and pal_path.startswith("objects/vehicles/mbt/ztz-20/textures/skin_obsidianblade/")
        )
        source_reflection = obsidian_surface or ((not is_wreck) and any(
            token in mtl_path.lower() for token in ("archangel", "xm1a3_s7th")))
        if source_reflection:
            cosmetic_sig = dict(cosmetic_sig or {}, source_reflection=True)
        sphinx_chart = (
            not is_wreck and slot_idx == 1 and mat_name == "Turret"
            and getattr(asset_plan, "vehicle_tag", "") == "Sphinx_Hull01"
            and getattr(asset_plan, "skin_tag", "") == "Sphinx_HLW_Skin_Bundle"
            and mtl_norm == "objects/vehicles/afv/sphinx/materials/skin_sphinx_hlw/sphinx_turret_sphinx_skin_sphinx_hlw.mtl"
            and pal_path == "objects/vehicles/afv/sphinx/textures/new/halloween_skin/turret/id.xml"
            and tx["LayerIndices"] == "objects/vehicles/afv/sphinx/textures/new/turret/id.dds"
        )
        if sphinx_chart:
            cosmetic_sig = dict(cosmetic_sig or {}, sphinx_shared_chart=True)
        wilk_chart = self._wilk_shared_wheel_chart(asset_plan, mtl_norm, slot_idx, pal_path, tx)
        if wilk_chart:
            cosmetic_sig = dict(cosmetic_sig or {}, wilk_shared_chart=True)
        xk3_layers = self._xk3_wheel_layers(asset_plan, mtl_norm, slot_idx, pal_path, lc, tx, source_dir)
        if xk3_layers:
            pal_path = tx["LayerIndices"].removesuffix(".dds") + ".xml"
            cosmetic_sig = dict(cosmetic_sig or {}, xk3_wheel_layers=xk3_layers)
        object640_layers = self._object640_shared_layers(asset_plan, mtl_norm, slot_idx, pal_path, tx, source_dir)
        if object640_layers:
            cosmetic_sig = dict(cosmetic_sig or {}, object640_layers=object640_layers)
        legacy_peers = {}
        if not is_wreck and getattr(asset_plan, "vehicle_tag", "") in {
            "T-80B_Hull01", "BMD-2_Hull01", "Merkava-I_Hull01", "T-64A_Hull01", "T-72Ural_Hull01",
            "Merkava-IIB_Hull01", "Merkava-IIC_Hull01", "Olifant-Mk2_Hull01", "VickersMk7_Hull01", "Leopard2AV_Hull01",
            "RDF-LT_Hull01", "LAV-150-90_Hull01", "Type80-II_Hull01", "M113-ACAV_Hull01",
        } or (is_wreck and getattr(asset_plan, "vehicle_tag", "") == "Centurion-MK11_Hull01"):
            from .wreck_charts import intact_layer_peers
            legacy_peers = intact_layer_peers(asset_plan.vehicle_tag, mtl_norm, slot_idx, pal_path)
            if legacy_peers:
                cosmetic_sig = dict(cosmetic_sig or {}, intact_layer_peers=legacy_peers)
        if iron_cross:
            cosmetic_sig = dict(cosmetic_sig or {}, decal=chart_override)
        sig = (
            self._compute_layered_signature(mat_el, pal_path, tx, preview_max_res, cosmetic_sig=cosmetic_sig)
            if bake_cache is not None
            else ""
        )
        if bake_cache is not None and sig in bake_cache:
            return self._clone_material_spec(bake_cache[sig], key, mtl_path, slot_idx, mat_name, textures_out_dir)

        palettes_root = self._palettes_cache.get(pal_path) if self._cache_active else None
        if palettes_root is None:
            pal_bytes = self._read_virtual_bytes(pal_path, source_dir=source_dir)
            if pal_bytes is None:
                warnings.append(f"[{key}] 缺少调色板文件 {pal_path}，回退标准材质流程")
                return None
            try:
                palettes_root = _parse_palettes_xml(pal_bytes.decode("utf-8", errors="ignore"))
                if self._cache_active:
                    self._palettes_cache[pal_path] = palettes_root
            except ET.ParseError as exc:
                warnings.append(f"[{key}] 调色板 XML 解析失败 {pal_path}: {exc}")
                return None

        packed_preloaded: np.ndarray | None = None
        # The BP9 ornament has sub-texel highlights in reduced previews.
        # Blend at native resolution, then filter the emitted light.
        bp9 = "objects/vehicles/mbt/type99a/textures/new/overmoon/bp9/"
        moon_dragon = (
            asset_plan.mode == "intact" and vehicle == "Type99A2_Hull01"
            and skin == "Type99A2_OverMoon_Skin_Bundle" and slot_idx == 9 and mat_name == "Render 2"
            and Path(mtl_norm).name == "type99a_spaced_skin_type99a2_overmoon.mtl"
            and tx.get("Custom") == bp9 + "bp9_basecolor.dds"
            and tx.get("LayerIndices") == bp9 + "id.dds" and tx.get("LayerWeights") == bp9 + "w.dds"
            and pal_path == bp9 + "id.xml"
            and all(flag in mat_el.get("StringGenMask", "") for flag in
                    ("%HAS_EMISSIVE", "%CAMO_AS_COLOR", "%OEI_CAMO_LAYER"))
            and "%BLENDLAYER" not in mat_el.get("StringGenMask", "")
        )
        dragon_preview_size = None
        if "LayerWeights" in tx:
            try:
                wi_full, weight_meta = self._load_dds_array(tx["LayerWeights"], source_dir=source_dir)
                if (reaper_roof and weight_meta.get("fourcc") == "DXT1"
                        and weight_meta.get("is_srgb") and not weight_meta.get("has_attached_alpha")):
                    wi_full = wi_full.copy()
                    wi_full[:, :, :3] = _srgb_to_linear(wi_full[:, :, :3])
                else:
                    reaper_roof = False
            except Exception as exc:
                warnings.append(f"[{key}] LayerWeights 解码失败 ({tx['LayerWeights']}): {exc}")
                return None
            orig_size = (wi_full.shape[1], wi_full.shape[0])
            if (getattr(asset_plan, "vehicle_tag", "") == "M1128Stryker_Hull01"
                    and not self._is_wreck_mode(asset_plan) and slot_idx == 3
                    and tx.get("Diffuse") == "objects/vehicles/textures_universal/lattice07/ao_d.dds"
                    and tx.get("LayerWeights") == "objects/vehicles/textures_universal/lattice07/w.dds"):
                # The tiny weight/ID maps are constant. Coverage is authored
                # at the full packed atlas resolution, including the holes.
                try:
                    atlas, _ = self._load_dds_array(tx["Diffuse"], source_dir=source_dir)
                except Exception as exc:
                    warnings.append(f"[{key}] Diffuse(ao_D) 解码失败 ({tx['Diffuse']}): {exc}")
                    return None
                orig_size = (atlas.shape[1], atlas.shape[0])
                del atlas
            if unpacked_lens:
                try:
                    chart, _ = self._load_dds_array(tx["Custom"], source_dir=source_dir, apply_srgb_decode=True)
                except Exception as exc:
                    warnings.append(f"[{key}] Custom 玻璃图集解码失败 ({tx['Custom']}): {exc}")
                    return None
                orig_size = (chart.shape[1], chart.shape[0])
                del chart
            target_size = _scaled_size(orig_size, preview_max_res)
            if moon_dragon and target_size != orig_size:
                dragon_preview_size, target_size = target_size, orig_size
            w, h = target_size
            wi = _resize_rgba(wi_full, target_size) if wi_full.shape[:2] != (h, w) else wi_full
            del wi_full
        else:
            try:
                packed_full, _ = self._load_dds_array(tx["Diffuse"], source_dir=source_dir)
            except Exception as exc:
                warnings.append(f"[{key}] Diffuse(ao_D) 解码失败 ({tx['Diffuse']}): {exc}")
                return None
            orig_size = (packed_full.shape[1], packed_full.shape[0])
            target_size = _scaled_size(orig_size, preview_max_res)
            w, h = target_size
            packed_preloaded = _resize_rgba(packed_full, target_size) if target_size != orig_size else packed_full
            del packed_full
            wi = np.zeros((h, w, 4), dtype=np.float32)

        try:
            ids_arr, _ = self._load_dds_array(tx["LayerIndices"], source_dir=source_dir, size=target_size, nearest=True)
            ids = np.rint(ids_arr[:, :, 0] * 255.0).astype(np.int32)
            del ids_arr
        except Exception as exc:
            warnings.append(f"[{key}] LayerIndices 解码失败 ({tx['LayerIndices']}): {exc}")
            return None

        if packed_preloaded is not None:
            packed = packed_preloaded
        elif unpacked_lens:
            # Unoccluded, opaque coverage. Custom.a is reserved for the
            # authored emission exponent, not transparency.
            packed = np.zeros((h, w, 4), dtype=np.float32)
            packed[:, :, 0] = packed[:, :, 3] = 1.0
        else:
            try:
                packed, _ = self._load_dds_array(tx["Diffuse"], source_dir=source_dir, size=target_size)
            except Exception as exc:
                warnings.append(f"[{key}] Diffuse(ao_D) 解码失败 ({tx['Diffuse']}): {exc}")
                return None

        if "Bumpmap" in tx:
            try:
                normal_base, _ = self._load_dds_array(tx["Bumpmap"], source_dir=source_dir, size=target_size)
            except Exception as exc:
                warnings.append(f"[{key}] Bumpmap 解码失败 ({tx['Bumpmap']}): {exc}")
                normal_base = np.broadcast_to(np.array([0.5, 0.5, 0.0, 1.0], dtype=np.float32), (h, w, 4)).copy()
        else:
            normal_base = np.broadcast_to(np.array([0.5, 0.5, 0.0, 1.0], dtype=np.float32), (h, w, 4)).copy()

        pp_main = mat_el.find("PublicParams").attrib if mat_el.find("PublicParams") is not None else {}
        str_mask = mat_el.get("StringGenMask", "")
        if m108_hull:
            str_mask += "%CAMO_AS_COLOR"
        if chart_override and tx.get("Custom") == chart_override:
            str_mask += "%CAMO_AS_COLOR"
        if rooikat_optic and tx.get("Custom") == _WRECK_DAMAGED_TEX:
            pp_main = dict(pp_main)
            for name, val in turret.find("PublicParams").attrib.items():
                if name.startswith("Camo"):
                    pp_main[name] = val
        fender_mask = self._ch2_fender_mask(fender_source, w, h) if fender_source else None
        if fender_mask is not None:
            ovr_info = dict(ovr_info, skip_slot=False)
        # Hades supplies its own APS paint and explicit black masks on both
        # charts. Do not inject the hull's tileable pattern over these slots.
        if btn_aps:
            ovr_info = None
        camo_mode, camo_vp, camo_colors_3, camo_pp = self._resolve_camo_config(
            tx,
            pp_main,
            str_mask,
            ovr_info,
            is_wreck=is_wreck,
            is_protected_slot=is_protected_slot,
            damaged_fallback_vp=damaged_fallback_vp,
        )
        camo_tex: np.ndarray | None = None
        if camo_mode != "none" and camo_vp:
            try:
                camo_tex, _ = self._load_dds_array(
                    camo_vp,
                    source_dir=source_dir,
                    apply_srgb_decode=(camo_mode == "cas"),
                )
            except Exception as exc:
                warnings.append(f"[{key}] Custom 迷彩贴图解码失败 ({camo_vp}): {exc}")
                camo_mode = "none"

        base_paint = effective_base_paint
        raw_diffuse_mult = _parse_vec3(pp_main.get("DiffuseMultiplier"), (1.0, 1.0, 1.0))
        diffuse_mult_clamped = False
        if "DiffuseMultiplier" in pp_main and not np.allclose(raw_diffuse_mult, 1.0, atol=1e-4):
            diffuse_mult = raw_diffuse_mult / np.float32(CRYENGINE_DIFFUSE_MULT_REF)
            if (not is_wreck) and (not is_protected_slot) and float(diffuse_mult.max()) < _MIN_INTACT_DIFFUSE_MULT_RATIO:
                diffuse_mult = np.ones(3, dtype=np.float32)
                diffuse_mult_clamped = True
            elif not is_wreck:
                diffuse_mult = np.clip(diffuse_mult, 0.25, 3.0)
        else:
            diffuse_mult = np.ones(3, dtype=np.float32)
        # AT_LayeredPaint declares AOInfluence=1 when no MTL value is authored.
        ao_influence = _safe_float(pp_main.get("AOInfluence"), 1.0)
        emissive_mult = 0.0 if is_wreck else _safe_float(pp_main.get("EmissiveMultiplier"), 0.0)
        camo_emission = ("HAS_EMISSIVE" in str_mask) and (emissive_mult > 0.0) and (camo_tex is not None)
        moon_lens = (
            camo_emission and camo_mode == "cas" and asset_plan.mode == "intact"
            and vehicle == "Type99A2_Hull01" and skin == "Type99A2_OverMoon_Skin_Bundle"
            and slot_idx == 6 and mat_name == "GlassMirror"
            and Path(mtl_path).name == "type99a_cannon_skin_type99a2_overmoon.mtl"
            and camo_vp == "objects/vehicles/mbt/type99a/textures/new/overmoon/cannon_basecolor.dds"
        )

        camo_direct: np.ndarray | None = None
        camo_sample_src: np.ndarray | None = None
        camo_pad: np.ndarray | None = None
        if camo_tex is not None:
            tu = _safe_float(camo_pp.get("CamoTilingU"), 1.0)
            tv = _safe_float(camo_pp.get("CamoTilingV"), 1.0)
            rot_c = _safe_float(camo_pp.get("CamoRotation"), 0.0)
            u_off = _safe_float(camo_pp.get("CamoUOffset"), 0.0)
            v_off = _safe_float(camo_pp.get("CamoVOffset"), 0.0)
            if abs(tu - 1.0) < 1e-6 and abs(tv - 1.0) < 1e-6 and abs(rot_c) < 1e-6 and abs(u_off) < 1e-6 and abs(v_off) < 1e-6:
                camo_direct = _resize_rgba(camo_tex, target_size) if (camo_tex.shape[1], camo_tex.shape[0]) != target_size else camo_tex
            else:
                camo_sample_src = np.ascontiguousarray(camo_tex if camo_emission else camo_tex[:, :, :3], dtype=np.float32)
                camo_pad = _pad_wrap_1px(camo_sample_src)

        items: dict[str, dict[str, str]] = {}
        for item_el in lc.findall("./Layers/Item"):
            lk = item_el.find("LayerKey")
            if lk is not None and lk.get("Val"):
                items[lk.get("Val")] = {child.tag: child.get("Val", "") for child in item_el}

        pal_nodes = palettes_root.findall("Palette")
        if xk3_layers:
            items.update(xk3_layers)
        # Only this S7TH wheel MTL calls the chart's Basepaint.tga BasePaint.
        # Keep the skin's own parameters. Do not case-fold unrelated layer keys.
        wilk_basepaint = (wilk_chart and "Basepaint" not in items
                          and items.get("BasePaint", {}).get("Material") == "materials/at_materials/basepaint_01"
                          and any(p.find("Layer[@name='Basepaint.tga']") is not None for p in pal_nodes))
        if wilk_basepaint:
            items["Basepaint"] = items.pop("BasePaint")
        # KF51 garage tracks have a sampled ID 0 but only palettes 1..20.
        # Use their common metal base on that missing region alone. Keep
        # authored indices, weights and all defined layer sets untouched.
        tracks = "objects/vehicles/mbt/kf51-panther/textures/tracks_garage/"
        kf51_track = (
            getattr(asset_plan, "vehicle_tag", "") == "KF51-Panther_Hull01"
            and not is_wreck and slot_idx == 4 and pal_path == tracks + "id.xml"
            and tx.get("LayerIndices") == tracks + "id.dds" and tx.get("LayerWeights") == tracks + "w.dds"
            and not any(p.get("id") == "0" for p in pal_nodes)
            and {p.get("name") for p in palettes_root.findall("Palette/BaseLayer")}
                == {"base_00FFFF", "base_FF0000", "base_FF00FF"}
            and all(items.get(k, {}).get("Material", "").lower() == "materials/at_materials/tracksmetal_01"
                    for k in ("base_00FFFF", "base_FF0000", "base_FF00FF")))
        if kf51_track:
            zero = ET.Element("Palette", id="0")
            ET.SubElement(zero, "BaseLayer", name="base_00FFFF")
            pal_nodes.append(zero)
        shared_rubber = None
        if sphinx_chart and "Dirt" in items and "Rubber" not in items:
            shared_rubber = self._sphinx_shared_palette_entry(pal_nodes, source_dir)
            if shared_rubber is not None:
                pal_nodes.append(shared_rubber[0])
                items["Rubber"] = shared_rubber[1]

        layer_mats: dict[str, ET.Element] = {}
        recovered_layers = {}
        peer_notes = []
        shared_wheel_paint = False
        bronze_layer_default = False
        wreck_rust_default = False
        # Titan's packed diffuse and weights have equal native dimensions.
        # Keep older reconstructions outside this verified material family.
        auto_detail = None if is_wreck else self._source_detail_scale(mtl_path, str_mask, pp_main, orig_size)
        for lkey, it in items.items():
            mat_rel = it.get("Material", "")
            if not mat_rel:
                continue
            mat_vp = self._resolve_asset_virtual_path(mat_rel + ".mtl", asset_plan, source_dir, as_dds=False)
            xml_root = self._load_material_xml(mat_vp, source_dir=source_dir)
            if (xml_root is None and lkey in legacy_peers and mat_vp == legacy_peers[lkey][0]
                    and not self._exists_virtual(mat_vp, source_dir=source_dir)):
                alt = legacy_peers[lkey][1]
                xml_root = self._load_material_xml(alt, source_dir)
                if xml_root is not None:
                    peer_notes.append(f"原图层 {mat_vp} 缺失，{lkey} 使用同类图层 {alt} 静态兼容重建")
            if (xml_root is None and lkey in object640_layers
                    and mat_vp == "materials/at_materials/tankbaremetal_00.mtl"
                    and not self._exists_virtual(mat_vp, source_dir=source_dir)
                    and any(p.get("id") == "2" and p.find("BaseLayer[@name='base_0000FF']") is not None
                            and p.find(f"Layer[@name='{lkey}.tga']") is not None for p in pal_nodes)):
                alternate = object640_layers[lkey] + ".mtl"
                xml_root = self._load_material_xml(alternate, source_dir)
                if xml_root is not None:
                    recovered_layers[lkey] = alternate
            if (wilk_chart and lkey == "base_FF0000" and xml_root is None
                    and mat_vp == "materials/at_materials/tankpaint_00.mtl"
                    and not self._exists_virtual(mat_vp, source_dir=source_dir)
                    and items.get("base_00FF00", {}).get("Material") == "materials/at_materials/paint_rolled_01"
                    and any(p.get("id") == "4" and p.find("BaseLayer[@name='base_FF0000']") is not None
                            for p in pal_nodes)):
                # All three other variants have identical indexed wheel UVs,
                # AO, normals and weight maps, with rolled paint in regions
                # 3 and 4. Retain Revenant's own layer weights and camo.
                xml_root = self._load_material_xml("materials/at_materials/paint_rolled_01.mtl", source_dir)
                shared_wheel_paint = xml_root is not None
            if xml_root is not None:
                layer_mats[lkey] = xml_root
            elif (
                ((mat_vp == _ALTAY_BRONZE_LAYER_PATH and lkey == "BasePaint" and _is_altay_bronze(asset_plan))
                 or (is_wreck and lkey == "Rust"
                     and getattr(asset_plan, "vehicle_tag", "") == "Object490_Hull01"
                     and getattr(asset_plan, "skin_tag", "") == "Object490_TH04_Skin_Bundle"
                     and mtl_norm == "objects/vehicles/mbt/object490/object490_th4_damaged.mtl"
                     and slot_idx in (0, 2, 3)
                     and mat_vp == "materials/at_materials/damaged/scratch_02.mtl"))
                and not self._exists_virtual(mat_vp, source_dir=source_dir)
            ):
                # The captured layer loader retains initialized parameters on
                # a null material (+40 RGB, +A4/+A8 paint weights). Its XML
                # alpha still contributes to the denominator. Do not borrow a
                # similarly named material. Only apply to these known gaps.
                init = ET.Element("Material", Diffuse="0,0,0", Specular="0,0,0", Shininess="0")
                ET.SubElement(init, "PublicParams", GlobalAlbedoWeight="0", CamoWeight="0")
                layer_mats[lkey] = init
                if is_wreck:
                    wreck_rust_default = True
                    warnings.append(f"[{key}] 缺失分层材质 {mat_vp} (layer=Rust)，依照初始化参数保留原始权重")
                else:
                    bronze_layer_default = True
            else:
                warnings.append(f"[{key}] 缺失分层材质 {mat_vp} (layer={lkey})")

        coating_f0 = {} if obsidian_surface else {name: f0 for name, layer in layer_mats.items()
                      if (f0 := _coating_f0(layer)) is not None}
        gloss_ao = ("DIFFUSE_EXISTS" in str_mask and "APPLY_AO_TO_DIFF_SPEC_GLOSS" in str_mask)

        # AT_LayeredPaint stores the single layer's exponent in albedoSolidExp.w
        # before ApplyCamoSample. A zero Custom multiplier does not disable it.
        layer_exponents = {}
        if not is_wreck and "HAS_EMISSIVE" in str_mask:
            for layer_key, layer_xml in layer_mats.items():
                params = layer_xml.find("PublicParams")
                if params is not None:
                    exponent = _safe_float(params.get("EmissiveExponent"), 0.0)
                    if exponent > 0.0:
                        layer_exponents[layer_key] = exponent
        has_emissive = camo_emission or bool(layer_exponents)
        has_detail11_in_layers = False
        for mat_xml in layer_mats.values():
            pp_l_el = mat_xml.find("PublicParams")
            if pp_l_el is None:
                continue
            if _safe_int(pp_l_el.get("SurfaceIndex"), -1) == 11 or _safe_int(pp_l_el.get("NormalIndex"), -1) == 11:
                has_detail11_in_layers = True
                break
        force_wreck_detail11 = is_wreck and (not is_protected_slot) and (not has_detail11_in_layers)

        col = np.zeros((h, w, 3), dtype=np.float32)
        gloss = np.zeros((h, w), dtype=np.float32)
        metal = np.zeros((h, w), dtype=np.float32)
        spec_reduction = np.zeros((h, w), dtype=np.float32) if coating_f0 else None
        reflect = np.zeros((h, w, 3), dtype=np.float32) if source_reflection else None
        dn = np.zeros((h, w, 2), dtype=np.float32)
        em_exp = np.zeros((h, w), dtype=np.float32) if has_emissive else None

        u_full = (np.arange(w, dtype=np.float32) + 0.5) / w - 0.5
        stripe_h = 256

        for y0 in range(0, h, stripe_h):
            y1 = min(y0 + stripe_h, h)
            sh = y1 - y0
            v_full = (np.arange(y0, y1, dtype=np.float32) + 0.5) / h - 0.5
            ids_s = ids[y0:y1]
            wi_s = wi[y0:y1]
            pk_s = packed[y0:y1]

            if camo_direct is not None:
                camo_s: np.ndarray | None = camo_direct[y0:y1]
            elif camo_sample_src is not None:
                camo_s = self._sample_camo_stripe(camo_sample_src, camo_pad, u_full, v_full, camo_pp)
            else:
                camo_s = None

            col_s = np.zeros((sh, w, 3), dtype=np.float32)
            gloss_s = np.zeros((sh, w), dtype=np.float32)
            metal_s = np.zeros((sh, w), dtype=np.float32)
            reflect_s = np.zeros((sh, w, 3), dtype=np.float32) if source_reflection else None
            dn_s = np.zeros((sh, w, 2), dtype=np.float32)
            em_s = np.zeros((sh, w), dtype=np.float32) if has_emissive else None

            stripe_detail_cache: dict[tuple[int, bool, float, float, float], np.ndarray | None] = {}

            for pal in pal_nodes:
                pal_id = _safe_int(pal.get("id"), -1)
                region = ids_s == pal_id
                if not np.any(region):
                    continue

                row_any = np.any(region, axis=1)
                col_any = np.any(region, axis=0)
                ry_idx = np.flatnonzero(row_any)
                rx_idx = np.flatnonzero(col_any)
                ry0, ry1 = int(ry_idx[0]), int(ry_idx[-1]) + 1
                rx0, rx1 = int(rx_idx[0]), int(rx_idx[-1]) + 1
                bh, bw = ry1 - ry0, rx1 - rx0

                reg_sub = region[ry0:ry1, rx0:rx1]
                full_box = bool(np.all(reg_sub))
                wi_sub = wi_s[ry0:ry1, rx0:rx1]
                pk_g_sub = pk_s[ry0:ry1, rx0:rx1, 1]
                pk_b_sub = pk_s[ry0:ry1, rx0:rx1, 2]
                region_paint = base_paint
                if fender_mask is not None:
                    lip = fender_mask[y0 + ry0:y0 + ry1, rx0:rx1]
                    region_paint = np.where(lip[:, :, None], fender_paint, base_paint)
                    pk_b_sub = np.where(lip, pk_b_sub, np.float32(1))
                if "DIFFUSE_EXISTS" not in str_mask:
                    # The shader supplies float2(0) for globalAlbedoCamoWeight
                    # in this permutation, even if the MTL retains a texture.
                    pk_g_sub = np.zeros((bh, bw), dtype=np.float32)
                    pk_b_sub = np.zeros((bh, bw), dtype=np.float32)
                camo_sub = camo_s[ry0:ry1, rx0:rx1] if camo_s is not None else None
                camo_3c_terms: tuple[np.ndarray, np.ndarray] | None = None
                if camo_mode == "3color" and camo_sub is not None and camo_colors_3 is not None:
                    camo_3c_terms = self._apply_three_color_camo_terms(camo_sub, camo_colors_3)
                u_sub = u_full[rx0:rx1]
                v_sub = v_full[ry0:ry1]

                keys: list[str] = []
                weights: list[np.ndarray] = []
                explicit_layers = pal.findall("Layer")
                for i, l_el in enumerate(explicit_layers):
                    lname = (l_el.get("name") or "").removesuffix(".tga")
                    keys.append(lname)
                    if lname.lower() == "dirt" or i >= wi_sub.shape[2]:
                        weights.append(np.zeros((bh, bw), dtype=np.float32))
                    else:
                        weights.append(wi_sub[:, :, i])

                non_add_explicit = [1.0 - _safe_float(items.get(k, {}).get("AdditiveBlending"), 0.0) for k in keys]
                base_layer_el = pal.find("BaseLayer")
                if base_layer_el is not None and base_layer_el.get("name"):
                    used_sum = np.zeros((bh, bw), dtype=np.float32)
                    for ww, na in zip(weights, non_add_explicit):
                        used_sum += ww * na
                    weights.append(np.clip(1.0 - used_sum, 0.0, 1.0))
                    keys.append(base_layer_el.get("name", ""))

                denom = np.zeros((bh, bw), dtype=np.float32)
                sden = np.zeros((bh, bw), dtype=np.float32)
                nden = np.zeros((bh, bw), dtype=np.float32)
                lc_sum = np.zeros((bh, bw, 3), dtype=np.float32)
                lg_sum = np.zeros((bh, bw), dtype=np.float32)
                reduction = np.zeros((bh, bw), dtype=np.float32) if any(k in coating_f0 for k in keys) else None
                lm_sum = np.zeros((bh, bw), dtype=np.float32)
                lr_sum = np.zeros((bh, bw, 3), dtype=np.float32) if source_reflection else None
                ln_sum = np.zeros((bh, bw, 2), dtype=np.float32)
                lem_sum = np.zeros((bh, bw), dtype=np.float32) if has_emissive else None

                for lkey, weight in zip(keys, weights):
                    if not np.any(weight if full_box else weight[reg_sub]):
                        continue
                    it = items.get(lkey)
                    mat_xml = layer_mats.get(lkey)
                    if it is None or mat_xml is None:
                        continue
                    pp_el = mat_xml.find("PublicParams")
                    pp = pp_el.attrib if pp_el is not None else {}

                    w_reg = weight if full_box else (weight * reg_sub)
                    c_layer = _parse_vec3(mat_xml.get("Diffuse"), (0.1, 0.1, 0.1))
                    gw_scalar = _safe_float(pp.get("GlobalAlbedoWeight"), 0.0)
                    cw = _safe_float(pp.get("CamoWeight"), 0.0) if (camo_mode != "none" and camo_sub is not None) else 0.0
                    if is_wreck and (not is_protected_slot) and camo_mode == "cas" and camo_sub is not None and gw_scalar > 0.0:
                        cw = max(cw, 0.70)

                    if gw_scalar == 0.0 and cw == 0.0:
                        c_val: np.ndarray = c_layer  # (3,) broadcasted directly
                    else:
                        if gw_scalar == 0.0:
                            c_val = c_layer[None, None, :]
                        else:
                            gw_map = gw_scalar * (1.0 - pk_g_sub)
                            c_val = c_layer[None, None, :] + (region_paint - c_layer) * gw_map[:, :, None]
                        if camo_sub is not None and cw > 0.0:
                            if camo_mode == "cas":
                                overlay = camo_sub[:, :, :3]
                                if is_wreck and host_paint and gw_scalar > 0.0:
                                    # The shared wreck overlay fully replaces paint when cw=1.
                                    # Keep the host's channel ratios only on paintable metal.
                                    tint = base_paint / max(float(base_paint.max()), 1e-6)
                                    overlay = overlay * (1.0 + (tint - 1.0) * gw_map[:, :, None])
                                c_val = c_val * (1.0 - cw) + overlay * cw
                            elif camo_mode == "3color" and camo_3c_terms is not None:
                                keep_f, col_term = camo_3c_terms
                                paint_col = c_val * keep_f + col_term
                                w_camo = (cw * (1.0 - pk_b_sub))[:, :, None]
                                c_val = c_val * (1.0 - w_camo) + paint_col * w_camo

                    is_dirt = lkey.lower() == "dirt"
                    ga = 1.0 if is_dirt else _safe_float(it.get("GlobalAlpha"), 1.0)
                    aa = 7.0 if is_dirt else _safe_float(it.get("AlbedoAlpha"), 1.0)
                    sa = _safe_float(it.get("SurfaceAlpha"), 1.0)
                    na_a = _safe_float(it.get("NormalsAlpha"), 1.0)
                    non_add = 1.0 if is_dirt else (1.0 - _safe_float(it.get("AdditiveBlending"), 0.0))

                    aw = w_reg * (aa * ga)
                    sw = w_reg * (sa * ga)
                    nw = w_reg * (na_a * ga)

                    if non_add != 0.0:
                        denom += aw * non_add
                        sden += sw * non_add
                        nden += nw * non_add

                    if auto_detail is not None:
                        tx_mult, ty_mult = auto_detail
                    else:
                        tx_mult = _safe_float(it.get("TilingXMultiplier"), 1.0)
                        ty_mult = _safe_float(it.get("TilingYMultiplier"), 1.0)
                    diff_contrib = _safe_float(pp.get("DiffuseContribution"), 1.0)
                    smooth_contrib = _safe_float(pp.get("SmoothnessContribution"), 1.0)
                    fresnel_contrib = _safe_float(pp.get("FresnelContribution"), 1.0)
                    s_idx = _safe_int(pp.get("SurfaceIndex"), -1)

                    if s_idx >= 0 and (diff_contrib != 0.0 or smooth_contrib != 0.0 or (source_reflection and fresnel_contrib != 0.0)):
                        s_rot = _safe_float(pp.get("SurfaceRotation"), 0.0) + _safe_float(it.get("SurfaceRotation"), 0.0)
                        s_til = (_safe_float(pp.get("SurfaceTilingU"), 1.0) * tx_mult, _safe_float(pp.get("SurfaceTilingV"), 1.0) * ty_mult)
                        dkey = (s_idx, False, s_til[0], s_til[1], s_rot)
                        if dkey in stripe_detail_cache:
                            cached_dt = stripe_detail_cache[dkey]
                            dt = cached_dt[ry0:ry1, rx0:rx1] if cached_dt is not None else None
                        elif (bh * bw) > (sh * w * 0.45):
                            full_dt = self._sample_detail_coords(s_idx, False, u_full, v_full, s_til, s_rot, source_dir)
                            stripe_detail_cache[dkey] = full_dt
                            dt = full_dt[ry0:ry1, rx0:rx1] if full_dt is not None else None
                        else:
                            dt = self._sample_detail_coords(s_idx, False, u_sub, v_sub, s_til, s_rot, source_dir)
                    else:
                        dt = None

                    if dt is not None:
                        cd: Any = self._surface_detail_factor(dt, diff_contrib, str_mask)
                        gd: Any = self._surface_detail_factor(dt, smooth_contrib, str_mask)
                    else:
                        cd = 1.0
                        gd = 1.0

                    lc_sum += c_val * (aw * cd)[:, :, None]
                    shin = _safe_float(mat_xml.get("Shininess"), 64.0) / 255.0
                    layer_gloss = shin * gd
                    if lkey in coating_f0:
                        fd = self._surface_detail_factor(dt, fresnel_contrib, str_mask) if dt is not None else 1.0
                        # ApplyAO uses Diffuse.r in this permutation. Retain the
                        # existing per-layer weights and leave adjacent slots alone.
                        ao = 1.0
                        if gloss_ao:
                            ao = 1.0 + (pk_s[ry0:ry1, rx0:rx1, 0] - 1.0) * ao_influence
                        layer_gloss = _coating_gloss(layer_gloss, ao)
                        # Apply the specular reduction only to this layer's
                        # actual surface share. Default dielectric F0 is 4%.
                        reduction += sw * (1.0 - np.clip(coating_f0[lkey] * gd * fd / 0.04, 0.0, 1.0))
                    lg_sum += sw * layer_gloss

                    # The source shader blends ColoredSpec; layer keys are labels,
                    # not a declaration of metal. Honor the source ColoredSpec
                    # for scratches, dirt, painted steel and track layers alike.
                    metallic_val = _safe_float(pp.get("ColoredSpec"), 0.0)
                    if metallic_val != 0.0:
                        lm_sum += sw * gd * metallic_val

                    if lr_sum is not None:
                        fd = self._surface_detail_factor(dt, fresnel_contrib, str_mask) if dt is not None else 1.0
                        spec_rgb = _parse_vec3(mat_xml.get("Specular"), (1.0, 1.0, 1.0))
                        spec_lum = float(np.dot(spec_rgb, [0.2126, 0.7152, 0.0722]))
                        lr_sum[:, :, 0] += sw * gd * spec_lum
                        lr_sum[:, :, 1] += sw * fd * _safe_float(pp.get("FresnelBias"), 0.0)
                        lr_sum[:, :, 2] += sw * fd * _safe_float(pp.get("FresnelScale"), 0.0)

                    if lem_sum is not None:
                        if lkey in layer_exponents:
                            keep = 1.0 - cw if camo_mode == "cas" else 1.0
                            lem_sum += aw * (keep * layer_exponents[lkey])
                        if camo_emission and camo_sub is not None and cw > 0.0:
                            camo_exp = camo_sub[:, :, 3]
                            if moon_lens or moon_dragon:
                                # GBuffer PS: log2(exp2(8*A) * 0.125), before
                                # EmissiveMultiplier and the per-layer blend.
                                camo_exp = 8.0 * camo_exp - 3.0
                            lem_sum += aw * (cw * emissive_mult) * camo_exp

                    n_idx = _safe_int(pp.get("NormalIndex"), -1)
                    n_contrib = _safe_float(pp.get("NormalsContribution"), 1.0)
                    if n_idx >= 0 and n_contrib != 0.0:
                        n_rot = _safe_float(pp.get("NormalRotation"), 0.0) + _safe_float(it.get("NormalRotation"), 0.0)
                        n_til = (_safe_float(pp.get("NormalTilingU"), 1.0) * tx_mult, _safe_float(pp.get("NormalTilingV"), 1.0) * ty_mult)
                        nkey = (n_idx, True, n_til[0], n_til[1], n_rot)
                        if nkey in stripe_detail_cache:
                            cached_nt = stripe_detail_cache[nkey]
                            nt = cached_nt[ry0:ry1, rx0:rx1] if cached_nt is not None else None
                        elif (bh * bw) > (sh * w * 0.45):
                            full_nt = self._sample_detail_coords(n_idx, True, u_full, v_full, n_til, n_rot, source_dir)
                            stripe_detail_cache[nkey] = full_nt
                            nt = full_nt[ry0:ry1, rx0:rx1] if full_nt is not None else None
                        else:
                            nt = self._sample_detail_coords(n_idx, True, u_sub, v_sub, n_til, n_rot, source_dir)

                        if nt is not None:
                            n_xy = nt * 2.0 - 1.0
                            th = math.radians(n_rot)
                            ct, st = math.cos(th), math.sin(th)
                            nw_c = nw * n_contrib
                            if abs(st) < 1e-6 and abs(ct - 1.0) < 1e-6:
                                ln_sum[:, :, 0] += n_xy[:, :, 0] * nw_c
                                ln_sum[:, :, 1] += n_xy[:, :, 1] * nw_c
                            else:
                                ln_sum[:, :, 0] += (ct * n_xy[:, :, 0] + st * n_xy[:, :, 1]) * nw_c
                                ln_sum[:, :, 1] += (-st * n_xy[:, :, 0] + ct * n_xy[:, :, 1]) * nw_c

                safe_denom = np.maximum(denom, 1e-6)
                safe_sden = np.maximum(sden, 1e-6)
                safe_nden = np.maximum(nden, 1e-6)
                if reduction is not None:
                    spec_reduction[y0 + ry0:y0 + ry1, rx0:rx1] += reduction / safe_sden

                if full_box:
                    col_s[ry0:ry1, rx0:rx1] += lc_sum / safe_denom[:, :, None]
                    gloss_s[ry0:ry1, rx0:rx1] += lg_sum / safe_sden
                    metal_s[ry0:ry1, rx0:rx1] += lm_sum / safe_sden
                    if reflect_s is not None:
                        reflect_s[ry0:ry1, rx0:rx1] += lr_sum / safe_sden[:, :, None]
                    dn_s[ry0:ry1, rx0:rx1] += ln_sum / safe_nden[:, :, None]
                    if em_s is not None and lem_sum is not None:
                        em_s[ry0:ry1, rx0:rx1] += lem_sum / safe_denom
                else:
                    col_s[ry0:ry1, rx0:rx1] += (lc_sum / safe_denom[:, :, None]) * reg_sub[:, :, None]
                    gloss_s[ry0:ry1, rx0:rx1] += (lg_sum / safe_sden) * reg_sub
                    metal_s[ry0:ry1, rx0:rx1] += (lm_sum / safe_sden) * reg_sub
                    if reflect_s is not None:
                        reflect_s[ry0:ry1, rx0:rx1] += (lr_sum / safe_sden[:, :, None]) * reg_sub[:, :, None]
                    dn_s[ry0:ry1, rx0:rx1] += (ln_sum / safe_nden[:, :, None]) * reg_sub[:, :, None]
                    if em_s is not None and lem_sum is not None:
                        em_s[ry0:ry1, rx0:rx1] += (lem_sum / safe_denom) * reg_sub

            if force_wreck_detail11:
                dt11 = self._sample_detail_coords(11, False, u_full, v_full, (4.0, 4.0), 0.0, source_dir)
                if dt11 is not None:
                    col_s *= (1.0 + (dt11[:, :, None] - 1.0) * 0.60)
                nt11 = self._sample_detail_coords(11, True, u_full, v_full, (4.0, 4.0), 0.0, source_dir)
                if nt11 is not None:
                    n_xy11 = (nt11 * 2.0 - 1.0) * 0.55
                    dn_s[:, :, 0] += n_xy11[:, :, 0]
                    dn_s[:, :, 1] += n_xy11[:, :, 1]

            col[y0:y1] = col_s
            gloss[y0:y1] = gloss_s
            metal[y0:y1] = metal_s
            if reflect is not None:
                reflect[y0:y1] = reflect_s
            dn[y0:y1] = dn_s
            if em_exp is not None and em_s is not None:
                em_exp[y0:y1] = em_s

        # Bake DiffuseMultiplier into BaseColor per §3.10.1 (no PaintMask/Divide nodes left in Blender)
        # Source saturation occurs BEFORE the material multiplier. Clamping
        # only at PNG encoding changes additive paint layers and their hue.
        col_baked = np.clip(col, 0.0, 1.0) * diffuse_mult[None, None, :]
        # These are full UV albedo sheets, not low-weight camouflage masks.
        direct_cloth = (vehicle == "VN-17_Hull01" and slot_idx == 8 and mat_name == "Render 1"
                        and chart_override and tx.get("Custom") == chart_override)
        direct_hussar = (vehicle == "KTO-Rosomak_Hull01" and not is_wreck and slot_idx in {0,9}
                         and "Winged-Hussar" in skin and tx.get("Custom","").endswith("/bakeside1_kto_hull_basecolor.dds"))
        if direct_cloth or direct_hussar:
            albedo, _ = self._load_dds_array(tx["Custom"], source_dir=source_dir, size=target_size,
                                             apply_srgb_decode=True)
            col_baked = albedo[:, :, :3] * diffuse_mult[None, None, :]
        if iron_cross:
            from .vehicle_fitments import apply_cross
            path = mtl_norm.removesuffix(".mtl") + ".cgf"
            source = self._read_virtual_bytes(path, source_dir)
            if source:
                decal, _ = self._load_dds_array(chart_override, source_dir=source_dir, apply_srgb_decode=True)
                apply_cross(col_baked, source, decal)
        base_srgb = _linear_to_srgb(col_baked)
        roughness = np.clip(1.0 - gloss, 0.06, 0.98).astype(np.float32)
        metallic = np.clip(metal, 0.0, 1.0).astype(np.float32)
        ao_map = np.clip(packed[:, :, 0], 0.0, 1.0).astype(np.float32)
        if obsidian_surface:
            # AT_LayeredPaint.ApplyAO attenuates gloss and the angle-dependent
            # Fresnel term, leaving the normal-incidence bias untouched.
            occlusion = 1.0 + (ao_map - 1.0) * ao_influence if gloss_ao else 1.0
            reflect[:, :, 2] *= occlusion
            # Convert the normalized Blinn exponent to approximate GGX
            # roughness, avoiding the old 1 - gloss mirror at high gloss.
            power = np.exp2(10.0 * np.clip(gloss, 0.0, 1.0) * occlusion + 1.0)
            roughness = (2.0 / (power + 2.0)) ** 0.25
        alpha_map = np.clip(packed[:, :, 3], 0.0, 1.0).astype(np.float32)
        # These Kraken AO atlases never reach the inferred 0.5 threshold.
        # The three visible opaque slots have no AlphaTest. Do not turn the
        # packed auxiliary channel into a cutout in either GLB or Blender.
        # Explicit Cage cutouts and separate Ghost blend materials stay intact.
        kraken_opaque = (
            not is_wreck and getattr(asset_plan, "skin_tag", "") == "K2-BlackPanther_S7TH_Skin_Bundle"
            and mat_el.get("AlphaTest") is None and _safe_float(mat_el.get("Opacity"), 1.0) == 1.0
            and (slot_idx, tx.get("Diffuse")) in {
                (5, "objects/vehicles/mbt/k2/textures/new/kraken/sideskirts/ao_d.dds"),
                (6, "objects/vehicles/mbt/k2/textures/new/kraken/wheels/ao_kraken.dds"),
                (1, "objects/vehicles/mbt/k2/textures/new/kraken/turret/ao_d.dds"),
            }
        )
        if kraken_opaque:
            alpha_map.fill(1.0)
        # Keep the packed channel for inspection. A shared grille atlas may
        # also be used by a different slot with an explicit cutout threshold.
        from .stock_surfaces import GRID_MAPS
        opaque_grid = (tx.get("Diffuse") in GRID_MAPS and mat_el.get("AlphaTest") is None
                       and _safe_float(mat_el.get("Opacity"), 1.0) == 1.0)
        # These intact/destroyed hull charts carry auxiliary values in AO.a.
        # Inferring a cutout discards 92–100% of the chart, including solid plates.
        opaque_hull = ((slot_idx, mat_name.lower()) in {(0,"hull"), (1,"hull2"), (9,"hull")}
                       and mat_el.get("AlphaTest") is None and _safe_float(mat_el.get("Opacity"), 1.0) == 1.0
                       and tx.get("Diffuse") in {
                           "objects/vehicles/afv/kto-rosomak/textures/new/hull/ao_d.dds",
                           "objects/vehicles/lt/teledynedfsv/textures/new/hull/ao_d.dds",
                           "objects/vehicles/mbt/mbt-70/textures/new/hull/ao_d.dds",
                           "objects/vehicles/td/bkm-1/textures/hull2/ao.dds",
                           "objects/vehicles/spg/m108/textures/new/hull/ao_d.dds",
                           "objects/vehicles/spg/m108/textures/new/m108ap 2022/m108ap.dds",
                       })
        normal_map = _compute_dx_normal_with_detail(normal_base, dn)

        tex_files: dict[str, str] = {}
        colorspaces: dict[str, str] = {}
        png_tasks: list[tuple[Path, np.ndarray, int]] = []

        def queue_tex(slot: str, fname: str, data: np.ndarray, cs: str) -> None:
            out_p = (textures_out_dir / fname).resolve()
            if dragon_preview_size and slot != "emission":
                data = _resize_rgba(data, dragon_preview_size)
            png_tasks.append((out_p, data, compress_level))
            tex_files[slot] = str(out_p)
            colorspaces[slot] = cs

        queue_tex("base_color", _texture_filename(key, "BaseColor", textures_out_dir), base_srgb, "sRGB")
        queue_tex("ao", _texture_filename(key, "AO", textures_out_dir), ao_map, "Non-Color")
        # ColoredSpec is carried by SourceReflection on this skin. A second
        # metallic term in the GLB would mask the diffuse golden crack layer.
        queue_tex("metallic", _texture_filename(key, "Metallic", textures_out_dir),
                  np.zeros_like(metallic) if obsidian_surface else metallic, "Non-Color")
        queue_tex("roughness", _texture_filename(key, "Roughness", textures_out_dir), roughness, "Non-Color")
        if spec_reduction is not None and np.any(spec_reduction > 0.5 / 255.0):
            queue_tex("coating_specular", _texture_filename(key, "CoatingSpecular", textures_out_dir),
                      1.0 - np.clip(spec_reduction, 0.0, 1.0), "Non-Color")
        queue_tex("alpha", _texture_filename(key, "Alpha", textures_out_dir), alpha_map, "Non-Color")
        queue_tex("normal", _texture_filename(key, "Normal", textures_out_dir), normal_map, "Non-Color")

        em_strength_val = 0.0
        emission_params = {}
        if (not is_wreck) and em_exp is not None and float(em_exp.max()) > 1e-6:
            em_val = np.exp2(8.0 * em_exp) - 1.0
            if moon_dragon:
                np.maximum(em_val, 0.0, out=em_val)
                if dragon_preview_size:
                    # Do not interpolate the sparse Custom alpha before exp2.
                    if cv2 is not None:
                        em_val = cv2.resize(em_val, dragon_preview_size, interpolation=cv2.INTER_AREA)
                    else:
                        em_val = np.asarray(Image.fromarray(em_val).resize(
                            dragon_preview_size, Image.Resampling.BOX), dtype=np.float32)
            em_max = float(em_val.max())
            if em_max > 1e-5:
                tex_scale = max(1.0, em_max)
                if moon_dragon or obsidian_surface:
                    # Preserve dim pixels next to the HDR peak on both skins.
                    log_scale = math.log2(1.0 + tex_scale)
                    emission_params["emission_log2_scale"] = log_scale
                    mask = np.rint(np.log2(1.0 + em_val) * (65535.0 / log_scale)).clip(0, 65535).astype(np.uint16)
                else:
                    mask = np.clip(em_val / tex_scale, 0.0, 1.0)
                queue_tex("emission", _texture_filename(key, "EmissionStrength", textures_out_dir), mask, "Non-Color")
                # Undo normalization exactly, including HDR peaks above 16.
                em_strength_val = tex_scale

        if reflect is not None:
            # GBuffer stores specLum * (bias, scale), independently of albedo.
            # ColoredSpec tints a normalized reflection; it is not PBR metallic.
            reflection_params = np.stack([reflect[:, :, 0] * reflect[:, :, 1],
                reflect[:, :, 0] * reflect[:, :, 2], metallic], axis=2)
            if obsidian_surface:
                # glTF's specular texture is relative to dielectric F0 = 0.04.
                # Blender reads both Fresnel terms directly from SourceReflection.
                queue_tex("coating_specular", _texture_filename(key, "CoatingSpecular", textures_out_dir),
                          np.clip(reflection_params[:, :, 0] / 0.04, 0.0, 1.0), "Non-Color")
                # Dark obsidian has F0 near 0.004. Distribute the 8-bit
                # precision toward black, then square in the shader group.
                np.sqrt(np.clip(reflection_params, 0.0, 1.0), out=reflection_params)
            queue_tex("source_reflection", _texture_filename(key, "SourceReflection", textures_out_dir),
                np.clip(reflection_params, 0.0, 1.0), "Non-Color")
        _save_png_batch(png_tasks)

        alpha_test_attr = mat_el.get("AlphaTest")
        alpha_thresh = _safe_float(alpha_test_attr, 0.5)
        has_cutout = not (opaque_grid or opaque_hull) and (
            (alpha_test_attr is not None and alpha_thresh > 0.0) or float(alpha_map.min()) < 0.99)
        alpha_mode: Literal["OPAQUE", "CLIP", "BLEND", "THIN_SHEET"] = "CLIP" if has_cutout else "OPAQUE"

        notes = [
            "Source per-slot MatDifColor/BaseColor selector; no implicit whole-vehicle paint override",
            "awr11 layered formula with per-channel GlobalAlpha normalization; dynamic dirt weight=0 (explicit reconstruction state)",
            f"§3.10.1 baked DiffuseMultiplier normalized by {CRYENGINE_DIFFUSE_MULT_REF} (legacy display adaptation) into BaseColor PNG (AO kept separate)",
        ]
        if shared_rubber is not None:
            notes.append("Sphinx Monster: shared index chart ID 4 and Rubber from stock slot 1 (local reconstruction)")
        notes.extend(peer_notes)
        if obsidian_surface:
            notes.append("Obsidian Blade: sqrt-encoded Fresnel bias/scale and ColoredSpec, ApplyAO, Blinn-to-GGX lobe")
        if moon_lens:
            notes.append("Moon Dragon rangefinder: Custom alpha through GBuffer PackHdrExponent(UnpackHdrExponent(A))")
        if moon_dragon:
            notes.append("Moon Dragon BP9: GBuffer Custom alpha, 16-bit log2(1 + emission) mask")
        if reaper_roof:
            notes.append("Reaper Hull: linearized EIF_SRGBRead BC1 layer weights before filtering (static reconstruction)")
        if kf51_track:
            notes.append("KF51 garage tracks: unspecified ID 0 uses shared tracksmetal_01 (static reconstruction)")
        for layer, path in recovered_layers.items():
            notes.append(f"Object 640: missing tankbaremetal_00.mtl, shared {layer} from {path} (local reconstruction)")
            warnings.append(f"[{key}] 原图层缺失，按同车相同图集兼容重建 {layer}（{path}）")
        if xk3_layers:
            notes.append("XK3 Wheels: own wheels/id.xml and DDS; intact hull paint and rubber library pair, unit layer weights (compatibility reconstruction)")
            warnings.append(f"[{key}] 原车轮 Layers 为空，按原车轮图集与同车材质引用兼容重建漆面和橡胶层，独立层系数未还原")
        if wilk_basepaint:
            notes.append("Wilk Revenant: mapped Basepaint.tga to the wheel slot's BasePaint declaration (local compatibility)")
        if shared_wheel_paint:
            notes.append("Wilk Revenant: missing tankpaint_00.mtl, reconstructed wheel ID 4 with the shared paint_rolled_01 layer")
            warnings.append(f"[{key}] 缺失 tankpaint_00.mtl，按本车同图集的 paint_rolled_01 兼容重建第 4 区")
        if bronze_layer_default:
            notes.append("Altay Bronze: absent original patina.mtl; initialized layer values with XML weights (static reconstruction)")
        if unpacked_lens:
            lens = "ZUBR flasher" if zubr_lens else "XM1A3 glass" if xm_lens else "MMEV glass"
            notes.append(f"{lens}: Custom RGB and emission alpha, neutral AO and coverage (no packed Diffuse)")
        if wreck_rust_default:
            notes.append("TH4 wreck Rust: initialized layer with source XML weights, scratch_02.mtl unavailable (static reconstruction)")
        if kraken_opaque:
            notes.append("Kraken opaque surface: Opacity=1 with no AlphaTest; ignored packed AO.a for coverage")
        if opaque_grid:
            notes.append("Opaque grille: retained packed AO.a without connecting it to opacity")
        if opaque_hull:
            notes.append("Solid hull: retained packed AO.a without connecting it to opacity")
        if auto_detail is not None:
            notes.append(f"Source AUTO_DET_TILING {orig_size[0]}x{orig_size[1]}: "
                         f"{auto_detail[0]:.6g} x {auto_detail[1]:.6g} before detail-library scaling")
        if camo_mode == "cas":
            notes.append("CAMO_AS_COLOR applied with EIF_SRGBRead check")
        elif camo_mode == "3color":
            notes.append("OEI_CAMO_LAYER 3-color camo applied (CamoColor1/2/3 + ao_D.B mask)")
        if ovr_info is not None and not ovr_info["skip_slot"]:
            notes.append("cosmetic_override applied")
        if host_aps_paint:
            notes.append("Challenger 2: host APS slot 4 paint on paired APS charts (static reconstruction)")
        if btn_aps:
            notes.append("Hades: retain explicit APS black mask and authored base paint")
        if fender_mask is not None:
            notes.append("Hades: match front Gear lips to adjoining ERA paint, retaining Gear details")
        if paint_unified:
            origin = paint_origin or ref_paint_info['source']
            notes.append(f"base paint unified ({origin})")
        if is_wreck and not is_protected_slot:
            notes.append("wreck charring applied (damaged01 + Detail 11)")
        if diffuse_mult_clamped:
            notes.append("normalized anomalous low DiffuseMultiplier (<0.25x) to 1.0")

        spec = ProcessedMaterialSpec(
            key=key,
            source_mtl=mtl_path,
            slot_index=slot_idx,
            material_name=mat_name,
            shader="AT_LayeredPaint",
            textures=tex_files,
            colorspaces=colorspaces,
            ao_strength=ao_influence,
            alpha_mode=alpha_mode,
            alpha_threshold=alpha_thresh,
            double_sided=bool(direct_cloth) or _is_two_sided(mat_el),
            tint_cloudiness=None,
            uv_scroll=None,
            emission_strength=em_strength_val,
            scalar_defaults={
                **emission_params,
                "base_paint_linear": base_paint.tolist(),
                "opaque_grid": opaque_grid,
                "opaque_hull": opaque_hull,
                "raw_diffuse_multiplier": raw_diffuse_mult.tolist(),
                "diffuse_multiplier": diffuse_mult.tolist(),
                "size": list(dragon_preview_size or (w, h)),
                "source_reflection": source_reflection,
            },
            notes=notes,
        )
        if bake_cache is not None and sig:
            bake_cache[sig] = spec
        return spec

    def _process_glass_transparent(
        self,
        key: str,
        mtl_path: str,
        slot_idx: int,
        mat_name: str,
        mat_el: ET.Element,
        asset_plan: ResolvedAssetPlan,
        source_dir: Path,
        textures_out_dir: Path,
        preview_max_res: int | None,
        compress_level: int,
        warnings: list[str],
    ) -> ProcessedMaterialSpec:
        pp_el = mat_el.find("PublicParams")
        pp = pp_el.attrib if pp_el is not None else {}
        tx = self._collect_textures_map(mat_el, asset_plan, source_dir)

        tint = _parse_vec3(pp.get("TintColor"), (0.70116949, 0.70829779, 0.62534475))
        cloudiness = _safe_float(pp.get("TintCloudiness"), 0.05)
        fresnel_bias = min(0.95, max(0.0, _safe_float(pp.get("FresnelBias"), 0.014)))
        fresnel_scale = _safe_float(pp.get("FresnelScale"), 9.7)
        bump_scale = _safe_float(pp.get("BumpScale"), 0.927)
        shininess = _safe_float(mat_el.get("Shininess"), 64.0)
        dif_color = _parse_vec3(mat_el.get("Diffuse"), (1.0, 1.0, 1.0))
        spec_color = _parse_vec3(mat_el.get("Specular"), (1.0, 1.0, 1.0))
        has_diff_map = "%DIFFUSE_MAP" in mat_el.get("StringGenMask", "")

        diff_arr: np.ndarray | None = None
        if "Diffuse" in tx:
            try:
                diff_arr, _ = self._load_dds_array(tx["Diffuse"], source_dir=source_dir, apply_srgb_decode=True)
            except Exception as exc:
                warnings.append(f"[{key}] Glass Diffuse 解码失败: {exc}")

        sp_arr: np.ndarray | None = None
        if "Specular" in tx:
            try:
                sp_arr, _ = self._load_dds_array(tx["Specular"], source_dir=source_dir)
            except Exception as exc:
                warnings.append(f"[{key}] Glass Specular 解码失败: {exc}")

        if diff_arr is not None:
            size = _scaled_size((diff_arr.shape[1], diff_arr.shape[0]), preview_max_res)
            if (diff_arr.shape[1], diff_arr.shape[0]) != size:
                diff_arr = _resize_rgba(diff_arr, size)
        elif sp_arr is not None:
            size = _scaled_size((sp_arr.shape[1], sp_arr.shape[0]), preview_max_res)
        else:
            size = (64, 64)

        w, h = size
        if sp_arr is not None and (sp_arr.shape[1], sp_arr.shape[0]) != size:
            sp_arr = _resize_rgba(sp_arr, size)

        if "Bumpmap" in tx:
            try:
                norm_arr, _ = self._load_dds_array(tx["Bumpmap"], source_dir=source_dir, size=size)
            except Exception:
                norm_arr = np.broadcast_to(np.array([0.5, 0.5, 0.0, 1.0], dtype=np.float32), (h, w, 4)).copy()
        else:
            norm_arr = np.broadcast_to(np.array([0.5, 0.5, 0.0, 1.0], dtype=np.float32), (h, w, 4)).copy()

        alpha_mask = diff_arr[:, :, 3:4] if (has_diff_map and diff_arr is not None) else np.zeros((h, w, 1), dtype=np.float32)
        sheet_params: dict[str, Any] = {}
        # This mirror closes the rangefinder aperture. With zero transmitted
        # tint and full Fresnel bias the cloudiness is not a coverage mask.
        if (slot_idx == 6 and mat_name == "GlassMirror" and asset_plan.mode == "intact"
                and asset_plan.vehicle_tag in {"Type99A_Hull01", "Type99A2_Hull01",
                                               "Type99A2-BTN_Hull01", "Type99A2-140_Hull01"}
                and Path(mtl_path).stem.startswith("type99a_cannon")
                and tx.get("Specular", "").endswith("/glass_lights_atlas_mirror_tint.dds")
                and not np.any(tint) and _safe_float(pp.get("FresnelBias"), 0.0) == 1.0
                and _safe_float(mat_el.get("Opacity"), 0.0) == 1.0):
            sheet_params.update(sheet_opacity=1.0, opaque_mirror=True)
        # This coloured roof lens has a separate emissive mesh. TintCloudiness
        # mixes transmitted and lit tint, not the visibility of the entire mesh.
        # Retain the authored blue RGB in the static thin-sheet approximation.
        if (getattr(asset_plan, "mode", "") == "intact"
                and getattr(asset_plan, "vehicle_tag", "") == "KornetEM_Hull01"
                and getattr(asset_plan, "skin_tag", "") == "KornetEM_Military-Police_Skin_Bundle"
                and slot_idx == 2 and Path(mtl_path).stem == "kornet-em_turret_skin_kornetem_military-police_bp13"
                and tx.get("Diffuse", "").endswith("/military-police_bp13/flasher_2.dds")
                and tx.get("Custom") == tx.get("Specular")
                and "%TINT_COLOR_MAP" in mat_el.get("StringGenMask", "")
                and has_diff_map and diff_arr is not None and sp_arr is not None):
            # glass.cfxb combines CustomMap.rgb with TintColor. The source
            # custom map is sRGB and is shared with the specular texture.
            mapped_tint = tint * np.power(_srgb_to_linear(sp_arr[:, :, :3]), 0.4545)
            color_lin = diff_arr[:, :, :3] * (mapped_tint * (1.0 - alpha_mask) + dif_color * alpha_mask)
            sheet_params["sheet_opacity"] = min(1.0, max(0.0, _safe_float(mat_el.get("Opacity"), 1.0)))
        elif (getattr(asset_plan, "mode", "") == "intact"
              and getattr(asset_plan, "vehicle_tag", "") == "ZUBR-PSP_Hull01"
              and getattr(asset_plan, "skin_tag", "") == "ZUBR-PSP_NGoR_Skin_Bundle"
              and slot_idx == 2 and Path(mtl_path).name == "zubr_spaced_armor_skin_zubr-psp_ngor.mtl"
              and tx.get("Custom") == "objects/vehicles/td/zubr/textures/new/flasher/flasher_2.dds"
              and tx.get("Diffuse") == tx["Custom"] and not has_diff_map and diff_arr is not None
              and "%TINT_COLOR_MAP" in mat_el.get("StringGenMask", "")):
            # Glass.cfxb uses CustomMap RGB to filter the background. Neither
            # its alpha nor zero TintCloudiness is a sheet coverage mask.
            color_lin = tint * np.power(np.clip(diff_arr[:, :, :3], 0.0, 1.0), 0.4545)
            sheet_params.update(enforcer_lens=True, mapped_tint=True,
                                sheet_fresnel_bias=_safe_float(pp.get("FresnelBias"), 1.0))
        elif ("%TINT_COLOR_MAP" in mat_el.get("StringGenMask", "")
                and tx.get("Custom", "") in {
                    "objects/vehicles/textures_universal/glass/glassatlas/glass_lights_atlas_transparent_d.dds",
                    "objects/vehicles/textures_universal/glass/glassatlas/glass_lights_atlas_d.dds"}
                and diff_arr is not None and np.any(tint)):
            # The tint lookup is independent of DIFFUSE_MAP. The first Custom
            # sampler is the colour atlas, not the second sampler's dirt map.
            atlas = diff_arr
            if tx["Custom"] != tx.get("Diffuse"):
                atlas, _ = self._load_dds_array(tx["Custom"], source_dir=source_dir,
                                                size=size, apply_srgb_decode=True)
            mapped = tint * np.power(np.clip(atlas[:, :, :3], 0.0, 1.0), 0.4545)
            color_lin = (diff_arr[:, :, :3] * (mapped * (1 - alpha_mask) + dif_color * alpha_mask)
                         if has_diff_map else mapped)
            sheet_params["mapped_tint"] = True
        elif diff_arr is not None and has_diff_map:
            color_lin = tint[None, None, :] * (1.0 - alpha_mask) + diff_arr[:, :, :3] * dif_color[None, None, :] * alpha_mask
        else:
            color_lin = np.broadcast_to(tint[None, None, :], (h, w, 3)).copy()

        gloss_val = 1.0 - (2.0 / (shininess + 2.0)) ** 0.25
        rough_val = float(np.clip(1.0 - gloss_val, 0.035, 0.98))
        roughness = np.full((h, w), rough_val, dtype=np.float32)
        metallic = np.zeros((h, w), dtype=np.float32)
        ao_map = np.ones((h, w), dtype=np.float32)
        alpha_map = np.ones((h, w), dtype=np.float32)
        normal_map = _compute_dx_normal_with_detail(norm_arr)

        if sp_arr is not None:
            spec_level = np.clip(sp_arr[:, :, 0] * float(spec_color[0]) * 0.5, 0.0, 1.0).astype(np.float32)
        else:
            spec_level = np.full((h, w), 0.5, dtype=np.float32)

        tex_files: dict[str, str] = {}
        colorspaces: dict[str, str] = {}
        png_tasks: list[tuple[Path, np.ndarray, int]] = []

        def write_tex(slot: str, fname: str, data: np.ndarray, cs: str) -> None:
            out_p = (textures_out_dir / fname).resolve()
            png_tasks.append((out_p, data, compress_level))
            tex_files[slot] = str(out_p)
            colorspaces[slot] = cs

        write_tex("base_color", _texture_filename(key, "BaseColor", textures_out_dir), _linear_to_srgb(color_lin), "sRGB")
        write_tex("ao", _texture_filename(key, "AO", textures_out_dir), ao_map, "Non-Color")
        write_tex("metallic", _texture_filename(key, "Metallic", textures_out_dir), metallic, "Non-Color")
        write_tex("roughness", _texture_filename(key, "Roughness", textures_out_dir), roughness, "Non-Color")
        write_tex("alpha", _texture_filename(key, "Alpha", textures_out_dir), alpha_map, "Non-Color")
        write_tex("normal", _texture_filename(key, "Normal", textures_out_dir), normal_map, "Non-Color")
        if sheet_params.get("enforcer_lens") and sp_arr is not None:
            # GLOSS_MAP without DIFFUSE_MAP or TINT_MAP selects SPEC_FROM_TINT_RGB.
            # Store the same half-level convention as the IOR socket in all channels.
            level_rgb = _srgb_to_linear(sp_arr[:, :, :3]) * spec_color * 0.5
            write_tex("specular_level", _texture_filename(key, "SpecularLevel", textures_out_dir),
                      _linear_to_srgb(level_rgb), "sRGB")
        else:
            write_tex("specular_level", _texture_filename(key, "SpecularLevel", textures_out_dir), spec_level, "Non-Color")

        if "Environment" in tx:
            try:
                env_bytes = self.merge_dds_streams(tx["Environment"], source_dir=source_dir)
                eq = self._decode_cubemap_to_equirect(env_bytes)
                if eq is not None:
                    write_tex("environment", _texture_filename(key, "EnvEquirect", textures_out_dir), eq, "sRGB")
            except Exception:
                pass

        _save_png_batch(png_tasks)

        sqrt_b = math.sqrt(fresnel_bias)
        ior = (1.0 + sqrt_b) / max(1.0 - sqrt_b, 1e-4)

        return ProcessedMaterialSpec(
            key=key,
            source_mtl=mtl_path,
            slot_index=slot_idx,
            material_name=mat_name,
            shader="Glass_Transparent",
            textures=tex_files,
            colorspaces=colorspaces,
            ao_strength=0.0,
            alpha_mode="THIN_SHEET",
            alpha_threshold=0.5,
            double_sided=_is_two_sided(mat_el),
            tint_cloudiness=cloudiness,
            uv_scroll=None,
            emission_strength=0.0,
            scalar_defaults={
                "tint_color": tint.tolist(),
                "tint_cloudiness": cloudiness,
                "fresnel_bias": fresnel_bias,
                "fresnel_scale": fresnel_scale,
                "bump_scale": bump_scale,
                "ior": ior,
                "specular_mean": float(spec_color.mean()),
                "has_diffuse_map": has_diff_map,
                **sheet_params,
            },
            notes=[
                "Glass shader mapped to thin-sheet Transparent+Principled blend (alpha kept 1.0); dynamic dirt=0",
                *(["Static coloured lens: source flasher_2 RGB, tint map and MTL opacity; separate glow mesh"]
                  if "sheet_opacity" in sheet_params else []),
                *(["Glass Custom RGB modulates the material tint independently of Diffuse alpha"]
                  if sheet_params.get("mapped_tint") else []),
            ],
        )

    def _apply_oei_custompaint_camo(
        self,
        paint_lin: np.ndarray,
        tx: dict[str, str],
        pp: dict[str, str],
        str_mask: str,
        ovr_info: dict[str, Any] | None,
        source_dir: Path,
        size: tuple[int, int],
        warnings: list[str],
        key: str,
        is_wreck: bool = False,
        is_protected_slot: bool = False,
        damaged_fallback_vp: str = "",
    ) -> np.ndarray:
        """Apply %CAMO_AS_COLOR or 3-color %OEI_CAMO_LAYER camo onto OEI_CustomPaint albedo."""
        camo_mode, camo_vp, camo_colors_3, camo_pp = self._resolve_camo_config(
            tx,
            pp,
            str_mask,
            ovr_info,
            is_wreck=is_wreck,
            is_protected_slot=is_protected_slot,
            damaged_fallback_vp=damaged_fallback_vp,
        )
        if camo_mode == "none" or not camo_vp:
            return paint_lin
        try:
            camo_tex, _ = self._load_dds_array(
                camo_vp,
                source_dir=source_dir,
                apply_srgb_decode=(camo_mode == "cas"),
            )
        except Exception as exc:
            warnings.append(f"[{key}] OEI_CustomPaint 迷彩贴图解码失败 ({camo_vp}): {exc}")
            return paint_lin

        w, h = size
        tu = _safe_float(camo_pp.get("CamoTilingU"), 1.0)
        tv = _safe_float(camo_pp.get("CamoTilingV"), 1.0)
        rot_c = _safe_float(camo_pp.get("CamoRotation"), 0.0)
        u_off = _safe_float(camo_pp.get("CamoUOffset"), 0.0)
        v_off = _safe_float(camo_pp.get("CamoVOffset"), 0.0)
        if abs(tu - 1.0) < 1e-6 and abs(tv - 1.0) < 1e-6 and abs(rot_c) < 1e-6 and abs(u_off) < 1e-6 and abs(v_off) < 1e-6:
            camo_sampled = _resize_rgba(camo_tex, size) if (camo_tex.shape[1], camo_tex.shape[0]) != size else camo_tex
            camo_rgb = camo_sampled[:, :, :3]
        else:
            src_rgb = np.ascontiguousarray(camo_tex[:, :, :3], dtype=np.float32)
            pad = _pad_wrap_1px(src_rgb)
            u_full = (np.arange(w, dtype=np.float32) + 0.5) / w - 0.5
            v_full = (np.arange(h, dtype=np.float32) + 0.5) / h - 0.5
            camo_rgb = self._sample_camo_stripe(src_rgb, pad, u_full, v_full, camo_pp)

        if camo_mode == "cas":
            return camo_rgb
        if camo_mode == "3color" and camo_colors_3 is not None:
            keep_f, col_term = self._apply_three_color_camo_terms(camo_rgb, camo_colors_3)
            return paint_lin * keep_f + col_term
        return paint_lin

    def _vehicle_light_emission(
        self,
        plan: ResolvedAssetPlan,
        mtl_path: str,
        slot: int,
        flags: str,
        textures: dict[str, str],
        source_dir: Path,
        diffuse: np.ndarray,
        is_srgb: bool,
        size: tuple[int, int],
        warnings: list[str],
    ) -> np.ndarray | None:
        """Bake the source Illum.VehicleLight branch before preview downsampling."""
        # Static previews have no runtime ToggleLight uniform. Restrict the
        # active state to verified material/atlas pairs and authored ID bits.
        if plan.mode != "intact" or "VEHICLE_LIGHT" not in flags.split("%"):
            return None
        atlas = "objects/vehicles/textures_universal/glass/glassatlas/glass_lights_atlas_"
        flasher = "objects/vehicles/td/zubr/textures/new/flasher/"
        if ((plan.vehicle_tag, slot) in {("BMT-72-140_Hull01", 0), ("Object292_Hull01", 7)}
                and "_spaced_armor" in Path(mtl_path).stem.lower()
                and textures.get("Diffuse") == atlas + "d.dds"
                and textures.get("LayerIndices") == atlas + "id.dds"):
            light_bits = 8
        elif (plan.vehicle_tag == "KornetEM_Hull01" and slot == 3
              and plan.skin_tag == "KornetEM_Military-Police_Skin_Bundle"
              and Path(mtl_path).stem.lower() == "kornet-em_turret_skin_kornetem_military-police_bp13"
              and textures.get("Diffuse") == flasher + "flasher_1.dds"
              and textures.get("LayerIndices") == flasher + "id.dds"):
            # Both halves of the blue beacon, shown simultaneously at rest.
            # This Illum variant also sets ALPHAGLOW, but has no GlowAmount.
            light_bits = 1 | 2
        else:
            return None
        try:
            indices, _ = self._load_dds_array(textures["LayerIndices"], source_dir=source_dir)
        except (ValueError, OSError) as exc:
            warnings.append(f"[{mtl_path}] VehicleLight mask unavailable: {exc}")
            return None
        ids = np.rint(indices[:, :, 0] * 255.0).astype(np.uint8)
        mask = _resize_rgba(((ids & light_bits) != 0).astype(np.float32),
                            (diffuse.shape[1], diffuse.shape[0]), nearest=True)
        rgb = diffuse[:, :, :3]
        linear = _srgb_to_linear(rgb) if is_srgb else rgb
        emitted = linear * (diffuse[:, :, 3] * mask)[:, :, None]
        if (emitted.shape[1], emitted.shape[0]) != size:
            emitted = (cv2.resize(emitted, size, interpolation=cv2.INTER_AREA)
                       if cv2 is not None else _resize_rgba(emitted, size))
        return _linear_to_srgb(emitted)

    def _process_standard_material(
        self,
        key: str,
        mtl_path: str,
        slot_idx: int,
        mat_name: str,
        src_shader: str,
        mat_el: ET.Element,
        asset_plan: ResolvedAssetPlan,
        source_dir: Path,
        textures_out_dir: Path,
        preview_max_res: int | None,
        compress_level: int,
        warnings: list[str],
        ref_paint_info: dict[str, Any] | None = None,
        flag_diffuse_override: str | None = None,
    ) -> ProcessedMaterialSpec:
        pp_el = mat_el.find("PublicParams")
        pp = pp_el.attrib if pp_el is not None else {}
        tx = self._collect_textures_map(mat_el, asset_plan, source_dir)
        str_mask = mat_el.get("StringGenMask", "")
        dif_color = _parse_vec3(mat_el.get("Diffuse"), (1.0, 1.0, 1.0))
        spec_color = _parse_vec3(mat_el.get("Specular"), (1.0, 1.0, 1.0))
        opacity = _safe_float(mat_el.get("Opacity"), 1.0)
        glow_amount = _safe_float(mat_el.get("GlowAmount"), 0.0)
        is_alphaglow = "ALPHAGLOW" in str_mask
        emissive_color = _parse_vec3(mat_el.get("Emissive"), (0.0, 0.0, 0.0))
        is_illum_emissive = src_shader == "Illum" and not is_alphaglow and float(emissive_color.max()) > 0.0
        is_geometry_beam = src_shader == "GeometryBeam"
        is_decal = "decal" in mat_name.lower()
        is_wreck = self._is_wreck_mode(asset_plan)
        is_protected_slot = self._is_cosmetic_protected_slot(mat_name)
        mtl_norm = _norm_virtual(mtl_path)
        # The generic flag MTL uses a grey test diffuse. Replace only flagA's
        # cloth input, never the shared test image globally or the pole slots.
        flag_image = None
        if (not is_wreck and mtl_norm == "objects/vehicles/vehicles_common/flags/flags.mtl"
                and slot_idx == 1 and mat_name.lower() == "cloth" and src_shader.lower() == "at_singlelayer"):
            flag_image = flag_diffuse_override or (getattr(asset_plan, "cosmetic_override", None) or {}).get("static_flag_diffuse")
            if flag_image:
                tx = dict(tx, Diffuse=flag_image)
        is_damaged_mtl = ("_damaged" in mtl_norm) or Path(mtl_norm).stem.lower().endswith("damaged")
        is_universal_mtl = any(tok in mtl_norm for tok in ("vehicles_common/", "universalprops/", "textures_universal/"))
        force_wreck_char = is_wreck and (not is_protected_slot) and (not is_universal_mtl) and (not is_alphaglow) and (not is_decal)
        damaged_fallback_vp = (
            _WRECK_DAMAGED_TEX
            if (force_wreck_char and self._exists_virtual(_WRECK_DAMAGED_TEX, source_dir=source_dir))
            else ""
        )

        is_layered_fallback = (mat_el.get("Shader") or "").strip().lower() == "at_layeredpaint"
        if is_layered_fallback:
            dif_color = self._authored_material_color(mat_el)
        is_oei_custompaint = src_shader.lower() == "oei_custompaint" or is_layered_fallback
        ovr_info = self._extract_cosmetic_override(asset_plan, mtl_path, mat_name, source_dir) if is_oei_custompaint else None
        paint_unified = False
        if force_wreck_char and is_oei_custompaint:
            dif_color = np.clip(np.minimum(dif_color, _WRECK_CHARRED_LINEAR), 0.025, None).astype(np.float32)
        elif is_oei_custompaint:
            if ovr_info is not None and not ovr_info["skip_slot"] and ovr_info["base_paint_lin"] is not None:
                dif_color = ovr_info["base_paint_lin"]
            elif self._should_unify_slot_paint(mtl_path, mat_name, dif_color, ref_paint_info, ovr_info):
                assert ref_paint_info is not None
                dif_color = ref_paint_info["lin"]
                paint_unified = True

        if is_layered_fallback and "DiffuseMultiplier" in pp:
            raw_dm = _parse_vec3(pp.get("DiffuseMultiplier"), (1.0, 1.0, 1.0))
            if not np.allclose(raw_dm, 1.0, atol=1e-4):
                dm_ratio = raw_dm / np.float32(CRYENGINE_DIFFUSE_MULT_REF)
                if (not is_wreck) and (not is_protected_slot) and float(dm_ratio.max()) < _MIN_INTACT_DIFFUSE_MULT_RATIO:
                    dm_ratio = np.ones(3, dtype=np.float32)
                elif not is_wreck:
                    dm_ratio = np.clip(dm_ratio, 0.25, 3.0)
                dif_color = dif_color * dm_ratio

        diff_arr: np.ndarray | None = None
        diff_is_srgb = True
        if "Diffuse" in tx:
            try:
                diff_arr, diff_meta = self._load_dds_array(tx["Diffuse"], source_dir=source_dir, apply_srgb_decode=False)
                diff_is_srgb = bool(diff_meta.get("is_srgb", True))
            except Exception as exc:
                warnings.append(f"[{key}] Diffuse 解码失败 ({tx['Diffuse']}): {exc}")

        sp_arr: np.ndarray | None = None
        if "Specular" in tx:
            try:
                sp_arr, _ = self._load_dds_array(tx["Specular"], source_dir=source_dir)
            except Exception as exc:
                warnings.append(f"[{key}] Specular 解码失败 ({tx['Specular']}): {exc}")

        vehicle_light = None
        light_strength = max(0.0, _safe_float(pp.get("VehicleLightBrightness"), 0.0))
        if diff_arr is not None:
            size = _scaled_size((diff_arr.shape[1], diff_arr.shape[0]), preview_max_res)
            if light_strength and src_shader.lower() == "illum":
                vehicle_light = self._vehicle_light_emission(
                    asset_plan, mtl_path, slot_idx, str_mask, tx, source_dir,
                    diff_arr, diff_is_srgb, size, warnings,
                )
            if (diff_arr.shape[1], diff_arr.shape[0]) != size:
                diff_arr = _resize_rgba(diff_arr, size)
        elif sp_arr is not None:
            size = _scaled_size((sp_arr.shape[1], sp_arr.shape[0]), preview_max_res)
        elif (is_oei_custompaint and "%CAMO_AS_COLOR" in str_mask and
              (getattr(asset_plan, "vehicle_tag", ""), is_wreck, Path(mtl_norm).name, slot_idx, tx.get("Custom")) in {
                  ("M1A2_Hull01", False, "m1a2_spaced_armor_skin_m1a2-sep-v2_polish-independence-day-2023.mtl",
                   4, "objects/vehicles/mbt/m1a2/textures/polish independence day 2023/m1a2c_sep_aps_m1a2c_basecolor.dds"),
                  ("Leopard-Cockerill_Hull01", True, "leopard-cockerill_turret_damaged.mtl",
                   0, "textures/layered_lib/damaged01.dds"),
              }):
            # The fallback paint pass has no Diffuse or Specular to size
            # itself from, but it does sample this full-size colour chart.
            try:
                chart, _ = self._load_dds_array(tx["Custom"], source_dir=source_dir, apply_srgb_decode=True)
                size = _scaled_size((chart.shape[1], chart.shape[0]), preview_max_res)
                del chart
            except Exception as exc:
                size = (16, 16)
                warnings.append(f"[{key}] Custom 图集无法确定分辨率 ({tx['Custom']}): {exc}")
        else:
            size = (16, 16)

        w, h = size
        if sp_arr is not None and (sp_arr.shape[1], sp_arr.shape[0]) != size:
            sp_arr = _resize_rgba(sp_arr, size)

        if "Bumpmap" in tx:
            try:
                norm_arr, _ = self._load_dds_array(tx["Bumpmap"], source_dir=source_dir, size=size)
            except Exception:
                norm_arr = np.broadcast_to(np.array([0.5, 0.5, 0.0, 1.0], dtype=np.float32), (h, w, 4)).copy()
        else:
            norm_arr = np.broadcast_to(np.array([0.5, 0.5, 0.0, 1.0], dtype=np.float32), (h, w, 4)).copy()

        # BaseColor computation (guard Diffuse=0,0,0 on OEI_CustomPaint + wreck charring)
        eff_dif_color = dif_color
        if is_oei_custompaint and (not force_wreck_char) and float(dif_color.max()) <= 1e-4:
            eff_dif_color = (
                np.ones(3, dtype=np.float32)
                if (diff_arr is not None and not is_layered_fallback)
                else np.array([0.22, 0.22, 0.22], dtype=np.float32)
            )

        # This Illum texture is white with a dithered alpha, not a painted
        # decal. The shared frag pass multiplies its RGB by MatDifColor.
        # Keep the original alpha/threshold and never mutate the DDS cache.
        dark_liner = (
            not is_wreck and getattr(asset_plan, "vehicle_tag", "") == "T-14-152_Hull01"
            and getattr(asset_plan, "skin_tag", "") in (
                "T-14-152_Koschei_Skin_Bundle", "T-14-152_OKOK_Skin_Bundle")
            and mtl_norm == "objects/vehicles/mbt/t-14armata/materials/skin_t-14-152_koschei_bp13/turret_multi.mtl"
            and slot_idx == 1 and mat_name == "InearDark" and src_shader == "Illum"
            and not str_mask and not np.any(dif_color) and not np.any(emissive_color)
            and tx.get("Diffuse") == ("objects/vehicles/mbt/t-14armata/textures/skin_koschei/"
                                      "_custom/turretdark/turretineardark_dither_alpha.dds")
            and diff_arr is not None and np.all(diff_arr[:, :, :3] >= 1.0 - 1e-5)
        )
        # Vanguard uses the same neutral atlas for blue strips and amber visors.
        # Illum.CalcAlphaGlow and fraglib both multiply by MatDifColor.
        # PL-01 calls its strip "ERA Broken", so use the resource, not slot names.
        vanguard_glow = (
            not is_wreck and src_shader == "Illum" and is_alphaglow
            and tx.get("Diffuse") == "objects/vehicles/mbt/cattb/textures/new/th4/glow01.dds"
            and getattr(asset_plan, "skin_tag", "") in (
                "CATTB_TH04_Skin_Bundle", "M48-GAU-8_TH04_Skin_Bundle",
                "Object490_TH04_Skin_Bundle", "PL-01_TH04_Skin_Bundle",
            )
            and diff_arr is not None
        )
        # BP5 uses a coloured atlas. Only the non-unit Diffuse slots need
        # attenuation. Hunter's cannon light lives outside the main BP5 MTL.
        enigma_glow = (
            not is_wreck and src_shader == "Illum" and is_alphaglow
            and tx.get("Diffuse") == "objects/vehicles/mbt/type10/textures/new/bp5/stripes_d.dds"
            and getattr(asset_plan, "skin_tag", "") in (
                "Type10_BattlePass05_Skin_Bundle", "NGAFV_BattlePass05_Skin_Bundle",
                "SBS-Pindad_BattlePass05_Skin_Bundle", "Seongun-915_BattlePass05_Skin_Bundle",
                "Type74_BattlePass05_Skin_Bundle",
            )
            and diff_arr is not None and np.any(dif_color != 1.0)
        )
        # Illum.CalcAlphaGlow applies MatDifColor regardless of atlas or bundle.
        # VEHICLE_LIGHT uses its own toggle/brightness and layer-index mask.
        tinted_glow = (
            not is_wreck and src_shader == "Illum" and is_alphaglow
            and "VEHICLE_LIGHT" not in str_mask and glow_amount > 0.0
            and diff_arr is not None and np.any(dif_color != 1.0)
        )
        obsidian_optic = (
            asset_plan.mode == "intact" and asset_plan.vehicle_tag == "ZTZ-20_Hull01"
            and asset_plan.skin_tag == "ZTZ-20_ObsidianBlade_Skin_Bundle"
            and key == "ztz-20_skinosidianblade_hull__0__slot_0" and tinted_glow
        )
        if diff_arr is not None:
            if tinted_glow:
                # The optic's DXT1 noise map has EIF_SRGBRead clear. Both
                # diffuse and the common glow pass use this linear sample.
                rgb = diff_arr[:, :, :3]
                if not obsidian_optic or diff_is_srgb:
                    rgb = _srgb_to_linear(rgb)
                base_srgb = _linear_to_srgb(rgb * dif_color)
            elif dark_liner:
                base_srgb = np.zeros((h, w, 3), dtype=np.float32)
            elif is_alphaglow or flag_image:
                base_srgb = np.clip(diff_arr[:, :, :3], 0.0, 1.0).astype(np.float32)
            elif is_oei_custompaint:
                if is_layered_fallback:
                    paint_lin = np.broadcast_to(eff_dif_color[None, None, :], (h, w, 3)).copy()
                else:
                    rgb_lin = _srgb_to_linear(diff_arr[:, :, :3]) if diff_is_srgb else diff_arr[:, :, :3]
                    paint_lin = rgb_lin * eff_dif_color[None, None, :]
                paint_lin = self._apply_oei_custompaint_camo(
                    paint_lin,
                    tx,
                    pp,
                    str_mask,
                    ovr_info,
                    source_dir,
                    size,
                    warnings,
                    key,
                    is_wreck=force_wreck_char,
                    is_protected_slot=is_protected_slot,
                    damaged_fallback_vp=damaged_fallback_vp,
                )
                if force_wreck_char:
                    paint_lin, norm_arr = self._apply_wreck_detail11_to_standard(paint_lin, norm_arr, source_dir)
                base_srgb = _linear_to_srgb(paint_lin)
            elif float(dif_color.max()) <= 1e-4:
                # Some Decal/Illum materials leave Diffuse="0,0,0" in MTL while using painted texture RGB
                base_srgb = np.clip(diff_arr[:, :, :3], 0.0, 1.0).astype(np.float32)
            else:
                rgb_lin = _srgb_to_linear(diff_arr[:, :, :3]) if diff_is_srgb else diff_arr[:, :, :3]
                base_srgb = _linear_to_srgb(rgb_lin * dif_color[None, None, :])
        elif is_oei_custompaint:
            paint_lin = np.broadcast_to(eff_dif_color[None, None, :], (h, w, 3)).copy()
            paint_lin = self._apply_oei_custompaint_camo(
                paint_lin,
                tx,
                pp,
                str_mask,
                ovr_info,
                source_dir,
                size,
                warnings,
                key,
                is_wreck=force_wreck_char,
                is_protected_slot=is_protected_slot,
                damaged_fallback_vp=damaged_fallback_vp,
            )
            if force_wreck_char:
                paint_lin, norm_arr = self._apply_wreck_detail11_to_standard(paint_lin, norm_arr, source_dir)
            base_srgb = _linear_to_srgb(paint_lin)
        else:
            base_srgb = np.broadcast_to(_linear_to_srgb(dif_color)[None, None, :], (h, w, 3)).copy()

        if force_wreck_char and (not is_oei_custompaint) and (not is_damaged_mtl):
            char_lin = np.minimum(_srgb_to_linear(base_srgb) * np.float32(0.35), _WRECK_CHARRED_LINEAR * np.float32(1.4))
            char_lin = np.maximum(char_lin, np.float32(0.015))
            char_lin, norm_arr = self._apply_wreck_detail11_to_standard(char_lin, norm_arr, source_dir)
            base_srgb = _linear_to_srgb(char_lin)

        # Roughness & SpecularLevel
        spec_level: np.ndarray | None = None
        if sp_arr is not None:
            gloss_b = _safe_float(pp.get("GlossMapChannelB"), 0.0)
            blue = 1.0 - gloss_b + gloss_b * sp_arr[:, :, 2]
            gloss = sp_arr[:, :, 3] * blue
            if src_shader.lower() == "illum" and "%GLOSS_MAP" in str_mask:
                # CommonZPass.GetSurfaceGloss starts with MatSpecColor.w.
                # Only SPECULARPOW_GLOSSALPHA multiplies that limit by A.
                # Preserve rougher existing texels outside that permutation.
                strength = _safe_float(mat_el.get("Shininess"), 255.0) / 255.0
                if 0.0 <= strength < 1.0:
                    if "%SPECULARPOW_GLOSSALPHA" in str_mask:
                        gloss = gloss * strength
                    else:
                        gloss = np.minimum(gloss, blue * strength)
            roughness = np.clip(1.0 - gloss, 0.035, 0.98).astype(np.float32)
            if any(k in pp for k in ("SpecMapChannelR", "SpecMapChannelG", "SpecMapChannelB")):
                ch_weights = np.array([
                    _safe_float(pp.get("SpecMapChannelR"), 0.0),
                    _safe_float(pp.get("SpecMapChannelG"), 0.0),
                    _safe_float(pp.get("SpecMapChannelB"), 0.0),
                ], dtype=np.float32)
                picked = np.clip((sp_arr[:, :, :3] * ch_weights[None, None, :]).sum(axis=2), 0.0, 1.0)
                mix_w = float(np.clip(ch_weights.sum(), 0.0, 1.0))
                spec_rgb = sp_arr[:, :, :3] * (1.0 - mix_w) + picked[:, :, None] * mix_w
                f0 = (spec_rgb * spec_color[None, None, :]).mean(axis=2)
                spec_level = np.clip(f0 / 0.08, 0.0, 1.0).astype(np.float32)
        elif mat_el.get("Shininess") is not None:
            shin = _safe_float(mat_el.get("Shininess"), 32.0)
            gloss_val = 1.0 - (2.0 / (shin + 2.0)) ** 0.25
            roughness = np.full((h, w), float(np.clip(1.0 - gloss_val, 0.06, 0.98)), dtype=np.float32)
        else:
            roughness = np.full((h, w), 0.5, dtype=np.float32)

        metallic = np.zeros((h, w), dtype=np.float32)
        if is_layered_fallback and diff_arr is not None:
            ao_map = np.clip(diff_arr[:, :, 0], 0.0, 1.0).astype(np.float32)
        else:
            ao_map = np.ones((h, w), dtype=np.float32)
        normal_map = _compute_dx_normal_with_detail(norm_arr)

        # Alpha mode handling (distinguish ALPHAGLOW emission coverage vs decal cutout vs opacity)
        alpha_test_attr = mat_el.get("AlphaTest")
        alpha_thresh = _safe_float(alpha_test_attr, 0.5)
        # The three Puma hulls author a scalar opacity independently of the
        # missing shared diffuse. Keep the warning and the material's own tint.
        puma_glass = (
            diff_arr is None and src_shader == "Illum" and not is_alphaglow
            and getattr(asset_plan, "mode", "") == "intact"
            and getattr(asset_plan, "vehicle_tag", "") == "Puma_Hull01"
            and slot_idx == 6 and mat_name == "Glass Clear"
            and mtl_norm.startswith("objects/vehicles/afv/puma/")
            and tx.get("Diffuse") == "objects/vehicles/mbt/m60tsabra/textures/m60tsabra_glass_d.dds"
            and alpha_test_attr is None and 0.0 < opacity < 1.0
        )
        is_decal = "decal" in mat_name.lower()
        alpha_mode: Literal["OPAQUE", "CLIP", "BLEND", "THIN_SHEET"] = "OPAQUE"

        if is_alphaglow and diff_arr is not None:
            low_name = mat_name.lower()
            if low_name in ("fire", "rotators", "stripes"):
                alpha_map = np.clip(diff_arr[:, :, 3] * opacity, 0.0, 1.0).astype(np.float32)
                alpha_mode = "BLEND"
            else:
                alpha_map = np.ones((h, w), dtype=np.float32)
                alpha_mode = "OPAQUE"
        elif (alpha_test_attr is not None and alpha_thresh > 0.0) or (is_decal and diff_arr is not None and float(diff_arr[:, :, 3].min()) < 0.99):
            alpha_map = diff_arr[:, :, 3] if diff_arr is not None else np.ones((h, w), dtype=np.float32)
            alpha_mode = "CLIP"
            if alpha_test_attr is None:
                alpha_thresh = 0.38
        elif is_geometry_beam and diff_arr is not None:
            alpha_map = np.clip(diff_arr[:, :, 3] * opacity, 0.0, 1.0).astype(np.float32)
            alpha_mode = "BLEND"
        elif puma_glass:
            alpha_map = np.full((h, w), opacity, dtype=np.float32)
            alpha_mode = "BLEND"
        elif opacity < 0.999 and diff_arr is not None and float(diff_arr[:, :, 3].min()) < 0.99:
            alpha_map = np.clip(diff_arr[:, :, 3] * opacity, 0.0, 1.0).astype(np.float32)
            alpha_mode = "BLEND"
        else:
            alpha_map = np.ones((h, w), dtype=np.float32)

        tex_files: dict[str, str] = {}
        colorspaces: dict[str, str] = {}
        png_tasks: list[tuple[Path, np.ndarray, int]] = []

        def write_tex(slot: str, fname: str, data: np.ndarray, cs: str) -> None:
            out_p = (textures_out_dir / fname).resolve()
            png_tasks.append((out_p, data, compress_level))
            tex_files[slot] = str(out_p)
            colorspaces[slot] = cs

        write_tex("base_color", _texture_filename(key, "BaseColor", textures_out_dir), base_srgb, "sRGB")
        write_tex("ao", _texture_filename(key, "AO", textures_out_dir), ao_map, "Non-Color")
        write_tex("metallic", _texture_filename(key, "Metallic", textures_out_dir), metallic, "Non-Color")
        write_tex("roughness", _texture_filename(key, "Roughness", textures_out_dir), roughness, "Non-Color")
        write_tex("alpha", _texture_filename(key, "Alpha", textures_out_dir), alpha_map, "Non-Color")
        write_tex("normal", _texture_filename(key, "Normal", textures_out_dir), normal_map, "Non-Color")
        # Illum with MTL_FLAG_ADDITIVE. Diffuse alpha controls the added
        # light, not coverage of the surface below. Rotators uses ALPHAGLOW.
        lava = (asset_plan.mode == "intact" and asset_plan.vehicle_tag == "Leclerc-Termi_Hull01"
                and asset_plan.skin_tag == "Leclerc-Termi_S7TH_Skin_Bundle" and key in {
                    "leclerc_t4_ash_wraith__2__Tubes",
                    "leclerc_spaced_armor_skin_leclerc-termi_s7th__2__Cage",
                } and src_shader == "Illum" and "%VERTCOLORS" in mat_el.get("StringGenMask", "")
                and bool(_safe_int(mat_el.get("MtlFlags"), 0) & 4) and alpha_mode == "BLEND")
        # S7TH particle atlases and the deformation map are separate from PBR.
        if lava and key == "leclerc_t4_ash_wraith__2__Tubes":
            profile = Path(__file__).resolve().parents[1] / "data" / "hellbeast.json"
            for slot, path in json.loads(profile.read_text(encoding="utf8"))["textures"].items():
                try:
                    rgba, meta = self._load_dds_array(path, source_dir=source_dir, apply_srgb_decode=False)
                    # The firepieces SRV is BC3_UNORM. Only the separate
                    # trianglefire, glow and spark maps request sRGB reads.
                    cs = "sRGB" if meta["is_srgb"] else "Non-Color"
                    write_tex("fx_" + slot, f"Hellbeast_{slot}.png", rgba, cs)
                except (ValueError, OSError) as exc:
                    warnings.append(f"Hellbeast particle texture unavailable: {path}: {exc}")
        if obsidian_optic:
            if not np.any(spec_color) and sp_arr is None:
                spec_level = np.zeros((h, w), dtype=np.float32)
            profile = Path(__file__).resolve().parents[1] / "data" / "obsidian_blade.json"
            for slot, path in json.loads(profile.read_text(encoding="utf8"))["textures"].items():
                try:
                    rgba, _ = self._load_dds_array(path, source_dir=source_dir, apply_srgb_decode=False)
                    cs = "Non-Color" if slot in {"heat", "noise"} else "sRGB"
                    write_tex("fx_" + slot, f"Obsidian_{slot}.png", rgba, cs)
                except (ValueError, OSError) as exc:
                    warnings.append(f"Obsidian particle texture unavailable: {path}: {exc}")
        if spec_level is not None:
            write_tex("specular_level", _texture_filename(key, "SpecularLevel", textures_out_dir), spec_level, "Non-Color")
            if obsidian_optic and not np.any(spec_color) and sp_arr is None:
                # Both Blender's IOR Level and glTF's specular weight are
                # exactly zero here, so the preview can reuse this map.
                tex_files["coating_specular"] = tex_files["specular_level"]
                colorspaces["coating_specular"] = "Non-Color"

        if vehicle_light is not None:
            write_tex("emission", _texture_filename(key, "VehicleLight", textures_out_dir), vehicle_light, "sRGB")
        elif is_alphaglow and (not is_wreck) and diff_arr is not None:
            source_rgba = np.clip(diff_arr, 0.0, 1.0)
            if tinted_glow:
                source_rgba[:, :, :3] = base_srgb
            write_tex("emission", _texture_filename(key, "SourceRGBA", textures_out_dir), source_rgba, "sRGB")
        elif (is_illum_emissive or is_geometry_beam) and not is_wreck:
            # Illum frag_ambient adds MatEmissiveColor before diffuse-map and
            # material multiplication. It is not ALPHAGLOW and must not use
            # atlas alpha as an emission-strength multiplier.
            tint = emissive_color if is_illum_emissive else np.ones(3, dtype=np.float32)
            emission_rgb = _linear_to_srgb(_srgb_to_linear(base_srgb) * tint)
            if is_geometry_beam and diff_arr is not None:
                emission_rgb = np.concatenate([emission_rgb, diff_arr[:, :, 3:4]], axis=2)
            write_tex("emission", _texture_filename(key, "EmissionColor", textures_out_dir), emission_rgb, "sRGB")

        beam_noise_size = None
        if is_geometry_beam and "%NOISE" in str_mask:
            noise_data = self._read_virtual_bytes("engineassets/textures/noise3d.dds", source_dir=source_dir)
            if noise_data:
                try:
                    atlas, beam_noise_size = _a8_volume_atlas(noise_data)
                    write_tex("beam_noise", _texture_filename(key, "SourceNoise3D", textures_out_dir), atlas, "Non-Color")
                except ValueError as exc:
                    warnings.append(f"[{key}] GeometryBeam source noise unsupported: {exc}")
        _save_png_batch(png_tasks)

        uv_scroll = self._extract_texmod_scroll(mat_el)
        if obsidian_optic and uv_scroll:
            mod = next(x for x in mat_el.iter("TexMod") if x.get("TexMod_UOscillatorType") == "2")
            uv_scroll["tile"] = [_safe_float(mod.get("Tile" + ch), 1.0) for ch in "UV"]
        notes = [f"Standard/Illum shader={src_shader}"]
        if obsidian_optic:
            notes.append(f"Obsidian optics: EIF_SRGBRead={int(diff_is_srgb)}; source Specular={spec_color.tolist()}")
        if vanguard_glow:
            notes.append("Vanguard: BaseColor and ALPHAGLOW RGB multiplied by linear MTL Diffuse")
        if enigma_glow:
            notes.append("Enigma Unit: BaseColor and ALPHAGLOW RGB multiplied by linear MTL Diffuse")
        if tinted_glow and not (vanguard_glow or enigma_glow):
            notes.append("Illum: BaseColor and ALPHAGLOW RGB multiplied by linear MTL Diffuse")
        if puma_glass:
            notes.append("Puma: MTL opacity with unit texture coverage (diffuse unavailable)")
        if dark_liner:
            notes.append("InearDark: authored black Illum tint with original dither coverage")
        if vehicle_light is not None:
            notes.append("Illum.VehicleLight: static active IDs, atlas RGB × alpha × LayerIndices mask")
            emission_mode, strength = "vehicle_light", light_strength
        elif is_geometry_beam:
            emission_mode = "geometry_beam"
            strength = (max(0.0, float(glow_amount)) if is_alphaglow
                        else _safe_float(pp.get("FinalMultiplier"), 1.0))
        elif is_illum_emissive:
            emission_mode, strength = "material_emissive", 1.0
        elif is_alphaglow:
            emission_mode, strength = "alpha_glow", max(0.0, float(glow_amount))
        else:
            emission_mode, strength = "none", 0.0
        if is_alphaglow and not is_wreck and vehicle_light is None:
            notes.append("ALPHAGLOW SourceRGBA exported for emission coverage (kept separate from armor alpha)")
        if paint_unified:
            notes.append(f"base paint unified ({ref_paint_info['source']})")
        if force_wreck_char:
            notes.append("wreck charring applied (Detail 11)")

        return ProcessedMaterialSpec(
            key=key,
            source_mtl=mtl_path,
            slot_index=slot_idx,
            material_name=mat_name,
            shader=src_shader or "Illum",
            textures=tex_files,
            colorspaces=colorspaces,
            ao_strength=0.0,
            alpha_mode=alpha_mode,
            alpha_threshold=alpha_thresh,
            double_sided=_is_two_sided(mat_el),
            tint_cloudiness=None,
            uv_scroll=uv_scroll,
            emission_strength=strength if not is_wreck else 0.0,
            scalar_defaults={
                "diffuse_linear": dif_color.tolist(),
                "specular_linear": spec_color.tolist(),
                "opacity": opacity,
                "glow_amount": glow_amount,
                **({"s7th_additive": True} if lava else {}),
                "emission_mode": emission_mode,
                "beam_view_dependency": _safe_float(pp.get("viewDependencyFactor"), 1.0),
                "beam_fading": _safe_float(pp.get("fadingFeaturing"), 1.0),
                "beam_ambient": _safe_float(pp.get("AmbStrength"), 0.0),
                "beam_noise_size": beam_noise_size,
            },
            notes=notes,
        )

    def process_materials(
        self,
        asset_plan: ResolvedAssetPlan,
        source_dir: Path,
        textures_out_dir: Path,
        preview_max_res: int | None = None,
    ) -> TexturePipelineResult:
        """Parse all .mtl files in asset_plan, execute layered/lens/illum synthesis, and write textures."""
        pipeline = self
        warnings: list[str] = []
        if (asset_plan.mode == "intact" and asset_plan.vehicle_tag == "ZTQ-15_Hull01"
                and asset_plan.skin_tag == "ZTQ-15_CNAA2021_Skin_Bundle" and self._pak_repo is not None):
            from .electra_sources import awakening_atlases
            # Keep regional DDS bytes and texture caches local to this bake.
            pipeline = TexturePipeline(self._pak_repo)
            pipeline._detail_lib = self._detail_lib
            pipeline._regional_dds = awakening_atlases(self._pak_repo, warnings)
        return pipeline._bake_materials(asset_plan, source_dir, textures_out_dir, preview_max_res, warnings)

    def _bake_materials(
        self, asset_plan: ResolvedAssetPlan, source_dir: Path, textures_out_dir: Path,
        preview_max_res: int | None, warnings: list[str],
    ) -> TexturePipelineResult:
        source_dir = Path(source_dir)
        textures_out_dir = Path(textures_out_dir)
        textures_out_dir.mkdir(parents=True, exist_ok=True)

        compress_level = 1
        materials: dict[str, ProcessedMaterialSpec] = {}
        mtl_slot_map: dict[str, list[str]] = {}

        used_stems: dict[str, str] = {}
        bake_cache: dict[str, ProcessedMaterialSpec] = {}

        self._cache_active = True
        try:
            ref_paint_info = self._compute_vehicle_ref_paint(asset_plan, source_dir)
            for raw_mtl in getattr(asset_plan, "material_files", []) or []:
                mtl_vp = _norm_virtual(raw_mtl)
                if not mtl_vp or mtl_vp in mtl_slot_map:
                    continue

                root = self._load_material_xml(mtl_vp, source_dir=source_dir,
                    restore_skin=getattr(asset_plan, "mode", "") == "intact")
                if root is None:
                    warnings.append(f"无法读取或解析材质文件: {mtl_vp}")
                    mtl_slot_map[mtl_vp] = []
                    continue

                stem = _sanitize_name(Path(mtl_vp).stem)
                if stem in used_stems and used_stems[stem] != mtl_vp:
                    stem = _sanitize_name(f"{Path(mtl_vp).parent.name}_{stem}")
                used_stems[stem] = mtl_vp

                sub_mats = root.findall("./SubMaterials/Material")
                mat_elements = sub_mats if sub_mats else [root]
                slot_keys: list[str] = []

                for slot_idx, mat_el in enumerate(mat_elements):
                    # The A hull's 48 side-panel faces use slot 6 with the
                    # same paint chart as slot 0. The AB skin tables label
                    # slot 6 as glass, but the A mesh still uses these UVs.
                    if (slot_idx == 6 and getattr(asset_plan, "vehicle_tag", "") == "T-72A_Hull01"
                            and asset_plan.mode == "intact"
                            and mat_el.get("Name") in {"Rubber_Hull", "Glass Clear"}
                            and mat_elements[0].get("Name") == "Hull"
                            and mat_elements[0].get("Shader") == "AT_LayeredPaint"):
                        base = "objects/vehicles/mbt/t-72b/materials/t-72a/base/t-72b_hull.mtl"
                        if (mtl_vp == asset_plan.palette_overrides.get(base, base)
                                and asset_plan.skin_tag in {"__default__", "T-72A_PromoOtr_Skin_Bundle",
                                                           "T-72A_Snow_Skin_Bundle", "T-72A_RUAN18_Skin_Bundle"}
                                and any(p.visible and p.source_path.endswith("/t-72a_detachparts01_hull.cgf")
                                        for p in asset_plan.parts)):
                            key = f"{stem}__6__Rubber_Hull"
                            materials[key] = self._clone_material_spec(
                                materials[slot_keys[0]], key, mtl_vp, 6, "Rubber_Hull", textures_out_dir)
                            slot_keys.append(key)
                            continue
                    if ((getattr(asset_plan, "vehicle_tag", ""), slot_idx) in {
                            ("Taifun_Hull01", 9), ("BMP-2_Hull01", 5), ("BMD-2_Hull01", 5),
                            ("VBL-TOW_Hull01", 4), ("VBL-TOW_Hull01", 9), ("Type59-IIA_Hull01", 0),
                            ("Type69_Hull01", 0), ("Type59_Hull01", 0),
                            ("BWP-1_Hull01", 8), ("BMP-1_Hull01", 5), ("Magach-5_Hull01", 0),
                            ("OF-40_Hull01", 4),
                            ("T-72A_Hull01", 1), ("Magach-6B_Hull01", 0)}
                            or (slot_idx == 1 and getattr(asset_plan, "vehicle_tag", "") in
                                ("T-80UM_Hull01", "Otomatic_Hull01"))
                            or (slot_idx == 4 and getattr(asset_plan, "vehicle_tag", "") == "BMP-3M-Drag125_Hull01")
                            or (slot_idx == 5 and getattr(asset_plan, "vehicle_tag", "") == "BVP-M2_Hull01")
                            or (slot_idx == 6 and getattr(asset_plan, "vehicle_tag", "") == "EE-18-Sucuri-II_Hull01")
                            or (slot_idx == 2 and getattr(asset_plan, "vehicle_tag", "") in
                                ("T-64BV-2022-2023_Hull01", "VT-4_Hull01"))
                            or (slot_idx == 8 and getattr(asset_plan, "vehicle_tag", "") in
                                ("M2Bradley_Hull01", "Marder-2-IFV_Hull01", "T-90-Burlak_Hull01", "T-90A_Hull01",
                                 "T-90_Hull01", "Wiesel1-HOT_Hull01"))):
                        from .wreck_charts import legacy_layer_slot
                        replacement = legacy_layer_slot(
                            asset_plan.vehicle_tag, asset_plan.mode, mtl_vp, slot_idx, mat_el,
                            lambda path: self._load_material_xml(path, source_dir),
                            lambda path: any(self._exists_virtual(path + s, source_dir=source_dir)
                                             for s in ("", ".0")))
                        if replacement is not None:
                            mat_el = replacement
                    if (slot_idx == 8 and self._is_wreck_mode(asset_plan)
                            and mtl_vp == "objects/vehicles/mbt/t-90ms/t-90ms_turret_t-90ms_damaged.mtl"):
                        from .wreck_charts import missing_common_layout
                        substitute = missing_common_layout(
                            getattr(asset_plan, "vehicle_tag", ""), mtl_vp, slot_idx, mat_el,
                            lambda path: self._load_material_xml(path, source_dir),
                            lambda path: any(self._exists_virtual(path + s, source_dir=source_dir)
                                             for s in ("", ".0")))
                        if substitute is not None:
                            mat_el = substitute
                    slot_mtl = mtl_vp
                    # Fox keeps the XM1 stowage UVs but drops the props colour
                    # map on the turret and switches the hull to the bars atlas.
                    if (slot_idx == 9 and mat_el.get("Name") == "Gear"
                            and asset_plan.vehicle_tag == "XM1_Hull01" and asset_plan.mode == "intact"
                            and asset_plan.skin_tag == "XM1_BD2_Skin_Bundle"
                            and mat_el.find("./Textures/Texture[@Map='Custom']") is None):
                        for base in ("objects/vehicles/mbt/xm1/xm1_hull.mtl",
                                     "objects/vehicles/mbt/xm1/xm1_turret_xm1.mtl"):
                            if asset_plan.palette_overrides.get(base) != mtl_vp:
                                continue
                            stock = self._load_material_xml(base, source_dir)
                            slots = stock.findall("./SubMaterials/Material") if stock is not None else []
                            if (len(slots) > slot_idx and slots[slot_idx].get("Name") == "Gear"
                                    and slots[slot_idx].get("Shader") == "AT_LayeredPaint"
                                    and any(t.get("File", "").lower().endswith("/universal_props_camo.tif")
                                            for t in slots[slot_idx].findall("./Textures/Texture[@Map='Custom']"))):
                                slot_mtl, mat_el = base, slots[slot_idx]
                            else:
                                warnings.append(f"XM1 Fox 无法读取原车 Gear 材质，保留涂装槽: {base}")
                            break
                    mat_name = mat_el.get("Name") or f"slot_{slot_idx}"
                    # Wataha relabels the default GunHeat overlay as Guns.
                    # Keep the underlying MK-44 barrel and suppress its hot overlay.
                    if (asset_plan.vehicle_tag == "KTO-Rosomak-M1_Hull01" and slot_idx == 8
                            and mtl_vp.endswith("/kto-rosomak-m1_cannon_mk-44_skin_kto-rosomak-m1_wta.mtl")
                            and mat_el.find("./Textures/Texture[@File='objects/vehicles/textures_universal/cannon_heat.tif']") is not None):
                        mat_name = "GunHeat"
                    safe_mat_name = _sanitize_name(mat_name)
                    key = f"{stem}__{slot_idx}__{safe_mat_name}"
                    while key in materials:
                        key = f"{key}_dup"

                    src_shader = (mat_el.get("Shader") or "Illum").strip()
                    spec: ProcessedMaterialSpec | None = None

                    if src_shader.lower() == "nodraw":
                        spec = ProcessedMaterialSpec(
                            key=key,
                            source_mtl=mtl_vp,
                            slot_index=slot_idx,
                            material_name=mat_name,
                            shader="NoDraw",
                            textures={},
                            colorspaces={},
                            ao_strength=0.0,
                            alpha_mode="OPAQUE",
                            scalar_defaults={"nodraw": True},
                            notes=["NoDraw slot preserved in mtl_slot_map"],
                        )
                    elif src_shader.lower() == "at_layeredpaint":
                        layout = None
                        if self._is_wreck_mode(asset_plan):
                            from .wreck_charts import layout_for_slot
                            layout = layout_for_slot(
                                getattr(asset_plan, "vehicle_tag", ""), mtl_vp, slot_idx, mat_el,
                                lambda path: self._load_material_xml(path, source_dir))
                        spec = self._process_layered_material(
                            key=key,
                            mtl_path=slot_mtl,
                            slot_idx=slot_idx,
                            mat_name=mat_name,
                            mat_el=layout if layout is not None else mat_el,
                            asset_plan=asset_plan,
                            source_dir=source_dir,
                            textures_out_dir=textures_out_dir,
                            preview_max_res=preview_max_res,
                            compress_level=compress_level,
                            warnings=warnings,
                            bake_cache=bake_cache,
                            ref_paint_info=ref_paint_info,
                        )
                        if layout is not None and spec is not None:
                            spec.notes.append("Reconstructed damaged UV chart: " +
                                              layout.find("./LayeredConfig/File").get("Val"))
                        if spec is None:
                            spec = self._process_standard_material(
                                key=key,
                                mtl_path=slot_mtl,
                                slot_idx=slot_idx,
                                mat_name=mat_name,
                                src_shader="OEI_CustomPaint",
                                mat_el=mat_el,
                                asset_plan=asset_plan,
                                source_dir=source_dir,
                                textures_out_dir=textures_out_dir,
                                preview_max_res=preview_max_res,
                                compress_level=compress_level,
                                warnings=warnings,
                                ref_paint_info=ref_paint_info,
                            )
                    elif src_shader.lower() == "glass":
                        spec = self._process_glass_transparent(
                            key=key,
                            mtl_path=mtl_vp,
                            slot_idx=slot_idx,
                            mat_name=mat_name,
                            mat_el=mat_el,
                            asset_plan=asset_plan,
                            source_dir=source_dir,
                            textures_out_dir=textures_out_dir,
                            preview_max_res=preview_max_res,
                            compress_level=compress_level,
                            warnings=warnings,
                        )
                    else:
                        spec = self._process_standard_material(
                            key=key,
                            mtl_path=mtl_vp,
                            slot_idx=slot_idx,
                            mat_name=mat_name,
                            src_shader=src_shader,
                            mat_el=mat_el,
                            asset_plan=asset_plan,
                            source_dir=source_dir,
                            textures_out_dir=textures_out_dir,
                            preview_max_res=preview_max_res,
                            compress_level=compress_level,
                            warnings=warnings,
                            ref_paint_info=ref_paint_info,
                        )

                    materials[key] = spec
                    slot_keys.append(key)

                mtl_slot_map[mtl_vp] = slot_keys
                if mtl_vp == "objects/vehicles/vehicles_common/flags/flags.mtl" and len(slot_keys) > 1:
                    flags = getattr(asset_plan, "cosmetic_override", None) or {}
                    # Keep the real MTL and its slot numbers on both instances.
                    # The first design already uses the regular cloth key.
                    for part_id, design in (flags.get("static_flag_instances") or {}).items():
                        if design == flags.get("static_flag_diffuse"):
                            continue
                        cloth = mat_elements[1]
                        if cloth.get("Name", "").lower() != "cloth" or cloth.get("Shader", "").lower() != "at_singlelayer":
                            continue
                        cloth_key = f"{slot_keys[1]}__{part_id}"
                        materials[cloth_key] = self._process_standard_material(
                            key=cloth_key, mtl_path=mtl_vp, slot_idx=1,
                            mat_name=cloth.get("Name"), src_shader=cloth.get("Shader"),
                            mat_el=cloth, asset_plan=asset_plan, source_dir=source_dir,
                            textures_out_dir=textures_out_dir, preview_max_res=preview_max_res,
                            compress_level=compress_level, warnings=warnings, ref_paint_info=ref_paint_info,
                            flag_diffuse_override=design,
                        )
                        instance_slots = list(slot_keys)
                        instance_slots[1] = cloth_key
                        mtl_slot_map[f"{mtl_vp}#{part_id}"] = instance_slots

            # Map overridden base .mtl paths to the active skin .mtl slot keys
            overrides = getattr(asset_plan, "palette_overrides", None) or {}
            for orig_vp, eff_vp in overrides.items():
                orig_n = _norm_virtual(orig_vp)
                eff_n = _norm_virtual(eff_vp)
                if orig_n.endswith(".mtl") and eff_n in mtl_slot_map:
                    mtl_slot_map.setdefault(orig_n, list(mtl_slot_map[eff_n]))
        finally:
            self._cache_active = False
            self._dds_cache.clear()
            self._dds_resized_cache.clear()
            self._xml_cache.clear()
            self._palettes_cache.clear()

        result = TexturePipelineResult(
            materials=materials,
            mtl_slot_map=mtl_slot_map,
            output_dir=textures_out_dir,
            warnings=warnings,
        )
        manifest_path = textures_out_dir / "material_manifest.json"
        manifest_path.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return result


__all__ = [
    "ProcessedMaterialSpec",
    "TexturePipelineResult",
    "TexturePipeline",
    "DEFAULT_DETAIL_LIB",
    "EIF_SRGB_READ",
]
