"""Generic vehicle wreck geometry & burned-material preparation pipeline."""

from __future__ import annotations

import copy
import re
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .material_xml import parse_material_xml, uses_object195_broken_palette

if TYPE_CHECKING:
    from .asset_resolver import ResolvedAssetPlan
    from .geometry_converter import GeometryConvertResult, GeometryConverter
    from .pak_reader import PakRepository
    from .texture_pipeline import TexturePipeline, TexturePipelineResult

_CHUNK_MTL_NAME = 0xCCCC0014
_VEHICLE_PATH_RE = re.compile(r"^(objects/vehicles/[^/]+/[^/]+)/(.+)$", re.IGNORECASE)


@dataclass
class WreckManifest:
    """Prepared wreck geometry and texture pipeline outputs ready for Blender/Preview builders."""

    vehicle_tag: str
    resolved_plan: ResolvedAssetPlan
    geometry_result: GeometryConvertResult
    texture_result: TexturePipelineResult
    warnings: list[str] = field(default_factory=list)
    overlay_faces: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_tag": self.vehicle_tag,
            "resolved_plan": (
                self.resolved_plan.to_dict()
                if hasattr(self.resolved_plan, "to_dict")
                else self.resolved_plan
            ),
            "geometry_result": (
                self.geometry_result.to_dict()
                if hasattr(self.geometry_result, "to_dict")
                else self.geometry_result
            ),
            "texture_result": (
                self.texture_result.to_dict()
                if hasattr(self.texture_result, "to_dict")
                else self.texture_result
            ),
            "warnings": list(self.warnings),
            "overlay_faces": dict(self.overlay_faces),
        }


def _norm_vp(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("/").lower()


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


def _extract_with_mips(
    pak_repo: PakRepository,
    virtual_paths: list[str],
    source_dir: Path,
    warnings: list[str],
) -> None:
    """Extract missing virtual paths (and .dds.0..9 split mipmaps) into source_dir."""
    to_extract: list[str] = []
    seen: set[str] = set()

    def queue_vp(vp: str) -> None:
        norm = _norm_vp(vp)
        if not norm or norm in seen:
            return
        seen.add(norm)
        local = _resolve_case_path(source_dir, norm)
        if local is not None and local.is_file():
            return
        if pak_repo.exists(norm):
            to_extract.append(norm)

    for vp in virtual_paths:
        norm = _norm_vp(vp)
        queue_vp(norm)
        if norm.endswith(".dds"):
            for mip in range(10):
                queue_vp(f"{norm}.{mip}")
            # Also check attached alpha stream (.dds.a)
            queue_vp(f"{norm}.a")
            for mip in range(10):
                queue_vp(f"{norm}.a.{mip}")

    if to_extract:
        try:
            pak_repo.extract_many(to_extract, source_dir, preserve_tree=True)
        except Exception as exc:
            warnings.append(f"Wreck source extract failed for batch ({len(to_extract)} files): {exc}")


def _read_cry_mtl_names(geom_path: Path) -> list[str]:
    """Read raw MtlName strings from 0xCCCC0014 chunks in a .cga/.cgf/.chr file."""
    data = geom_path.read_bytes()
    if len(data) < 20:
        return []
    sig4 = data[:4]
    chunks: list[tuple[int, int, int]] = []
    file_ver = 0
    if sig4 == b"CrCh":
        file_ver, num_chunks, table_offset = struct.unpack_from("<III", data, 4)
        for i in range(num_chunks):
            off = table_offset + i * 16
            if off + 16 > len(data):
                break
            ctype_lo, _cver, _cid, _csize, coff = struct.unpack_from("<HHiII", data, off)
            chunks.append((ctype_lo + 0xCCCBF000, coff, file_ver))
    elif data[:7] == b"CryTek\x00":
        _ftype, file_ver, table_offset = struct.unpack_from("<III", data, 8)
        if table_offset + 4 > len(data):
            return []
        num_chunks = struct.unpack_from("<I", data, table_offset)[0]
        step = 16 if file_ver == 0x744 else 20
        for i in range(num_chunks):
            off = table_offset + 4 + i * step
            if off + step > len(data):
                break
            if file_ver == 0x744:
                ctype, _cver, coff, _cid = struct.unpack_from("<IIIi", data, off)
            else:
                ctype, _cver, coff, _cid, _csize = struct.unpack_from("<IIIiI", data, off)
            chunks.append((ctype, coff, file_ver))

    out: list[str] = []
    for ctype, coff, fver in chunks:
        if ctype != _CHUNK_MTL_NAME:
            continue
        doff = coff + (16 if fver in (0x744, 0x745) else 0)
        if doff + 128 <= len(data):
            name = data[doff : doff + 128].split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
            if name:
                out.append(name)
    return out


def _resolve_mtl_virtual_path(
    raw_mtl_name: str,
    owner_asset_vp: str,
    asset_root: str,
    source_dir: Path,
    pak_repo: PakRepository,
) -> str | None:
    norm = _norm_vp(raw_mtl_name)
    if not norm:
        return None
    if not norm.endswith(".mtl"):
        norm = f"{norm}.mtl"

    owner_dir = Path(_norm_vp(owner_asset_vp)).parent.as_posix()
    candidates: list[str] = []
    if "/" in norm:
        candidates.append(norm)
    if owner_dir and owner_dir != ".":
        candidates.append(f"{owner_dir}/{Path(norm).name}")
    if asset_root:
        candidates.append(f"{_norm_vp(asset_root)}/{Path(norm).name}")
    candidates.append(norm)

    for cand in candidates:
        if _resolve_case_path(source_dir, cand) is not None or pak_repo.exists(cand):
            return cand
    return None


def _find_damaged_counterpart(
    intact_mtl_vp: str,
    asset_root: str,
    source_dir: Path,
    pak_repo: PakRepository,
) -> str | None:
    """Find corresponding *_damaged.mtl for an intact .mtl referenced by reused .chr parts."""
    norm = _norm_vp(intact_mtl_vp)
    if norm.endswith("_damaged.mtl"):
        return norm
    stem = Path(norm).stem
    parent = Path(norm).parent.as_posix()

    # Strip common skin/camo suffixes to locate base damaged mtl if needed.
    stems_to_try = [stem]
    for marker in ("_camo", "_skin_"):
        if marker in stem:
            stems_to_try.append(stem.split(marker, 1)[0])
    # Also try stripping trailing variant tag like _vt5 or _l44 if exact match absent.
    if "_" in stem and not stem.endswith(("_spaced_turret", "_spaced_armor_turret")):
        # Spaced turret tables often consist solely of NoDraw slots. A
        # different spaced atlas is not a shorter form of that material.
        stems_to_try.append(stem.rsplit("_", 1)[0])

    candidates: list[str] = []
    for st in stems_to_try:
        candidates.append(f"{parent}/{st}_damaged.mtl")
        if asset_root:
            candidates.append(f"{_norm_vp(asset_root)}/{st}_damaged.mtl")

    for cand in candidates:
        if _resolve_case_path(source_dir, cand) is not None or pak_repo.exists(cand):
            return cand
    return None


def _find_intact_main_cga(
    damaged_main_vp: str,
    asset_root: str,
    source_dir: Path,
    pak_repo: PakRepository,
) -> str | None:
    """Find intact main .cga corresponding to *_damaged.cga to recover missing anchor nodes."""
    norm = _norm_vp(damaged_main_vp)
    if not norm.endswith("_damaged.cga"):
        return None
    candidate = norm.removesuffix("_damaged.cga") + ".cga"
    if _resolve_case_path(source_dir, candidate) is not None or pak_repo.exists(candidate):
        return candidate
    # Never import the first alphabetic CGA from a shared vehicle directory.
    return None


def _slot_definitions(mtl_path: Path) -> list[tuple[str, str]]:
    try:
        root = parse_material_xml(mtl_path.read_bytes())
    except (ET.ParseError, OSError):
        return []
    subs = root.findall("./SubMaterials/Material")
    return [((m.get("Name") or f"Material_{i}").strip(), (m.get("Shader") or "").lower())
            for i, m in enumerate(subs or [root])]


def _wreck_slot_keys(
    source: list[tuple[str, str]], damaged: list[tuple[str, str]],
    keys: list[str], hidden_key: str | None,
) -> list[str]:
    """Keep the *source* slot numbering, including collision-only tail slots."""
    def norm(value: str) -> str:
        value = value.casefold()
        return "track" if value == "tracks" else value

    by_name: dict[str, list[int]] = {}
    for idx, (name, _) in enumerate(damaged[:len(keys)]):
        by_name.setdefault(norm(name), []).append(idx)
    hidden = next((keys[j] for j, (name, shader) in enumerate(damaged[:len(keys)])
                   if shader == "nodraw" and norm(name).startswith("proxy")), hidden_key)
    result = []
    for index, (name, shader) in enumerate(source):
        # Never let a physics-only source slot fall through to a short
        # damaged table's visible Hull, Glass or ERA.
        if hidden and (shader == "nodraw" or norm(name).startswith("proxy")):
            result.append(hidden)
            continue
        matches = by_name.get(norm(name), ())
        if index in matches:
            result.append(keys[index])
        elif len(matches) == 1:
            result.append(keys[matches[0]])
        elif index < len(keys):
            result.append(keys[index])
        else:
            result.append(hidden or keys[0])
    return result


# Reused geometry keeps the source subset indices. The damage palettes below
# reorder atlases, sometimes retaining misleading names such as "Hull".
# Limit this to matched source slots, never reinterpret a native damaged CGF.
_REUSED_ATLAS_SLOTS = {
    "objects/vehicles/afv/bmp-2m/bmp-2m_cannon.mtl": (0, 1),
    "objects/vehicles/afv/ampv-30_lv/ampv-30_lv_cannon.mtl": (4,),
    "objects/vehicles/mbt/type100-csv/type100-csv_hull.mtl": (5,),
    "objects/vehicles/mbt/xk3/xk3_spaced_armor.mtl": (3,),
    "objects/vehicles/afv/zbd-100/zbd-100_turret.mtl": (0, 8),
    "objects/vehicles/afv/zbd-100/zbd-100_hull.mtl": (0, 1),
    "objects/vehicles/mbt/ztz-100/ztz-100_turret.mtl": (8,),
}


def _match_reused_damage_atlases(source_path: str, source_file: Path, damage_file: Path,
                                 mapped: list[str], damage_keys: list[str]) -> None:
    """Prefer one exact damaged atlas to a misleading slot label or index."""
    allowed = _REUSED_ATLAS_SLOTS.get(source_path)
    if not allowed:
        return
    try:
        source = parse_material_xml(source_file.read_bytes()).findall("./SubMaterials/Material")
        damaged = parse_material_xml(damage_file.read_bytes()).findall("./SubMaterials/Material")
    except (ET.ParseError, OSError):
        return

    def atlas(mat):
        if mat.get("Shader", "").casefold() != "at_layeredpaint":
            return {}
        return {t.get("Map"): _norm_vp(t.get("File") or "").rsplit(".", 1)[0]
                for t in mat.findall("./Textures/Texture")}

    damage = [atlas(m) for m in damaged]
    for slot in allowed:
        if slot >= min(len(source), len(mapped)):
            continue
        src = atlas(source[slot])
        required = ("Diffuse", "Bumpmap", "LayerWeights", "LayerIndices")
        # This source slot uses an older ID file, but AO, normal and weights
        # all belong to turret_uv1. The damaged #8 points at another vehicle.
        if source_path == "objects/vehicles/afv/zbd-100/zbd-100_turret.mtl" and slot == 8:
            if not src.get("Diffuse", "").endswith("/turret_uv1/turret_uv1_ao_d"):
                continue
            required = required[:-1]
        matches = [k for k, tx in zip(damage_keys, damage)
                   if tx.get("Custom") == "textures/layered_lib/damaged01"
                   and all(src.get(ch) and src[ch] == tx.get(ch) for ch in required)]
        if len(matches) == 1:
            mapped[slot] = matches[0]


_BMPT_BODY_MTL = "objects/vehicles/td/bmpt-2025/bmpt-2025_turret.mtl"
_BMPT_SHARED_DAMAGE = "objects/vehicles/td/bmpt/bmpt_spaced_armor_damaged.mtl"
_BMPT_CALENDAR = "objects/vehicles/td/bmpt/textures/new/advent_calendar_2021/calendar_item/"


def _calendar_damage_key(source_dir: Path, slot_map: dict[str, list[str]]) -> str | None:
    """Match the AC21 UV layout, not the recurring Track or ERA02 slot label."""
    def materials(path):
        local = _resolve_case_path(source_dir, path)
        if local is None:
            return []
        try:
            return parse_material_xml(local.read_bytes()).findall("./SubMaterials/Material")
        except (ET.ParseError, OSError):
            return []

    def matches(mat, damaged):
        tex = {t.get("Map"): _norm_vp(t.get("File") or "").rsplit(".", 1)[0]
               for t in mat.findall("./Textures/Texture")}
        palette = mat.find("./LayeredConfig/File")
        return (palette is not None and _norm_vp(palette.get("Val") or "") == _BMPT_CALENDAR + "id.xml"
                and all(tex.get(k) == _BMPT_CALENDAR + name for k, name in
                        (("LayerIndices", "id"), ("LayerWeights", "w"), ("Diffuse", "ao_d")))
                and (not damaged or tex.get("Custom") == "textures/layered_lib/damaged01"))

    original = materials(_BMPT_BODY_MTL)
    if len(original) <= 3 or not matches(original[3], False):
        return None
    # Prefer a native repair if the vehicle's own damage table ever gains
    # the matching atlas. The current build only has it in the shared table.
    for path in (_BMPT_BODY_MTL[:-4] + "_damaged.mtl", _BMPT_SHARED_DAMAGE):
        candidates = [key for mat, key in zip(materials(path), slot_map.get(path, ()))
                      if matches(mat, True)]
        if len(candidates) == 1:
            return candidates[0]
    return None


def _shadow_support(spec, plan, slots, repo, pipeline, textures, source_dir, out_dir, resolution, warnings):
    """Restore only the common support CGF. Never expose the NoDraw slot on the damaged turret itself."""
    stem = "objects/vehicles/afv/shadow/shadow_turret"
    intact, wreck = stem + ".mtl", stem + "_damaged.mtl"
    if (spec.source_path != stem + "base.cgf" or spec.part_id != "shadow_turretbase" or
            not spec.visible or spec.material_hint or not slots.get(intact)):
        return
    expected = {spec.source_path: 1324514682, intact: 4019312870, wreck: 3413879393}
    for path, crc in expected.items():
        entry = repo.get_entry(path)
        if entry is None or (entry.crc & 0xffffffff) != crc:
            return
    if not any(p.visible and p.source_path == stem + "_jav_damaged.cgf" for p in plan.parts):
        return
    from .wreck_charts import _damage_chart, _slot, _textures
    def read(path):
        return pipeline._load_material_xml(path, source_dir)
    source = _slot(read, "afv/shadow/shadow_turret", 0)
    hidden = _slot(read, "afv/shadow/shadow_turret_damaged", 0)
    damage = _slot(read, "afv/shadow/shadow_turret_damaged", 1)
    if (source is None or source.get("Name") != "TurretBase" or hidden is None or
            hidden.get("Shader") != "NoDraw" or damage is None or damage.get("Name") != "Turret"):
        return
    xml = _damage_chart(source, damage)
    if xml is None:
        return
    prefix = "objects/vehicles/afv/shadow/textures/new/turretbase/"
    charts = _textures(xml)
    if any(charts.get(k) != prefix + name for k, name in (
            ("LayerIndices", "id"), ("LayerWeights", "w"), ("Diffuse", "ao_d"), ("Bumpmap", "normal_ddn"))):
        return
    # No separate damaged atlas exists. Use only the source chart with this
    # vehicle's damaged palette, damaged01 and Detail 11, never its intact RGB.
    files = [prefix + name for name in ("id.xml", "id.dds", "w.dds", "ao_d.dds", "normal_ddn.dds")]
    if not all(repo.get_entry(p) or repo.get_entry(p + ".0") for p in files):
        return
    _extract_with_mips(repo, files, source_dir, warnings)
    key = "shadow_turret_damaged__0__TurretBase_support"
    xml.set("Name", "TurretBase")
    baked = pipeline._process_layered_material(
        key, wreck, 0, "TurretBase", xml, plan, source_dir, out_dir, resolution, 1, warnings)
    if baked is None:
        return
    baked.notes.append("Shared support UVs, reconstructed with Shadow damage layers")
    textures.materials[key] = baked
    mapped = list(slots[intact])
    mapped[0] = key
    spec.material_hint = intact
    slots[f"{intact}#{spec.part_id.lower()}"] = mapped


class WreckPipeline:
    """Generic pipeline for damaged vehicle geometry, anchor recovery, and burned PBR materials."""

    def _resolve_pak_fallback(
        self,
        raw_vp: str,
        asset_root: str,
        source_dir: Path,
        pak_repo: PakRepository,
        as_dds: bool = False,
    ) -> str | None:
        norm = _norm_vp(raw_vp)
        if as_dds and norm and not norm.endswith(".dds"):
            norm = f"{Path(norm).with_suffix('').as_posix()}.dds"
        if not norm:
            return None

        def exists_any(cand: str) -> bool:
            if _resolve_case_path(source_dir, cand) is not None or pak_repo.exists(cand):
                return True
            if as_dds and (
                _resolve_case_path(source_dir, cand + ".0") is not None or pak_repo.exists(cand + ".0")
            ):
                return True
            return False

        if exists_any(norm):
            return norm

        # Rewrite stale class/vehicle prefix (e.g. objects/vehicles/mbt/vt-5/... -> objects/vehicles/lt/vt-5/...).
        if asset_root:
            m = _VEHICLE_PATH_RE.match(norm)
            if m:
                rewritten = f"{_norm_vp(asset_root)}/{m.group(2)}"
                if exists_any(rewritten):
                    return rewritten
            # Try same basename inside asset_root.
            fname = Path(norm).name
            root_cand = f"{_norm_vp(asset_root)}/{fname}"
            if exists_any(root_cand):
                return root_cand
            # Try pak_repo search inside asset_root.
            try:
                hits = pak_repo.find(prefix=_norm_vp(asset_root) + "/", pattern=fname + ("*" if as_dds else ""))
                for h in hits:
                    base_h = re.sub(r"\.dds\.\d+$", ".dds", h.name)
                    if base_h.endswith(fname):
                        return base_h
            except Exception:
                pass
        return None

    def _audit_and_extract_mtl_deps(
        self,
        mtl_vps: list[str],
        asset_root: str,
        source_dir: Path,
        pak_repo: PakRepository,
        palette_overrides: dict[str, str],
        warnings: list[str],
    ) -> list[str]:
        """Inspect damaged MTLs for palettes, layer MTLs, damaged01 & detail-11 DDS, and broken paths."""
        needed_files: list[str] = [
            "textures/layered_lib/damaged.dds",
            "textures/layered_lib/damaged_nm.dds",
            "textures/layered_lib/damaged01.dds",
        ]
        visited_mtls: set[str] = set()
        queue = [_norm_vp(m) for m in mtl_vps if m]

        while queue:
            mtl_vp = queue.pop(0)
            if mtl_vp in visited_mtls:
                continue
            visited_mtls.add(mtl_vp)
            _extract_with_mips(pak_repo, [mtl_vp], source_dir, warnings)
            mtl_file = _resolve_case_path(source_dir, mtl_vp)
            if mtl_file is None or not mtl_file.is_file():
                continue
            try:
                root = parse_material_xml(mtl_file.read_bytes())
            except ET.ParseError as exc:
                warnings.append(f"Failed to parse wreck MTL {mtl_vp}: {exc}")
                continue

            # Collect Texture references (Diffuse, Bumpmap, Specular, Custom=damaged01.dds, LayerWeights, etc.).
            for tex_el in root.iter("Texture"):
                raw_tex = (tex_el.attrib.get("File") or "").strip()
                if not raw_tex:
                    continue
                raw_norm = _norm_vp(raw_tex)
                resolved = self._resolve_pak_fallback(raw_norm, asset_root, source_dir, pak_repo, as_dds=True)
                if resolved:
                    dds_orig = f"{Path(raw_norm).with_suffix('').as_posix()}.dds"
                    if resolved != dds_orig:
                        palette_overrides[raw_norm] = resolved
                        palette_overrides[dds_orig] = resolved
                        warnings.append(f"Wreck texture path fallback: {raw_norm} -> {resolved}")
                    needed_files.append(resolved)
                else:
                    warnings.append(f"Missing wreck texture referenced in {mtl_vp}: {raw_tex}")

            # Collect LayeredConfig palette XML and layer MTLs.
            for lc in root.iter("LayeredConfig"):
                file_el = lc.find("File")
                if file_el is not None and file_el.get("Val"):
                    raw_pal = _norm_vp(file_el.get("Val", ""))
                    resolved_pal = self._resolve_pak_fallback(raw_pal, asset_root, source_dir, pak_repo, as_dds=False)
                    if resolved_pal:
                        if resolved_pal != raw_pal:
                            palette_overrides[raw_pal] = resolved_pal
                            warnings.append(f"Wreck palette path fallback: {raw_pal} -> {resolved_pal}")
                        needed_files.append(resolved_pal)
                    else:
                        warnings.append(f"Missing wreck palette file referenced in {mtl_vp}: {raw_pal}")

                for item_el in lc.findall("./Layers/Item"):
                    mat_el = item_el.find("Material")
                    if mat_el is not None and mat_el.get("Val"):
                        raw_lmtl = _norm_vp(mat_el.get("Val", ""))
                        if not raw_lmtl.endswith(".mtl"):
                            raw_lmtl = f"{raw_lmtl}.mtl"
                        resolved_lmtl = self._resolve_pak_fallback(
                            raw_lmtl, asset_root, source_dir, pak_repo, as_dds=False
                        )
                        if resolved_lmtl:
                            if resolved_lmtl != raw_lmtl:
                                palette_overrides[raw_lmtl] = resolved_lmtl
                                palette_overrides[raw_lmtl[:-4]] = resolved_lmtl[:-4]
                            needed_files.append(resolved_lmtl)
                            if resolved_lmtl not in visited_mtls:
                                queue.append(resolved_lmtl)

        _extract_with_mips(pak_repo, needed_files, source_dir, warnings)
        return needed_files

    def prepare(
        self,
        asset_plan: ResolvedAssetPlan,
        source_dir: Path,
        work_dir: Path,
        textures_out_dir: Path,
        pak_repo: PakRepository,
        geometry_converter: GeometryConverter,
        texture_pipeline: TexturePipeline,
        preview_max_res: int | None = None,
    ) -> WreckManifest:
        """Prepare damaged geometry, anchor recovery, and burned PBR materials for any vehicle."""
        source_dir = Path(source_dir)
        work_dir = Path(work_dir)
        textures_out_dir = Path(textures_out_dir)
        warnings: list[str] = []

        vehicle_tag = str(getattr(asset_plan, "vehicle_tag", "vehicle"))
        asset_root = _norm_vp(str(getattr(asset_plan, "asset_root", "") or ""))
        main_norm = _norm_vp(str(getattr(asset_plan, "main_model_path", "") or ""))
        palette_overrides: dict[str, str] = {
            _norm_vp(k): _norm_vp(v)
            for k, v in (getattr(asset_plan, "palette_overrides", {}) or {}).items()
        }

        # 1. Discover all MTLs actually referenced by wreck geometry parts, and map intact MTLs -> damaged MTLs
        #    for reused intact parts (e.g., suspension_left/right.chr, cannonbase_skinned.chr).
        geom_vps: list[str] = []
        if main_norm:
            geom_vps.append(main_norm)
        for part in getattr(asset_plan, "parts", []) or []:
            sp = _norm_vp(str(getattr(part, "source_path", "") or ""))
            if sp and sp not in geom_vps:
                geom_vps.append(sp)
        _extract_with_mips(pak_repo, geom_vps, source_dir, warnings)

        damaged_mtls: list[str] = [_norm_vp(m) for m in (getattr(asset_plan, "material_files", []) or []) if m]
        intact_to_damaged_mtl: dict[str, str] = {}
        embedded: dict[str, set[str]] = {}

        for gvp in geom_vps:
            gfile = _resolve_case_path(source_dir, gvp)
            if gfile is None or not gfile.is_file():
                continue
            for raw_mname in _read_cry_mtl_names(gfile):
                resolved_mtl = _resolve_mtl_virtual_path(raw_mname, gvp, asset_root, source_dir, pak_repo)
                if not resolved_mtl:
                    continue
                embedded.setdefault(gvp, set()).add(resolved_mtl)
                if "_damaged" in Path(resolved_mtl).stem:
                    if resolved_mtl not in damaged_mtls:
                        damaged_mtls.append(resolved_mtl)
                else:
                    dmg_cand = _find_damaged_counterpart(resolved_mtl, asset_root, source_dir, pak_repo)
                    if dmg_cand:
                        intact_to_damaged_mtl[resolved_mtl] = dmg_cand
                        if dmg_cand not in damaged_mtls:
                            damaged_mtls.append(dmg_cand)
                    elif resolved_mtl not in damaged_mtls:
                        damaged_mtls.append(resolved_mtl)

        original = "objects/vehicles/mbt/object195/object195_spaced_armor.mtl"
        candidate = original[:-4] + "_damaged.mtl"
        if (intact_to_damaged_mtl.get(original) == candidate
                and uses_object195_broken_palette(pak_repo, {
                    path: {Path(m).stem for m in refs} for path, refs in embedded.items()
                })):
            intact_to_damaged_mtl.pop(original)
            if palette_overrides.get(original) == candidate:
                palette_overrides.pop(original)
            damaged_mtls = [original if path == candidate else path for path in damaged_mtls]

        # Keep only damaged MTLs (plus universal/unreplaced MTLs) in texture_plan so we don't bake intact hull/turret.
        replaced_intact = set(intact_to_damaged_mtl.keys())
        tex_mtls = list(dict.fromkeys(m for m in damaged_mtls if m not in replaced_intact))

        # The 2A7DK hull and upper overlays use the UnityDay atlas. The first
        # slots of the generic damaged table belong to Glass/Gear/Cage; keep
        # the authored UV-matched sources and still bake them in wreck mode.
        dk = "objects/vehicles/mbt/leopard2a7dk/leopard2a7dk_spaced_armor.mtl"
        dk_slots: set[int] = set()
        if (vehicle_tag == "Leopard2A7DK_Hull01" and dk in intact_to_damaged_mtl
                and any(dk in refs and path.endswith(("/leopard2a7dk_applique01_hull.cgf",
                                                       "/leopard2a7dk_applique01_turret.cgf"))
                        for path, refs in embedded.items())):
            _extract_with_mips(pak_repo, [dk, intact_to_damaged_mtl[dk]], source_dir, warnings)
            src = _resolve_case_path(source_dir, dk)
            dst = _resolve_case_path(source_dir, intact_to_damaged_mtl[dk])
            if src and dst:
                before = _slot_definitions(src)
                after = _slot_definitions(dst)
                for j, (authored, substitute) in enumerate((
                    ("Turret_Apllique", "Glass"), ("Lattice", "Gear"), ("Lattice2", "Cage"),
                )):
                    if (j < len(before) and j < len(after) and before[j] == (authored, "at_layeredpaint")
                            and after[j][0] == substitute):
                        dk_slots.add(j)
                if dk_slots and dk not in tex_mtls:
                    tex_mtls.append(dk)

        # 2. Ensure palettes, layer MTLs, damaged01.dds, and detail lib 11 (Damaged) are extracted with fallback paths.
        self._audit_and_extract_mtl_deps(
            tex_mtls, asset_root, source_dir, pak_repo, palette_overrides, warnings
        )

        # Build an adapted copy of asset_plan with merged palette_overrides and wreck-only material_files.
        effective_plan = copy.copy(asset_plan)
        effective_plan.material_files = tex_mtls
        effective_plan.palette_overrides = palette_overrides

        # 3. Run TexturePipeline on wreck/damaged materials (baking Detail 11 + CAMO_AS_COLOR damaged01 + §3.10.1).
        texture_result = texture_pipeline.process_materials(
            asset_plan=effective_plan,
            source_dir=source_dir,
            textures_out_dir=textures_out_dir,
            preview_max_res=preview_max_res,
        )
        warnings.extend(getattr(texture_result, "warnings", []) or [])

        # 4. Extract any intact MTLs referenced by reused .chr parts and build slot-matched mtl_slot_map
        #    so GeometryConverter binds damaged material keys onto suspension/cannonbase GLBs automatically.
        effective_mtl_slot_map: dict[str, list[str]] = {
            _norm_vp(k): list(v)
            for k, v in (getattr(texture_result, "mtl_slot_map", {}) or {}).items()
        }
        if intact_to_damaged_mtl:
            _extract_with_mips(pak_repo, list(intact_to_damaged_mtl.keys()), source_dir, warnings)
            for intact_vp, damaged_vp in intact_to_damaged_mtl.items():
                dmg_keys = effective_mtl_slot_map.get(_norm_vp(damaged_vp))
                if not dmg_keys:
                    continue
                intact_file = _resolve_case_path(source_dir, intact_vp)
                damaged_file = _resolve_case_path(source_dir, damaged_vp)
                if intact_file is None or damaged_file is None:
                    continue
                source_slots = _slot_definitions(intact_file)
                dmg_slots = _slot_definitions(damaged_file)
                if not source_slots or not dmg_slots:
                    continue
                fallback = next((k for k, spec in texture_result.materials.items()
                                 if getattr(spec, "shader", "").lower() == "nodraw"
                                 and getattr(spec, "material_name", "").lower().startswith("proxy")), None)
                mapped_slots = _wreck_slot_keys(source_slots, dmg_slots, dmg_keys, fallback)
                _match_reused_damage_atlases(intact_vp, intact_file, damaged_file, mapped_slots, dmg_keys)
                if intact_vp == dk and dk_slots:
                    source_keys = effective_mtl_slot_map.get(intact_vp, [])
                    for j in dk_slots:
                        if j < len(source_keys) and j < len(mapped_slots):
                            mapped_slots[j] = source_keys[j]
                effective_mtl_slot_map[intact_vp] = mapped_slots
                if intact_vp not in effective_plan.material_files:
                    effective_plan.material_files = [*effective_plan.material_files, intact_vp]

        # Geometry conversion must see the long, remapped tables instead of
        # mirroring a shorter damaged palette over a valid original table.
        geometry_plan = copy.copy(effective_plan)
        geometry_plan.palette_overrides = {
            k: v for k, v in palette_overrides.items()
            if not (k in intact_to_damaged_mtl and v == intact_to_damaged_mtl[k]
                    and k in effective_mtl_slot_map)
        }
        # An intact Track slot is protected from wreck recoloring. Reuse
        # only its UV layout, never its paint, normal or protected-slot policy.
        bmpt = _BMPT_BODY_MTL
        inserts = set()
        calendar_key = None
        if vehicle_tag == "BMPT-2025_Hull01" and bmpt in intact_to_damaged_mtl:
            inserts = {f"{asset_root}/bmpt-2025_missile{i:02d}_ac2021.cgf" for i in range(1, 5)}
            if any(bmpt in embedded.get(path, ()) for path in inserts):
                calendar_key = _calendar_damage_key(source_dir, effective_mtl_slot_map)
                if not calendar_key:
                    warnings.append("BMPT-2025 AC21: matching damaged atlas unavailable; using vehicle damage table")
        geometry_plan.parts = []
        for part in getattr(effective_plan, "parts", ()):
            spec = copy.copy(part)
            hint = _norm_vp(getattr(part, "material_hint", None) or "")
            source = embedded.get(_norm_vp(part.source_path), set())
            if calendar_key and spec.source_path in inserts and bmpt in source:
                slots = list(effective_mtl_slot_map.get(bmpt, ()))
                if len(slots) > 3 and slots[3].lower().endswith("__3__track"):
                    slots[3] = calendar_key
                    spec.material_hint = bmpt
                    effective_mtl_slot_map[f"{bmpt}#{spec.part_id.lower()}"] = slots
            if (vehicle_tag == "BMP-Kurganets-25_Hull01"
                    and spec.source_path == "objects/vehicles/afv/kurganec-25/kurganec25_detachparts_hull.cgf"):
                # The stock deck is carried by the shared detachable shell.
                # The BP6 wreck body leaves the corresponding opening. The
                # shell's destroyed table hides both inserts, but their four
                # original map paths match the damaged Hull and Gear slots.
                prefix = "objects/vehicles/afv/kurganec-25/kurganec25_"
                original = prefix + "spaced_armor.mtl"
                hull = prefix + "hull_damaged.mtl"
                slots = list(effective_mtl_slot_map.get(original, ()))
                deck = effective_mtl_slot_map.get(hull, ())
                if (len(slots) >= 4 and len(deck) > 9 and deck[0].lower().endswith("__0__hull")
                        and deck[9].lower().endswith("__9__gear") and original in source):
                    slots[1], slots[2] = deck[9], deck[0]
                    spec.material_hint = original
                    effective_mtl_slot_map[f"{original}#{spec.part_id.lower()}"] = slots
            if hint and len(source) == 1:
                original = next(iter(source))
                if original in effective_mtl_slot_map and intact_to_damaged_mtl.get(original) == hint:
                    spec.material_hint = original
            if (spec.source_path == "objects/vehicles/mbt/bmt-72-140/bmt-72-140--lattice.cgf"
                    and not spec.material_hint):
                # Two tiled quads: Lattice is slot 1 on the damaged body.
                # The placeholder "qwe_default" cannot safely imply Glass.
                hull = "objects/vehicles/mbt/bmt-72-140/bmt-72-140_hull_damaged.mtl"
                keys = effective_mtl_slot_map.get(hull, [])
                if len(keys) > 1 and keys[1].lower().endswith("__1__lattice"):
                    spec.material_hint = hull
                    effective_mtl_slot_map[f"{hull}#{spec.part_id.lower()}"] = [keys[1]]
            if vehicle_tag == "RST-V-Shadow_Hull01" and spec.part_id == "shadow_turretbase":
                _shadow_support(spec, effective_plan, effective_mtl_slot_map, pak_repo,
                                texture_pipeline, texture_result, source_dir, textures_out_dir,
                                preview_max_res, warnings)
            geometry_plan.parts.append(spec)
        # A static wreck needs rest transforms but no animation tracks.
        for attr in ("recoil_animations", "door_animations", "special_animations", "chr_animations", "animation_files"):
            if hasattr(geometry_plan, attr):
                setattr(geometry_plan, attr, [])

        # 5. Convert wreck geometry via GeometryConverter.
        geometry_result = geometry_converter.convert_assets(
            asset_plan=geometry_plan,
            source_dir=source_dir,
            work_dir=work_dir,
            mtl_slot_map=effective_mtl_slot_map,
        )
        warnings.extend(getattr(geometry_result, "warnings", []) or [])

        # 6. Recover complete 0x823 anchor hierarchy from intact main .cga if damaged .cga lacks attachment nodes.
        # Shared wreck geometry supplies only the body. The resolver knows
        # which original CGA owns the current variant's attachment frames.
        intact_main_vp = next((
            _norm_vp(vp) for vp in (getattr(asset_plan, "physics_sources", None) or [])
            if _norm_vp(vp).endswith(".cga") and "_damaged." not in _norm_vp(vp)
            and (_resolve_case_path(source_dir, vp) is not None or pak_repo.exists(vp))
        ), None) if main_norm.endswith("_damaged.cga") else None
        if not intact_main_vp:
            intact_main_vp = _find_intact_main_cga(main_norm, asset_root, source_dir, pak_repo)
        if intact_main_vp and _norm_vp(intact_main_vp) != main_norm:
            _extract_with_mips(pak_repo, [intact_main_vp], source_dir, warnings)
            intact_main_file = _resolve_case_path(source_dir, intact_main_vp)
            if intact_main_file and intact_main_file.is_file():
                try:
                    intact_nodes = geometry_converter.parse_cga_nodes(intact_main_file)
                    existing_names = {
                        str(nd.get("name_lower") or nd.get("name") or "").lower()
                        for nd in geometry_result.cga_nodes
                    }
                    added = 0
                    for nd in intact_nodes:
                        nm = str(nd.get("name_lower") or nd.get("name") or "").lower()
                        if nm and nm not in existing_names:
                            geometry_result.cga_nodes.append(nd)
                            existing_names.add(nm)
                            added += 1
                    if added:
                        warnings.append(
                            f"Recovered {added} missing wreck attachment anchors from intact CGA: {intact_main_vp}"
                        )
                except Exception as exc:
                    warnings.append(f"Failed to recover intact CGA anchors from {intact_main_vp}: {exc}")

        # Use the same rest transforms and UVs for the preview and the .blend.
        # Apply this only to the writable, converted copies in this job.
        from .wreck_charts import repair_charts
        from .wreck_surfaces import reconcile_static_surfaces
        repair_charts(effective_plan, geometry_result, texture_result, texture_pipeline,
                      source_dir, work_dir, textures_out_dir, preview_max_res, warnings)
        overlay_faces = reconcile_static_surfaces(vehicle_tag, geometry_result, texture_result, work_dir,
                                                  source_dir=source_dir)
        return WreckManifest(
            vehicle_tag=vehicle_tag,
            overlay_faces=overlay_faces,
            resolved_plan=effective_plan,
            geometry_result=geometry_result,
            texture_result=texture_result,
            warnings=list(dict.fromkeys(warnings)),
        )
