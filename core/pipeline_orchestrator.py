"""End-to-end extraction pipeline orchestrator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Callable, Literal, Sequence
import uuid

ExtractMode = Literal["intact", "armor", "wreck"]
ProgressCallback = Callable[[str, int, str], None]

TOOL_ROOT = Path(__file__).resolve().parent.parent


def _to_serializable(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_serializable(obj.to_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_serializable(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def _sanitize_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    return cleaned.strip("._") or "vehicle"


def _expand_path(raw: str | Path, base_dir: Path = TOOL_ROOT) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(raw).strip()))
    p = Path(expanded)
    if not p.is_absolute():
        p = base_dir / p
    return Path(os.path.normpath(str(p)))


@dataclass
class ExtractionRequest:
    vehicle_tag: str
    mode: ExtractMode = "intact"
    skin_tag: str = "__default__"
    module_tags: list[str] = field(default_factory=list)
    export_dir: str | Path | None = None
    include_collision_proxies: bool = True
    pack_textures_in_blend: bool = False

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(asdict(self))


@dataclass
class ExtractionResult:
    success: bool
    vehicle_tag: str
    mode: ExtractMode
    output_dir: Path
    blend_path: Path | None
    manifest_path: Path
    source_files_count: int
    textures_count: int
    warnings: list[str]
    validation: dict[str, Any]
    duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        return _to_serializable(asdict(self))


class PipelineOrchestrator:
    """Coordinates asset resolution, PAK extraction, texture/geometry/armor/wreck pipelines, and Blender assembly."""

    def __init__(
        self,
        config: dict[str, Any],
        catalog_vehicles: dict[str, dict[str, Any]] | Sequence[dict[str, Any]] | None = None,
        detail_lib_meta: dict[str, Any] | None = None,
    ) -> None:
        self._config = dict(config)
        self._paths = self._resolve_config_paths(self._config)
        self._lock = threading.RLock()

        if catalog_vehicles is None:
            self._catalog = self._load_catalog_from_disk()
        elif isinstance(catalog_vehicles, dict):
            self._catalog = dict(catalog_vehicles)
        else:
            self._catalog = {
                str(item["vehicle_tag"]): item
                for item in catalog_vehicles
                if isinstance(item, dict) and item.get("vehicle_tag")
            }

        self._detail_lib_meta = (
            detail_lib_meta if detail_lib_meta is not None else self._load_detail_meta_from_disk()
        )
        self._cosmetic_overrides = self._load_cosmetic_overrides_from_disk()

        self._pak_repo: Any = None
        self._asset_resolver: Any = None
        self._texture_pipeline: Any = None
        self._geometry_converter: Any = None
        self._armor_extractor: Any = None
        self._wreck_pipeline: Any = None
        self._blender_builder: Any = None
        self._preview_builder: Any = None

    @staticmethod
    def _resolve_config_paths(config: dict[str, Any]) -> dict[str, Path]:
        resolved = config.get("resolved") if isinstance(config.get("resolved"), dict) else {}

        def pick(*keys: str, default: str = "") -> Path:
            for k in keys:
                val = resolved.get(k) or config.get(k)
                if val:
                    return _expand_path(val)
            if not default:
                raise ValueError(f"请在环境与导出设置中配置路径：{keys[-1]}")
            return _expand_path(default)

        return {
            "game_root": pick("game_root", "game_pak_root"),
            "pak_index_dir": Path(resolved["pak_index_path"]).parent if resolved.get("pak_index_path") else TOOL_ROOT,
            "blender_exe": pick("blender_exe"),
            "cgf_converter_exe": TOOL_ROOT / "tools" / "cgf-converter.exe",
            "export_dir": pick("default_export_dir", "export_dir"),
            "preview_cache_dir": pick("preview_cache_dir", default="cache"),
            "temp_work_dir": pick("temp_work_dir", default="work"),
            "data_dir": pick("data_dir", default="data"),
        }

    def _load_catalog_from_disk(self) -> dict[str, dict[str, Any]]:
        catalog_path = self._paths["data_dir"] / "vehicles_343.json"
        if not catalog_path.is_file():
            return {}
        data = json.loads(catalog_path.read_text(encoding="utf-8"))
        vehicles = data.get("vehicles", []) if isinstance(data, dict) else data
        return {
            str(v["vehicle_tag"]): v
            for v in vehicles
            if isinstance(v, dict) and v.get("vehicle_tag")
        }

    def _load_detail_meta_from_disk(self) -> dict[str, Any]:
        detail_path = self._paths["data_dir"] / "detail_lib_meta.json"
        if not detail_path.is_file():
            return {}
        loaded = json.loads(detail_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            return {str(item.get("index", i)): item for i, item in enumerate(loaded) if isinstance(item, dict)}
        return loaded if isinstance(loaded, dict) else {}

    def _load_cosmetic_overrides_from_disk(self) -> dict[str, Any]:
        overrides_path = self._paths["data_dir"] / "cosmetic_overrides.json"
        if not overrides_path.is_file():
            return {}
        loaded = json.loads(overrides_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}

    @staticmethod
    def resolve_effective_skin_tag(vehicle_record: dict[str, Any], skin_tag: str | None) -> str:
        """Resolve empty skin_tag to vehicle default_skin_tag while preserving explicit '__default__'."""
        if skin_tag is not None and str(skin_tag).strip():
            return str(skin_tag).strip()
        default_skin = str(vehicle_record.get("default_skin_tag") or "").strip()
        return default_skin or "__default__"

    def update_config(self, config: dict[str, Any]) -> None:
        with self._lock:
            self._config = dict(config)
            self._paths = self._resolve_config_paths(self._config)
            self._cosmetic_overrides = self._load_cosmetic_overrides_from_disk()
            self._pak_repo = None
            self._asset_resolver = None
            self._texture_pipeline = None
            self._geometry_converter = None
            self._armor_extractor = None
            self._wreck_pipeline = None
            self._blender_builder = None
            self._preview_builder = None

    def _ensure_components(self, progress_cb: ProgressCallback | None = None) -> None:
        with self._lock:
            if self._pak_repo is None:
                from .pak_reader import PakRepository

                self._paths["preview_cache_dir"].mkdir(parents=True, exist_ok=True)
                repository = PakRepository(
                    pak_root=self._paths["game_root"],
                    cache_dir=self._paths["pak_index_dir"],
                )
                if progress_cb:
                    progress_cb("pak_index", 5, "正在加载 PAK 资源索引...")
                repository.load_or_build_index(progress_cb=progress_cb)
                self._pak_repo = repository

            if self._asset_resolver is None:
                from .asset_resolver import AssetResolver

                ar_params = inspect.signature(AssetResolver.__init__).parameters
                ar_kwargs: dict[str, Any] = {"detail_lib_meta": self._detail_lib_meta}
                if "cosmetic_overrides" in ar_params and self._cosmetic_overrides:
                    ar_kwargs["cosmetic_overrides"] = self._cosmetic_overrides
                self._asset_resolver = AssetResolver(self._pak_repo, **ar_kwargs)

            if self._texture_pipeline is None:
                from .texture_pipeline import TexturePipeline

                self._texture_pipeline = TexturePipeline(self._pak_repo, detail_lib_meta=self._detail_lib_meta)

            if self._geometry_converter is None:
                from .geometry_converter import GeometryConverter

                self._geometry_converter = GeometryConverter(self._paths["cgf_converter_exe"])

            if self._armor_extractor is None:
                from .armor_physics import ArmorPhysicsExtractor

                self._armor_extractor = ArmorPhysicsExtractor()

            if self._wreck_pipeline is None:
                from .wreck_pipeline import WreckPipeline

                self._wreck_pipeline = WreckPipeline()

            if self._blender_builder is None:
                from .blender_builder import BlenderBuilder

                self._blender_builder = BlenderBuilder(self._paths["blender_exe"])

    def get_preview_builder(self, progress_cb: ProgressCallback | None = None) -> Any:
        with self._lock:
            self._ensure_components(progress_cb=progress_cb)
            if self._preview_builder is None:
                from .preview_builder import PreviewBuilder

                self._preview_builder = PreviewBuilder(
                    cache_dir=self._paths["preview_cache_dir"],
                    pak_repo=self._pak_repo,
                    asset_resolver=self._asset_resolver,
                    geometry_converter=self._geometry_converter,
                    texture_pipeline=self._texture_pipeline,
                    armor_extractor=self._armor_extractor,
                    wreck_pipeline=self._wreck_pipeline,
                )
            return self._preview_builder

    @staticmethod
    def _collect_source_paths(asset_plan: Any) -> list[str]:
        candidates: list[str] = []

        def add(path_val: str | None) -> None:
            if path_val and isinstance(path_val, str):
                norm = path_val.strip().replace("\\", "/").lstrip("/")
                if norm and norm not in candidates:
                    candidates.append(norm)

        add(getattr(asset_plan, "main_model_path", None))
        add(getattr(asset_plan, "cdf_path", None))
        for part in getattr(asset_plan, "parts", []) or []:
            add(getattr(part, "source_path", None))
        for mtl in getattr(asset_plan, "material_files", []) or []:
            add(mtl)
        overrides = getattr(asset_plan, "palette_overrides", {}) or {}
        for orig_p, override_p in overrides.items():
            add(orig_p)
            add(override_p)
        for anim in getattr(asset_plan, "animation_files", []) or []:
            add(anim)
        for door_anim in getattr(asset_plan, "door_animations", []) or []:
            if isinstance(door_anim, dict):
                add(door_anim.get("chr_path"))
                add(door_anim.get("chrparams_path"))
                add(door_anim.get("caf_open"))
                add(door_anim.get("caf_close"))
                for caf in door_anim.get("caf_files") or []:
                    add(caf)
            else:
                add(getattr(door_anim, "chr_path", None))
                add(getattr(door_anim, "chrparams_path", None))
                add(getattr(door_anim, "caf_open", None))
                add(getattr(door_anim, "caf_close", None))
                for caf in getattr(door_anim, "caf_files", []) or []:
                    add(caf)
        for phys in getattr(asset_plan, "physics_sources", []) or []:
            add(phys)
        for tex in getattr(asset_plan, "universal_textures", []) or []:
            add(tex)
        cosmetic_ov = getattr(asset_plan, "cosmetic_override", None)
        if isinstance(cosmetic_ov, dict):
            add(cosmetic_ov.get("pattern_dds"))
            add(cosmetic_ov.get("camo_pattern_dds"))
            for extra_tex in cosmetic_ov.get("textures") or []:
                add(extra_tex)
        return candidates

    def _extract_sources(
        self,
        virtual_paths: Sequence[str],
        source_dir: Path,
        warnings: list[str],
    ) -> dict[str, Path]:
        extracted: dict[str, Path] = {}
        from .pak_reader import staged_source_files
        existing_paths = staged_source_files(self._pak_repo, virtual_paths, warnings)

        if existing_paths:
            extracted.update(self._pak_repo.extract_many(existing_paths, source_dir, preserve_tree=True))

        # Best-effort extraction of textures referenced inside extracted .mtl XML files.
        mtl_tex_paths = self._discover_mtl_textures(extracted)
        missing_from_batch = [p for p in mtl_tex_paths if p not in extracted and self._pak_repo.exists(p)]
        if missing_from_batch:
            extracted.update(self._pak_repo.extract_many(missing_from_batch, source_dir, preserve_tree=True))
            mtl_mips: list[str] = []
            for vp in missing_from_batch:
                if vp.lower().endswith(".dds"):
                    for mip_idx in range(10):
                        mip_vp = f"{vp}.{mip_idx}"
                        if self._pak_repo.exists(mip_vp):
                            mtl_mips.append(mip_vp)
            if mtl_mips:
                extracted.update(self._pak_repo.extract_many(mtl_mips, source_dir, preserve_tree=True))

        return extracted

    @staticmethod
    def _discover_mtl_textures(extracted_sources: dict[str, Path]) -> list[str]:
        import xml.etree.ElementTree as ET

        found: list[str] = []
        seen: set[str] = set()
        for vp, local_path in extracted_sources.items():
            if not vp.lower().endswith(".mtl") or not local_path.is_file():
                continue
            try:
                root = ET.fromstring(local_path.read_text(encoding="utf-8", errors="ignore"))
            except ET.ParseError:
                continue
            for tex_el in root.iter("Texture"):
                raw_file = (tex_el.attrib.get("File") or "").strip().replace("\\", "/").lstrip("/")
                if not raw_file:
                    continue
                norm = raw_file.lower()
                if not norm.endswith(".dds"):
                    norm = os.path.splitext(norm)[0] + ".dds"
                if norm not in seen:
                    seen.add(norm)
                    found.append(norm)
        return found

    @staticmethod
    def _count_texture_files(textures_dir: Path) -> int:
        if not textures_dir.is_dir():
            return 0
        return sum(1 for p in textures_dir.rglob("*") if p.is_file())

    def run_extraction(
        self,
        request: ExtractionRequest,
        progress_cb: ProgressCallback | None = None,
    ) -> ExtractionResult:
        started = time.monotonic()

        def emit(stage: str, percent: int, message: str) -> None:
            if progress_cb:
                progress_cb(stage, max(0, min(100, int(percent))), message)

        if request.mode not in ("intact", "armor", "wreck"):
            raise ValueError(f"Unsupported mode: {request.mode!r}")

        vehicle_record = self._catalog.get(request.vehicle_tag)
        if vehicle_record is None:
            raise KeyError(f"Unknown vehicle_tag: {request.vehicle_tag!r}")

        emit("init", 2, f"初始化 {request.vehicle_tag} ({request.mode}) 提取任务...")
        self._ensure_components(progress_cb=progress_cb)

        base_export_dir = _expand_path(request.export_dir) if request.export_dir else self._paths["export_dir"]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"{_sanitize_slug(request.vehicle_tag)}_{request.mode}_{timestamp}"
        output_dir = base_export_dir / folder_name
        source_dir = output_dir / "source"
        textures_dir = output_dir / "textures"
        output_dir.mkdir(parents=True, exist_ok=True)
        source_dir.mkdir(parents=True, exist_ok=True)
        textures_dir.mkdir(parents=True, exist_ok=True)

        work_dir = self._paths["temp_work_dir"] / f"extract_{uuid.uuid4().hex[:12]}"
        geom_work_dir = work_dir / "geometry"
        work_dir.mkdir(parents=True, exist_ok=True)
        geom_work_dir.mkdir(parents=True, exist_ok=True)

        warnings: list[str] = []
        blend_out_path = output_dir / f"{_sanitize_slug(request.vehicle_tag)}_{request.mode}.blend"
        manifest_path = output_dir / "export_manifest.json"
        blender_log_path = work_dir / "blender_build.log"
        validation_out_path = work_dir / "blender_validation.json"

        try:
            effective_skin_tag = self.resolve_effective_skin_tag(vehicle_record, request.skin_tag)
            emit("resolve", 12, "正在解析车辆几何、模块与涂装配置...")
            asset_plan = self._asset_resolver.resolve(
                vehicle_record=vehicle_record,
                mode=request.mode,
                skin_tag=effective_skin_tag,
                module_tags=list(request.module_tags),
            )
            warnings.extend(getattr(asset_plan, "warnings", []) or [])

            emit("pak_extract", 24, "正在从 PAK 解包并校验源文件...")
            source_paths = self._collect_source_paths(asset_plan)
            extracted_sources = self._extract_sources(source_paths, source_dir, warnings)
            emit("pak_extract", 35, f"已解包 {len(extracted_sources)} 个源文件（CRC 校验通过）")

            geometry_result: Any = None
            texture_result: Any = None
            armor_result: Any = None

            if request.mode == "intact":
                emit("texture_pipeline", 45, "正在处理分层材质与烘焙 BaseColor/AO/PBR 贴图...")
                texture_result = self._texture_pipeline.process_materials(
                    asset_plan=asset_plan,
                    source_dir=source_dir,
                    textures_out_dir=textures_dir,
                    preview_max_res=None,
                )
                warnings.extend(getattr(texture_result, "warnings", []) or [])

                emit("geometry_converter", 62, "正在转换 CGF/CGA/CHR 几何并解析挂点与后坐动画...")
                geometry_result = self._geometry_converter.convert_assets(
                    asset_plan=asset_plan,
                    source_dir=source_dir,
                    work_dir=geom_work_dir,
                    mtl_slot_map=getattr(texture_result, "mtl_slot_map", None),
                )
                from .wreck_surfaces import reconcile_static_surfaces
                reconcile_static_surfaces(request.vehicle_tag, geometry_result, texture_result,
                                          geom_work_dir, mode="intact")
                warnings.extend(getattr(geometry_result, "warnings", []) or [])

            elif request.mode == "wreck":
                emit("wreck_pipeline", 50, "正在构建战损几何与损毁贴图管线...")
                wreck_manifest = self._wreck_pipeline.prepare(
                    asset_plan=asset_plan,
                    source_dir=source_dir,
                    work_dir=geom_work_dir,
                    textures_out_dir=textures_dir,
                    pak_repo=self._pak_repo,
                    geometry_converter=self._geometry_converter,
                    texture_pipeline=self._texture_pipeline,
                    preview_max_res=None,
                )
                geometry_result = wreck_manifest.geometry_result
                texture_result = wreck_manifest.texture_result
                warnings.extend(getattr(wreck_manifest, "warnings", []) or [])

            elif request.mode == "armor":
                emit("geometry_converter", 48, "正在解析车辆节点挂点层级...")
                geometry_result = self._geometry_converter.convert_assets(
                    asset_plan=asset_plan,
                    source_dir=source_dir,
                    work_dir=geom_work_dir,
                    mtl_slot_map=None,
                )
                warnings.extend(getattr(geometry_result, "warnings", []) or [])

                emit("armor_physics", 65, "正在解析 MeshPhysicsData 0x800 装甲判定几何...")
                armor_result = self._armor_extractor.extract(
                    asset_plan=asset_plan,
                    source_dir=source_dir,
                    geometry_result=geometry_result,
                    include_collision_proxies=request.include_collision_proxies,
                )
                warnings.extend(getattr(armor_result, "warnings", []) or [])

            emit("blender_build", 78, "正在调用 Blender 组装规范 .blend 场景...")
            blender_manifest: dict[str, Any] = {
                "vehicle_tag": request.vehicle_tag,
                "vehicle_name": vehicle_record.get("name", request.vehicle_tag),
                "mode": request.mode,
                "skin_tag": getattr(asset_plan, "skin_tag", effective_skin_tag),
                "active_modules": list(getattr(asset_plan, "active_modules", request.module_tags)),
                "blend_out_path": str(blend_out_path),
                "textures_dir": str(textures_dir),
                "validation_out_path": str(validation_out_path),
                "geometry_parts": _to_serializable(getattr(geometry_result, "parts", [])) if geometry_result else [],
                "materials": _to_serializable(getattr(texture_result, "materials", {})) if texture_result else {},
                "recoil_clips": _to_serializable(getattr(geometry_result, "recoil_clips", [])) if geometry_result else [],
                "animations": list(getattr(asset_plan, "animation_files", []) or []),
                "door_clips": _to_serializable(getattr(geometry_result, "door_clips", [])) if geometry_result else [],
                "cga_nodes": _to_serializable(getattr(geometry_result, "cga_nodes", [])) if geometry_result else [],
                "armor_data": _to_serializable(armor_result) if armor_result is not None else None,
                "options": {
                    "pack_textures": bool(request.pack_textures_in_blend),
                    "add_nla": request.mode == "intact",
                    "include_collision_proxies": bool(request.include_collision_proxies),
                },
            }

            if (request.mode == "intact" and request.vehicle_tag == "ZTQ-15_Hull01"
                    and blender_manifest["skin_tag"] in {"ZTQ-15_CNAA2021CN_Skin_Bundle", "ZTQ-15_CNAA2021_Skin_Bundle"}):
                from .electra_sources import prepare
                fx_name = "Awakening" if blender_manifest["skin_tag"] == "ZTQ-15_CNAA2021_Skin_Bundle" else "Electra"
                try:
                    blender_manifest["electra"] = prepare(self._texture_pipeline, source_dir, textures_dir, work_dir)
                    blender_manifest["electra"]["skin_name"] = fx_name
                except (ValueError, KeyError, OSError) as exc:
                    warnings.append(f"{fx_name} particle source unavailable: {exc}")

            if (request.mode == "intact" and
                    (blender_manifest["skin_tag"] or "").endswith("_BattlePass06_Skin_Bundle")):
                from .vagabond_sources import prepare
                try:
                    effect = prepare(self._texture_pipeline, source_dir, textures_dir, work_dir,
                                     request.vehicle_tag, blender_manifest["skin_tag"])
                    if effect:
                        blender_manifest["vagabond"] = effect
                except (ValueError, KeyError, OSError) as exc:
                    warnings.append(f"Vagabond particle source unavailable: {exc}")

            build_result = self._blender_builder.build(
                manifest=blender_manifest,
                log_path=blender_log_path,
            )
            warnings.extend(getattr(build_result, "warnings", []) or [])
            validation_report = dict(getattr(build_result, "validation_report", {}) or {})
            success = bool(getattr(build_result, "success", False)) and blend_out_path.is_file()

            emit("manifest", 95, "正在写入 export_manifest.json...")
            dedup_warnings = list(dict.fromkeys(str(w) for w in warnings if w))
            textures_count = self._count_texture_files(textures_dir)
            duration_sec = round(time.monotonic() - started, 3)

            manifest_payload = {
                "schema_version": "1.0",
                "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "success": success,
                "request": request.to_dict(),
                "vehicle": {
                    "id": vehicle_record.get("id"),
                    "vehicle_tag": request.vehicle_tag,
                    "name": vehicle_record.get("name"),
                    "tier": vehicle_record.get("tier"),
                    "vehicle_class": vehicle_record.get("vehicle_class"),
                    "dealer": vehicle_record.get("dealer"),
                },
                "resolved_plan": _to_serializable(asset_plan),
                "outputs": {
                    "output_dir": str(output_dir),
                    "source_dir": str(source_dir),
                    "textures_dir": str(textures_dir),
                    "blend_path": str(blend_out_path) if blend_out_path.is_file() else None,
                    "source_files_count": len(extracted_sources),
                    "textures_count": textures_count,
                },
                "validation": validation_report,
                "warnings": dedup_warnings,
                "duration_sec": duration_sec,
            }
            manifest_path.write_text(
                json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            emit("done", 100, "整车提取完成" if success else "整车提取完成（存在构建异常，请检查 warnings）")
            return ExtractionResult(
                success=success,
                vehicle_tag=request.vehicle_tag,
                mode=request.mode,
                output_dir=output_dir,
                blend_path=blend_out_path if blend_out_path.is_file() else None,
                manifest_path=manifest_path,
                source_files_count=len(extracted_sources),
                textures_count=textures_count,
                warnings=dedup_warnings,
                validation=validation_report,
                duration_sec=duration_sec,
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
