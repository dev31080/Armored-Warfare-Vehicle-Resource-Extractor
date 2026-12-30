"""Preview cache management, GLB path safety validation, and async preview scheduling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Sequence

from .catalog_service import CatalogService
from .job_manager import JobManager

CACHE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
VALID_MODES = ("intact", "armor", "wreck")


def validate_cache_key(key: str) -> bool:
    """Ensure preview cache key contains only safe [A-Za-z0-9_-] characters."""
    return bool(key) and bool(CACHE_KEY_RE.fullmatch(key))


def resolve_effective_skin_tag(vehicle_record: dict[str, Any], skin_tag: str | None) -> str:
    """Resolve effective skin tag: explicit non-empty skin_tag wins; empty/None falls back to vehicle default_skin_tag."""
    if isinstance(skin_tag, str) and skin_tag.strip():
        return skin_tag.strip()
    default_tag = str(vehicle_record.get("default_skin_tag") or "").strip()
    return default_tag or "__default__"


def make_cache_key(
    vehicle_tag: str,
    mode: str,
    skin_tag: str = "__default__",
    module_tags: Sequence[str] | None = None,
    include_collision_proxies: bool = True,
    *, vehicle_record: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic, filesystem-safe preview cache key."""
    try:
        from core.preview_builder import PreviewBuilder

        key = PreviewBuilder.make_cache_key(
            vehicle_tag=vehicle_tag,
            mode=mode,  # type: ignore[arg-type]
            skin_tag=skin_tag,
            # Only the builder knows when mutually exclusive inputs are order-sensitive.
            module_tags=module_tags,
            include_collision_proxies=include_collision_proxies,
            vehicle_record=vehicle_record,
        )
        if validate_cache_key(key):
            return key
        sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", str(key))
        if validate_cache_key(sanitized):
            return sanitized
    except ImportError:
        pass

    normalized_modules = sorted({str(t).strip() for t in (module_tags or []) if str(t).strip()})
    safe_tag = re.sub(r"[^A-Za-z0-9_-]", "_", vehicle_tag.strip()) or "vehicle"
    safe_mode = re.sub(r"[^A-Za-z0-9_-]", "_", mode.strip()) or "intact"
    payload = json.dumps(
        {
            "vehicle_tag": vehicle_tag,
            "mode": mode,
            "skin_tag": skin_tag or "__default__",
            "module_tags": normalized_modules,
            **({"include_collision_proxies": bool(include_collision_proxies)} if safe_mode == "armor" else {}),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{safe_tag}__{safe_mode}__{digest}"


def get_preview_file_path(cache_dir: str | Path, key: str) -> Path | None:
    """Resolve and verify a cached GLB file inside <cache_dir>/previews/."""
    if not validate_cache_key(key):
        return None
    previews_dir = (Path(cache_dir) / "previews").resolve()
    candidate = (previews_dir / f"{key}.glb").resolve()
    if candidate.parent != previews_dir:
        return None
    if not candidate.is_file() or candidate.stat().st_size <= 0:
        return None
    return candidate


class PreviewService:
    """Coordinates 3D preview cache lookup, background GLB generation, and file serving."""

    def __init__(
        self,
        *,
        cache_dir: str | Path,
        catalog_service: CatalogService,
        job_manager: JobManager,
        orchestrator_getter: Callable[[], Any],
    ) -> None:
        self.set_cache_dir(cache_dir)
        self._catalog = catalog_service
        self._jobs = job_manager
        self._orchestrator_getter = orchestrator_getter

    @property
    def cache_dir(self) -> Path | None:
        return self._cache_dir

    def set_cache_dir(self, cache_dir: str | Path) -> None:
        self._cache_dir = Path(cache_dir) if cache_dir else None

    def resolve_glb_file(self, key: str) -> Path | None:
        return get_preview_file_path(self._cache_dir, key) if self._cache_dir else None

    def request_preview(
        self,
        *,
        vehicle_tag: str,
        mode: str = "intact",
        skin_tag: str | None = None,
        module_tags: Sequence[str] | None = None,
        force_rebuild: bool = False,
        include_collision_proxies: bool = True,
    ) -> dict[str, Any]:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Expected one of: {', '.join(VALID_MODES)}")

        vehicle_record = self._catalog.get_vehicle(vehicle_tag)
        if vehicle_record is None:
            raise LookupError(f"Vehicle '{vehicle_tag}' not found in catalog")

        canonical_tag = str(vehicle_record["vehicle_tag"])
        supported_modes = vehicle_record.get("supported_modes") or list(VALID_MODES)
        if mode not in supported_modes:
            raise ValueError(f"Vehicle '{canonical_tag}' does not support mode '{mode}'")

        normalized_skin = resolve_effective_skin_tag(vehicle_record, skin_tag)
        normalized_modules = [str(t).strip() for t in (module_tags or []) if str(t).strip()]
        cache_key = make_cache_key(canonical_tag, mode, normalized_skin, normalized_modules,
                                   include_collision_proxies, vehicle_record=vehicle_record)
        preview_url = f"/api/preview/file/{cache_key}"

        if not force_rebuild:
            cached_path = self.resolve_glb_file(cache_key)
            if cached_path is not None:
                return {
                    "status": "ready",
                    "cache_key": cache_key,
                    "skin_tag": normalized_skin,
                    "preview_url": preview_url,
                    "cached": True,
                    "stats": {
                        "file_size_bytes": cached_path.stat().st_size,
                    },
                    "warnings": [],
                }

        def _get_builder(progress_cb: Callable[[str, int, str], None]) -> Any:
            orchestrator = self._orchestrator_getter()
            return orchestrator.get_preview_builder(progress_cb=progress_cb)

        job_id = self._jobs.submit_preview(
            cache_key=cache_key,
            preview_url=preview_url,
            vehicle_record=vehicle_record,
            mode=mode,
            skin_tag=normalized_skin,
            module_tags=normalized_modules,
            force_rebuild=force_rebuild,
            preview_builder_getter=_get_builder,
            include_collision_proxies=include_collision_proxies,
        )
        return {
            "status": "running",
            "job_id": job_id,
            "cache_key": cache_key,
            "skin_tag": normalized_skin,
            "preview_url": preview_url,
        }
