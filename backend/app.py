"""Starlette + Uvicorn REST API and static asset server for Armored Warfare Vehicle Extractor."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
import subprocess
from pathlib import Path
import sys
import threading
import uuid
from typing import Any

TOOL_ROOT = Path(__file__).resolve().parent.parent
if str(TOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOL_ROOT))

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from backend.catalog_service import CatalogService
from backend.path_picker import TITLES, pick_path
from backend.config_loader import (
    DEFAULT_CONFIG_PATH,
    USER_PATHS,
    ensure_runtime_dirs,
    expand_path,
    index_repository,
    load_config,
    resolve_paths,
    to_api_response,
    update_config,
    validate_environment,
)
from backend.job_manager import JobManager
from backend.routes_preview import PreviewService, VALID_MODES, resolve_effective_skin_tag, validate_cache_key

MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json; charset=utf-8",
    ".png": "image/png",
    ".webp": "image/webp",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
}


class ApiError(Exception):
    """Structured API error mapped to the api_contract.md JSON error envelope."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or {}


def _json_response(payload: Any, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        content=payload,
        status_code=status_code,
        media_type="application/json; charset=utf-8",
    )


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".aw_write_probe_{uuid.uuid4().hex[:8]}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _open_directory_in_os(target_dir: Path) -> None:
    """Open an existing local directory in the OS file explorer."""
    if os.name == "nt":
        os.startfile(str(target_dir))  # type: ignore[attr-defined]
        return
    raise RuntimeError("Opening folders is only supported on Windows in this release")


def _format_config_response(config: dict[str, Any], index_failed: bool = False) -> dict[str, Any]:
    resp = to_api_response(config)
    validation = config.get("validation") or validate_environment(config)
    repo = index_repository(config["resolved"])
    ready = bool(repo and repo.cache_ready())
    resp["checks"]["pak_index_exists"] = ready
    resp["checks"]["pak_index_failed"] = bool(repo and index_failed and not ready)
    resp["checks"]["vehicles_catalog_exists"] = bool(validation.get("vehicles_catalog_exists"))
    return resp


def _safe_static_file(base_dir: Path, rel_path: str) -> Response:
    cleaned = (rel_path or "").replace("\\", "/").lstrip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        raise ApiError(404, "NOT_FOUND", f"Static resource not found: {rel_path}")
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / cleaned).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ApiError(404, "NOT_FOUND", f"Static resource not found: {rel_path}") from exc
    if not candidate.is_file():
        raise ApiError(404, "NOT_FOUND", f"Static resource not found: {rel_path}")
    media_type = MIME_TYPES.get(candidate.suffix.lower())
    return FileResponse(path=candidate, media_type=media_type)


class AppState:
    """Shared application state for routes and background job workers."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        if config is not None:
            resolved_cfg_path = config.get("_config_path") or config_path or DEFAULT_CONFIG_PATH
            self.config_path = Path(resolved_cfg_path)
            merged = dict(config)
            merged.setdefault("_config_path", str(self.config_path))
            if "resolved" not in merged:
                merged["resolved"] = resolve_paths(merged)
            if "validation" not in merged:
                merged["validation"] = validate_environment(merged)
            self.config = merged
        else:
            self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
            self.config = load_config(self.config_path)

        self._config_on_disk = self.config_path.is_file()
        self.index_wakeup = threading.Event()
        self.index_stop = threading.Event()
        self.index_failed = False
        ensure_runtime_dirs(self.config)
        resolved = self.config["resolved"]

        self.catalog = CatalogService(resolved["data_dir"])
        self.jobs = JobManager()
        self._orchestrator: Any = None
        self.preview = PreviewService(
            cache_dir=resolved["preview_cache_dir"],
            catalog_service=self.catalog,
            job_manager=self.jobs,
            orchestrator_getter=self.get_orchestrator,
        )

    def maintain_index(self) -> None:
        """Keep the disk cache usable even when previews are already cached."""
        while not self.index_stop.is_set():
            self.index_wakeup.clear()
            config = self.read_runtime_config()
            failed = False
            try:
                repo = index_repository(config["resolved"])
                if repo and not repo.cache_ready():
                    logging.getLogger("uvicorn.error").info("Building PAK index...")
                    repo.ensure_cache()
                    logging.getLogger("uvicorn.error").info("PAK index ready.")
            except (OSError, ValueError) as error:
                failed = True
                logging.getLogger("uvicorn.error").warning("PAK index unavailable: %s", error)
            except Exception:
                failed = True
                logging.getLogger("uvicorn.error").exception("Could not build PAK index")
            with self._lock:
                if self.config is config:
                    self.index_failed = failed
            self.index_wakeup.wait(60 if failed else 5)

    def read_runtime_config(self) -> dict[str, Any]:
        # The local server can outlive a browser refresh or a removed config.
        with self._lock:
            if self._config_on_disk and not self.config_path.is_file():
                self.config = load_config(self.config_path)
                self._config_on_disk = False
                self._orchestrator = None
                self.preview.set_cache_dir(self.config["resolved"]["preview_cache_dir"])
            return self.config

    def require_paths(self) -> None:
        resolved = self.read_runtime_config()["resolved"]
        if not all(resolved.get(key) for key in USER_PATHS):
            raise ApiError(400, "INVALID_CONFIG", "请先在环境与导出设置中填写并保存五项路径。")

    def get_orchestrator(self) -> Any:
        with self._lock:
            from core.pipeline_orchestrator import PipelineOrchestrator

            vehicle_map = self.catalog.get_vehicle_map()
            if self._orchestrator is None:
                self._orchestrator = PipelineOrchestrator(
                    config=self.config,
                    catalog_vehicles=vehicle_map,
                    detail_lib_meta=self.catalog.get_detail_lib_meta(),
                )
            else:
                if vehicle_map and not getattr(self._orchestrator, "_catalog", None):
                    self._orchestrator._catalog = vehicle_map
                elif vehicle_map and len(vehicle_map) != len(getattr(self._orchestrator, "_catalog", {})):
                    self._orchestrator._catalog = vehicle_map
            return self._orchestrator

    def update_runtime_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ApiError(400, "INVALID_CONFIG", "Request body must be a JSON object")

        key_aliases = {
            "game_pak_root": "game_root",
            "game_root": "game_root",
            "blender_exe": "blender_exe",
            "export_dir": "default_export_dir",
            "default_export_dir": "default_export_dir",
            "preview_cache_dir": "preview_cache_dir",
            "temp_work_dir": "temp_work_dir",
        }

        patch: dict[str, Any] = {}
        invalid_fields: dict[str, str] = {}

        for req_key, target_key in key_aliases.items():
            if req_key not in payload:
                continue
            raw_val = payload[req_key]
            if raw_val is None:
                continue
            if not isinstance(raw_val, str) or not raw_val.strip():
                invalid_fields[req_key] = "Path must be a non-empty string"
                continue
            cleaned = raw_val.strip()
            expanded = expand_path(cleaned)

            if target_key == "game_root":
                if not expanded.is_dir():
                    invalid_fields[req_key] = f"Directory does not exist: {expanded}"
                    continue
            elif target_key == "blender_exe":
                if not expanded.is_file():
                    invalid_fields[req_key] = f"File does not exist: {expanded}"
                    continue
            elif target_key in ("default_export_dir", "preview_cache_dir", "temp_work_dir"):
                if expanded.exists() and not expanded.is_dir():
                    invalid_fields[req_key] = f"Path exists and is not a directory: {expanded}"
                    continue
                if not _is_dir_writable(expanded):
                    invalid_fields[req_key] = f"Directory is not writable: {expanded}"
                    continue

            patch[target_key] = cleaned

        if invalid_fields:
            raise ApiError(
                400,
                "INVALID_CONFIG",
                "One or more configuration paths are invalid or inaccessible",
                details={"fields": invalid_fields},
            )

        with self._lock:
            try:
                updated = update_config(patch, config_path=self.config_path) if patch else load_config(self.config_path)
            except ValueError as exc:
                raise ApiError(400, "INVALID_CONFIG", str(exc)) from exc
            ensure_runtime_dirs(updated)
            self.config = updated
            self.index_failed = False
            self.index_wakeup.set()
            self._config_on_disk = self.config_path.is_file()
            resolved = updated["resolved"]
            self.catalog.set_data_dir(resolved["data_dir"])
            self.preview.set_cache_dir(resolved["preview_cache_dir"])
            if not self._config_on_disk:
                self._orchestrator = None
            elif self._orchestrator is not None:
                self._orchestrator.update_config(updated)
            return _format_config_response(updated)


async def _parse_json_body(request: Request) -> dict[str, Any]:
    try:
        raw = await request.body()
        if not raw:
            return {}
        data = await request.json()
    except Exception as exc:
        raise ApiError(400, "INVALID_JSON", f"Malformed JSON request body: {exc}") from exc
    if not isinstance(data, dict):
        raise ApiError(400, "INVALID_JSON", "JSON request body must be an object")
    return data


def create_app(
    config_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> Starlette:
    """Create the configured Starlette ASGI application."""
    state = AppState(config_path=config_path, config=config)

    async def index_page(request: Request) -> Response:
        web_dir = Path(state.config["resolved"]["web_dir"])
        return _safe_static_file(web_dir, "index.html")

    async def static_styles(request: Request) -> Response:
        web_dir = Path(state.config["resolved"]["web_dir"])
        return _safe_static_file(web_dir / "styles", request.path_params["path"])

    async def static_scripts(request: Request) -> Response:
        web_dir = Path(state.config["resolved"]["web_dir"])
        return _safe_static_file(web_dir / "scripts", request.path_params["path"])

    async def static_vendor(request: Request) -> Response:
        web_dir = Path(state.config["resolved"]["web_dir"])
        return _safe_static_file(web_dir / "vendor", request.path_params["path"])

    async def static_icons(request: Request) -> Response:
        data_dir = Path(state.config["resolved"]["data_dir"])
        return _safe_static_file(data_dir / "icons", request.path_params["path"])

    async def api_health(request: Request) -> Response:
        return _json_response({"status": "ok"})

    async def api_get_config(request: Request) -> Response:
        return _json_response(_format_config_response(state.read_runtime_config(), state.index_failed))

    async def api_update_config(request: Request) -> Response:
        body = await _parse_json_body(request)
        updated = state.update_runtime_config(body)
        return _json_response(updated)

    async def api_list_vehicles(request: Request) -> Response:
        qp = request.query_params
        try:
            page = int(qp.get("page", "1"))
            page_size = int(qp.get("page_size", "40"))
        except ValueError as exc:
            raise ApiError(400, "INVALID_PARAM", f"Invalid integer pagination parameter: {exc}") from exc

        try:
            result = state.catalog.list_vehicles(
                q=qp.get("q"),
                dealer=qp.get("dealer"),
                nationality=qp.get("nationality"),
                tier=qp.get("tier"),
                vehicle_class=qp.get("vehicle_class"),
                tags=qp.get("tags"),
                has_skins=qp.get("has_skins"),
                has_geometry_modules=qp.get("has_geometry_modules"),
                sort=qp.get("sort", "tier"),
                order=qp.get("order"),
                page=page,
                page_size=page_size,
            )
        except ValueError as exc:
            raise ApiError(400, "INVALID_PARAM", str(exc)) from exc
        return _json_response(result)

    async def api_get_vehicle(request: Request) -> Response:
        tag = request.path_params["tag"]
        vehicle = state.catalog.get_vehicle(tag)
        if vehicle is None:
            raise ApiError(404, "NOT_FOUND", f"Vehicle '{tag}' not found")
        return _json_response(vehicle)

    async def api_post_preview(request: Request) -> Response:
        state.require_paths()
        body = await _parse_json_body(request)
        vehicle_tag = body.get("vehicle_tag")
        if not isinstance(vehicle_tag, str) or not vehicle_tag.strip():
            raise ApiError(400, "INVALID_REQUEST", "Field 'vehicle_tag' is required")

        mode = str(body.get("mode") or "intact").strip()
        raw_skin = body.get("skin_tag")
        skin_tag = raw_skin.strip() if isinstance(raw_skin, str) and raw_skin.strip() else None
        module_tags_raw = body.get("module_tags") or []
        if not isinstance(module_tags_raw, list):
            raise ApiError(400, "INVALID_REQUEST", "Field 'module_tags' must be an array of strings")
        module_tags = [str(m) for m in module_tags_raw if isinstance(m, (str, int))]
        force_rebuild = bool(body.get("force_rebuild", False))

        try:
            res = state.preview.request_preview(
                vehicle_tag=vehicle_tag.strip(),
                mode=mode,
                skin_tag=skin_tag,
                module_tags=module_tags,
                force_rebuild=force_rebuild,
                include_collision_proxies=body.get("include_collision_proxies") is not False,
            )
        except LookupError as exc:
            raise ApiError(404, "NOT_FOUND", str(exc)) from exc
        except ValueError as exc:
            raise ApiError(400, "INVALID_REQUEST", str(exc)) from exc
        return _json_response(res)

    async def api_get_preview_file(request: Request) -> Response:
        key = request.path_params["key"]
        if not validate_cache_key(key):
            raise ApiError(400, "INVALID_KEY", f"Invalid preview cache key: {key}")
        glb_path = state.preview.resolve_glb_file(key)
        if glb_path is None:
            raise ApiError(404, "NOT_FOUND", f"Preview file '{key}.glb' not found")
        return FileResponse(path=glb_path, media_type="model/gltf-binary")

    async def api_post_extract(request: Request) -> Response:
        state.require_paths()
        body = await _parse_json_body(request)
        vehicle_tag = body.get("vehicle_tag")
        if not isinstance(vehicle_tag, str) or not vehicle_tag.strip():
            raise ApiError(400, "INVALID_REQUEST", "Field 'vehicle_tag' is required")

        vehicle = state.catalog.get_vehicle(vehicle_tag.strip())
        if vehicle is None:
            raise ApiError(404, "NOT_FOUND", f"Vehicle '{vehicle_tag}' not found")
        canonical_tag = str(vehicle["vehicle_tag"])

        mode = str(body.get("mode") or "intact").strip()
        if mode not in VALID_MODES:
            raise ApiError(
                400,
                "INVALID_REQUEST",
                f"Unsupported mode '{mode}'. Expected one of: {', '.join(VALID_MODES)}",
            )
        supported_modes = vehicle.get("supported_modes") or list(VALID_MODES)
        if mode not in supported_modes:
            raise ApiError(400, "INVALID_REQUEST", f"Vehicle '{canonical_tag}' does not support mode '{mode}'")

        raw_skin = body.get("skin_tag")
        skin_tag = resolve_effective_skin_tag(vehicle, raw_skin if isinstance(raw_skin, str) else None)
        module_tags_raw = body.get("module_tags") or []
        if not isinstance(module_tags_raw, list):
            raise ApiError(400, "INVALID_REQUEST", "Field 'module_tags' must be an array of strings")
        module_tags = [str(m).strip() for m in module_tags_raw if str(m).strip()]

        export_dir_raw = body.get("export_dir")
        export_dir: str | None = None
        if export_dir_raw is not None and str(export_dir_raw).strip():
            expanded_export = expand_path(str(export_dir_raw).strip())
            if expanded_export.exists() and not expanded_export.is_dir():
                raise ApiError(400, "INVALID_PATH", f"export_dir is not a directory: {expanded_export}")
            export_dir = str(expanded_export)

        include_collision_proxies = bool(body.get("include_collision_proxies", True))
        pack_textures_in_blend = bool(body.get("pack_textures_in_blend", False))

        job_id = state.jobs.submit_extract(
            vehicle_tag=canonical_tag,
            mode=mode,
            skin_tag=skin_tag,
            module_tags=module_tags,
            export_dir=export_dir,
            include_collision_proxies=include_collision_proxies,
            pack_textures_in_blend=pack_textures_in_blend,
            orchestrator_getter=state.get_orchestrator,
        )
        return _json_response({"job_id": job_id, "status": "queued"}, status_code=202)

    async def api_get_job(request: Request) -> Response:
        job_id = request.path_params["job_id"]
        raw_offset = request.query_params.get("log_offset", "0")
        try:
            log_offset = int(raw_offset)
        except ValueError as exc:
            raise ApiError(400, "INVALID_PARAM", f"Invalid log_offset: {raw_offset}") from exc
        if log_offset < 0:
            raise ApiError(400, "INVALID_PARAM", "log_offset must be >= 0")

        job_data = state.jobs.get_job(job_id, log_offset=log_offset)
        if job_data is None:
            raise ApiError(404, "NOT_FOUND", f"Job '{job_id}' not found")
        return _json_response(job_data)

    picker_lock = threading.Lock()

    async def api_pick_path(request: Request) -> Response:
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            raise ApiError(403, "INVALID_ORIGIN", "只能从提取器页面打开选择窗口。")
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            raise ApiError(400, "INVALID_REQUEST", "需要 JSON 请求。")
        body = await _parse_json_body(request)
        field, current = body.get("field"), body.get("current", "")
        if not isinstance(field, str) or field not in TITLES or not isinstance(current, str):
            raise ApiError(400, "INVALID_REQUEST", "请选择有效的路径设置项。")
        initial = str(expand_path(current.strip())) if current.strip() else ""
        if not picker_lock.acquire(blocking=False):
            raise ApiError(409, "PICKER_BUSY", "请先完成已打开的选择窗口。")
        try:
            language = "en" if body.get("language") == "en" else "zh-CN"
            selected = await run_in_threadpool(pick_path, field, initial, language)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise ApiError(500, "PICKER_FAILED", "无法打开选择窗口，请手动填写路径。") from exc
        finally:
            picker_lock.release()
        if selected:
            path = Path(selected)
            if field == "blender_exe":
                if path.suffix.lower() != ".exe" or not path.is_file():
                    raise ApiError(400, "INVALID_PATH", "请选择 Blender 的 .exe 文件。")
            elif not path.is_dir():
                raise ApiError(400, "INVALID_PATH", "请选择有效的文件夹。")
        return _json_response({"path": selected})

    async def api_open_folder(request: Request) -> Response:
        body = await _parse_json_body(request)
        raw_path = body.get("path")
        if raw_path is None or not str(raw_path).strip():
            state.require_paths()
            target = Path(state.config["resolved"]["default_export_dir"]).resolve()
        else:
            target = expand_path(str(raw_path).strip()).resolve()

        if not target.exists():
            raise ApiError(404, "NOT_FOUND", f"Directory does not exist: {target}")
        if not target.is_dir():
            raise ApiError(400, "INVALID_PATH", f"Target path is not a directory: {target}")

        try:
            _open_directory_in_os(target)
        except Exception as exc:
            raise ApiError(500, "OPEN_FOLDER_FAILED", f"Failed to open directory: {exc}") from exc

        return _json_response({"opened": True, "path": str(target)})

    async def api_error_handler(request: Request, exc: ApiError) -> Response:
        return _json_response(
            {
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                }
            },
            status_code=exc.status_code,
        )

    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> Response:
        code = "NOT_FOUND" if exc.status_code == 404 else "HTTP_ERROR"
        return _json_response(
            {
                "error": {
                    "code": code,
                    "message": str(exc.detail),
                    "details": {},
                }
            },
            status_code=exc.status_code,
        )

    async def unhandled_error_handler(request: Request, exc: Exception) -> Response:
        return _json_response(
            {
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": f"Internal server error: {exc}",
                    "details": {"exception_type": type(exc).__name__},
                }
            },
            status_code=500,
        )

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        worker = threading.Thread(target=state.maintain_index, name="pak-index", daemon=True)
        worker.start()
        try:
            yield
        finally:
            state.index_stop.set()
            state.index_wakeup.set()
            await run_in_threadpool(worker.join, 2)
            state.jobs.shutdown(wait=False)

    routes = [
        Route("/", index_page, methods=["GET"]),
        Route("/styles/{path:path}", static_styles, methods=["GET"]),
        Route("/scripts/{path:path}", static_scripts, methods=["GET"]),
        Route("/vendor/{path:path}", static_vendor, methods=["GET"]),
        Route("/icons/{path:path}", static_icons, methods=["GET"]),
        Route("/data/icons/{path:path}", static_icons, methods=["GET"]),
        Route("/api/health", api_health, methods=["GET"]),
        Route("/api/config", api_get_config, methods=["GET"]),
        Route("/api/config", api_update_config, methods=["POST", "PUT"]),
        Route("/api/vehicles", api_list_vehicles, methods=["GET"]),
        Route("/api/vehicles/{tag}", api_get_vehicle, methods=["GET"]),
        Route("/api/preview", api_post_preview, methods=["POST"]),
        Route("/api/preview/file/{key}", api_get_preview_file, methods=["GET"]),
        Route("/api/extract", api_post_extract, methods=["POST"]),
        Route("/api/jobs/{job_id}", api_get_job, methods=["GET"]),
        Route("/api/pick_path", api_pick_path, methods=["POST"]),
        Route("/api/open_folder", api_open_folder, methods=["POST"]),
    ]

    app = Starlette(
        debug=False,
        routes=routes,
        lifespan=lifespan,
        exception_handlers={
            ApiError: api_error_handler,
            StarletteHTTPException: http_error_handler,
            Exception: unhandled_error_handler,
        },
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.aw_state = state
    return app


def run_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    config_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    log_level: str = "info",
) -> None:
    """阻塞运行本地 Web 服务，同时托管前端静态资源与 /api/* 接口。"""
    import uvicorn

    app = create_app(config_path=config_path, config=config)
    effective_log = (log_level or "info").lower()
    if config and isinstance(config.get("server"), dict) and not log_level:
        effective_log = str(config["server"].get("log_level", "info")).lower()

    uvicorn.run(
        app,
        host=host,
        port=int(port),
        log_level=effective_log,
        access_log=False,
    )


if __name__ == "__main__":
    run_server()
