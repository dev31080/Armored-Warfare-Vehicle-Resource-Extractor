"""Background job queue and progress/log manager for extraction and preview tasks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import threading
import time
from typing import Any, Callable, Literal

JobType = Literal["extract", "preview"]
JobStatus = Literal["queued", "running", "done", "error"]

MAX_STORED_JOBS = 200


def _now_hhmmss() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _clamp_progress(value: int | float) -> int:
    return max(0, min(100, int(round(value))))


@dataclass
class JobState:
    job_id: str
    job_type: JobType
    status: JobStatus = "queued"
    progress: int = 0
    stage: str = "queued"
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    cache_key: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_response(self, log_offset: int = 0) -> dict[str, Any]:
        safe_offset = max(0, min(log_offset, len(self.logs)))
        return {
            "job_id": self.job_id,
            "type": self.job_type,
            "status": self.status,
            "progress": self.progress,
            "stage": self.stage,
            "logs": self.logs[safe_offset:],
            "next_log_offset": len(self.logs),
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    """Thread-safe async job queue for vehicle extraction and 3D preview generation."""

    def __init__(self, max_extract_workers: int = 1, max_preview_workers: int = 2) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, JobState] = {}
        self._job_order: list[str] = []
        self._active_preview_keys: dict[str, str] = {}
        self._seq_counter = 0
        self._extract_executor = ThreadPoolExecutor(
            max_workers=max_extract_workers,
            thread_name_prefix="aw-extract",
        )
        self._preview_executor = ThreadPoolExecutor(
            max_workers=max_preview_workers,
            thread_name_prefix="aw-preview",
        )

    def _next_job_id(self, prefix: str) -> str:
        with self._lock:
            self._seq_counter += 1
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return f"{prefix}_{stamp}_{self._seq_counter:04d}"

    def _prune_old_jobs(self) -> None:
        while len(self._job_order) > MAX_STORED_JOBS:
            oldest_id = self._job_order[0]
            oldest = self._jobs.get(oldest_id)
            if oldest and oldest.status in ("queued", "running"):
                break
            self._job_order.pop(0)
            self._jobs.pop(oldest_id, None)

    def append_log(self, job_id: str, message: str, stage: str | None = None, progress: int | None = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if stage:
                job.stage = str(stage)
            if progress is not None:
                job.progress = _clamp_progress(progress)
            if message:
                line = f"[{_now_hhmmss()}] {message}"
                if not job.logs or job.logs[-1] != line:
                    job.logs.append(line)
            job.updated_at = time.time()

    def _mark_running(self, job_id: str, stage: str = "starting", message: str = "") -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "running"
            job.stage = stage
            if message:
                job.logs.append(f"[{_now_hhmmss()}] {message}")
            job.updated_at = time.time()

    def _mark_done(self, job_id: str, result: dict[str, Any], message: str = "") -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "done"
            job.progress = 100
            job.stage = "done"
            job.result = result
            job.error = None
            if message:
                job.logs.append(f"[{_now_hhmmss()}] {message}")
            if job.cache_key and self._active_preview_keys.get(job.cache_key) == job_id:
                self._active_preview_keys.pop(job.cache_key, None)
            job.updated_at = time.time()

    def _mark_error(
        self,
        job_id: str,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "error"
            job.stage = "error"
            job.result = result
            job.error = {
                "code": code,
                "message": message,
                "details": details or {},
            }
            job.logs.append(f"[{_now_hhmmss()}] [ERROR:{code}] {message}")
            if job.cache_key and self._active_preview_keys.get(job.cache_key) == job_id:
                self._active_preview_keys.pop(job.cache_key, None)
            job.updated_at = time.time()

    def get_job(self, job_id: str, log_offset: int = 0) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return job.to_response(log_offset=log_offset)

    def get_active_preview_job(self, cache_key: str) -> JobState | None:
        with self._lock:
            job_id = self._active_preview_keys.get(cache_key)
            if not job_id:
                return None
            job = self._jobs.get(job_id)
            if job and job.status in ("queued", "running"):
                return job
            self._active_preview_keys.pop(cache_key, None)
            return None

    def submit_extract(
        self,
        *,
        vehicle_tag: str,
        mode: str,
        skin_tag: str,
        module_tags: list[str],
        export_dir: str | None,
        include_collision_proxies: bool,
        pack_textures_in_blend: bool,
        orchestrator_getter: Callable[[], Any],
    ) -> str:
        job_id = self._next_job_id("ext")
        job = JobState(
            job_id=job_id,
            job_type="extract",
            status="queued",
            progress=0,
            stage="queued",
            logs=[f"[{_now_hhmmss()}] 任务已入队: {vehicle_tag} ({mode}, skin={skin_tag})"],
        )
        with self._lock:
            self._jobs[job_id] = job
            self._job_order.append(job_id)
            self._prune_old_jobs()

        def _worker() -> None:
            self._mark_running(job_id, stage="initializing", message="正在初始化提取管线...")
            try:
                from core.pipeline_orchestrator import ExtractionRequest
            except ImportError as exc:
                self._mark_error(
                    job_id,
                    "CORE_NOT_READY",
                    f"核心编排模块 core.pipeline_orchestrator 尚未就绪: {exc}",
                )
                return

            try:
                orchestrator = orchestrator_getter()
                req = ExtractionRequest(
                    vehicle_tag=vehicle_tag,
                    mode=mode,  # type: ignore[arg-type]
                    skin_tag=skin_tag,
                    module_tags=list(module_tags),
                    export_dir=export_dir,
                    include_collision_proxies=include_collision_proxies,
                    pack_textures_in_blend=pack_textures_in_blend,
                )

                def _progress_cb(stage: str, percent: int, msg: str) -> None:
                    self.append_log(job_id, msg, stage=stage, progress=percent)

                res = orchestrator.run_extraction(req, progress_cb=_progress_cb)
                result_payload = {
                    "output_dir": str(res.output_dir),
                    "blend_path": str(res.blend_path) if res.blend_path else None,
                    "manifest_path": str(res.manifest_path),
                    "source_files_count": int(res.source_files_count),
                    "textures_count": int(res.textures_count),
                    "warnings": list(res.warnings or []),
                    "duration_sec": float(res.duration_sec),
                }
                if bool(getattr(res, "success", False)):
                    self._mark_done(
                        job_id,
                        result_payload,
                        message=f"提取完成: {result_payload['blend_path'] or result_payload['output_dir']}",
                    )
                else:
                    self._mark_error(
                        job_id,
                        "EXTRACTION_FAILED",
                        "整车提取未能生成有效 .blend 文件，请查看 warnings 与日志。",
                        details={"warnings": result_payload["warnings"], "manifest_path": result_payload["manifest_path"]},
                        result=result_payload,
                    )
            except ImportError as exc:
                self._mark_error(
                    job_id,
                    "CORE_NOT_READY",
                    f"依赖的 core 子模块尚未全部就绪: {exc}",
                )
            except Exception as exc:
                self._mark_error(
                    job_id,
                    "EXTRACTION_ERROR",
                    f"提取过程发生异常: {exc}",
                    details={"exception_type": type(exc).__name__},
                )

        self._extract_executor.submit(_worker)
        return job_id

    def submit_preview(
        self,
        *,
        cache_key: str,
        preview_url: str,
        vehicle_record: dict[str, Any],
        mode: str,
        skin_tag: str,
        module_tags: list[str],
        force_rebuild: bool,
        preview_builder_getter: Callable[[Callable[[str, int, str], None]], Any],
        include_collision_proxies: bool = True,
    ) -> str:
        with self._lock:
            if not force_rebuild:
                existing = self.get_active_preview_job(cache_key)
                if existing is not None:
                    return existing.job_id

            job_id = self._next_job_id("prev")
            job = JobState(
                job_id=job_id,
                job_type="preview",
                status="queued",
                progress=0,
                stage="queued",
                cache_key=cache_key,
                logs=[
                    f"[{_now_hhmmss()}] 预览任务已入队: {vehicle_record.get('vehicle_tag')} ({mode}, skin={skin_tag})"
                ],
            )
            self._jobs[job_id] = job
            self._job_order.append(job_id)
            self._active_preview_keys[cache_key] = job_id
            self._prune_old_jobs()

        def _worker() -> None:
            self._mark_running(job_id, stage="initializing", message="正在准备 3D 预览管线...")

            def _progress_cb(stage: str, percent: int, msg: str) -> None:
                self.append_log(job_id, msg, stage=stage, progress=percent)

            try:
                builder = preview_builder_getter(_progress_cb)
                preview_res = builder.build_preview(
                    vehicle_record=vehicle_record,
                    mode=mode,
                    skin_tag=skin_tag,
                    module_tags=list(module_tags),
                    force_rebuild=force_rebuild,
                    progress_cb=_progress_cb,
                    **({"include_collision_proxies": False} if mode == "armor" and not include_collision_proxies else {}),
                )
                resolved_key = str(getattr(preview_res, "cache_key", cache_key) or cache_key)
                glb_path = Path(getattr(preview_res, "glb_path"))
                stats = dict(getattr(preview_res, "stats", {}) or {})
                if glb_path.is_file() and "file_size_bytes" not in stats:
                    stats["file_size_bytes"] = glb_path.stat().st_size

                result_payload = {
                    "cache_key": resolved_key,
                    "preview_url": f"/api/preview/file/{resolved_key}",
                    "stats": stats,
                    "warnings": list(getattr(preview_res, "warnings", []) or []),
                }
                self._mark_done(job_id, result_payload, message=f"3D 预览构建完成: {resolved_key}")
            except ImportError as exc:
                self._mark_error(
                    job_id,
                    "CORE_NOT_READY",
                    f"预览构建模块尚未就绪: {exc}",
                )
            except Exception as exc:
                self._mark_error(
                    job_id,
                    "PREVIEW_ERROR",
                    f"3D 预览生成失败: {exc}",
                    details={"exception_type": type(exc).__name__},
                )

        self._preview_executor.submit(_worker)
        return job_id

    def shutdown(self, wait: bool = False) -> None:
        self._extract_executor.shutdown(wait=wait)
        self._preview_executor.shutdown(wait=wait)
