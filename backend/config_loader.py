"""Configuration loader, path resolver, and runtime directory manager for the extractor."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

TOOL_ROOT: Path = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT: Path = TOOL_ROOT.parent
DEFAULT_CONFIG_PATH: Path = TOOL_ROOT / "config.json"
PAK_INDEX_PATH: Path = TOOL_ROOT / "pak_index.jsonl"

DEFAULT_DIRS = {"preview_cache_dir": "cache", "temp_work_dir": "work"}
USER_PATHS = ("game_pak_root", "export_dir", "blender_exe", *DEFAULT_DIRS)

DEFAULT_CONFIG: dict[str, Any] = {
    "version": "1.0.0",
    **dict.fromkeys(USER_PATHS, ""),
    **DEFAULT_DIRS,
    "pak_subdirs": ["gamesdk", "engine", "localization"],
    "data_dir": "data",
    "web_dir": "web",
    "server": {
        "host": "127.0.0.1",
        "preferred_port": 8765,
        "port_range": [8765, 8865],
        "open_browser": True,
        "log_level": "info",
    },
}

_CONFIG_LOCK = threading.RLock()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _normalize_aliases(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize legacy/alias keys to the canonical api_contract.md schema."""
    data = copy.deepcopy(raw)
    # Bundled files always travel with the launcher, even with an older config.
    data.pop("cgf_converter_exe", None)
    data.pop("pak_index_path", None)
    if "game_root" in data and "game_pak_root" not in data:
        data["game_pak_root"] = data.pop("game_root")
    else:
        data.pop("game_root", None)
    if "default_export_dir" in data and "export_dir" not in data:
        data["export_dir"] = data.pop("default_export_dir")
    else:
        data.pop("default_export_dir", None)
    return data


def expand_path(raw_path: str | Path, base_dir: Path = TOOL_ROOT) -> Path:
    """Expand environment variables and user home, resolving relative paths against base_dir."""
    text = str(raw_path).strip()
    if not text:
        return base_dir.resolve()
    expanded = os.path.expandvars(os.path.expanduser(text))
    candidate = Path(expanded)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return Path(os.path.normpath(str(candidate)))


def _is_dir_writable(target: Path) -> bool:
    """Check whether target directory exists (or can be created) and accepts file writes."""
    try:
        if target.exists() and not target.is_dir():
            return False
        target.mkdir(parents=True, exist_ok=True)
        fd, probe_name = tempfile.mkstemp(prefix=".aw_probe_", dir=str(target))
        os.close(fd)
        Path(probe_name).unlink(missing_ok=True)
        return True
    except OSError:
        return False


def resolve_paths(config: dict[str, Any]) -> dict[str, str]:
    """Resolve all configured filesystem paths to normalized absolute strings."""
    def configured(key: str) -> str:
        value = str(config.get(key) or "").strip() or DEFAULT_DIRS.get(key, "")
        return str(expand_path(value)) if value else ""

    game_pak_root = configured("game_pak_root")
    export_dir = configured("export_dir")

    return {
        "tool_root": str(TOOL_ROOT),
        "workspace_root": str(WORKSPACE_ROOT),
        "game_pak_root": game_pak_root,
        "game_root": game_pak_root,
        "pak_index_path": str(PAK_INDEX_PATH),
        "blender_exe": configured("blender_exe"),
        "cgf_converter_exe": str(TOOL_ROOT / "tools" / "cgf-converter.exe"),
        "export_dir": export_dir,
        "default_export_dir": export_dir,
        "preview_cache_dir": configured("preview_cache_dir"),
        "temp_work_dir": configured("temp_work_dir"),
        "data_dir": str(expand_path(config.get("data_dir", "data"))),
        "web_dir": str(expand_path(config.get("web_dir", "web"))),
    }


def index_repository(resolved: dict[str, str]):
    from core.pak_reader import PakRepository

    root = resolved["game_pak_root"]
    if root and Path(root).is_dir():
        return PakRepository(root, cache_dir=Path(resolved["pak_index_path"]).parent)
    return None


def validate_environment(config: dict[str, Any]) -> dict[str, Any]:
    """Check whether configured tools, game PAK root, export dir, and data files are ready."""
    resolved = resolve_paths(config)
    game_pak_root = Path(resolved["game_pak_root"]) if resolved["game_pak_root"] else None
    pak_subdirs = config.get("pak_subdirs", ["gamesdk", "engine", "localization"])
    pak_dirs_status = {
        sub: bool(game_pak_root and (game_pak_root / sub).is_dir())
        for sub in pak_subdirs
    }
    blender_path = Path(resolved["blender_exe"]) if resolved["blender_exe"] else None
    cgf_path = Path(resolved["cgf_converter_exe"]) if resolved["cgf_converter_exe"] else None
    repository = index_repository(resolved)
    export_dir = Path(resolved["export_dir"]) if resolved["export_dir"] else None
    data_dir = Path(resolved["data_dir"])
    web_dir = Path(resolved["web_dir"])

    return {
        "game_pak_root_exists": bool(game_pak_root and game_pak_root.is_dir()),
        "pak_subdirs": pak_dirs_status,
        "pak_index_exists": bool(repository and repository.cache_ready()),
        "blender_exe_exists": bool(blender_path and blender_path.is_file()),
        "cgf_converter_exe_exists": bool(cgf_path and cgf_path.is_file()),
        "export_dir_writable": bool(export_dir and _is_dir_writable(export_dir)),
        "vehicles_catalog_exists": (data_dir / "vehicles_343.json").is_file(),
        "web_entry_exists": (web_dir / "index.html").is_file(),
    }


def ensure_runtime_dirs(config: dict[str, Any]) -> dict[str, Path]:
    """Create runtime directories (preview cache, temp work, export dir)."""
    resolved = resolve_paths(config)
    if not all(resolved[key] for key in USER_PATHS):
        return {}
    created: dict[str, Path] = {}
    for key in ("preview_cache_dir", "temp_work_dir", "export_dir"):
        path = Path(resolved[key])
        path.mkdir(parents=True, exist_ok=True)
        created[key] = path
    (created["preview_cache_dir"] / "previews").mkdir(parents=True, exist_ok=True)
    return created


def to_api_response(config: dict[str, Any]) -> dict[str, Any]:
    """Format loaded config into the exact GET /api/config response schema."""
    resolved = config.get("resolved") or resolve_paths(config)
    validation = config.get("validation") or validate_environment(config)
    return {
        "game_pak_root": resolved["game_pak_root"],
        "blender_exe": resolved["blender_exe"],
        "cgf_converter_exe": resolved["cgf_converter_exe"],
        "export_dir": resolved["export_dir"],
        "preview_cache_dir": resolved["preview_cache_dir"],
        "temp_work_dir": resolved["temp_work_dir"],
        "pak_index_path": resolved["pak_index_path"],
        "checks": {
            "paths_configured": all(resolved.get(key) for key in USER_PATHS),
            "game_pak_root_exists": bool(validation.get("game_pak_root_exists")),
            "blender_exe_exists": bool(validation.get("blender_exe_exists")),
            "cgf_converter_exe_exists": bool(validation.get("cgf_converter_exe_exists")),
            "export_dir_writable": bool(validation.get("export_dir_writable")),
        },
    }


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config.json merged with defaults and attach resolved path metadata."""
    target = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with _CONFIG_LOCK:
        user_data: dict[str, Any] = {}
        if target.is_file():
            with target.open("r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                user_data = _normalize_aliases(loaded)

        merged = _deep_merge(DEFAULT_CONFIG, user_data)
        merged["_config_path"] = str(target)
        merged["resolved"] = resolve_paths(merged)
        merged["validation"] = validate_environment(merged)
        return merged


def save_config(config: dict[str, Any], config_path: str | Path | None = None) -> dict[str, Any]:
    """Persist editable config fields cleanly to config.json and return reloaded config."""
    target = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    serializable = {
        k: v
        for k, v in _normalize_aliases(config).items()
        if k not in {"_config_path", "resolved", "validation"}
    }
    # Keep the two default folders relative when users move the extractor.
    for key, subdir in DEFAULT_DIRS.items():
        if serializable.get(key) and expand_path(serializable[key]) == TOOL_ROOT / subdir:
            serializable[key] = subdir
    with _CONFIG_LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(serializable, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        return load_config(target)


def _validate_patch_paths(patch: dict[str, Any]) -> None:
    """Validate incoming path fields before persisting via update_config."""
    for key in USER_PATHS:
        if key not in patch:
            continue
        val = patch[key]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"配置项 {key} 必须为非空路径字符串")
        expanded = expand_path(val)
        if key in ("export_dir", *DEFAULT_DIRS):
            if expanded.exists() and not expanded.is_dir():
                raise ValueError(f"配置项 {key} 指向已存在的文件而非目录: {expanded}")
            if not _is_dir_writable(expanded):
                raise ValueError(f"配置项 {key} 目录不可写: {expanded}")
        elif key == "game_pak_root":
            if not expanded.is_dir():
                raise ValueError(f"游戏根目录不存在: {expanded}")
        elif key == "blender_exe":
            if not expanded.is_file():
                raise ValueError(f"可执行文件不存在 ({key}): {expanded}")



def update_config(patch: dict[str, Any], config_path: str | Path | None = None) -> dict[str, Any]:
    """Validate and apply a partial config update (e.g. from /api/config), then persist."""
    if not isinstance(patch, dict):
        raise ValueError("请求体必须为 JSON 对象")
    normalized_patch = _normalize_aliases(patch)
    allowed_top_keys = {*USER_PATHS, "pak_subdirs", "server"}
    filtered_patch = {k: v for k, v in normalized_patch.items() if k in allowed_top_keys}
    _validate_patch_paths(filtered_patch)

    with _CONFIG_LOCK:
        current = load_config(config_path)
        current_clean = {
            k: v
            for k, v in current.items()
            if k not in {"_config_path", "resolved", "validation"}
        }
        updated = _deep_merge(current_clean, filtered_patch)
        if not all(str(updated.get(key) or "").strip() for key in USER_PATHS):
            raise ValueError("请填写完整的五项路径。")
        return save_config(updated, config_path)
