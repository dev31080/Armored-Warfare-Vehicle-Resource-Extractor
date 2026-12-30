"""One-click launcher for the Armored Warfare Vehicle Extractor local Web UI."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import socket
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

TOOL_ROOT = Path(__file__).resolve().parent
if str(TOOL_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOL_ROOT))

from backend.config_loader import ensure_runtime_dirs, load_config, to_api_response  # noqa: E402


def is_port_free(host: str, port: int) -> bool:
    """Return True if TCP port on host can be bound exclusively."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def find_free_port(host: str, preferred_port: int = 8765, port_range: tuple[int, int] = (8765, 8865)) -> int:
    """Select preferred_port if free, otherwise scan port_range, falling back to OS ephemeral port."""
    candidates = [preferred_port]
    start, end = port_range
    for p in range(start, end + 1):
        if p != preferred_port:
            candidates.append(p)

    for port in candidates:
        if 1 <= port <= 65535 and is_port_free(host, port):
            return port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _wait_and_open_browser(host: str, port: int, timeout_seconds: float = 15.0) -> None:
    """Wait until the local HTTP server starts accepting connections, then open the browser."""
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{connect_host}:{port}/"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.3)
            if sock.connect_ex((connect_host, port)) == 0:
                webbrowser.open(url, new=2)
                return
        time.sleep(0.2)
    print(f"[AW Extractor] Server did not open port within {timeout_seconds:.0f}s; please open {url} manually.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Armored Warfare Vehicle Extractor Launcher")
    parser.add_argument("--config", type=str, default=None, help="Optional path to config.json")
    parser.add_argument("--host", type=str, default=None, help="Bind host (default from config.json)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (auto-selected if omitted)")
    parser.add_argument("--log-level", type=str, default=None, help="Server log level (e.g. info, warning)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    parser.add_argument("--check", action="store_true", help="Print resolved config & environment check and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config: dict[str, Any] = load_config(args.config)
    ensure_runtime_dirs(config)

    if args.check:
        print(json.dumps({
            "api_config": to_api_response(config),
            "resolved": config["resolved"],
            "validation": config["validation"],
        }, ensure_ascii=False, indent=2))
        return 0

    server_cfg = config.get("server", {})
    host = args.host or server_cfg.get("host", "127.0.0.1")
    preferred_port = int(server_cfg.get("preferred_port", 8765))
    raw_range = server_cfg.get("port_range", [8765, 8865])
    port_range = (int(raw_range[0]), int(raw_range[1])) if len(raw_range) >= 2 else (8765, 8865)
    log_level = args.log_level or str(server_cfg.get("log_level", "info"))

    port = args.port if args.port is not None else find_free_port(host, preferred_port, port_range)
    should_open = (not args.no_browser) and bool(server_cfg.get("open_browser", True))

    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    print(f"[AW Extractor] Tool Root    : {TOOL_ROOT}")
    print(f"[AW Extractor] Preview Cache: {config['resolved']['preview_cache_dir']}")
    print(f"[AW Extractor] Export Dir   : {config['resolved']['export_dir']}")
    print(f"[AW Extractor] Listening    : http://{connect_host}:{port}/")

    try:
        from backend.app import run_server
    except ImportError as exc:
        print(f"[AW Extractor] backend.app is not ready yet: {exc}", file=sys.stderr)
        return 1

    if should_open:
        threading.Thread(
            target=_wait_and_open_browser,
            args=(host, port),
            daemon=True,
        ).start()

    run_server(
        host=host,
        port=port,
        config_path=args.config or config.get("_config_path"),
        config=config,
        log_level=log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
