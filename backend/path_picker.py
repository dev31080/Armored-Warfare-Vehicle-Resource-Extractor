"""Run the native settings picker in its own Tk main thread."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


TITLES = {
    "game_pak_root": "选择游戏根目录",
    "export_dir": "选择模型导出路径",
    "blender_exe": "选择 Blender 可执行文件",
    "preview_cache_dir": "选择预览缓存目录",
    "temp_work_dir": "选择临时工作目录",
}


EN_TITLES = {
    "game_pak_root": "Select the game folder",
    "export_dir": "Select the model export folder",
    "blender_exe": "Select the Blender executable",
    "preview_cache_dir": "Select the preview cache folder",
    "temp_work_dir": "Select the temporary working folder",
}


def pick_path(field: str, current: str, language: str = "zh-CN") -> str:
    # Isolate Tk from the ASGI event loop and its reusable worker threads.
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve())],
        input=json.dumps([field, current, language]), capture_output=True, encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True,
    )
    return json.loads(result.stdout)


def show_dialog(field: str, current: str, language: str = "zh-CN") -> str:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        titles = EN_TITLES if language == "en" else TITLES
        options = {"parent": root, "title": titles[field]}
        if current:
            path = Path(current)
            folder = path if path.is_dir() else path.parent
            if folder.is_dir():
                options["initialdir"] = str(folder)
            if field == "blender_exe" and path.is_file() and path.suffix.lower() == ".exe":
                options["initialfile"] = path.name
        if field == "blender_exe":
            selected = filedialog.askopenfilename(**options, filetypes=[("Executables" if language == "en" else "可执行文件", "*.exe")])
        else:
            selected = filedialog.askdirectory(**options, mustexist=True)
        return str(Path(selected)) if selected else ""
    finally:
        root.destroy()


if __name__ == "__main__":
    print(json.dumps(show_dialog(*json.load(sys.stdin))))
