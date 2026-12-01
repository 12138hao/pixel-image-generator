#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把桌面版打包成单个 exe（PyInstaller）。

用法：
    python desktop/build_exe.py

产物：dist/像素绘画图生成器/像素绘画图生成器.exe
注意：exe 只包含界面和像素化后端；生图仍然需要本机的 ComfyUI 服务
（默认 127.0.0.1:8288），这是架构里就定下来的外部依赖。
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("先装 PyInstaller：python -m pip install pyinstaller")
        return 2

    entry = os.path.join(HERE, "app.py")
    sep = ";" if os.name == "nt" else ":"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--windowed",
        "--name", "像素绘画图生成器",
        "--paths", os.path.join(ROOT, "app"),
        "--paths", os.path.join(ROOT, "pixelizer"),
        "--add-data", f"{os.path.join(ROOT, 'app')}{sep}app",
        "--add-data", f"{os.path.join(ROOT, 'pixelizer')}{sep}pixelizer",
        "--hidden-import", "PIL",
        "--hidden-import", "numpy",
        "--hidden-import", "comfy",
        "--hidden-import", "pipeline",
        "--hidden-import", "forge",
        "--hidden-import", "art_styles",
        "--hidden-import", "translate",
        "--hidden-import", "sketch",
        "--hidden-import", "control_forge",
        "--hidden-import", "pixelizer",
        "--hidden-import", "inpaint",
        "--hidden-import", "sheet",
        entry,
    ]
    print(" ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
