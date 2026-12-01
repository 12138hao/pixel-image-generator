#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ComfyUI 服务的发现 / 启动 / 等待。

为什么单独一个模块：软件要"能用好用"，就不能把 urlopen 的 traceback 甩给用户。
生图引擎是外部服务（架构里就是这样定的），那就得由界面负责把它拉起来并等它就绪。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request

DEFAULT_PORT = 8288
DEFAULT_DIR = r"D:\ai\ComfyUI"
DEFAULT_PY = r"D:\ai\venv\Scripts\python.exe"
DEFAULT_ARGS = ["main.py", "--port", str(DEFAULT_PORT),
                "--disable-cuda-malloc", "--disable-smart-memory"]


def _base_dir() -> str:
    """打包后返回 exe 所在目录，源码运行时返回项目根。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def settings_path() -> str:
    return os.path.join(_base_dir(), "pixelimagegen.json")


def load_settings() -> dict:
    cfg = {"comfy_dir": DEFAULT_DIR, "python": DEFAULT_PY, "args": DEFAULT_ARGS,
           "port": DEFAULT_PORT}
    try:
        with open(settings_path(), encoding="utf-8") as f:
            cfg.update({k: v for k, v in json.load(f).items() if v})
    except Exception:
        pass
    # 自动纠错：python 不存在时退回一个能用的
    if not os.path.exists(cfg["python"]):
        for cand in (DEFAULT_PY, r"E:\python\Python312\python.exe", "python"):
            if cand == "python" or os.path.exists(cand):
                cfg["python"] = cand
                break
    return cfg


def save_settings(cfg: dict) -> None:
    try:
        with open(settings_path(), "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def url(port: int, path: str = "/system_stats") -> str:
    return f"http://127.0.0.1:{port}{path}"


def is_up(port: int = DEFAULT_PORT, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url(port), timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def start(cfg: dict | None = None) -> str:
    """后台启动 ComfyUI（脱离本进程，关掉界面也继续跑）。返回一句话说明。"""
    cfg = cfg or load_settings()
    d = cfg["comfy_dir"]
    py = cfg["python"]
    if not os.path.isdir(d):
        return f"找不到 ComfyUI 目录：{d}"
    if not (os.path.exists(py) or py == "python"):
        return f"找不到 Python：{py}"
    log = os.path.join(_base_dir(), "comfyui_launch.log")
    creation = 0
    if os.name == "nt":
        creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | \
            getattr(subprocess, "DETACHED_PROCESS", 0) | \
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        with open(log, "ab") as f:
            subprocess.Popen([py, *cfg["args"]], cwd=d, stdout=f, stderr=f,
                             stdin=subprocess.DEVNULL, creationflags=creation,
                             close_fds=True)
        return f"已在后台启动 ComfyUI（日志：{log}）"
    except Exception as e:  # noqa: BLE001
        return f"启动失败：{e}"


def wait_up(port: int = DEFAULT_PORT, timeout: float = 240.0, on_tick=None) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if is_up(port, timeout=2.0):
            return True
        if on_tick:
            on_tick(int(time.time() - t0))
        time.sleep(2.0)
    return False


def ensure(port: int = DEFAULT_PORT, on_log=None, timeout: float = 240.0) -> tuple[bool, str]:
    """确保服务在跑：已在跑直接返回；不在跑就启动并等待。"""
    log = on_log or (lambda s: None)
    if is_up(port):
        return True, "ComfyUI 已在运行"
    log("ComfyUI 没在运行，正在后台启动…")
    msg = start(load_settings() | {"port": port})
    log(msg)
    if not msg.startswith("已在后台启动"):
        return False, msg
    ok = wait_up(port, timeout, on_tick=lambda s: log(f"  等待 ComfyUI 就绪… {s}s"))
    if ok:
        log("ComfyUI 已就绪")
        return True, "ComfyUI 已就绪"
    return False, "ComfyUI 启动超时（模型首次加载可能要几分钟，稍后再点一次生成）"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--start", action="store_true")
    a = ap.parse_args()
    cfg = load_settings()
    print("settings:", cfg)
    if a.check:
        print("up:", is_up(cfg["port"]))
    if a.start:
        print(start(cfg))
        print("wait:", wait_up(cfg["port"], on_tick=lambda s: print(" ", s, "s", flush=True)))
