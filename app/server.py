#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pixel Image Generator 本地服务：网页 UI + 生成流水线。

启动：py app/server.py [--port 17890]
打开：http://127.0.0.1:17890

不碰 ComfyUI 进程，只走它的 HTTP API；GPU 串行执行（一次一个任务）。
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STATIC = os.path.join(HERE, "static")
RESULTS = os.environ.get("FORGE_RESULTS", os.path.join(ROOT, "runs"))
os.makedirs(RESULTS, exist_ok=True)

import sys
sys.path.insert(0, HERE)
import forge as F  # noqa: E402

JOBS: dict[str, dict] = {}
JOB_Q: "queue.Queue[tuple[str, dict]]" = queue.Queue()
LOCK = threading.Lock()

PRESETS = [
    {"id": "sdxl_pixel", "name": "SDXL + pixel-art-xl（像素画最正）",
     "route": "checkpoint", "server": "http://127.0.0.1:8288",
     "ckpt": "sd_xl_base_1.0.safetensors", "lora": "pixel-art-xl.safetensors",
     "lora_weight": 0.9, "size": 1024, "steps": 28, "cfg": 7.0,
     "sampler": "dpmpp_2m", "scheduler": "karras", "colors": 32,
     "grid": (128, 128), "pixel_mode": "grid", "factor": 8, "face_fix": False},
    {"id": "flux_anchor", "name": "风格锚定：参考图 img2img（推荐）",
     "route": "flux_anchor", "server": "http://127.0.0.1:8288",
     "ckpt": "flux1-fill-dev-Q4_K_S.gguf", "lora": None,
     "lora_weight": 0.0, "size": 1024, "steps": 20, "denoise": 0.55,
     "sampler": "euler", "scheduler": "simple", "guidance": 25.0,
     "anchor": "ref_style1024.png", "colors": 24,
     "grid": (64, 128), "pixel_mode": "fake", "factor": 8, "face_fix": True, "face_variants": 2, "grid_lock": 8, "ramp": None},
    {"id": "flux_pixel", "name": "Flux + 像素 LoRA（不用参考图，64×64）",
     "route": "flux_fill", "server": "http://127.0.0.1:8288",
     "ckpt": "flux1-fill-dev-Q4_K_S.gguf", "lora": "ume_modern_pixelart.safetensors",
     "lora_weight": 0.85, "size": 512, "steps": 16, "cfg": 1.0,
     "sampler": "euler", "scheduler": "simple", "colors": 20,
     "grid": (64, 64), "pixel_mode": "fake", "factor": None},
    {"id": "sd15_pixel", "name": "SD1.5 像素模型（快，质量低）",
     "route": "checkpoint", "server": "http://127.0.0.1:8188",
     "ckpt": "Public-Prompts-Pixel-Model.ckpt", "lora": None,
     "lora_weight": 0.8, "size": 512, "steps": 25, "cfg": 8.0,
     "sampler": "dpmpp_2m", "scheduler": "karras", "colors": 20,
     "grid": (64, 64), "pixel_mode": "fake", "factor": None},
]

PRESET_KEYS = ("route", "server", "ckpt", "lora", "lora_weight", "size", "steps",
               "cfg", "sampler", "scheduler", "colors", "denoise", "guidance", "anchor",
               "grid", "pixel_mode", "factor", "face_fix", "face_variants", "grid_lock", "ramp")


def _run_sketchcn(jid, req, out_dir, job):
    """结构线 → ControlNet 上色：跑 sketch.py 出线稿，再跑 control_forge.py 出像素画。"""
    import subprocess
    import sys as _sys
    poses = req.get("poses") or ["stand"]
    sk_dir = os.path.join(out_dir, "sk")
    os.makedirs(sk_dir, exist_ok=True)
    tag = "sk"

    def run(cmd, what):
        job["log"].append(f"{time.time() - job['started']:5.1f}s  → {what}")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            job["log"].append(f"{time.time() - job['started']:5.1f}s    {line.rstrip()}")
        if proc.wait() != 0:
            raise RuntimeError(f"{what} 退出码非 0")

    run([_sys.executable, "-u", os.path.join(HERE, "sketch.py"),
         "--out", sk_dir, "--poses", *poses, "--tag", tag], "生成结构线稿")

    sketches = [f"{tag}_{i:02d}.png" for i in range(len(poses))]
    cmd = [_sys.executable, "-u", os.path.join(HERE, "control_forge.py"),
           "--sketches", *sketches, "--out", out_dir, "--tag", "cn",
           "--seed", str(req.get("seed", 3401)), "--steps", str(req.get("steps", 24)),
           "--size", str(req.get("size", 768)), "--grid", req.get("grid", "96x96"),
           "--init-denoise", str(req.get("denoise", 0.72)),
           "--cn-strength", str(req.get("cn_strength", 0.85)),
           "--pixelize"]

    # 角色形象锚：把用户选定的角色图拷进 ComfyUI input，后面每帧都从它 img2img
    anchor = req.get("anchor")
    if anchor and os.path.exists(anchor):
        import shutil
        comfy_in = os.environ.get("COMFY_INPUT", r"D:\ai\ComfyUI\input")
        name = f"anchor_{jid}.png"
        try:
            shutil.copy(anchor, os.path.join(comfy_in, name))
            cmd += ["--init-image", name]
            job["log"].append(f"{time.time() - job['started']:5.1f}s    角色锚 = {os.path.basename(anchor)}")
        except Exception as e:  # noqa: BLE001
            job["log"].append(f"{time.time() - job['started']:5.1f}s    角色锚复制失败：{e}")

    cmd += ["--style", req.get("style") or "creature"]
    if req.get("subject"):
        cmd += ["--subject", req["subject"]]
    if req.get("prompt"):
        cmd += ["--prompt", req["prompt"]]
    run(cmd, "ControlNet 上色 + 像素化")

    px = os.path.join(out_dir, "px")
    files = sorted(os.path.join(px, f) for f in os.listdir(px)
                   if f.endswith(".png") and not f.endswith("_x8.png")) if os.path.isdir(px) else []
    return {
        "kind": "anim",
        "frames": [{"tag": os.path.splitext(os.path.basename(f))[0], "png": f,
                    "preview": f[:-4] + "_x8.png"} for f in files],
        "sheet": os.path.join(out_dir, "cn_sheet.png") if os.path.exists(os.path.join(out_dir, "cn_sheet.png")) else None,
        "sheet_json": os.path.join(out_dir, "cn_sheet.json"),
        "gif": None,
        "out_dir": out_dir,
        "prompt": req.get("prompt", ""),
    }


def _run_anim(jid, req, out_dir, job):
    """跑多帧动画：直接调用 app/frames.py（保持一条实现，CLI 和网页行为一致）。"""
    import subprocess
    import sys as _sys
    poses = req.get("poses") or ["standing idle", "squashed down", "stretched up"]
    cmd = [_sys.executable, "-u", os.path.join(HERE, "frames.py"),
           "--desc", req["desc"], "--out", out_dir,
           "--poses", *poses,
           "--denoise", str(req.get("denoise", 0.40)),
           "--seed", str(req.get("seed", 4242)),
           "--fps", str(req.get("fps", 6))]
    if req.get("anchor"):
        cmd += ["--anchor", req["anchor"]]
    if req.get("face_fix"):
        cmd += ["--face-fix"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        job["log"].append(f"{time.time() - job['started']:5.1f}s  {line.rstrip()}")
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"frames.py 退出码 {code}")
    px = os.path.join(out_dir, "px")
    files = sorted(os.path.join(px, f) for f in os.listdir(px) if f.endswith(".png")
                   and not f.endswith("_x8.png")) if os.path.isdir(px) else []
    sheet = os.path.join(out_dir, "anim_sheet.png")
    gif = os.path.join(out_dir, "anim.gif")
    return {
        "kind": "anim",
        "frames": [{"tag": os.path.splitext(os.path.basename(f))[0], "png": f,
                    "preview": f[:-4] + "_x8.png"} for f in files],
        "sheet": sheet if os.path.exists(sheet) else None,
        "sheet_json": os.path.join(out_dir, "anim_sheet.json"),
        "gif": gif if os.path.exists(gif) else None,
        "out_dir": out_dir,
        "prompt": req["desc"],
    }


def _run_draft(jid, req, out_dir, job):
    """手绘底稿 + 精修：跑 app/sil_forge.py（代码画底稿 → Flux 低 denoise 精修 → 像素化）。"""
    import subprocess
    import sys as _sys
    cmd = [_sys.executable, "-u", os.path.join(HERE, "sil_forge.py"),
           "--out", out_dir, "--frames", str(int(req.get("frames") or 1)),
           "--seed", str(req.get("seed", 909))]
    if req.get("desc"):
        cmd += ["--desc", req["desc"]]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        job["log"].append(f"{time.time() - job['started']:5.1f}s  {line.rstrip()}")
    if proc.wait() != 0:
        raise RuntimeError("sil_forge.py 失败")
    px = os.path.join(out_dir, "px")
    pngs = sorted(os.path.join(px, f) for f in os.listdir(px)
                  if f.endswith(".png") and not f.endswith("_x8.png")) if os.path.isdir(px) else []
    sheet = os.path.join(out_dir, "walk_sheet.png")
    return {
        "kind": "anim",
        "frames": [{"tag": os.path.splitext(os.path.basename(f))[0], "png": f,
                    "preview": f[:-4] + "_x8.png"} for f in pngs],
        "sheet": sheet if os.path.exists(sheet) else None,
        "sheet_json": os.path.join(out_dir, "walk_sheet.json"),
        "gif": os.path.join(out_dir, "walk.gif") if os.path.exists(os.path.join(out_dir, "walk.gif")) else None,
        "out_dir": out_dir,
        "prompt": req.get("desc", ""),
    }


def worker_loop():
    while True:
        jid, req = JOB_Q.get()
        job = JOBS[jid]
        job["status"] = "running"
        job["started"] = time.time()
        try:
            out_dir = os.path.join(RESULTS, jid)
            if req.get("kind") == "sketchcn":
                job["result"] = _run_sketchcn(jid, req, out_dir, job)
                job["status"] = "done"
                job["finished"] = time.time()
                continue
            if req.get("kind") == "draft":
                job["result"] = _run_draft(jid, req, out_dir, job)
                job["status"] = "done"
                job["finished"] = time.time()
                continue
            if req.get("kind") == "anim":
                job["result"] = _run_anim(jid, req, out_dir, job)
                job["status"] = "done"
                job["finished"] = time.time()
                continue
            summary = F.forge(
                req["desc"], out_dir,
                cfg=req.get("cfg") or {},
                n=int(req.get("n", 4)),
                seed=int(req.get("seed", 1234)),
                ref_png=req.get("ref"),
                progress=lambda m: job["log"].append(f"{time.time() - job['started']:5.1f}s  {m}"),
            )
            job["result"] = {
                "best": summary["best"],
                "best_score": summary["best_score"],
                "candidates": [
                    {"tag": c["tag"], "png": c["png"], "raw": c["raw"],
                     "score": (c.get("score") or {}).get("total"),
                     "block": c.get("block"), "factor": c.get("factor"),
                     "aligned": c.get("aligned")}
                    for c in summary["candidates"]
                ],
                "prompt": summary["prompt"],
                "out_dir": out_dir,
            }
            job["status"] = "done"
        except Exception as e:  # noqa: BLE001
            job["status"] = "error"
            job["error"] = f"{type(e).__name__}: {e}"
            job["log"].append("ERROR " + job["error"])
            job["log"].append(traceback.format_exc()[-800:])
        job["finished"] = time.time()


def rel(p):
    """把绝对路径转成 /files/ 相对路径。"""
    try:
        return "/files/" + os.path.relpath(p, RESULTS).replace("\\", "/")
    except Exception:
        return ""


class Handler(BaseHTTPRequestHandler):
    server_version = "PixelImageGenerator/0.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self._file(os.path.join(STATIC, "index.html"), "text/html; charset=utf-8")
        if p.startswith("/static/"):
            return self._file(os.path.join(STATIC, p[len("/static/"):]))
        if p.startswith("/files/"):
            return self._file(os.path.join(RESULTS, p[len("/files/"):].replace("/", os.sep)))
        if p == "/api/presets":
            return self._json(200, {"presets": PRESETS})
        if p == "/api/styles":
            from art_styles import STYLES, DEFAULT_STYLE
            return self._json(200, {"styles": [{"id": k, "name": v["name"]} for k, v in STYLES.items()],
                                    "default": DEFAULT_STYLE})
        if p == "/api/poses":
            from sketch import POSE_PRESETS
            return self._json(200, {"poses": list(POSE_PRESETS.keys())})
        if p == "/api/jobs":
            with LOCK:
                return self._json(200, {"jobs": [
                    {"id": k, "status": v["status"], "desc": v.get("desc", "")}
                    for k, v in sorted(JOBS.items(), key=lambda kv: -kv[1]["created"])][:20]})
        if p.startswith("/api/job/"):
            jid = p[len("/api/job/"):]
            job = JOBS.get(jid)
            if not job:
                return self._json(404, {"error": "no such job"})
            out = {k: job[k] for k in ("status", "log", "error", "created", "started", "finished") if k in job}
            if job.get("result"):
                r = dict(job["result"])
                if r.get("kind") == "anim":
                    r["frames"] = [dict(f, png=rel(f["png"]), preview=rel(f["preview"]))
                                   for f in r.get("frames", [])]
                    for key in ("sheet", "sheet_json", "gif"):
                        if r.get(key):
                            r[key] = rel(r[key])
                else:
                    r["best"] = rel(r["best"])
                    r["candidates"] = [dict(c, png=rel(c["png"]), raw=rel(c["raw"]))
                                       for c in r["candidates"]]
                out["result"] = r
            return self._json(200, out)
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        p = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        except Exception:
            return self._json(400, {"error": "bad json"})
        if p == "/api/forge":
            desc = (body.get("desc") or "").strip()
            if not desc:
                return self._json(400, {"error": "描述不能为空"})
            preset = next((x for x in PRESETS if x["id"] == body.get("preset")), PRESETS[0])
            cfg = {k: preset[k] for k in PRESET_KEYS if k in preset}
            cfg.update(body.get("cfg") or {})
            if body.get("style"):
                cfg["art_style"] = body["style"]
            jid = uuid.uuid4().hex[:12]
            JOBS[jid] = {"id": jid, "desc": desc, "status": "queued", "log": [], "created": time.time()}
            JOB_Q.put((jid, {"desc": desc, "n": body.get("n", 4), "seed": body.get("seed", 1234),
                             "cfg": cfg, "ref": body.get("ref"),
                             "style": body.get("style") or ""}))
            return self._json(200, {"job": jid})
        if p == "/api/sketch":
            poses = body.get("poses") or ["stand"]
            jid = uuid.uuid4().hex[:12]
            JOBS[jid] = {"id": jid, "desc": ",".join(poses), "status": "queued", "log": [], "created": time.time()}
            JOB_Q.put((jid, {"kind": "sketchcn", "poses": poses,
                             "seed": body.get("seed", 3401),
                             "steps": body.get("steps", 24),
                             "size": body.get("size", 768),
                             "grid": body.get("grid", "96x96"),
                             "denoise": body.get("denoise", 0.72),
                             "cn_strength": body.get("cn_strength", 0.85),
                             "anchor": body.get("anchor") or "",
                             "style": body.get("style") or "creature",
                             "subject": body.get("subject") or "",
                             "prompt": body.get("prompt", "")}))
            return self._json(200, {"job": jid})
        if p == "/api/draft":
            desc = (body.get("desc") or "chubby yellow bird").strip()
            jid = uuid.uuid4().hex[:12]
            JOBS[jid] = {"id": jid, "desc": desc, "status": "queued", "log": [], "created": time.time()}
            JOB_Q.put((jid, {"kind": "draft", "desc": desc, "seed": body.get("seed", 909)}))
            return self._json(200, {"job": jid})
        if p == "/api/anim":
            desc = (body.get("desc") or "").strip()
            if not desc:
                return self._json(400, {"error": "描述不能为空"})
            jid = uuid.uuid4().hex[:12]
            JOBS[jid] = {"id": jid, "desc": desc, "status": "queued", "log": [], "created": time.time()}
            # 默认走「代码底稿 → SDXL 精修」的走路循环（4 帧）
            JOB_Q.put((jid, {"kind": "draft", "frames": int(body.get("frames") or 4),
                             "desc": desc, "seed": body.get("seed", 4004)}))
            return self._json(200, {"job": jid})
        return self._json(404, {"error": "not found"})

    def _file(self, path, ctype=None):
        if not os.path.isfile(path):
            return self._json(404, {"error": "no file"})
        if ctype is None:
            ext = os.path.splitext(path)[1].lower()
            ctype = {".png": "image/png", ".json": "application/json; charset=utf-8",
                     ".html": "text/html; charset=utf-8", ".css": "text/css",
                     ".js": "application/javascript", ".gpl": "text/plain"}.get(ext, "application/octet-stream")
        with open(path, "rb") as f:
            return self._send(200, f.read(), ctype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=17890)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    threading.Thread(target=worker_loop, daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Pixel Image Generator: http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
