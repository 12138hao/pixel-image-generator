#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""剪影锚出图：程序化剪影 → Flux Fill 在剪影内填色 → 像素化 → 共用色板 → sheet/GIF。

与"风格锚"的区别：形体由剪影决定（我画的），扩散只负责填色/明暗/描边。
这样姿态可控，走路循环才做得出来。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "pixelizer"))

import forge as F  # noqa: E402
import silhouette as S  # noqa: E402
from pixelizer import pixelize, idx_to_rgba, upscale_preview, save_palette_gpl  # noqa: E402


def build_wf(cfg, image_name, prompt, seed, denoise=0.62):
    """SDXL(+pixel-art-xl) 的 img2img：代码底稿 → 像素画精修。"""
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": cfg["ckpt"]}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "shadow, ground, platform, blurry, photo, 3d, text, watermark", "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image_name}},
    }
    model_src, clip_src = ["1", 0], ["1", 1]
    if cfg.get("lora"):
        g["20"] = {"class_type": "LoraLoader",
                   "inputs": {"model": ["1", 0], "clip": ["1", 1], "lora_name": cfg["lora"],
                              "strength_model": cfg.get("lora_weight", 0.9),
                              "strength_clip": cfg.get("lora_weight", 0.9)}}
        model_src, clip_src = ["20", 0], ["20", 1]
        g["2"]["inputs"]["clip"] = clip_src
        g["3"]["inputs"]["clip"] = clip_src
    g["5"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}}
    g["6"] = {"class_type": "KSampler",
              "inputs": {"model": model_src, "seed": seed, "steps": cfg.get("steps", 28),
                         "cfg": cfg.get("cfg", 7.0), "sampler_name": "dpmpp_2m",
                         "scheduler": "karras", "positive": ["2", 0], "negative": ["3", 0],
                         "latent_image": ["5", 0], "denoise": denoise}}
    g["7"] = {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}}
    g["8"] = {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "walk"}}
    return g


def upscale_preview_rgba(png_path, out_path, factor=8):
    """按 RGBA 直接放大 8 倍铺棋盘（用于统一五官后刷新预览）。"""
    im = Image.open(png_path).convert("RGBA")
    w, h = im.size
    W, H = w * factor, h * factor
    checker = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    px = checker.load()
    s = max(2, factor // 2)
    arr = np.asarray(checker).copy()
    yy, xx = np.mgrid[0:H, 0:W]
    mask = ((yy // s) + (xx // s)) % 2 == 0
    arr[mask] = (205, 205, 205, 255)
    checker = Image.fromarray(arr, "RGBA")
    checker.alpha_composite(im.resize((W, H), Image.NEAREST))
    checker.save(out_path)


def unify_faces(pngs, log=print):
    """把首帧的脸贴到后续帧，保证多帧五官完全一致。

    走路循环最扎眼的问题就是每帧眼睛/喙都不一样（模型每帧各画各的）。
    各帧身体比例一致、只是上下浮动，所以按"精灵包围盒顶部"对齐贴过去即可。
    """
    frames = [Image.open(p).convert("RGBA") for p in pngs]
    if len(frames) < 2:
        return pngs
    a0 = np.asarray(frames[0])
    ys, xs = np.where(a0[:, :, 3] > 128)
    if len(ys) == 0:
        return pngs
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sh = y1 - y0
    fy0 = y0 + int(sh * 0.06)
    fy1 = y0 + int(sh * 0.42)
    patch = a0[fy0:fy1, x0:x1].copy()
    mask = patch[:, :, 3] > 128
    for i in range(1, len(frames)):
        arr = np.asarray(frames[i]).copy()
        ys2, _ = np.where(arr[:, :, 3] > 128)
        if len(ys2) == 0:
            continue
        dy = int(ys2.min()) - y0
        ty0, ty1 = fy0 + dy, fy1 + dy
        if ty0 >= 0 and ty1 <= arr.shape[0]:
            region = arr[ty0:ty1, x0:x1]
            region[mask] = patch[mask]
            arr[ty0:ty1, x0:x1] = region
            frames[i] = Image.fromarray(arr, "RGBA")
            frames[i].save(pngs[i])
            log(f"  统一五官 {os.path.basename(pngs[i])}（脸区 {fy0}:{fy1}，dy={dy}）")
    # 首帧也重存一次，保证 x8 预览与之一致
    frames[0].save(pngs[0])
    return pngs


def run_frame(server, cfg, image_name, prompt, seed, out_png, log):
    wf = build_wf(cfg, image_name, prompt, seed)
    t0 = time.time()
    pid = F._post("/prompt", {"prompt": wf}, server=server).get("prompt_id")
    if not pid:
        raise RuntimeError("提交失败")
    while time.time() - t0 < 1200:
        time.sleep(1.5)
        hist = F._get(f"/history/{pid}", server=server)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "success":
                for _, out in hist[pid].get("outputs", {}).items():
                    for img in out.get("images", []):
                        url = (f"/view?filename={urllib.parse.quote(img['filename'])}"
                               f"&subfolder={urllib.parse.quote(img.get('subfolder', ''))}&type=output")
                        with open(out_png, "wb") as f:
                            f.write(urllib.request.urlopen(server + url, timeout=90).read())
                        log(f"  {os.path.basename(out_png)} {time.time() - t0:.0f}s")
                        return out_png
                raise RuntimeError("没有输出")
            if st.get("status_str") == "error":
                raise RuntimeError(f"执行失败 {json.dumps(st)[:300]}")
    raise TimeoutError("超时")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", default="a chubby yellow bird, bright yellow feathers, cream belly, "
                                    "orange beak, big dark eye, pixel art sprite, 16-bit game sprite, "
                                    "crisp pixel edges, clean dark outline, white background")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--w", type=int, default=64)
    ap.add_argument("--h", type=int, default=128)
    ap.add_argument("--upscale", type=int, default=8)
    ap.add_argument("--colors", type=int, default=24)
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args()

    cfg = dict(F.DEFAULT)
    cfg["server"] = "http://127.0.0.1:8288"
    cfg["ckpt"] = "sd_xl_base_1.0.safetensors"
    cfg["lora"] = "pixel-art-xl.safetensors"
    cfg["lora_weight"] = 0.9
    cfg["steps"] = 28
    cfg["cfg"] = 7.0
    srv = cfg["server"]
    os.makedirs(args.out, exist_ok=True)
    sil_dir = os.path.join(args.out, "sil")
    raw_dir = os.path.join(args.out, "raw")
    px_dir = os.path.join(args.out, "px")
    for d in (sil_dir, raw_dir, px_dir):
        os.makedirs(d, exist_ok=True)

    def log(m):
        print(m, flush=True)

    # 1) 带明暗的底稿（代码画，姿态可控）
    frames = S.make_shaded_frames(args.w, args.h)
    for i, (name, im) in enumerate(frames[:args.frames]):
        big = im.resize((args.w * args.upscale, args.h * args.upscale), Image.NEAREST)
        big.save(os.path.join(F.COMFY_INPUT, f"shaded_{i:02d}.png"))
        im.save(os.path.join(sil_dir, f"shaded_{i:02d}.png"))
    log(f"底稿 {min(args.frames, len(frames))} 帧已写入 ComfyUI input")

    # 2) 逐帧精修（img2img 低 denoise：保形状，统一描边与色阶）
    raws = []
    for i in range(min(args.frames, len(frames))):
        out = os.path.join(raw_dir, f"shaded_{i:02d}.png")
        log(f"精修 frame_{i:02d} …")
        run_frame(srv, cfg, f"shaded_{i:02d}.png", args.desc, args.seed + i, out, log)
        raws.append(out)

    # 3) 像素化（首帧定色板）
    pngs = []
    pal = None
    for i, raw in enumerate(raws):
        tag = f"frame_{i:02d}"
        res = pixelize(Image.open(raw), args.w, args.h, n_colors=args.colors,
                       outline=True, outline_mode="outer", align="bottom",
                       pre_quantize=True, force_factor=args.upscale, force_palette=pal, verbose=False)
        pal = res["palette"]
        png = os.path.join(px_dir, f"{tag}.png")
        idx_to_rgba(res["index"], res["palette"]).save(png)
        upscale_preview(res["index"], res["palette"], 8).save(os.path.join(px_dir, f"{tag}_x8.png"))
        save_palette_gpl(res["palette"], os.path.join(px_dir, f"{tag}.gpl"), tag)
        pngs.append(png)
        log(f"  像素化 {tag}：{res['log'].get('colors_in_final')} 色")

    # 3.5) 统一五官：把首帧的脸贴到后续帧（模型每帧各画各的眼，这里强制一致）
    if len(pngs) > 1:
        pngs = unify_faces(pngs, log)
        # 重出 x8 预览（上面的预览是"统一前"的，会跟成品不一致）
        for png in pngs:
            stem = os.path.splitext(os.path.basename(png))[0]
            upscale_preview_rgba(png, os.path.join(px_dir, f"{stem}_x8.png"), 8)

    # 4) sheet + gif
    import subprocess
    subprocess.run([sys.executable, os.path.join(HERE, "sheet.py"),
                    "--pngs", *pngs, "--out", args.out, "--name", "walk",
                    "--layout", "horizontal", "--scale", "6",
                    "--fps", str(args.fps), "--gif"], check=True)
    log(f"完成：{args.out}")


if __name__ == "__main__":
    main()
