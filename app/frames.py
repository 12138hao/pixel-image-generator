#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多帧动画：首帧为锚，逐帧姿态 prompt 生成 → 共用首帧色板 → 拼 sprite sheet。

设计（对应架构 §8.2）：
  * 首帧 = 风格锚 + 形象锚；
  * 后续帧用首帧当 img2img 底图（denoise 0.30–0.45），只改姿态不改身份；
  * 所有帧量化到**首帧色板**，硬保证调色板一致；
  * 拼 sheet 由 app/sheet.py 负责。

用法：
  py app/frames.py --desc "一只圆滚滚的黄色小鸟" --out runs/anim1 \
      --poses "standing idle" "wings raised" "crouching before jump"
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import uuid
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "pixelizer"))

import forge as F  # noqa: E402
from pixelizer import pixelize, idx_to_rgba, upscale_preview, save_palette_gpl  # noqa: E402


def img2img(server, cfg, comfy_input, init_path, prompt, seed, denoise, out_path, log):
    """用 Flux Fill 做 img2img（VAEEncode + KSampler denoise<1）。"""
    name = f"anim_{uuid.uuid4().hex[:8]}.png"
    Image.open(init_path).convert("RGB").save(os.path.join(comfy_input, name))
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": cfg["ckpt"]}},
        "2": {"class_type": "DualCLIPLoader",
              "inputs": {"clip_name1": F.FLUX_CLIP_L, "clip_name2": F.FLUX_CLIP_T5, "type": "flux"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": F.FLUX_VAE}},
        "4": {"class_type": "LoadImage", "inputs": {"image": name}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "6": {"class_type": "FluxGuidance",
              "inputs": {"conditioning": ["5", 0], "guidance": cfg.get("guidance", 25.0)}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["3", 0]}},
        "9": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "seed": seed, "steps": cfg.get("steps", 20), "cfg": 1.0,
                         "sampler_name": cfg.get("sampler", "euler"),
                         "scheduler": cfg.get("scheduler", "simple"),
                         "positive": ["6", 0], "negative": ["6", 0],
                         "latent_image": ["7", 0], "denoise": denoise}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "anim"}},
    }
    t0 = time.time()
    pid = F._post("/prompt", {"prompt": g}, server=server).get("prompt_id")
    if not pid:
        raise RuntimeError("帧生成提交失败")
    while time.time() - t0 < 900:
        time.sleep(1.5)
        hist = F._get(f"/history/{pid}", server=server)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "success":
                for _, out in hist[pid].get("outputs", {}).items():
                    for img in out.get("images", []):
                        url = (f"/view?filename={urllib.parse.quote(img['filename'])}"
                               f"&subfolder={urllib.parse.quote(img.get('subfolder', ''))}&type=output")
                        with open(out_path, "wb") as f:
                            f.write(urllib.request.urlopen(server + url, timeout=90).read())
                        log(f"  {os.path.basename(out_path)} {time.time() - t0:.0f}s")
                        return out_path
                raise RuntimeError("帧生成没有输出")
            if st.get("status_str") == "error":
                raise RuntimeError(f"帧生成失败: {json.dumps(st)[:300]}")
    raise TimeoutError("帧生成超时")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", required=True, help="角色描述（中文可以）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--poses", nargs="+", default=["standing idle", "wings slightly raised", "crouching to jump"])
    ap.add_argument("--anchor", default=None, help="首帧底图（不给就用风格锚现生成一张）")
    ap.add_argument("--denoise", type=float, default=0.38)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--grid", default="64x128")
    ap.add_argument("--colors", type=int, default=24)
    ap.add_argument("--face-fix", action="store_true", help="每帧锁网格修脸，统一五官")
    args = ap.parse_args()

    cfg = dict(F.DEFAULT)
    cfg["grid"] = tuple(int(v) for v in args.grid.lower().split("x"))
    cfg["colors"] = args.colors
    cfg["steps"] = 20
    srv = cfg["server"]
    comfy_input = F.COMFY_INPUT
    os.makedirs(args.out, exist_ok=True)
    raw_dir = os.path.join(args.out, "raw")
    px_dir = os.path.join(args.out, "px")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(px_dir, exist_ok=True)

    def log(m):
        print(m, flush=True)

    # 中文描述 → 英文
    from translate import translate_cn
    en, src = translate_cn(args.desc)
    log(f"描述 → {en}  ({src})")

    # 1) 首帧
    if args.anchor:
        base = os.path.join(raw_dir, "frame_00.png")
        shutil.copy(args.anchor, base)
        log(f"首帧用现成底图：{args.anchor}")
    else:
        log("生成首帧（风格锚 img2img）…")
        name = f"anim_base_{uuid.uuid4().hex[:8]}.png"
        # 直接用 inpaint 模块的 blockify 不需要，这里走标准 img2img
        empty = os.path.join(comfy_input, name)
        shutil.copy(os.path.join(comfy_input, cfg["anchor"]), empty)
        base = os.path.join(raw_dir, "frame_00.png")
        img2img(srv, cfg, comfy_input, empty,
                F.build_prompt(args.desc, cfg), args.seed, cfg.get("denoise", 0.55), base, log)

    # 2) 逐帧（首帧为锚）
    frames_raw = [base]
    for i, pose in enumerate(args.poses[1:], start=1):
        prompt = (f"{en}, {pose}, " + cfg.get("style_suffix", "").lstrip(", "))
        out = os.path.join(raw_dir, f"frame_{i:02d}.png")
        log(f"第 {i} 帧：{pose}")
        img2img(srv, cfg, comfy_input, base, prompt, args.seed + i, args.denoise, out, log)
        frames_raw.append(out)

    # 2.5) 每帧锁网格修脸（可选，统一五官）
    if args.face_fix:
        import inpaint as I
        fixed_all = []
        for i, raw in enumerate(frames_raw):
            out = os.path.join(raw_dir, f"frame_{i:02d}_face.png")
            log(f"  修脸 frame_{i:02d} …")
            I.run(srv, cfg, comfy_input, raw, out, region="face",
                  seed=args.seed + 500 + i, grid_lock=8,
                  prompt=("a cute baby bird face, one round dark eye with white highlight, "
                          "small orange beak, clean dark outline, pixel art sprite, same art style"),
                  log=None)
            fixed_all.append(out)
        frames_raw = fixed_all

    # 3) 像素化（首帧定色板，其余沿用）
    pngs = []
    pal = None
    for i, raw in enumerate(frames_raw):
        tag = f"frame_{i:02d}"
        res = pixelize(Image.open(raw), cfg["grid"][0], cfg["grid"][1],
                       n_colors=cfg["colors"], outline=True, outline_mode="outer",
                       align="bottom", pre_quantize=True, auto_block=False,
                       force_factor=cfg.get("factor"), force_palette=pal, verbose=False)
        pal = res["palette"]  # 首帧之后一致沿用
        png = os.path.join(px_dir, f"{tag}.png")
        idx_to_rgba(res["index"], res["palette"]).save(png)
        upscale_preview(res["index"], res["palette"], 8).save(os.path.join(px_dir, f"{tag}_x8.png"))
        save_palette_gpl(res["palette"], os.path.join(px_dir, f"{tag}.gpl"), tag)
        pngs.append(png)
        log(f"  像素化 {tag}：{res['log'].get('colors_in_final')} 色")

    # 4) 拼 sheet
    import subprocess
    sheet_cmd = [sys.executable, os.path.join(HERE, "sheet.py"),
                 "--pngs", *pngs, "--out", args.out, "--name", "anim",
                 "--layout", "horizontal", "--scale", "4", "--fps", str(args.fps), "--gif"]
    subprocess.run(sheet_cmd, check=True)
    log(f"完成：{args.out}")


if __name__ == "__main__":
    main()
