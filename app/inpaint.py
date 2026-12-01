#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""局部重绘（inpaint）工具：只改 sprite 的一块（默认脸），其余像素原样保留。

Flux Fill 本身就是 inpaint 模型，这是它最擅长的活。
原理：把要重绘的区域在 alpha 上抠成 0（ComfyUI 的 LoadImage 会算 mask = 1 - alpha），
RGB 保留原图作为上下文，KSampler denoise=1.0 只重画 mask 内。
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
import sys
sys.path.insert(0, os.path.join(ROOT, "pixelizer"))
from pixelizer import detect_background  # noqa: E402

FLUX_CLIP_L = "clip_l.safetensors"
FLUX_CLIP_T5 = "t5xxl_fp8_e4m3fn.safetensors"
FLUX_VAE = "ae.safetensors"


def _post(server, path, data, timeout=90):
    req = urllib.request.Request(server + path, data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get(server, path, timeout=60):
    with urllib.request.urlopen(server + path, timeout=timeout) as r:
        return json.load(r)


def sprite_bbox(im: Image.Image):
    a = np.asarray(im.convert("RGBA"), dtype=np.float64) / 255.0
    if (a[:, :, 3] < 0.5).mean() > 0.02:
        m = a[:, :, 3] >= 0.5
    else:
        bg, _ = detect_background(a[:, :, :3])
        m = ~bg
    ys, xs = np.where(m)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


REGIONS = {
    "face": dict(cy=0.22, h=0.38, w=0.80),
    "wing": dict(cy=0.56, h=0.30, w=0.72),
}


def blockify(im: Image.Image, factor: int = 8) -> Image.Image:
    """把图先锁到 factor 像素的块上再放大回去（最近邻）。

    目的：让 inpaint 的模型在一块「已经是像素网格」的画布上工作，
    重画出来的笔画大小会和身体一致，不会出现"脸是 16px 块、身体是 8px 块"的割裂。
    """
    w, h = im.size
    small = im.convert("RGB").resize((max(1, w // factor), max(1, h // factor)), Image.BOX)
    return small.resize((w, h), Image.NEAREST).convert("RGBA")


def make_mask_image(src_path, out_path, region="face", grid_lock=0, feather=0):
    """生成 alpha 抠洞的图，写到 ComfyUI input 目录。返回文件名。

    grid_lock>0 时先把图锁到该像素块大小，再抠洞。
    feather>0 时把洞稍微外扩（按 bbox 比例），用于把轮廓边缘一起改掉。
    """
    r = dict(REGIONS.get(region, REGIONS["face"]))
    im = Image.open(src_path).convert("RGBA")
    if grid_lock and grid_lock > 1:
        im = blockify(im, grid_lock)
    x0, y0, x1, y1 = sprite_bbox(im)
    w, h = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2
    cy = y0 + h * r["cy"]
    rx = w * (r["w"] + feather) / 2
    ry = h * (r["h"] + feather) / 2
    alpha = Image.new("L", im.size, 255)
    ImageDraw.Draw(alpha).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=0)
    out = im.copy()
    out.putalpha(alpha)
    out.save(out_path)
    return os.path.basename(out_path)


def build_wf(cfg, image_name, prompt, neg, seed):
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": cfg["ckpt"]}},
        "2": {"class_type": "DualCLIPLoader",
              "inputs": {"clip_name1": FLUX_CLIP_L, "clip_name2": FLUX_CLIP_T5, "type": "flux"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": FLUX_VAE}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "6": {"class_type": "FluxGuidance",
              "inputs": {"conditioning": ["5", 0], "guidance": cfg.get("guidance", 30.0)}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["2", 0]}},
        "8": {"class_type": "InpaintModelConditioning",
              "inputs": {"positive": ["6", 0], "negative": ["7", 0], "vae": ["3", 0],
                         "pixels": ["4", 0], "mask": ["4", 1], "noise_mask": True}},
        "9": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "seed": seed, "steps": cfg.get("steps", 20),
                         "cfg": 1.0, "sampler_name": cfg.get("sampler", "euler"),
                         "scheduler": cfg.get("scheduler", "simple"),
                         "positive": ["8", 0], "negative": ["8", 1],
                         "latent_image": ["8", 2], "denoise": 1.0}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "forge_inp"}},
    }
    return g


def run(server, cfg, comfy_input, src_png, out_png, region="face", prompt="", neg="", seed=7,
        timeout=900, log=None, grid_lock=0, feather=0.0):
    """对 src_png 做局部重绘，结果写到 out_png。返回 out_png。

    grid_lock: 先把画布锁到 N 像素块，让重绘笔画和身体同尺度（0=不锁）
    feather:   洞外扩比例（按 bbox），用来把轮廓边缘一起重画
    """
    os.makedirs(comfy_input, exist_ok=True)
    tag = os.path.splitext(os.path.basename(out_png))[0]
    mask_path = os.path.join(comfy_input, f"{tag}_{region}_src.png")
    name = make_mask_image(src_png, mask_path, region, grid_lock=grid_lock, feather=feather)
    if not prompt:
        prompt = ("a cute baby bird face, one round dark eye with white highlight, "
                  "small orange beak, clean dark outline, pixel art sprite, same art style")
    if not neg:
        neg = "blurry, deformed, extra eyes, text, watermark"

    wf = build_wf(cfg, name, prompt, neg, seed)
    t0 = time.time()
    pid = _post(server, "/prompt", {"prompt": wf}).get("prompt_id")
    if not pid:
        raise RuntimeError("inpaint 提交失败")
    if log:
        log(f"局部重绘 {region}：prompt_id={pid}")
    while time.time() - t0 < timeout:
        time.sleep(1.5)
        hist = _get(server, f"/history/{pid}")
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "success":
                for _, out in hist[pid].get("outputs", {}).items():
                    for img in out.get("images", []):
                        url = (f"/view?filename={urllib.parse.quote(img['filename'])}"
                               f"&subfolder={urllib.parse.quote(img.get('subfolder', ''))}&type=output")
                        with open(out_png, "wb") as f:
                            f.write(urllib.request.urlopen(server + url, timeout=90).read())
                        if log:
                            log(f"局部重绘 {region} 完成 {time.time() - t0:.0f}s")
                        return out_png
                raise RuntimeError("inpaint 没有输出图")
            if st.get("status_str") == "error":
                raise RuntimeError(f"inpaint 执行失败: {json.dumps(st)[:300]}")
    raise TimeoutError("inpaint 超时")
