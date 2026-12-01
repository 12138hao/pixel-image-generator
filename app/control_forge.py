#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ControlNet 上色：结构线草图 → SDXL + pixel-art-xl → 像素画角色。

和纯文字生图的区别：姿态/构图由线稿决定，模型只负责画法（明暗、质感、像素工艺）。
这是"大幅动作"和"设计感"的关键——动作由骨架定，设计感由结构线定。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

from PIL import Image

import art_styles

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "pixelizer"))

SERVER = os.environ.get("COMFY_URL", "http://127.0.0.1:8288")
RAW = os.path.join(ROOT, "M0_v2", "raw")

CKPT = "sd_xl_base_1.0.safetensors"
LORA = "pixel-art-xl.safetensors"
CN_SCRIBBLE = "sdxl_scribble_xinsir.safetensors"
CN_OPENPOSE = "sdxl_openpose_xinsir.safetensors"


def post(path, data, timeout=90):
    req = urllib.request.Request(SERVER + path, data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(path, timeout=60):
    with urllib.request.urlopen(SERVER + path, timeout=timeout) as r:
        return json.load(r)


# 必须成对：ip-adapter_sdxl 要 bigG(1664)，ip-adapter-plus_sdxl_vit-h 要 ViT-H(1280)。
# 原来配的是 sdxl + ViT-H —— 实测报 proj.weight 尺寸不匹配。
# 换成 plus + ViT-H（验证过能跑，且 plus 对身份/风格保持更好）。
IPADAPTER = "ip-adapter-plus_sdxl_vit-h.safetensors"
CLIP_VISION = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"


def build(image_name, prompt, neg, seed, steps, cfg, cn_strength, cn_start, cn_end,
          size=1024, lora_weight=0.9, ckpt=CKPT, lora=LORA, cn_name=CN_SCRIBBLE,
          init_name=None, denoise=1.0, ipa_image=None, ipa_weight=0.85,
          ipa_weight_type="linear", ipa_start=0.0, ipa_end=1.0, no_cn=False):
    """init_name 给了就走 img2img；ipa_image 给了就走 IP-Adapter（保角色形象）。

    IP-Adapter 的作用：把「角色长什么样」从图像里提出来注入交叉注意力，
    这样结构（ControlNet 线稿）可以自由变，但脸/配色/体块还是那一只。
    比 img2img 强的地方：不靠"保留多少原图像素"，所以姿态能真正改掉。
    """
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "LoraLoader",
              "inputs": {"model": ["1", 0], "clip": ["1", 1], "lora_name": lora,
                         "strength_model": lora_weight, "strength_clip": lora_weight}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 1]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["2", 1]}},
    }
    if no_cn:
        # 干脆不加载 ControlNet：少一个模型来回换显存。
        # 实测出方向视图这一步能从 895 秒降到一两百秒。
        pos, negv = ["3", 0], ["4", 0]
    else:
        g["5"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
        g["6"] = {"class_type": "ControlNetLoader",
                  "inputs": {"control_net_name": cn_name}}
        g["7"] = {"class_type": "ControlNetApplyAdvanced",
                  "inputs": {"positive": ["3", 0], "negative": ["4", 0],
                             "control_net": ["6", 0], "image": ["5", 0],
                             "strength": cn_strength,
                             "start_percent": cn_start, "end_percent": cn_end}}
        pos, negv = ["7", 0], ["7", 1]

    model_src = ["2", 0]
    if ipa_image:
        g["20"] = {"class_type": "LoadImage", "inputs": {"image": ipa_image}}
        g["21"] = {"class_type": "IPAdapterModelLoader",
                   "inputs": {"ipadapter_file": IPADAPTER}}
        g["22"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION}}
        g["23"] = {"class_type": "IPAdapterAdvanced",
                   "inputs": {"model": ["2", 0], "ipadapter": ["21", 0],
                              "image": ["20", 0], "clip_vision": ["22", 0],
                              "weight": ipa_weight, "weight_type": ipa_weight_type,
                              "combine_embeds": "concat", "start_at": ipa_start,
                              "end_at": ipa_end, "embeds_scaling": "V only"}}
        model_src = ["23", 0]

    if init_name:
        g["8"] = {"class_type": "LoadImage", "inputs": {"image": init_name}}
        g["9"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}}
    else:
        g["8"] = {"class_type": "EmptyLatentImage",
                  "inputs": {"width": size, "height": size, "batch_size": 1}}
        g["9"] = g["8"]  # 直接用空 latent
    latent = ["9", 0] if init_name else ["8", 0]
    g["10"] = {"class_type": "KSampler",
               "inputs": {"model": model_src, "seed": seed, "steps": steps, "cfg": cfg,
                          "sampler_name": "dpmpp_2m", "scheduler": "karras",
                          "positive": pos, "negative": negv,
                          "latent_image": latent, "denoise": denoise}}
    g["11"] = {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["1", 2]}}
    g["12"] = {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": "cn"}}
    return g


def run_one(image_name, prompt, neg, seed, steps, cfg, cn_strength, out_png,
            cn_start=0.0, cn_end=1.0, size=1024, init_name=None, denoise=1.0,
            ipa_image=None, ipa_weight=0.85, ipa_weight_type="linear",
            cn_name=None, no_cn=False):
    wf = build(image_name, prompt, neg, seed, steps, cfg, cn_strength, cn_start, cn_end,
               size, init_name=init_name, denoise=denoise,
               ipa_image=ipa_image, ipa_weight=ipa_weight, ipa_weight_type=ipa_weight_type,
               cn_name=cn_name or CN_SCRIBBLE, no_cn=no_cn)
    t0 = time.time()
    pid = post("/prompt", {"prompt": wf}).get("prompt_id")
    if not pid:
        raise RuntimeError("提交失败")
    while time.time() - t0 < 3600:
        time.sleep(2)
        hist = get(f"/history/{pid}")
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "success":
                for _, out in hist[pid].get("outputs", {}).items():
                    for img in out.get("images", []):
                        url = (f"/view?filename={urllib.parse.quote(img['filename'])}"
                               f"&subfolder={urllib.parse.quote(img.get('subfolder', ''))}&type=output")
                        with open(out_png, "wb") as f:
                            f.write(urllib.request.urlopen(SERVER + url, timeout=90).read())
                        return out_png, round(time.time() - t0, 1)
                raise RuntimeError("没有输出")
            if st.get("status_str") == "error":
                raise RuntimeError(f"执行失败 {json.dumps(st)[:400]}")
    raise TimeoutError("超时")


def free_if_tight(threshold_gb: float = 1.5) -> None:
    """显存吃紧时先 /free 卸掉模型。

    实测：SDXL + ControlNet + LoRA 在 8G 卡上连跑几帧后，显存会累积到只剩 <1G，
    此时 ComfyUI 会陷入"权重换进换出"的忙等（GPU 0%、CPU 100%、单帧永远不出）。
    每帧前检查一次，够用就不动，避免不必要的重载。
    """
    try:
        st = get("/system_stats", timeout=10)
        free_gb = st["devices"][0]["vram_free"] / (1024 ** 3)
        if free_gb < threshold_gb:
            post("/free", {"unload_models": True, "free_memory": True}, timeout=30)
            print(f"    显存只剩 {free_gb:.2f}G，已卸载模型（下一帧会重新加载）", flush=True)
            time.sleep(2)
    except Exception as e:  # noqa: BLE001
        print(f"    /free 检查失败（不影响继续）：{e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sketches", nargs="+", required=True,
                    help="ComfyUI input 目录里的线稿文件名（如 sk3_00.png）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--neg", default="")
    ap.add_argument("--seed", type=int, default=3001)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=7.0)
    ap.add_argument("--cn-strength", type=float, default=1.0)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--tag", default="cn")
    ap.add_argument("--same-seed", action="store_true", default=True)
    ap.add_argument("--vary-seed", dest="same_seed", action="store_false")
    ap.add_argument("--init-first", action="store_true", default=True,
                    help="首帧当形象锚，后续帧用它 img2img")
    ap.add_argument("--no-init-first", dest="init_first", action="store_false")
    ap.add_argument("--init-denoise", type=float, default=0.62)
    ap.add_argument("--chain", action="store_true",
                    help="链式生成：用上一帧当 init（帧间连贯，不跳）")
    ap.add_argument("--comfy-input", default=r"D:\ai\ComfyUI\input")
    ap.add_argument("--style", default="creature",
                    help="美术方向：jrpg / mascot / arcade / creature")
    ap.add_argument("--subject", default=None, help="主体描述（配合 --style 拼 prompt）")
    ap.add_argument("--init-image", default=None,
                    help="角色形象锚（ComfyUI input 里的文件名）；给了就每帧都从它做 img2img + 姿态线稿")
    ap.add_argument("--pixelize", action="store_true", help="顺便像素化成 128 网格")
    ap.add_argument("--grid", default="128x128")
    ap.add_argument("--colors", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(RAW, exist_ok=True)
    if args.prompt:
        prompt = args.prompt
    else:
        subject = args.subject or "yellow bird creature"
        prompt = art_styles.build_prompt(args.style, subject, "sketch")
        prompt += (", plain white background, no shadow, no ground, full body, single character")
    neg = args.neg or (art_styles.style_negative(args.style) +
                       ", shadow, ground, platform, multiple characters")

    pngs = []
    init_name = None
    prev_png = None
    for i, sk in enumerate(args.sketches):
        out = os.path.join(RAW, f"{args.tag}_{i:02d}.png")
        seed_i = args.seed if args.same_seed else args.seed + i
        if args.chain and prev_png:
            # 链式：用上一帧当 init，帧间只会小幅漂移 → 动作连贯不跳
            import shutil
            chain_name = f"{args.tag}_chain{i:02d}.png"
            shutil.copy(prev_png, os.path.join(args.comfy_input, chain_name))
            use_init = chain_name
        elif args.init_image:
            use_init = args.init_image
        else:
            use_init = init_name if (args.init_first and i > 0) else None
        free_if_tight()
        print(f"[{i}] {sk} → {out} (seed={seed_i}, init={use_init or '-'})", flush=True)
        p, secs = run_one(sk, prompt, neg, seed_i, args.steps, args.cfg,
                          args.cn_strength, out, size=args.size,
                          init_name=use_init, denoise=args.init_denoise)
        print(f"    OK {secs}s", flush=True)
        pngs.append(p)
        prev_png = p
        if args.init_first and i == 0:
            import shutil
            init_name = f"{args.tag}_init.png"
            shutil.copy(p, os.path.join(args.comfy_input, init_name))
            print(f"    首帧设为形象锚 → {init_name}", flush=True)

    if args.pixelize:
        from pixelizer import pixelize_frames, idx_to_rgba, upscale_preview, save_palette_gpl
        gw, gh = (int(v) for v in args.grid.lower().split("x"))
        os.makedirs(os.path.join(args.out, "px"), exist_ok=True)
        # 多帧统一：共用色板 + 共用缩放 + 脚底中心对齐（避免逐帧各自缩放/居中导致乱跳）
        results = pixelize_frames(pngs, gw, gh, n_colors=args.colors,
                                  outline=True, outline_mode="outer")
        for i, res in enumerate(results):
            tag = f"{args.tag}_{i:02d}"
            png = os.path.join(args.out, "px", f"{tag}.png")
            idx_to_rgba(res["index"], res["palette"]).save(png)
            upscale_preview(res["index"], res["palette"], 8).save(
                os.path.join(args.out, "px", f"{tag}_x8.png"))
            save_palette_gpl(res["palette"], os.path.join(args.out, "px", f"{tag}.gpl"), tag)
            print(f"    像素化 {tag}: {res['log'].get('colors_in_final')} 色, "
                  f"block={res['log']['block_detect']['block']}, "
                  f"scale={res.get('scale')}, rim={res['log'].get('rim_band')}", flush=True)
        # 拼一张总览
        import subprocess
        subprocess.run([sys.executable, os.path.join(HERE, "sheet.py"),
                        "--pngs", *[os.path.join(args.out, "px", f"{args.tag}_{i:02d}.png")
                                    for i in range(len(pngs))],
                        "--out", args.out, "--name", args.tag, "--layout", "horizontal",
                        "--scale", "5", "--fps", "8"], check=False)


if __name__ == "__main__":
    main()
