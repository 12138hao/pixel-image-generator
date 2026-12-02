#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pixel Image Generator 核心流水线：一句话描述 → 候选图 → 像素化 → 评分 → 选出最好的一张。

对外只有两个入口函数：
  generate_candidates(desc, n, cfg) -> [png paths]
  forge(desc, out_dir, ...)         -> 结果 dict（含 best 路径、评分、色板）

设计约束：
  * ComfyUI 只是 HTTP 服务，不重启、不改配置；
  * 所有产物落到调用方给的目录；
  * 任何一步失败都要能拿到原因，不静默。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PYX = os.path.join(ROOT, "pixelizer")
sys.path.insert(0, PYX)
sys.path.insert(0, os.path.join(ROOT, "M0_v2", "tools"))

# 默认指向本项目自己的实例（8288）。原来默认 8188 是用户自己的 ComfyUI，
# 不带 server 参数调用 run_workflow 时会打到 8188 → ConnectionRefused（踩过）
SERVER = os.environ.get("COMFY_URL", "http://127.0.0.1:8288")
COMFY_INPUT = os.environ.get("COMFY_INPUT", r"D:\ai\ComfyUI\input")

# 默认配方（Flux Fill GGUF + pixel-art LoRA，走 8288 的 native-allocator 实例）
DEFAULT = {
    # 默认走 SDXL + 像素 LoRA（文生图）。
    # 原来的 flux_anchor（固定锚图 + denoise 0.55）实测**文本完全无效**：
    # 三个差异极大的描述（狼/蝙蝠/法师）出图像素差只有 1.0，等于同一张图。
    # 提到 denoise 0.9 文本生效了，但细节全丢、变成黄块；
    # sdxl_pixel 既听文本（像素差 ~35）又快一倍（112s vs 210s）。
    "route": "sdxl_pixel",
    "server": "http://127.0.0.1:8288",
    "ckpt": "sd_xl_base_1.0.safetensors",
    "lora": "pixel-art-xl.safetensors",
    "lora_weight": 0.9,
    "size": 768,
    "steps": 26,
    "cfg": 7.0,
    "denoise": 1.0,
    "guidance": 3.5,
    "sampler": "euler",
    "scheduler": "simple",
    "anchor": None,
    "grid": (64, 128),
    "colors": 24,
    "pixel_mode": "grid",
    "factor": 8,
    "style_prefix": "",
    "style_suffix": (", full body, single character, centered, plain simple background, "
                     "pixel art sprite, 16 bit game sprite, crisp hard pixel edges, "
                     "flat colors, clean dark outline, limited color palette"),
    "negative": ("blurry, smooth gradient, anti-aliasing, soft edges, painting, photo, "
                 "3d render, watermark, text, signature, multiple characters, "
                 "sprite sheet, cropped, extra limbs, background scenery"),
}

FLUX_CLIP_L = "clip_l.safetensors"
FLUX_CLIP_T5 = "t5xxl_fp8_e4m3fn.safetensors"
FLUX_VAE = "ae.safetensors"


# ---------------------------------------------------------------- ComfyUI


def _post(path, data, timeout=60, server=None):
    req = urllib.request.Request((server or SERVER) + path,
                                 data=json.dumps(data).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get(path, timeout=60, server=None):
    with urllib.request.urlopen((server or SERVER) + path, timeout=timeout) as r:
        return json.load(r)


def free_vram(server=None):
    try:
        _post("/free", {"unload_models": True, "free_memory": True}, timeout=15, server=server)
        return True
    except Exception:
        return False


def build_flux_wf(prompt, neg, cfg, seed, batch=1):
    """Flux Fill 走「全透明画布」文生图（LoadImage alpha=0 → mask=1）。"""
    canvas = f"blank{cfg['size']}.png"
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": cfg["ckpt"]}},
        "2": {"class_type": "DualCLIPLoader",
              "inputs": {"clip_name1": FLUX_CLIP_L, "clip_name2": FLUX_CLIP_T5, "type": "flux"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": FLUX_VAE}},
        "4": {"class_type": "LoadImage", "inputs": {"image": canvas}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "6": {"class_type": "FluxGuidance",
              "inputs": {"conditioning": ["5", 0], "guidance": cfg.get("guidance", 30.0)}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": neg or "low quality", "clip": ["2", 0]}},
    }
    model_src = ["1", 0]
    if cfg.get("lora"):
        g["20"] = {"class_type": "LoraLoaderModelOnly",
                   "inputs": {"model": ["1", 0], "lora_name": cfg["lora"],
                              "strength_model": cfg.get("lora_weight", 0.85)}}
        model_src = ["20", 0]
    g["8"] = {"class_type": "InpaintModelConditioning",
              "inputs": {"positive": ["6", 0], "negative": ["7", 0], "vae": ["3", 0],
                         "pixels": ["4", 0], "mask": ["4", 1], "noise_mask": True}}
    g["9"] = {"class_type": "KSampler",
              "inputs": {"model": model_src, "seed": seed, "steps": cfg["steps"],
                         "cfg": cfg.get("cfg", 1.0), "sampler_name": cfg["sampler"],
                         "scheduler": cfg["scheduler"],
                         "positive": ["8", 0], "negative": ["8", 1],
                         "latent_image": ["8", 2], "denoise": 1.0}}
    g["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}}
    g["11"] = {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "forge"}}
    return g


def build_anchor_wf(prompt, neg, cfg, seed):
    """风格锚定 img2img：拿参考 sprite 当底图，低-中 denoise 换内容保风格。"""
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": cfg["ckpt"]}},
        "2": {"class_type": "DualCLIPLoader",
              "inputs": {"clip_name1": FLUX_CLIP_L, "clip_name2": FLUX_CLIP_T5, "type": "flux"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": FLUX_VAE}},
        "4": {"class_type": "LoadImage", "inputs": {"image": cfg["anchor"]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "6": {"class_type": "FluxGuidance",
              "inputs": {"conditioning": ["5", 0], "guidance": cfg.get("guidance", 25.0)}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["3", 0]}},
    }
    model_src = ["1", 0]
    if cfg.get("lora"):
        g["20"] = {"class_type": "LoraLoaderModelOnly",
                   "inputs": {"model": ["1", 0], "lora_name": cfg["lora"],
                              "strength_model": cfg.get("lora_weight", 0.85)}}
        model_src = ["20", 0]
    g["9"] = {"class_type": "KSampler",
              "inputs": {"model": model_src, "seed": seed, "steps": cfg["steps"], "cfg": 1.0,
                         "sampler_name": cfg["sampler"], "scheduler": cfg["scheduler"],
                         "positive": ["6", 0], "negative": ["6", 0],
                         "latent_image": ["7", 0], "denoise": cfg.get("denoise", 0.55)}}
    g["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}}
    g["11"] = {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "forge"}}
    return g


def build_t2i_wf(prompt, neg, cfg, seed, batch=1):
    if cfg.get("route") == "flux_anchor":
        return build_anchor_wf(prompt, neg, cfg, seed)
    if cfg.get("route") == "flux_fill":
        return build_flux_wf(prompt, neg, cfg, seed, batch)
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": cfg["ckpt"]}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage",
              "inputs": {"width": cfg["size"], "height": cfg["size"], "batch_size": batch}},
    }
    model_src = ["1", 0]
    if cfg.get("lora"):
        g["20"] = {"class_type": "LoraLoader",
                   "inputs": {"model": ["1", 0], "clip": ["1", 1], "lora_name": cfg["lora"],
                              "strength_model": cfg["lora_weight"],
                              "strength_clip": cfg["lora_weight"]}}
        model_src = ["20", 0]
        g["2"]["inputs"]["clip"] = ["20", 1]
        g["3"]["inputs"]["clip"] = ["20", 1]
    g["5"] = {"class_type": "KSampler",
              "inputs": {"model": model_src, "seed": seed, "steps": cfg["steps"], "cfg": cfg["cfg"],
                         "sampler_name": cfg["sampler"], "scheduler": cfg["scheduler"],
                         "positive": ["2", 0], "negative": ["3", 0],
                         "latent_image": ["4", 0], "denoise": 1.0}}
    g["6"] = {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}}
    g["7"] = {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "forge"}}
    return g


def build_img2img_wf(prompt, neg, cfg, seed, image_name, batch=1):
    """SDXL img2img：拿已批准的角色当底图，低-中去噪换细节保身份。

    为什么需要：文本生成每次换种子都是新角色（实测同描述换种子的差异 34.3，
    和换描述 38.3 几乎一样）。要"在同一个角色上改配色/加围巾"，
    只能走 img2img 锁住底图。
    """
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": cfg["ckpt"]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "40": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
    }
    model_src = ["1", 0]
    if cfg.get("lora"):
        g["20"] = {"class_type": "LoraLoader",
                   "inputs": {"model": ["1", 0], "clip": ["1", 1], "lora_name": cfg["lora"],
                              "strength_model": cfg["lora_weight"],
                              "strength_clip": cfg["lora_weight"]}}
        model_src = ["20", 0]
    g["2"] = {"class_type": "CLIPTextEncode",
              "inputs": {"text": prompt, "clip": (["20", 1] if cfg.get("lora") else ["1", 1])}}
    g["3"] = {"class_type": "CLIPTextEncode",
              "inputs": {"text": neg, "clip": (["20", 1] if cfg.get("lora") else ["1", 1])}}
    g["5"] = {"class_type": "KSampler",
              "inputs": {"model": model_src, "seed": seed, "steps": cfg["steps"],
                         "cfg": cfg["cfg"], "sampler_name": cfg["sampler"],
                         "scheduler": cfg["scheduler"], "positive": ["2", 0],
                         "negative": ["3", 0], "latent_image": ["40", 0],
                         "denoise": float(cfg.get("denoise", 0.5))}}
    g["6"] = {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}}
    g["7"] = {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "forge_i2i"}}
    return g


def run_workflow(wf, timeout=900, server=None):
    pid = _post("/prompt", {"prompt": wf}, server=server).get("prompt_id")
    if not pid:
        raise RuntimeError("ComfyUI 拒绝了工作流")
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(1.5)
        hist = _get(f"/history/{pid}", timeout=20, server=server)
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "success":
                imgs = []
                for node, out in hist[pid].get("outputs", {}).items():
                    imgs.extend(out.get("images", []))
                return imgs, round(time.time() - t0, 1)
            if st.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI 执行失败: {json.dumps(st)[:400]}")
    raise TimeoutError(f"{timeout}s 未出图")


def download_image(img, dest, server=None):
    url = (f"/view?filename={urllib.parse.quote(img['filename'])}"
           f"&subfolder={urllib.parse.quote(img.get('subfolder', ''))}&type=output")
    data = urllib.request.urlopen((server or SERVER) + url, timeout=90).read()
    with open(dest, "wb") as f:
        f.write(data)


# ---------------------------------------------------------------- 主流程


# 视角预设：描述里没写视角时，用它主动指定（2026-12-02 新增）
VIEW_WORDS = {
    "auto": "",
    "front": "front view, facing the viewer",
    "side_r": "side view, standing in profile facing right",
    "side_l": "side view, standing in profile facing left",
    "back": "back view, seen from behind",
    "three_quarter": "three-quarter view, slightly angled",
}


def build_prompt(desc, cfg):
    out = _build_prompt_inner(desc, cfg)
    v = (cfg or {}).get("view") or "auto"
    add = VIEW_WORDS.get(v, "")
    if add:
        # 视角词必须放**最前面**：SDXL 对靠前的词权重明显更高，
        # 放句尾实测几乎不起作用（同一提示词出图仍是正面）。
        marker = "pixel art sprite of "
        if out.startswith(marker):
            out = marker + add + ", " + out[len(marker):]
        else:
            out = add + ", " + out
    return out


def _build_prompt_inner(desc, cfg):
    en = desc.strip()
    if cfg.get("translate", True):
        try:
            from translate import translate_cn
            en, src = translate_cn(en)
            if src not in ("none",):
                pass
        except Exception:
            en = desc.strip()

    # 形状优先编译：先把"圆滚滚/无棱角"之类的形状词提到句首，物种退居其次。
    # SDXL 对物种名词的先验极强（说"龙"就出角+翅膀+鳞片），只在后面补一句"圆滚滚"压不住。
    style = cfg.get("art_style")
    try:
        import subject as SUBJ
        tpl = "pixel art sprite of {subject}"
        if style:
            import art_styles
            st = art_styles.STYLES.get(style)
            if st:
                tpl = st.get("free") or tpl
        return SUBJ.compile_prompt(desc, tpl, en_text=en,
                                   switches=(cfg or {}).get("switches"))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 形状优先编译失败，退回简单拼接：{e}")

    if style:
        try:
            import art_styles
            return art_styles.build_prompt(style, en, "free")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] art_style {style} 没套上：{e}")
    return cfg.get("style_prefix", "") + en + cfg.get("style_suffix", "")


def style_negative(style):
    try:
        import art_styles
        return art_styles.style_negative(style)
    except Exception:
        return ""


def forge(desc, out_dir, cfg=None, n=4, seed=1234, progress=None, ref_png=None):
    """返回 {"raw": [...], "pixelized": [...], "scores": [...], "best": path, ...}"""
    from PIL import Image

    cfg = {**DEFAULT, **(cfg or {})}
    os.makedirs(out_dir, exist_ok=True)
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    def say(msg):
        if progress:
            progress(msg)

    prompt = build_prompt(desc, cfg)
    # 负向词：默认 + 美术方向 + 物种刻板特征（角/翅膀/鳞片…）
    try:
        import subject as SUBJ
        cfg["negative"] = SUBJ.compile_negative(
            desc, style_negative(cfg.get("art_style")), switches=cfg.get("switches"))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 负向词编译失败：{e}")
        if cfg.get("art_style"):
            extra = style_negative(cfg["art_style"])
            if extra:
                base = [s.strip() for s in str(cfg.get("negative", "")).split(",") if s.strip()]
                add = [s.strip() for s in extra.split(",") if s.strip()]
                cfg["negative"] = ", ".join(dict.fromkeys(base + add))
    srv = cfg.get("server")
    say(f"提交生成：{cfg['ckpt']} + {cfg.get('lora') or '无 LoRA'}，{cfg['size']}px ×{n}")
    raws = []

    # 锁身份变体：有参考图就走 img2img（否则每次换种子都是新角色）
    if ref_png and os.path.exists(ref_png) and cfg.get("route", "").startswith("sdxl"):
        import shutil as _sh
        os.makedirs(COMFY_INPUT, exist_ok=True)
        ref_name = f"forge_ref_{int(time.time() * 1000) % 1000000}.png"
        # 必须先把小精灵放大铺满画布：直接喂 64x128 会让 latent 只有 8x16，
        # 出图就是个小白点（实测踩过）
        try:
            from PIL import Image as _Im
            _size = int(cfg.get("size", 768))
            _im = _Im.open(ref_png).convert("RGBA")
            _bg = _Im.new("RGBA", _im.size, (255, 255, 255, 255))
            _im = _Im.alpha_composite(_bg, _im).convert("RGB")
            # 先裁到内容包围盒：精灵四周常有大片透明，直接放大后角色只占画布一小块，
            # 像素化会报"没有检测到前景内容"（实测踩过）
            # 精灵可能是"白底"而不是透明底，getbbox() 会返回整张图，
            # 所以按"非白像素"自己算包围盒
            import numpy as _np
            _arr = _np.asarray(_im.convert("RGB"))
            _solid = _arr.min(axis=2) < 235
            if _solid.any():
                _ys, _xs = _np.where(_solid)
                _im = _im.crop((int(_xs.min()), int(_ys.min()),
                                int(_xs.max()) + 1, int(_ys.max()) + 1))
            _f = _size * 0.85 / max(_im.size)
            _im = _im.resize((max(8, int(_im.width * _f)), max(8, int(_im.height * _f))),
                             _Im.NEAREST)
            _canvas = _Im.new("RGB", (_size, _size), (255, 255, 255))
            _canvas.paste(_im, ((_size - _im.width) // 2, (_size - _im.height) // 2))
            _canvas.save(os.path.join(COMFY_INPUT, ref_name))
        except Exception:  # noqa: BLE001
            _sh.copy(ref_png, os.path.join(COMFY_INPUT, ref_name))
        say(f"锁身份 img2img：denoise={cfg.get('denoise', 0.5)}（参考图已放大到 "
            f"{cfg.get('size', 768)}）")
        for i in range(n):
            wf = build_img2img_wf(prompt, cfg["negative"], cfg, seed + i, ref_name)
            imgs, secs = run_workflow(wf, server=srv)
            for img in imgs:
                p = os.path.join(raw_dir, f"cand_{i:02d}.png")
                download_image(img, p, server=srv)
                raws.append(p)
            say(f"第 {i + 1}/{n} 张完成，{secs}s")
        results_note = "img2img"
    elif cfg.get("route") == "flux_anchor":
        # 锚定路线没有 batch，逐张跑（每张种子不同）
        for i in range(n):
            wf = build_t2i_wf(prompt, cfg["negative"], cfg, seed + i)
            imgs, secs = run_workflow(wf, server=srv)
            for img in imgs:
                p = os.path.join(raw_dir, f"cand_{i:02d}.png")
                download_image(img, p, server=srv)
                raws.append(p)
            say(f"第 {i + 1}/{n} 张完成，{secs}s")
    else:
        # 2026-12-02：原来一批候选共用一个种子，出图构图几乎一样
        # （用户反馈"千篇一律"）。改成每张独立种子，候选之间才有姿态差异。
        secs = 0.0
        if n <= 1:
            wf = build_t2i_wf(prompt, cfg["negative"], cfg, seed, batch=1)
            imgs, secs = run_workflow(wf, server=srv)
            for i, img in enumerate(imgs):
                p = os.path.join(raw_dir, f"cand_{i:02d}.png")
                download_image(img, p, server=srv)
                raws.append(p)
        else:
            for i in range(n):
                wf = build_t2i_wf(prompt, cfg["negative"], cfg, seed + i, batch=1)
                imgs, s1 = run_workflow(wf, server=srv)
                secs += s1
                for img in imgs:
                    p = os.path.join(raw_dir, f"cand_{i:02d}.png")
                    download_image(img, p, server=srv)
                    raws.append(p)
                say(f"第 {i + 1}/{n} 张完成，{s1}s")
        say(f"出图 {len(raws)} 张，用时 {secs}s")

    results = []
    gw, gh = cfg["grid"]
    n_face = max(1, int(cfg.get("face_variants") or 1)) if cfg.get("face_fix") else 1
    for i, raw in enumerate(raws):
        if cfg.get("face_fix") and n_face > 1:
            say(f"{raw} → 出 {n_face} 张脸让人挑")
        for v in range(n_face):
            tag = f"cand_{i:02d}" if n_face == 1 else f"cand_{i:02d}f{v}"
            src = raw
            if cfg.get("face_fix"):
                try:
                    import inpaint as I
                    fixed = os.path.join(raw_dir, f"{tag}_facefix.png")
                    say(f"局部重绘 {tag} 的脸 …" if n_face == 1 else f"  局部重绘 {tag} …")
                    I.run(srv, cfg, COMFY_INPUT, raw, fixed, region="face",
                          prompt=cfg.get("face_prompt") or "",
                          seed=seed + 1000 + i * 17 + v,
                          grid_lock=int(cfg.get("grid_lock") or 0),
                          log=(lambda m: say("  " + m)) if n_face == 1 else None)
                    src = fixed
                except Exception as e:  # noqa: BLE001
                    say(f"局部重绘失败，跳过（{type(e).__name__}: {e}）")
            say(f"像素化 {tag} …")
            rec = _pixelize_one(src, out_dir, tag, cfg)
            results.append(rec)

    # 结构门禁：模型有时会吐一张"零件表/多视图拼图"（实测四足那只就是 3×3 的狗零件），
    # 整张被像素化后就没法用了。放在模块级函数里，出错也能看见。
    try:
        keep_ok = []
        for rec in list(results):
            try:
                bad, why = looks_like_sheet_file(rec["png"])
            except Exception as e:  # noqa: BLE001
                print(f"[warn] 拼图检测失败 {rec.get('tag')}: {e}")
                bad, why = False, ""
            if bad:
                print(f"[gate] {rec.get('tag', '?')} 判废：{why}")
                rec["rejected"] = why
            else:
                keep_ok.append(rec)
        if keep_ok:
            results = keep_ok
        else:
            print("[gate] 所有候选都像拼图，只能凑合用一个")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 结构门禁异常：{e}")

    # 评分（给了参考图才有）
    if ref_png and os.path.exists(ref_png):
        from score import score as _score
        for rec in results:
            try:
                rec["score"] = _score(rec["png"], ref_png)
            except Exception as e:  # noqa: BLE001
                rec["score"] = {"total": None, "error": str(e)}
    if ref_png and os.path.exists(ref_png):
        best = max(results, key=lambda r: (r.get("score") or {}).get("total") or 0) if results else None
    else:
        # 没有参考图 → 用绝对分挑，别再默认返回第一个
        for rec in results:
            try:
                rec["abs_score"] = absolute_score(rec["png"])
            except Exception as e:  # noqa: BLE001
                print(f"[warn] 绝对评分失败 {rec.get('tag')}: {e}")
                rec["abs_score"] = 0.0
            print(f"[score] {rec.get('tag')} = {rec['abs_score']:.2f}")
        best = max(results, key=lambda r: r.get("abs_score") or 0.0) if results else None
    if best is None:
        raise RuntimeError("没有产出任何图")

    # 导出最优
    export = os.path.join(out_dir, "best")
    os.makedirs(export, exist_ok=True)
    for suffix in ("", f"_x8", ".gpl", ".json"):
        src = best["png"].replace(".png", suffix) if suffix in ("_x8",) else best["png"].replace(".png", suffix)
        if suffix in ("", "_x8"):
            src = best["png"][:-4] + suffix + ".png"
        if os.path.exists(src):
            shutil.copy(src, os.path.join(export, os.path.basename(src)))
    shutil.copy(best["raw"], os.path.join(export, "source_raw.png"))

    summary = {"desc": desc, "prompt": prompt, "config": {k: v for k, v in cfg.items() if k != "grid"},
               "grid": list((gw, gh)), "candidates": results,
               "best": best["png"], "best_score": (best.get("score") or {}).get("total")}
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    say(f"完成，最优 = {os.path.basename(best['png'])}")
    return summary


def absolute_score(png_path):
    """没有参考图时给候选打个绝对分（越高越好）。

    之前无参考图时所有候选分数都是 0，`max()` 直接返回第一个——
    实测选了"带灰底方框"的那张，而另外两张（边缘干净）反而更好。
    这里按像素游戏素材的硬常识打分：
      * 背景越白越干净越好（模型画了底板/画框会拉低）；
      * 主体占画面 30%~70% 最好；
      * 主色集中度别太低（碎成噪点扣分）。
    """
    import numpy as np
    from PIL import Image
    from pixelizer import detect_background, rgba_to_index

    im = Image.open(png_path).convert("RGBA")
    arr = np.asarray(im).astype(np.float64) / 255.0
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    bgm, _ = detect_background(rgb, tol=26)
    # 透明区域也算背景
    bgm = bgm | (alpha < 0.5)
    fg = ~bgm
    if fg.sum() < 50:
        return 0.0
    bg_frac = float(bgm.mean())
    area = float(fg.mean())
    idx, pal = rgba_to_index(im)
    solid = idx >= 0
    if solid.any():
        cnt = np.bincount(idx[solid], minlength=len(pal)).astype(float)
        top = float(cnt.max() / max(1.0, cnt.sum()))
    else:
        top = 0.0
    # 背景白不白（透明算满分）
    px = rgb[bgm] if bgm.any() else np.ones((1, 3))
    bg_lum = float(px.mean())
    if alpha[bgm].mean() < 0.5 if bgm.any() else False:
        bg_lum = 1.0
    score = (1.6 * min(1.0, bg_lum)
             + 1.4 * min(1.0, bg_frac / 0.55)
             + 1.0 * (1.0 - abs(area - 0.45) / 0.45)
             + 0.8 * min(1.0, top / 0.30))
    return float(score)


def looks_like_sheet_file(png_path):
    """这张成品是不是"零件表 / 多视图拼图"？

    判据：主体里出现 >=3 个面积相近（>= 最大块 15%）的连通块。

    **已知局限**（实测多次尝试都没能可靠解决，如实记录在这里）：
    如果拼图里各个零件靠得很近（比如狗的下方都有影子把空隙填住），
    它们会连成一个大连通块，这个判据就抓不到。
    试过"网格缝隙"判据（数贯穿整幅的全空行/全空列），同样因为影子
    和降采样模糊而失效。目前只能拦住"零件分散"的拼图。
    """
    import numpy as np
    from PIL import Image
    from pixelizer import rgba_to_index

    idx, _ = rgba_to_index(Image.open(png_path))
    solid = idx >= 0
    if not solid.any():
        return True, "空图"
    h, w = idx.shape
    seen = np.zeros_like(solid, dtype=bool)
    sizes = []
    for y0 in range(h):
        for x0 in range(w):
            if not solid[y0, x0] or seen[y0, x0]:
                continue
            st = [(y0, x0)]
            seen[y0, x0] = True
            n = 0
            while st:
                cy, cx = st.pop()
                n += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        st.append((ny, nx))
            sizes.append(n)
    big = [n for n in sizes if n >= max(sizes) * 0.15]
    if len(big) >= 3:
        return True, f"{len(big)} 块大小相近的主体"
    return False, ""


def _pixelize_one(raw, out_dir, tag, cfg):
    from pixelizer import pixelize, idx_to_rgba, upscale_preview, save_palette_gpl
    from PIL import Image

    grid_w, grid_h = cfg["grid"]
    im = Image.open(raw)
    mode = cfg.get("pixel_mode")
    factor = cfg.get("factor")
    if mode is None:
        # 先探一次：有真实像素网格就走「按块降采样」，假像素走「先量化再取众数」
        probe = pixelize(im, grid_w, grid_h, n_colors=cfg["colors"], outline=False,
                         pre_quantize=False, verbose=False)
        k = (probe["log"].get("block_detect") or {}).get("block", 1) or 1
        mode = "grid" if k > 1 else "fake"
        factor = k if k > 1 else None
    use_pre = (mode == "fake")
    ramp = cfg.get("ramp")
    if isinstance(ramp, list):
        ramp = tuple(ramp)
    res = pixelize(im, grid_w, grid_h, n_colors=cfg["colors"],
                   outline=True, outline_mode="outer", align="bottom",
                   pre_quantize=use_pre, auto_block=(mode == "grid"),
                   force_factor=factor if (mode == "grid" and factor) else None,
                   align_grid=(mode == "grid"), ramp=ramp, verbose=False)
    log = res["log"]
    log["strategy"] = "真网格：按块降采样" if mode == "grid" else "假像素：先量化再取众数"
    png = os.path.join(out_dir, f"{tag}_px.png")
    idx_to_rgba(res["index"], res["palette"]).save(png)
    upscale_preview(res["index"], res["palette"], 8).save(os.path.join(out_dir, f"{tag}_px_x8.png"))
    save_palette_gpl(res["palette"], os.path.join(out_dir, f"{tag}_px.gpl"), tag)
    with open(os.path.join(out_dir, f"{tag}_px.json"), "w", encoding="utf-8") as f:
        json.dump({"log": log, "palette": log.get("palette_out")}, f, ensure_ascii=False, indent=2)
    return {"tag": tag, "raw": raw, "png": png, "log": log,
            "block": log.get("block_detect", {}).get("block"),
            "factor": log.get("downsample_factor"),
            "aligned": log.get("block_vs_factor")}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--ckpt", default=DEFAULT["ckpt"])
    ap.add_argument("--lora", default=DEFAULT["lora"])
    ap.add_argument("--lora-weight", type=float, default=DEFAULT["lora_weight"])
    ap.add_argument("--size", type=int, default=DEFAULT["size"])
    ap.add_argument("--colors", type=int, default=DEFAULT["colors"])
    args = ap.parse_args()
    lora = args.lora
    if lora is None or lora.lower() in ("", "none", "no", "-"):
        lora = None
    summary = forge(args.desc, args.out, cfg={"ckpt": args.ckpt, "lora": lora,
                                              "lora_weight": args.lora_weight,
                                              "size": args.size, "colors": args.colors},
                    n=args.n, seed=args.seed, ref_png=args.ref,
                    progress=lambda m: print("  " + m, flush=True))
    print(json.dumps({"best": summary["best"], "best_score": summary["best_score"]}, ensure_ascii=False))
