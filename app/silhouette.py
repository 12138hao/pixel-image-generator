#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""程序化画剪影（结构锚）：控制姿态和轮廓，让扩散模型只在里面填上色和明暗。

这样"形体设计"从模型猜变成我定——走路循环才做得出来。
输出的剪影按原生像素网格画（默认 64×128），后续放大 N 倍送 inpaint，
模型填完再降回原生，天然像素对齐。
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw


def bird_frame(w, h, phase, bob=0.0, fwd_l=0.0, fwd_r=0.0, lift_l=0.0, lift_r=0.0,
               sway=0.0, scale=1.0):
    """画一帧胖鸟剪影。坐标按 w×h 归一化，phase 只影响细节。

    bob: 身体整体上下偏移（>0 向上）
    leg_spread: 两脚前后张开（-1..1）
    lift_l / lift_r: 左右脚抬起高度（0..1）
    sway: 左右摆动
    """
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)

    cx = w / 2 + sway * w * 0.02
    cy = h * 0.52 - bob * h * 0.02
    bw = w * 0.30 * scale      # 身体半宽
    bh = h * 0.24 * scale      # 身体半高
    hw = w * 0.20 * scale      # 头半径
    hy = cy - bh * 1.05        # 头心

    # 梨形身体：下宽上窄（三个椭圆叠加）
    d.ellipse([cx - bw, cy - bh * 0.55, cx + bw, cy + bh], fill=255)          # 下部（肚子）
    d.ellipse([cx - bw * 0.82, cy - bh * 1.05, cx + bw * 0.82, cy + bh * 0.55], fill=255)  # 中部
    d.ellipse([cx - bw * 0.60, cy - bh * 1.30, cx + bw * 0.60, cy + bh * 0.20], fill=255)  # 肩
    # 头（比肩略宽，形成轮廓拐点）
    d.ellipse([cx - hw, hy - hw * 0.92, cx + hw, hy + hw * 0.92], fill=255)
    # 喙（朝左，粗三角）
    bx = cx - hw * 0.88
    d.polygon([(bx, hy - h * 0.020), (bx - w * 0.115, hy + h * 0.006), (bx, hy + h * 0.030)], fill=255)
    # 尾巴（朝右上）
    tx = cx + bw * 0.80
    d.polygon([(tx, cy - bh * 0.55), (tx + w * 0.11, cy - bh * 0.80), (tx, cy - bh * 0.05)], fill=255)
    # 小翅膀（身体两侧的浅凸起，让轮廓有层次）
    d.ellipse([cx - bw * 0.95, cy - bh * 0.10, cx - bw * 0.15, cy + bh * 0.45], fill=255)
    d.ellipse([cx + bw * 0.15, cy - bh * 0.10, cx + bw * 0.95, cy + bh * 0.45], fill=255)

    # 腿：从身体底部往下；fwd 控制前后，lift 控制抬起
    hip_y = cy + bh * 0.92
    leg_len = h * 0.115
    foot_w = w * 0.13
    for side in (-1, 1):
        fwd = fwd_l if side < 0 else fwd_r
        lift = lift_l if side < 0 else lift_r
        hip_x = cx + side * w * 0.070
        foot_x = hip_x + fwd * w * 0.075
        foot_y = hip_y + leg_len - lift * h * 0.040
        d.line([(hip_x, hip_y), (foot_x, foot_y)], fill=255, width=max(2, int(w * 0.045)))
        d.rectangle([foot_x - foot_w * 0.70, foot_y - h * 0.006,
                     foot_x + foot_w * 0.55, foot_y + h * 0.010], fill=255)
    return m


def shaded_sprite(w, h, phase, bob=0.0, fwd_l=0.0, fwd_r=0.0, lift_l=0.0, lift_r=0.0,
                  sway=0.0, scale=1.0, colors=None):
    """带明暗的底稿：平涂 + 两档阴影 + 高光 + 1px 描边。

    这是"AI 草稿 + 人工精修"的反向用法：代码先把形体/姿态/明暗结构定死，
    扩散只做统一化（干净的 1px 边、色阶收敛）。这样姿态可控且明暗是我定的。
    """
    c = colors or {}
    body = c.get("body", (250, 205, 62))
    body_d = c.get("body_d", (232, 168, 40))     # 暗部
    body_l = c.get("body_l", (255, 232, 120))    # 高光
    belly = c.get("belly", (247, 231, 188))
    belly_d = c.get("belly_d", (226, 206, 160))
    beak = c.get("beak", (232, 132, 32))
    beak_d = c.get("beak_d", (196, 100, 20))
    leg = c.get("leg", (128, 78, 28))
    eye = c.get("eye", (34, 26, 22))
    outline = c.get("outline", (86, 52, 16))

    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)

    cx = w / 2 + sway * w * 0.02
    cy = h * 0.52 - bob * h * 0.02
    bw = w * 0.30 * scale
    bh = h * 0.24 * scale
    hw = w * 0.20 * scale
    hy = cy - bh * 1.05

    # 腿
    hip_y = cy + bh * 0.92
    leg_len = h * 0.115
    foot_w = w * 0.13
    for side in (-1, 1):
        fwd = fwd_l if side < 0 else fwd_r
        lift = lift_l if side < 0 else lift_r
        hip_x = cx + side * w * 0.070
        foot_x = hip_x + fwd * w * 0.075
        foot_y = hip_y + leg_len - lift * h * 0.040
        d.line([(hip_x, hip_y), (foot_x, foot_y)], fill=leg, width=max(2, int(w * 0.045)))
        d.rectangle([foot_x - foot_w * 0.70, foot_y - h * 0.006,
                     foot_x + foot_w * 0.55, foot_y + h * 0.010], fill=leg)
        # 三根脚趾
        for k, dz in ((-1, 0.016), (0, 0.018), (1, 0.016)):
            d.line([(foot_x - foot_w * 0.55, foot_y + h * 0.006),
                    (foot_x - foot_w * (0.95 + k * 0.10), foot_y + h * dz)],
                   fill=leg, width=max(1, int(w * 0.020)))

    # 身体（先整体暗部，再用亮部盖出受光面）
    body_rects = [
        (cx - bw, cy - bh * 0.55, cx + bw, cy + bh),
        (cx - bw * 0.82, cy - bh * 1.05, cx + bw * 0.82, cy + bh * 0.55),
        (cx - bw * 0.60, cy - bh * 1.30, cx + bw * 0.60, cy + bh * 0.20),
    ]
    for r in body_rects:
        d.ellipse(r, fill=body)
    d.ellipse([cx - hw, hy - hw * 0.92, cx + hw, hy + hw * 0.92], fill=body)
    # 暗部：右下压一层
    for r in body_rects:
        d.ellipse([r[0] + bw * 0.18, r[1] + bh * 0.30, r[2] + bw * 0.06, r[3] + bh * 0.06], fill=body_d)
    d.ellipse([cx - hw + hw * 0.20, hy - hw * 0.55 + hw * 0.30,
               cx + hw + hw * 0.06, hy + hw * 0.92], fill=body_d)
    # 亮部：左上补一层
    for r in body_rects:
        d.ellipse([r[0] + bw * 0.05, r[1] + bh * 0.05, r[2] - bw * 0.35, r[3] - bh * 0.45], fill=body_l)
    d.ellipse([cx - hw * 0.75, hy - hw * 0.85, cx + hw * 0.10, hy + hw * 0.10], fill=body_l)
    # 重新盖回主色（避免亮暗盖住整体轮廓）
    for r in body_rects:
        d.ellipse([r[0] + bw * 0.03, r[1] + bh * 0.08, r[2] - bw * 0.10, r[3] - bh * 0.20], fill=body)
    d.ellipse([cx - hw * 0.92, hy - hw * 0.85, cx + hw * 0.92, hy + hw * 0.80], fill=body)

    # 肚皮 + 肚皮暗部
    d.ellipse([cx - bw * 0.55, cy - bh * 0.15, cx + bw * 0.55, cy + bh * 0.85], fill=belly)
    d.ellipse([cx - bw * 0.55 + bw * 0.12, cy - bh * 0.15 + bh * 0.30,
               cx + bw * 0.55 + bw * 0.02, cy + bh * 0.85], fill=belly_d)
    d.ellipse([cx - bw * 0.50, cy - bh * 0.10, cx + bw * 0.40, cy + bh * 0.70], fill=belly)

    # 尾巴：贴身的圆弧小凸起（不要尖三角——模型会把它当成第二个喙）
    tx = cx + bw * 0.92
    d.ellipse([tx - bw * 0.22, cy + bh * 0.10, tx + bw * 0.20, cy + bh * 0.55], fill=body)

    # 头顶高光
    d.ellipse([cx - hw * 0.55, hy - hw * 0.80, cx - hw * 0.02, hy - hw * 0.28], fill=body_l)

    # 肚皮底部再加一圈阴影，把肚子托起来
    d.arc([cx - bw * 0.55, cy - bh * 0.10, cx + bw * 0.55, cy + bh * 0.92],
          start=20, end=160, fill=belly_d, width=max(1, int(w * 0.025)))

    # 喙（上亮下暗）
    bx = cx - hw * 0.88
    d.polygon([(bx, hy - h * 0.020), (bx - w * 0.115, hy + h * 0.006), (bx, hy + h * 0.030)], fill=beak)
    d.polygon([(bx, hy + h * 0.008), (bx - w * 0.10, hy + h * 0.008), (bx, hy + h * 0.030)], fill=beak_d)

    # 眼睛
    er = w * 0.058
    ex, ey = cx - hw * 0.28, hy - h * 0.015
    d.ellipse([ex - er * 1.15, ey - er * 1.15, ex + er * 1.15, ey + er * 1.15], fill=(252, 248, 240))
    d.ellipse([ex - er * 0.78, ey - er * 0.78, ex + er * 0.78, ey + er * 0.78], fill=eye)
    d.ellipse([ex - er * 0.72, ey - er * 0.85, ex - er * 0.05, ey - er * 0.10], fill=(255, 255, 255))
    # 腮红
    d.ellipse([ex + hw * 0.50 - w * 0.045, ey + h * 0.020,
               ex + hw * 0.50 + w * 0.045, ey + h * 0.052], fill=(244, 170, 120))

    # 描边：把"非白"区域外扩 1px 画深色
    a = np.asarray(im.convert("L")) < 250
    edge = np.zeros_like(a)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        edge |= np.roll(a, (dy, dx), axis=(0, 1))
    edge &= ~a
    px = np.asarray(im).copy()
    px[edge] = np.array(outline, dtype=np.uint8)
    return Image.fromarray(px, "RGB")


def make_shaded_frames(native_w=64, native_h=128, poses=None):
    poses = poses or [
        ("walk0", dict(bob=0.0, fwd_l=1.0, fwd_r=-1.0)),
        ("walk1", dict(bob=0.6, fwd_l=0.0, fwd_r=0.0, lift_r=1.0, sway=0.3)),
        ("walk2", dict(bob=0.0, fwd_l=-1.0, fwd_r=1.0)),
        ("walk3", dict(bob=0.6, fwd_l=0.0, fwd_r=0.0, lift_l=1.0, sway=-0.3)),
    ]
    return [(n, shaded_sprite(native_w, native_h, 0, **kw)) for n, kw in poses]


def make_frames(native_w=64, native_h=128, poses=None):
    """返回 [(name, mask L image)]。"""
    poses = poses or [
        ("walk0", dict(bob=0.0, fwd_l=1.0, fwd_r=-1.0)),
        ("walk1", dict(bob=0.6, fwd_l=0.0, fwd_r=0.0, lift_r=1.0, sway=0.3)),
        ("walk2", dict(bob=0.0, fwd_l=-1.0, fwd_r=1.0)),
        ("walk3", dict(bob=0.6, fwd_l=0.0, fwd_r=0.0, lift_l=1.0, sway=-0.3)),
    ]
    out = []
    for name, kw in poses:
        out.append((name, bird_frame(native_w, native_h, 0, **kw)))
    return out


def flat_sprite(w, h, phase, bob=0.0, fwd_l=0.0, fwd_r=0.0, lift_l=0.0, lift_r=0.0,
                sway=0.0, scale=1.0, colors=None):
    """画一版平涂的粗 sprite（代码打底稿），交给扩散去加明暗和描边。

    可控性的关键：轮廓、姿态、五官位置由代码定；模型只负责"上色、加明暗"。
    """
    c = colors or {}
    body = c.get("body", (250, 205, 60))
    belly = c.get("belly", (248, 232, 190))
    beak = c.get("beak", (232, 132, 32))
    leg = c.get("leg", (128, 78, 28))
    eye = c.get("eye", (30, 24, 20))
    white = (255, 255, 255)

    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)

    cx = w / 2 + sway * w * 0.02
    cy = h * 0.52 - bob * h * 0.02
    bw = w * 0.30 * scale
    bh = h * 0.24 * scale
    hw = w * 0.20 * scale
    hy = cy - bh * 1.05

    hip_y = cy + bh * 0.92
    leg_len = h * 0.115
    foot_w = w * 0.13
    for side in (-1, 1):
        fwd = fwd_l if side < 0 else fwd_r
        lift = lift_l if side < 0 else lift_r
        hip_x = cx + side * w * 0.070
        foot_x = hip_x + fwd * w * 0.075
        foot_y = hip_y + leg_len - lift * h * 0.040
        d.line([(hip_x, hip_y), (foot_x, foot_y)], fill=leg, width=max(2, int(w * 0.045)))
        d.rectangle([foot_x - foot_w * 0.70, foot_y - h * 0.006,
                     foot_x + foot_w * 0.55, foot_y + h * 0.010], fill=leg)

    d.ellipse([cx - bw, cy - bh * 0.55, cx + bw, cy + bh], fill=body)
    d.ellipse([cx - bw * 0.82, cy - bh * 1.05, cx + bw * 0.82, cy + bh * 0.55], fill=body)
    d.ellipse([cx - bw * 0.60, cy - bh * 1.30, cx + bw * 0.60, cy + bh * 0.20], fill=body)
    d.ellipse([cx - hw, hy - hw * 0.92, cx + hw, hy + hw * 0.92], fill=body)
    d.ellipse([cx - bw * 0.55, cy - bh * 0.15, cx + bw * 0.55, cy + bh * 0.85], fill=belly)
    bx = cx - hw * 0.88
    d.polygon([(bx, hy - h * 0.020), (bx - w * 0.115, hy + h * 0.006), (bx, hy + h * 0.030)], fill=beak)
    er = w * 0.055
    ex, ey = cx - hw * 0.30, hy - h * 0.012
    d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=white)
    d.ellipse([ex - er * 0.55, ey - er * 0.55, ex + er * 0.55, ey + er * 0.55], fill=eye)
    wing = tuple(int(v * 0.93) for v in body)
    d.ellipse([cx - bw * 0.95, cy - bh * 0.15, cx - bw * 0.20, cy + bh * 0.45], fill=wing)
    d.ellipse([cx + bw * 0.20, cy - bh * 0.15, cx + bw * 0.95, cy + bh * 0.45], fill=wing)
    return im


def make_flat_frames(native_w=64, native_h=128, poses=None):
    """返回 [(name, flat RGB image)]，姿态与剪影一致。"""
    poses = poses or [
        ("walk0", dict(bob=0.0, fwd_l=1.0, fwd_r=-1.0)),
        ("walk1", dict(bob=0.6, fwd_l=0.0, fwd_r=0.0, lift_r=1.0, sway=0.3)),
        ("walk2", dict(bob=0.0, fwd_l=-1.0, fwd_r=1.0)),
        ("walk3", dict(bob=0.6, fwd_l=0.0, fwd_r=0.0, lift_l=1.0, sway=-0.3)),
    ]
    return [(n, flat_sprite(native_w, native_h, 0, **kw)) for n, kw in poses]


def to_comfy_input(mask_l: Image.Image, path: str, upscale: int = 8,
                   bg=(255, 255, 255), inside_rgb=(252, 214, 96)):
    """剪影 → ComfyUI 用的 RGBA：剪影内部 alpha=0（mask=1 → 重绘），外部 alpha=255。"""
    w, h = mask_l.size
    a = np.asarray(mask_l) > 127
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.array(bg, dtype=np.uint8)
    rgba[:, :, 3] = 255
    rgba[a, :3] = np.array(inside_rgb, dtype=np.uint8)   # 剪影内部染成主体色
    rgba[a, 3] = 0                                       # 内部：要重绘
    im = Image.fromarray(rgba, "RGBA")
    if upscale > 1:
        im = im.resize((w * upscale, h * upscale), Image.NEAREST)
    im.save(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=int, default=64)
    ap.add_argument("--h", type=int, default=128)
    ap.add_argument("--upscale", type=int, default=8)
    ap.add_argument("--comfy-input", default=r"D:\ai\ComfyUI\input")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    frames = make_frames(args.w, args.h)
    for i, (name, mask) in enumerate(frames):
        mask.save(os.path.join(args.out, f"sil_{i:02d}_{name}.png"))
        to_comfy_input(mask, os.path.join(args.comfy_input, f"sil_{i:02d}.png"), args.upscale)
        # 预览：剪影 x4
        prev = mask.resize((mask.width * 4, mask.height * 4), Image.NEAREST).convert("RGB")
        prev.save(os.path.join(args.out, f"sil_{i:02d}_{name}_x4.png"))
    # 拼一张总览
    w, h = frames[0][1].size
    sheet = Image.new("RGB", (w * 4 * len(frames), h * 4), (255, 255, 255))
    for i, (name, mask) in enumerate(frames):
        sheet.paste(mask.resize((w * 4, h * 4), Image.NEAREST).convert("RGB"), (i * w * 4, 0))
    sheet.save(os.path.join(args.out, "silhouettes_x4.png"))
    print(f"[OK] {len(frames)} 帧剪影 -> {args.out}")
    print(f"     ComfyUI input: sil_00.png … sil_{len(frames)-1:02d}.png ({w*args.upscale}x{h*args.upscale})")


if __name__ == "__main__":
    main()
