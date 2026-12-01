#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""像素变形动画：不重新生成，直接对已定稿的 sprite 做结构化形变。

为什么换这条路
--------------
之前每一帧都跑一次 SDXL+ControlNet+IP-Adapter：每帧都是一次重新掷骰子 →
靠概率、命中率低、640 一帧 100–180 秒。像素游戏的常规做法其实是**形变已有的 sprite**：
同一批像素被压扁/拉长/上下弹/左右摆，所以角色绝对一致、完全确定、几乎零耗时。

实现要点
--------
用**连续的纵向映射**代替"分条带各自缩放"：
  1. 在身高方向取几个控制点（头顶 / 脖子 / 腰 / 脚底）；
  2. 每个区段给一个纵向缩放系数，累加得到目标位置 knots；
  3. 用单调插值把"目标行 → 源行"变成一条连续曲线 → **没有条带接缝**；
  4. 横向同理：每个控制点给 (横向缩放, 横向位移)，按高度插值；
  5. 最近邻采样，保持像素感。
"""
from __future__ import annotations

import math

import numpy as np

# 控制点（按身高比例）：头顶 / 脖子 / 腰 / 脚底
KNOTS = (0.0, 0.45, 0.80, 1.0)


def content_bbox(idx: np.ndarray):
    ys, xs = np.where(idx >= 0)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def warp_smooth(idx: np.ndarray, seg_scale, disp_y: float = 0.0,
                seg_sx=None, seg_dx=None, cx: float | None = None) -> np.ndarray:
    """连续形变（只动内容，贴回原位，不会把轮廓拉成黑条）。

    seg_scale : 三段（头/身/腿）的纵向缩放，长度 3
    disp_y    : 整体上下位移（正数=下移）
    seg_sx    : 四个控制点处的横向缩放（按 KNOTS）
    seg_dx    : 四个控制点处的横向位移（按 KNOTS）
    """
    h, w = idx.shape
    bb = content_bbox(idx)
    if bb is None:
        return idx.copy()
    y_top, y_bot, x0, x1 = bb
    if cx is None:
        cx = (x0 + x1) / 2.0

    # 只对内容裁剪区做变形，避免"画布留白"参与映射
    crop = idx[y_top:y_bot + 1, :]           # 保留整行宽度，横向位移才不会被切掉
    ch = crop.shape[0]

    seg_scale = list(seg_scale) + [1.0] * (3 - len(seg_scale))
    src_knots = list(KNOTS)
    seg_len = [src_knots[i + 1] - src_knots[i] for i in range(3)]
    dst_seg = [seg_len[i] * seg_scale[i] for i in range(3)]
    total = sum(dst_seg)                      # 整体纵向缩放（<1 压扁，>1 拉长）

    # 关键：把"目标块"建成 total 倍高、下沿贴在内容底部，块内用归一化曲线重分布。
    # 这样块外一定出界（透明），块内曲线首尾都是 0/1，不会出现"轮廓行被复制"的横条。
    dst_knots_norm = [0.0]
    acc = 0.0
    for d in dst_seg:
        acc += d
        dst_knots_norm.append(acc / max(1e-9, total))

    th = max(2.0, ch * total)                 # 目标块高度（像素）
    bottom = y_bot + disp_y                   # 目标块下沿（画布坐标，disp_y 正=下移）
    top = bottom - (th - 1)

    # 直接在**整张画布**坐标里映射：这样拉长时头部可以顶进画布留白，不会被裁掉
    rows = np.arange(h, dtype=float)
    dv = (rows - top) / max(1e-9, (th - 1))
    inside = (dv >= 0.0) & (dv <= 1.0)
    src_v = np.interp(dv, dst_knots_norm, src_knots)
    src_rows = np.round(y_top + src_v * (ch - 1)).astype(int).clip(0, h - 1)

    if seg_sx is None:
        seg_sx = [1.0, 1.0, 1.0, 1.0]
    if seg_dx is None:
        seg_dx = [0.0, 0.0, 0.0, 0.0]
    sx_col = np.interp(src_v, src_knots, seg_sx)
    dx_col = np.interp(src_v, src_knots, seg_dx)

    cols = np.arange(w)
    out = np.full((h, w), -1, dtype=np.int32)
    for r in range(h):
        if not inside[r]:
            continue
        sxr = float(sx_col[r])
        dxr = float(dx_col[r])
        src_cols = np.round(cx + (cols - cx - dxr) / max(1e-3, sxr)).astype(int)
        ok = (src_cols >= 0) & (src_cols < w)
        out[r, ok] = idx[src_rows[r], src_cols[ok]]
    return out


# ---------------------------------------------------------------- 动作定义


def _params(kind: str, t: float):
    """返回 (seg_scale, disp_y, seg_sx, seg_dx)。"""
    w = 2 * math.pi * t
    s = math.sin(w)
    c = math.cos(w)
    up = -math.cos(2 * w)          # +1 最高 / -1 最低（每循环两次）

    if kind == "walk":
        # 弹跳走："正常"和"压扁"交替。
        # 拉伸要头上有留白，而 sprite 画布顶部通常只有 1–2 px，所以拉伸幅度很小、
        # 主要靠"压扁"做节奏（这也是 2D 像素游戏最常见的做法）。
        k = (up + 1) / 2.0                # 0=压扁  1=正常
        seg = [0.86 + 0.16 * k, 0.84 + 0.18 * k, 0.92 + 0.08 * k]
        wide = 1.10 - 0.10 * k            # 压扁时变宽（体积守恒）
        # 头略微反方向摆，四帧才不是两两重复
        return seg, 1.0 - 1.0 * k, [wide, wide, 1.0, 1.0], [-1.8 * c, 1.8 * c, 0.0, 0.0]

    if kind == "walk_step":
        seg = [0.98, 1.0 + 0.02 * s, 1.0 - 0.05 * abs(s)]
        return seg, -0.8 * abs(s), [1.0] * 4, [1.2 * c] * 4

    if kind == "idle":
        seg = [1.0, 1.0 + 0.035 * s, 1.0]
        return seg, -1.2 - 1.2 * s, [1.0 + 0.025 * s] * 4, [0.0] * 4

    if kind == "hurt":
        k = max(0.0, 1.0 - t * 1.6)
        return [1.0, 1.06 - 0.06 * k, 1.0], -0.5 * k, [1.02] * 4, [-2.5 * k] * 4

    if kind == "attack":
        k = math.sin(math.pi * min(1.0, t * 1.4))
        return ([1.0 - 0.10 * k, 1.0 + 0.12 * k, 1.0], 1.5 * k,
                [1.0 + 0.06 * k, 1.0 + 0.04 * k, 1.0, 1.0], [5.0 * k] * 4)

    if kind == "jump":
        if t < 0.34:      # 蹲
            k = t / 0.34
            return [0.94 - 0.02 * k, 0.90 - 0.02 * k, 0.92], 2.0 * k, [1.04] * 4, [0.0] * 4
        if t < 0.67:      # 起跳拉长
            k = (t - 0.34) / 0.33
            return [1.06 + 0.04 * k, 1.06 + 0.06 * k, 1.10], -1.0 * k, [0.97] * 4, [0.0] * 4
        k = (t - 0.67) / 0.33   # 落
        return [1.04 - 0.04 * k, 1.08 - 0.12 * k, 1.04 - 0.10 * k], 0.0, [1.02] * 4, [0.0] * 4

    return [1.0, 1.0, 1.0], 0.0, [1.0] * 4, [0.0] * 4


CYCLE_NAMES = {"walk": "walk", "walk_step": "walk_step", "idle": "idle",
               "hurt": "hurt", "attack": "attack", "jump": "jump"}
FRAME_COUNT = {"walk": 4, "walk_step": 4, "idle": 4, "hurt": 3, "attack": 4, "jump": 6}


def make_frames(idx: np.ndarray, kind: str = "walk", n: int | None = None):
    """生成一个动作循环的索引图列表（同一个 sprite 变形而来，绝对一致）。"""
    n = n or FRAME_COUNT.get(kind, 4)
    bb = content_bbox(idx)
    h, w = idx.shape
    cx = ((bb[2] + bb[3]) / 2.0) if bb else (w - 1) / 2.0
    out = []
    for i in range(n):
        t = i / n
        seg, disp, sx, dx = _params(CYCLE_NAMES.get(kind, kind), t)
        out.append(warp_smooth(idx, seg, disp_y=disp, seg_sx=sx, seg_dx=dx, cx=cx))
    return out


# ---------------------------------------------------------------- CLI 自测

if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/pixelizer")
    from PIL import Image

    from pixelizer import idx_to_rgba, upscale_preview

    if len(sys.argv) < 2:
        print("用法: python deform.py <sprite_png> [kind] [frames]")
        raise SystemExit(1)
    src = sys.argv[1]
    kind = sys.argv[2] if len(sys.argv) > 2 else "walk"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else None

    im = Image.open(src).convert("RGBA")
    a = np.asarray(im)
    colors, idx = {}, np.full((a.shape[0], a.shape[1]), -1, dtype=np.int32)
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            if a[y, x, 3] < 128:
                continue
            key = tuple(int(v) for v in a[y, x, :3])
            if key not in colors:
                colors[key] = len(colors)
            idx[y, x] = colors[key]
    pal = np.array([[c / 255.0 for c in k] for k in colors], dtype=np.float64)

    frames = make_frames(idx, kind, n)
    od = os.path.dirname(src)
    for i, f in enumerate(frames):
        idx_to_rgba(f, pal).save(os.path.join(od, f"df_{kind}_{i:02d}.png"))
    print(f"OK {len(frames)} 帧 → {od}")
