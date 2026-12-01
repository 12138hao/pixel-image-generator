#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""角色可用率自动检测：批量生成 + 逐项体检，给出"可用率"这个数字。

为什么必须有这个
----------------
"好不好"不能凭感觉。这个脚本对每一套生成的角色跑一组机器可判定的检查，
全过的算"可用"，最后打印百分比。目标：>95%。

检查项（都是像素游戏角色必须满足的硬条件）
  1. 非空 & 占画布比例合理（8%~45%）
  2. 四个方向都有内容
  3. 四个方向至少有两两不同（不是复制的同一张）
  4. 走路帧之间有差异（动画真的动了）
  5. 调色板 ≤ 16 色
  6. 外轮廓描边覆盖率 ≥ 60%
  7. 没有孤立像素（3×3 邻域里只有它自己）
  8. 水平居中（包围盒中心偏离 ≤ 2px）
"""
from __future__ import annotations

import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import char32 as C  # noqa: E402

CW, CH = C.CW, C.CH


def make_palette(rng: random.Random) -> dict:
    def col(hue, sat, val):
        import colorsys
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        return (r, g, b)

    h_skin = rng.uniform(0.05, 0.11)
    h_hair = rng.random()
    h_shirt = (h_hair + rng.uniform(0.3, 0.7)) % 1.0
    h_pants = (h_hair + rng.uniform(0.1, 0.4)) % 1.0
    return {
        C.OUTLINE: (0.13, 0.10, 0.12),
        C.SKIN: col(h_skin, rng.uniform(0.25, 0.45), rng.uniform(0.90, 0.98)),
        C.SKIN_S: col(h_skin, rng.uniform(0.35, 0.55), rng.uniform(0.72, 0.84)),
        C.HAIR: col(h_hair, rng.uniform(0.35, 0.75), rng.uniform(0.35, 0.65)),
        C.HAIR_L: col(h_hair, rng.uniform(0.30, 0.65), rng.uniform(0.60, 0.85)),
        C.HAIR_S: col(h_hair, rng.uniform(0.40, 0.80), rng.uniform(0.20, 0.35)),
        C.EYE: (0.15, 0.13, 0.18),
        C.SHIRT: col(h_shirt, rng.uniform(0.35, 0.75), rng.uniform(0.55, 0.85)),
        C.SHIRT_S: col(h_shirt, rng.uniform(0.45, 0.85), rng.uniform(0.35, 0.60)),
        C.PANTS: col(h_pants, rng.uniform(0.15, 0.45), rng.uniform(0.25, 0.45)),
        C.PANTS_S: col(h_pants, rng.uniform(0.20, 0.50), rng.uniform(0.14, 0.28)),
        C.SHOE: (0.20, 0.14, 0.12),
        C.WHITE: (0.98, 0.98, 0.98),
    }


def outline_ratio(idx: np.ndarray) -> float:
    solid = idx >= 0
    if not solid.any():
        return 0.0
    boundary = 0
    outlined = 0
    h, w = idx.shape
    for y in range(h):
        for x in range(w):
            if not solid[y, x]:
                continue
            near_empty = False
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if not (0 <= ny < h and 0 <= nx < w) or not solid[ny, nx]:
                    near_empty = True
                    break
            if near_empty:
                boundary += 1
                if int(idx[y, x]) == C.OUTLINE:
                    outlined += 1
    return outlined / max(1, boundary)


def orphans(idx: np.ndarray) -> int:
    solid = idx >= 0
    h, w = solid.shape
    n = 0
    for y in range(h):
        for x in range(w):
            if not solid[y, x]:
                continue
            cnt = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and solid[ny, nx]:
                        cnt += 1
            if cnt == 0:
                n += 1
    return n


def check_one(pal, cw=CW, ch=CH) -> tuple[bool, list]:
    fails = []
    frames = {}
    for d in C.DIRECTIONS:
        for f in range(C.WALK_FRAMES):
            frames[(d, f)] = C.build_character(d, f, pal, cw, ch)

    shadows = []
    for k, idx in frames.items():
        solid = idx >= 0
        ratio = solid.mean()
        if ratio < 0.08:
            fails.append(f"{k} 太空 ({ratio:.0%})")
        if ratio > 0.45:
            fails.append(f"{k} 太满 ({ratio:.0%})")
        # 居中度
        ys, xs = np.where(solid)
        if len(xs):
            cx_off = abs((xs.min() + xs.max()) / 2 - (cw - 1) / 2)
            if cx_off > 2:
                fails.append(f"{k} 不居中 (偏 {cx_off:.1f}px)")
        # 调色板
        if len(np.unique(idx[solid])) > 16:
            fails.append(f"{k} 颜色超 16")
        # 描边覆盖
        r = outline_ratio(idx)
        if r < 0.60:
            fails.append(f"{k} 描边覆盖不足 {r:.0%}")
        # 孤立像素
        o = orphans(idx)
        if o > 0:
            fails.append(f"{k} 有 {o} 个孤立像素")

    # 方向之间要不同
    base = frames[("down", 0)]
    same = sum(1 for d in ("left", "right", "up")
               if np.array_equal(frames[(d, 0)], base))
    if same >= 3:
        fails.append("四个方向画的是同一张")

    # 走路帧要有差异
    for d in C.DIRECTIONS:
        a = frames[(d, 0)]
        diffs = [np.mean(a != frames[(d, f)]) for f in range(1, C.WALK_FRAMES)]
        if max(diffs) < 0.01:
            fails.append(f"{d} 走路帧没有变化")
    return (len(fails) == 0), fails


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    rng = random.Random(2026)
    ok = 0
    all_fails = []
    for i in range(n):
        pal = make_palette(rng)
        good, fails = check_one(pal)
        if good:
            ok += 1
        else:
            all_fails.append((i, fails))
    rate = ok / n
    print(f"批量 {n} 套：可用 {ok} 套，可用率 {rate:.1%}")
    for i, fails in all_fails[:8]:
        print(f"  #{i}: " + "; ".join(fails[:4]))
    return 0 if rate >= 0.95 else 1


if __name__ == "__main__":
    sys.exit(main())
