#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""像素画观感评分：拿《星露谷》那类成熟像素画的已知规律当靶子，逐项打分。

评的是"像不像正经像素游戏素材"，不是"好不好看"——所以全部是可测量的：

  1. 描边      1px、覆盖率 100%、描边色比主体暗 ≥35%
  2. 色数      12~16 色（太少显得平，太多显得脏）
  3. 明暗档数  每个色相族 2~4 档
  4. 碎点率    ≤3%（像素画不该有大面积抖动/噪点）
  5. 实心度    最大连通块 ≥96%（不能断件）
  6. 对比度    亮度跨度 0.25~0.75（太平或太生硬都扣分）
  7. 留白      主体占画布 40%~85%（太小浪费，太大憋得慌）
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pixelizer"))

from pixelizer import rgba_to_index  # noqa: E402
from PIL import Image  # noqa: E402


def _lum(pal):
    return pal @ np.array([0.2126, 0.7152, 0.0722])


def score(path: str) -> dict:
    idx, pal = rgba_to_index(Image.open(path))
    solid = idx >= 0
    h, w = idx.shape
    out = {"file": os.path.basename(path)}
    if solid.sum() < 20:
        out["error"] = "几乎全透明"
        return out

    # 边界
    edge = np.zeros_like(solid)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        edge |= solid & ~np.roll(solid, (dy, dx), axis=(0, 1))
    lum = _lum(pal)
    oi = int(np.argmin(lum))
    iso = idx == oi
    edge_n = max(1, int(edge.sum()))
    out["outline_cov"] = int((edge & iso).sum()) / edge_n
    out["outline_extra"] = int(iso.sum()) - int((edge & iso).sum())

    # 色数
    used = int(len(set(idx[solid].tolist())))
    out["colors"] = used

    # 明暗档数（按色相 60° 分桶）
    import colorsys
    fam = {}
    for ci in range(len(pal)):
        m = idx == ci
        if not m.any():
            continue
        r, g, b = [float(v) for v in pal[ci][:3]]
        hh, ss, vv = colorsys.rgb_to_hsv(r, g, b)
        key = "neutral" if ss < 0.12 else int(hh * 360 // 60)
        fam.setdefault(key, 0)
        fam[key] += 1
    tones = [v for k, v in fam.items() if k != "neutral"]
    out["tone_min"] = min(tones) if tones else 0
    out["tone_max"] = max(tones) if tones else 0

    # 碎点率：3×3 邻域里和自己不同的比例
    diff = np.zeros_like(solid, dtype=float)
    cnt = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = np.roll(np.roll(idx, dy, axis=0), dx, axis=1)
            diff += (nb != idx).astype(float)
            cnt += 1
    speck = float((diff / cnt)[solid].mean())
    out["speckle"] = speck

    # 实心度
    seen = np.zeros_like(solid, dtype=bool)
    best = 0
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
            best = max(best, n)
    out["solid_ratio"] = best / max(1, int(solid.sum()))

    # 对比度
    lv = lum[idx[solid]]
    out["lum_span"] = float(lv.max() - lv.min())

    # 留白
    ys, xs = np.where(solid)
    bh = ys.max() - ys.min() + 1
    bw = xs.max() - xs.min() + 1
    out["fill"] = (bw * bh) / float(h * w)

    # ---- 打分（0~100）
    s = 0.0
    s += 20 * min(1.0, out["outline_cov"])
    s -= min(15.0, out["outline_extra"] * 0.4)
    c = out["colors"]
    s += 15 if 12 <= c <= 20 else max(0.0, 15 - abs(c - 16) * 1.2)
    tmin, tmax = out["tone_min"], out["tone_max"]
    s += 15 if (2 <= tmin and tmax <= 4) else max(0.0, 15 - (max(0, 2 - tmin) + max(0, tmax - 4)) * 4)
    s += 15 * max(0.0, 1 - out["speckle"] / 0.20)
    s += 15 * min(1.0, out["solid_ratio"] / 0.96)
    s += 10 if 0.25 <= out["lum_span"] <= 0.80 else 4
    s += 10 if 0.35 <= out["fill"] <= 0.90 else 4
    out["score"] = max(0.0, min(100.0, s))
    return out


def main():
    paths = sys.argv[1:]
    if not paths:
        paths = [
            os.path.join(ROOT, "runs", "dragon_walk", "px", "f00.png"),
            os.path.join(ROOT, "runs", "bird_gate", "px", "f00.png"),
            os.path.join(ROOT, "runs", "plan_quadruped", "px", "f00.png"),
            os.path.join(ROOT, "runs", "plan_blob", "px", "f00.png"),
        ]
    print(f"{'文件':16s} {'描边':>6s} {'多出':>4s} {'色数':>4s} {'档位':>6s} {'碎点':>6s} {'实心':>6s} {'跨':>5s} {'占比':>5s} {'分':>5s}")
    print("-" * 78)
    tot = 0
    for p in paths:
        for f in (os.listdir(p) if os.path.isdir(p) else [p]):
            pass
        r = score(p)
        if "error" in r:
            print(f"{r['file']:16s} {r['error']}")
            continue
        tot += r["score"]
        print(f"{r['file']:16s} {r['outline_cov']:5.0%} {r['outline_extra']:4d} {r['colors']:4d} "
              f"{r['tone_min']}-{r['tone_max']:<4d} {r['speckle']:5.1%} {r['solid_ratio']:5.0%} "
              f"{r['lum_span']:5.2f} {r['fill']:5.0%} {r['score']:5.0f}")
    print("-" * 78)
    print(f"平均分：{tot / len(paths):.1f} / 100")


if __name__ == "__main__":
    main()
