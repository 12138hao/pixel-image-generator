#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""程序化像素物件生成 v2（20 种）。

v1 太"幼儿园"：一个形状涂一种颜色，出来就是简笔画。
v2 的三条规则：

1. **分层（layer）**：一个物件由很多形状叠加而成，每个形状是独立图层，
   图层交界被当作"边"来打光，于是自动出现"一片片"的层次。
2. **按图层打光**：每个图层自己的上/左边缘 → 亮档，下/右边缘 → 暗档。
3. **明度递进代替黑线**：内部分层靠色档差（树叶 4 档），只在最外轮廓描一圈深色。

另外每个物件还会加：轮廓凸起（打破光滑边）、高光块、纹理线（树皮/木纹/血槽）。
"""
from __future__ import annotations

import numpy as np

MATERIALS = {
    "body": ((0.99, 0.68, 0.62), (0.86, 0.36, 0.34), (0.58, 0.18, 0.20)),
    "glass": ((0.90, 0.97, 1.00), (0.66, 0.82, 0.94), (0.40, 0.56, 0.72)),
    "liquid": ((0.66, 0.97, 0.80), (0.28, 0.80, 0.54), (0.12, 0.50, 0.34)),
    "metal": ((0.98, 0.99, 1.00), (0.72, 0.76, 0.86), (0.40, 0.43, 0.54)),
    "gold": ((1.00, 0.93, 0.60), (0.93, 0.73, 0.22), (0.62, 0.43, 0.09)),
    "wood": ((0.80, 0.58, 0.36), (0.60, 0.38, 0.20), (0.34, 0.19, 0.10)),
    "leaf": ((0.62, 0.90, 0.42), (0.34, 0.70, 0.28), (0.16, 0.42, 0.16)),
    "leaf0": ((0.84, 0.99, 0.64), (0.66, 0.91, 0.46), (0.46, 0.74, 0.30)),
    "leaf1": ((0.72, 0.94, 0.52), (0.52, 0.83, 0.36), (0.34, 0.62, 0.24)),
    "leaf2": ((0.60, 0.86, 0.44), (0.40, 0.73, 0.30), (0.24, 0.52, 0.19)),
    "leaf3": ((0.48, 0.76, 0.36), (0.32, 0.62, 0.25), (0.18, 0.43, 0.15)),
    "stone": ((0.84, 0.84, 0.88), (0.60, 0.60, 0.66), (0.34, 0.34, 0.40)),
    "gem": ((0.90, 0.80, 1.00), (0.60, 0.36, 0.94), (0.32, 0.14, 0.60)),
    "dark": ((0.32, 0.28, 0.28), (0.16, 0.14, 0.16), (0.09, 0.08, 0.09)),
    "cream": ((1.00, 0.98, 0.92), (0.93, 0.87, 0.77), (0.66, 0.58, 0.48)),
}
MAT_IDS = {k: i for i, k in enumerate(MATERIALS)}
OUTLINE_ID = len(MAT_IDS)
OUTLINE_COLOR = np.array([0.13, 0.11, 0.13])


def _ell(h, w, cx, cy, rx, ry):
    yy, xx = np.mgrid[0:h, 0:w]
    return ((xx - cx) / max(1e-6, rx)) ** 2 + ((yy - cy) / max(1e-6, ry)) ** 2 <= 1.0


def _rect(h, w, x0, y0, x1, y1):
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)


def _poly(h, w, pts):
    """多边形填充（标准奇偶规则）。

    之前那版用 xx < xint 逐边异或，遇到**近水平边**时 xint 会算出天文数字，
    整行被填满 → 画面里甩出孤立杂块（实测花的叶子就是这样跑到了 (58,58)）。
    现在按行收集交点再排序成对填充，不会有这个问题。
    """
    yy = np.arange(h)
    mask = np.zeros((h, w), dtype=bool)
    n = len(pts)
    for y in range(h):
        xs = []
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            if y0 == y1:
                continue
            if (y0 <= y < y1) or (y1 <= y < y0):
                xs.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
        if len(xs) < 2:
            continue
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            xa = int(np.ceil(xs[k]))
            xb = int(np.floor(xs[k + 1]))
            if xb >= xa:
                mask[y, max(0, xa):min(w, xb + 1)] = True
    return mask


def _ell_mask(w, h, cx, cy, rx, ry):
    return _ell(h, w, cx, cy, rx, ry)


def _rect_mask(w, h, x0, y0, x1, y1):
    return _rect(h, w, x0, y0, x1, y1)


def _poly_mask(w, h, pts):
    return _poly(h, w, pts)


def _paint(shape, specs):
    h, w = shape
    matmap = np.full((h, w), -1, dtype=np.int32)
    layermap = np.full((h, w), -1, dtype=np.int32)
    for li, (mat, fn) in enumerate(specs):
        # fn 可能是三种东西：①函数(h,w)->mask ②函数()->mask ③已经是布尔掩码
        if callable(fn):
            try:
                res = fn(h, w)
            except TypeError:
                res = fn()
            mask = np.asarray(res(h, w) if callable(res) else res, dtype=bool)
        else:
            mask = np.asarray(fn, dtype=bool)
        if mask.shape != (h, w):
            continue
        matmap[mask] = MAT_IDS[mat]
        layermap[mask] = li
    return matmap, layermap


def _shade(matmap, layermap):
    h, w = matmap.shape
    out = np.full((h, w), -1, dtype=np.int32)
    for mat, mid in MAT_IDS.items():
        m = matmap == mid
        if not m.any():
            continue
        base = mid * 3
        light = np.zeros_like(m)
        dark = np.zeros_like(m)
        for lid in np.unique(layermap[m]):
            reg = m & (layermap == lid)
            if not reg.any():
                continue
            up = np.roll(~reg, 1, axis=0)
            lf = np.roll(~reg, 1, axis=1)
            dn = np.roll(~reg, -1, axis=0)
            rt = np.roll(~reg, -1, axis=1)
            light |= reg & ((up & lf) | up)
            dark |= reg & ((dn & rt) | dn)
        out[m] = base + 1
        out[m & light & ~dark] = base
        out[m & dark & ~light] = base + 2
    return out


def _outline(out, solid):
    edge = np.zeros_like(solid)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        edge |= solid & ~np.roll(solid, (dy, dx), axis=(0, 1))
    res = out.copy()
    res[edge] = OUTLINE_ID * 3 + 1
    return res


def palette():
    pal = []
    for mat in MAT_IDS:
        pal += [np.array(MATERIALS[mat][0]), np.array(MATERIALS[mat][1]),
                np.array(MATERIALS[mat][2])]
    pal.append(OUTLINE_COLOR)
    return np.array(pal, dtype=np.float64)


def _keep_main(idx, min_ratio=0.10):
    """只保留主体连通块：画多边形时偶尔会甩出一两个孤立像素，
    在游戏里就是"断件"，检测也会判失败。小碎块直接丢掉。"""
    solid = idx >= 0
    h, w = idx.shape
    seen = np.zeros_like(solid, dtype=bool)
    comps = []
    for y in range(h):
        for x in range(w):
            if not solid[y, x] or seen[y, x]:
                continue
            st = [(y, x)]
            seen[y, x] = True
            cells = []
            while st:
                cy, cx = st.pop()
                cells.append((cy, cx))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        st.append((ny, nx))
            comps.append(cells)
    if not comps:
        return idx
    comps.sort(key=len, reverse=True)
    keep = np.zeros_like(solid)
    for c in comps:
        if len(c) >= len(comps[0]) * min_ratio:
            for (cy, cx) in c:
                keep[cy, cx] = True
    out = idx.copy()
    out[~keep] = -1
    return out


def render(specs, size=32):
    h = w = size
    matmap, layermap = _paint((h, w), specs)
    solid = matmap >= 0
    if not solid.any():
        return np.full((h, w), -1, dtype=np.int32), palette()
    out = _keep_main(_outline(_shade(matmap, layermap), solid))
    return out, palette()


def tree(size=32):
    """树：多簇树叶 + 4 档明度 + 轮廓凸起 + 树皮纹理 + 树冠高光。"""
    h = w = size
    cx = w / 2

    def clump(ox, oy, rx, ry):
        return lambda hh, ww: _ell(hh, ww, cx + ox * ww, hh * oy, ww * rx, hh * ry)

    CLUMPS = [
        ("leaf3", 0.02, 0.46, 0.220, 0.110),
        ("leaf3", -0.21, 0.44, 0.140, 0.090),
        ("leaf3", 0.23, 0.43, 0.130, 0.085),
        ("leaf2", 0.00, 0.37, 0.210, 0.115),
        ("leaf2", -0.18, 0.35, 0.145, 0.100),
        ("leaf2", 0.18, 0.34, 0.140, 0.095),
        ("leaf1", -0.07, 0.28, 0.170, 0.105),
        ("leaf1", 0.11, 0.26, 0.155, 0.100),
        ("leaf0", 0.02, 0.22, 0.150, 0.090),
        ("leaf0", -0.14, 0.23, 0.115, 0.075),
        ("leaf1", -0.31, 0.31, 0.075, 0.055),
        ("leaf2", 0.32, 0.30, 0.070, 0.050),
        ("leaf0", -0.25, 0.185, 0.070, 0.050),
        ("leaf1", 0.25, 0.19, 0.065, 0.048),
        ("leaf2", 0.00, 0.485, 0.135, 0.060),
    ]
    specs = [
        ("wood", lambda hh, ww: _poly(hh, ww, [(cx - ww * 0.050, hh * 0.50),
                                               (cx + ww * 0.050, hh * 0.50),
                                               (cx + ww * 0.090, hh * 0.90),
                                               (cx - ww * 0.090, hh * 0.90)])),
        ("wood", lambda hh, ww: _ell(hh, ww, cx, hh * 0.90, ww * 0.140, hh * 0.045)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.014, hh * 0.54,
                                      cx + ww * 0.006, hh * 0.88)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx + ww * 0.038, hh * 0.56,
                                      cx + ww * 0.052, hh * 0.86)),
        ("leaf0", lambda hh, ww: _ell(hh, ww, cx - ww * 0.10, hh * 0.20,
                                      ww * 0.115, hh * 0.055)),
    ]
    for mat, ox, oy, rx, ry in CLUMPS:
        specs.append((mat, clump(ox, oy, rx, ry)))
    return render(specs, size)


def flower(size=32):
    """花：花茎 + 两片叶 + 5 片花瓣（围绕花心）+ 花心。

    花瓣直接用"预计算好的布尔掩码"塞进 specs，不再用 lambda 捕获坐标——
    之前用嵌套 lambda 捕获 px/py 时，掩码位置会跑到底图角落。
    """
    import math
    h = w = size
    cx = w // 2
    cy = int(h * 0.30)
    pr = max(3.0, w * 0.13)
    dist = max(2.0, w * 0.115)

    specs = [
        ("leaf2", _rect_mask(w, h, cx - max(1.0, w * 0.030), h * 0.42,
                             cx + max(1.0, w * 0.030), h * 0.92)),
        ("leaf1", _poly_mask(w, h, [(cx - w * 0.030, h * 0.700),
                                    (cx + w * 0.190, h * 0.615),
                                    (cx + w * 0.040, h * 0.780)])),
        ("leaf3", _poly_mask(w, h, [(cx + w * 0.030, h * 0.600),
                                    (cx - w * 0.165, h * 0.515),
                                    (cx - w * 0.020, h * 0.680)])),
    ]
    for k in range(5):
        a = -math.pi / 2 + k * (2 * math.pi / 5)
        px = cx + math.cos(a) * dist
        py = cy + math.sin(a) * dist
        specs.append(("body", _ell_mask(w, h, px, py, pr, pr)))
    specs.append(("gold", _ell_mask(w, h, cx, cy, pr * 0.58, pr * 0.58)))
    return render(specs, size)


def potion(size=32):
    """药水：圆肚玻璃瓶 + 液面 + 高光 + 软木塞。"""
    h = w = size
    cx = w / 2
    specs = [
        ("glass", lambda hh, ww: _ell(hh, ww, cx, hh * 0.68, ww * 0.245, hh * 0.235)),
        ("glass", lambda hh, ww: _ell(hh, ww, cx, hh * 0.50, ww * 0.155, hh * 0.150)),
        ("glass", lambda hh, ww: _rect(hh, ww, cx - ww * 0.070, hh * 0.28,
                                       cx + ww * 0.070, hh * 0.42)),
        ("liquid", lambda hh, ww: _ell(hh, ww, cx, hh * 0.73, ww * 0.198, hh * 0.170)),
        ("liquid", lambda hh, ww: _rect(hh, ww, cx - ww * 0.185, hh * 0.605,
                                        cx + ww * 0.185, hh * 0.680)),
        ("cream", lambda hh, ww: _rect(hh, ww, cx - ww * 0.120, hh * 0.588,
                                       cx + ww * 0.075, hh * 0.606)),
        ("cream", lambda hh, ww: _ell(hh, ww, cx - ww * 0.145, hh * 0.640,
                                      ww * 0.042, hh * 0.075)),
        ("wood", lambda hh, ww: _rect(hh, ww, cx - ww * 0.098, hh * 0.190,
                                      cx + ww * 0.098, hh * 0.292)),
    ]
    return render(specs, size)


def sword(size=32):
    """剑：刃 + 血槽 + 护手 + 缠柄 + 圆头。"""
    h = w = size
    cx = w / 2
    specs = [
        ("metal", lambda hh, ww: _poly(hh, ww, [(cx, hh * 0.07),
                                                (cx + ww * 0.060, hh * 0.16),
                                                (cx + ww * 0.050, hh * 0.60),
                                                (cx - ww * 0.050, hh * 0.60),
                                                (cx - ww * 0.060, hh * 0.16)])),
        ("metal", lambda hh, ww: _rect(hh, ww, cx - ww * 0.014, hh * 0.15,
                                       cx + ww * 0.014, hh * 0.58)),
        ("gold", lambda hh, ww: _rect(hh, ww, cx - ww * 0.190, hh * 0.600,
                                      cx + ww * 0.190, hh * 0.648)),
        ("wood", lambda hh, ww: _rect(hh, ww, cx - ww * 0.052, hh * 0.648,
                                      cx + ww * 0.052, hh * 0.835)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.052, hh * 0.700,
                                      cx + ww * 0.052, hh * 0.714)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.052, hh * 0.760,
                                      cx + ww * 0.052, hh * 0.774)),
        ("gold", lambda hh, ww: _ell(hh, ww, cx, hh * 0.862, ww * 0.072, ww * 0.072)),
    ]
    return render(specs, size)


def chest(size=32):
    """宝箱：箱体木板 + 拱盖 + 铁箍 + 锁扣 + 铆钉。"""
    h = w = size
    cx = w / 2
    bw = w * 0.27
    specs = [
        ("wood", lambda hh, ww: _rect(hh, ww, cx - bw, hh * 0.44, cx + bw, hh * 0.80)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - bw, hh * 0.558, cx + bw, hh * 0.570)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - bw, hh * 0.686, cx + bw, hh * 0.698)),
        ("wood", lambda hh, ww: _ell(hh, ww, cx, hh * 0.445, bw, hh * 0.135)),
        ("wood", lambda hh, ww: _rect(hh, ww, cx - bw, hh * 0.375, cx + bw, hh * 0.448)),
        ("metal", lambda hh, ww: _rect(hh, ww, cx - bw, hh * 0.470, cx + bw, hh * 0.502)),
        ("metal", lambda hh, ww: _rect(hh, ww, cx - bw, hh * 0.722, cx + bw, hh * 0.752)),
        ("metal", lambda hh, ww: _rect(hh, ww, cx - ww * 0.028, hh * 0.33,
                                       cx + ww * 0.028, hh * 0.80)),
        ("gold", lambda hh, ww: _rect(hh, ww, cx - ww * 0.062, hh * 0.498,
                                      cx + ww * 0.062, hh * 0.592)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.020, hh * 0.532,
                                      cx + ww * 0.020, hh * 0.568)),
        ("gold", lambda hh, ww: _ell(hh, ww, cx - bw * 0.72, hh * 0.486,
                                     ww * 0.019, hh * 0.013)),
        ("gold", lambda hh, ww: _ell(hh, ww, cx + bw * 0.72, hh * 0.486,
                                     ww * 0.019, hh * 0.013)),
    ]
    return render(specs, size)


def gem(size=32):
    """宝石：六边切面 + 顶部高光面。"""
    h = w = size
    cx, cy = w / 2, h * 0.52
    specs = [
        ("gem", lambda hh, ww: _poly(hh, ww, [(cx, cy - hh * 0.25),
                                              (cx + ww * 0.225, cy - hh * 0.06),
                                              (cx + ww * 0.150, cy + hh * 0.14),
                                              (cx, cy + hh * 0.26),
                                              (cx - ww * 0.150, cy + hh * 0.14),
                                              (cx - ww * 0.225, cy - hh * 0.06)])),
        ("gem", lambda hh, ww: _poly(hh, ww, [(cx, cy - hh * 0.25),
                                              (cx + ww * 0.080, cy - hh * 0.04),
                                              (cx - ww * 0.080, cy - hh * 0.04)])),
    ]
    return render(specs, size)


def coin(size=32):
    h = w = size
    specs = [
        ("gold", lambda hh, ww: _ell(hh, ww, ww / 2, hh * 0.52, ww * 0.245, hh * 0.245)),
        ("gold", lambda hh, ww: _ell(hh, ww, ww / 2, hh * 0.52, ww * 0.150, hh * 0.150)),
    ]
    return render(specs, size)


def mushroom(size=32):
    """蘑菇：伞盖（带白点）+ 柄。"""
    h = w = size
    cx = w / 2
    specs = [
        ("cream", lambda hh, ww: _rect(hh, ww, cx - ww * 0.075, hh * 0.50,
                                       cx + ww * 0.075, hh * 0.88)),
        ("body", lambda hh, ww: _ell(hh, ww, cx, hh * 0.42, ww * 0.265, hh * 0.190)),
        ("cream", lambda hh, ww: _ell(hh, ww, cx - ww * 0.11, hh * 0.37,
                                      ww * 0.048, hh * 0.038)),
        ("cream", lambda hh, ww: _ell(hh, ww, cx + ww * 0.09, hh * 0.34,
                                      ww * 0.040, hh * 0.032)),
        ("cream", lambda hh, ww: _ell(hh, ww, cx + ww * 0.02, hh * 0.46,
                                      ww * 0.035, hh * 0.028)),
    ]
    return render(specs, size)


def key(size=32):
    h = w = size
    specs = [
        ("gold", lambda hh, ww: _ell(hh, ww, ww * 0.30, hh * 0.50, ww * 0.145, ww * 0.145)),
        ("gold", lambda hh, ww: _rect(hh, ww, ww * 0.10, hh * 0.455, ww * 0.30, hh * 0.545)),
        ("gold", lambda hh, ww: _rect(hh, ww, ww * 0.30, hh * 0.465, ww * 0.92, hh * 0.535)),
        ("gold", lambda hh, ww: _rect(hh, ww, ww * 0.72, hh * 0.535, ww * 0.82, hh * 0.660)),
        ("gold", lambda hh, ww: _rect(hh, ww, ww * 0.58, hh * 0.535, ww * 0.66, hh * 0.630)),
    ]
    return render(specs, size)


def book(size=32):
    h = w = size
    specs = [
        ("cream", lambda hh, ww: _rect(hh, ww, ww * 0.18, hh * 0.18, ww * 0.82, hh * 0.84)),
        ("body", lambda hh, ww: _rect(hh, ww, ww * 0.30, hh * 0.18, ww * 0.86, hh * 0.84)),
        ("dark", lambda hh, ww: _rect(hh, ww, ww * 0.28, hh * 0.18, ww * 0.33, hh * 0.84)),
        ("gold", lambda hh, ww: _rect(hh, ww, ww * 0.50, hh * 0.26, ww * 0.72, hh * 0.31)),
        ("gold", lambda hh, ww: _rect(hh, ww, ww * 0.50, hh * 0.62, ww * 0.68, hh * 0.67)),
    ]
    return render(specs, size)


def scroll(size=32):
    h = w = size
    specs = [
        ("cream", lambda hh, ww: _rect(hh, ww, ww * 0.22, hh * 0.26, ww * 0.78, hh * 0.74)),
        ("wood", lambda hh, ww: _ell(hh, ww, ww * 0.50, hh * 0.215, ww * 0.345, hh * 0.085)),
        ("wood", lambda hh, ww: _ell(hh, ww, ww * 0.50, hh * 0.785, ww * 0.345, hh * 0.085)),
        ("gold", lambda hh, ww: _rect(hh, ww, ww * 0.34, hh * 0.430, ww * 0.66, hh * 0.470)),
        ("gold", lambda hh, ww: _rect(hh, ww, ww * 0.34, hh * 0.545, ww * 0.60, hh * 0.585)),
    ]
    return render(specs, size)


def apple(size=32):
    h = w = size
    cx = w / 2
    specs = [
        ("body", lambda hh, ww: _ell(hh, ww, cx, hh * 0.60, ww * 0.255, hh * 0.270)),
        ("body", lambda hh, ww: _ell(hh, ww, cx - ww * 0.06, hh * 0.50,
                                     ww * 0.120, hh * 0.120)),
        ("wood", lambda hh, ww: _rect(hh, ww, cx - ww * 0.022, hh * 0.20,
                                      cx + ww * 0.022, hh * 0.36)),
        ("leaf1", lambda hh, ww: _ell(hh, ww, cx + ww * 0.135, hh * 0.235,
                                      ww * 0.115, hh * 0.055)),
    ]
    return render(specs, size)


def bread(size=32):
    """面包：圆胖一条 + 顶部高光带 + 三道斜割口（不画凹进去的奶油面）。"""
    h = w = size
    cx = w / 2
    specs = [
        ("wood", lambda hh, ww: _ell(hh, ww, cx, hh * 0.56, ww * 0.315, hh * 0.215)),
        # 顶部浅色（只覆盖上缘，形成"烤面"）
        ("cream", lambda hh, ww: _ell(hh, ww, cx, hh * 0.500, ww * 0.290, hh * 0.140)),
        # 三道斜割口
        ("dark", lambda hh, ww: _poly(hh, ww, [(cx - ww * 0.155, hh * 0.470),
                                               (cx - ww * 0.105, hh * 0.520),
                                               (cx - ww * 0.070, hh * 0.520),
                                               (cx - ww * 0.120, hh * 0.470)])),
        ("dark", lambda hh, ww: _poly(hh, ww, [(cx - ww * 0.025, hh * 0.455),
                                               (cx + ww * 0.025, hh * 0.505),
                                               (cx + ww * 0.060, hh * 0.505),
                                               (cx + ww * 0.010, hh * 0.455)])),
        ("dark", lambda hh, ww: _poly(hh, ww, [(cx + ww * 0.105, hh * 0.470),
                                               (cx + ww * 0.155, hh * 0.520),
                                               (cx + ww * 0.190, hh * 0.520),
                                               (cx + ww * 0.140, hh * 0.470)])),
    ]
    return render(specs, size)


def ore(size=32):
    h = w = size
    cx, cy = w / 2, h * 0.58
    specs = [
        ("stone", lambda hh, ww: _poly(hh, ww, [(cx - ww * 0.30, cy + hh * 0.20),
                                                (cx - ww * 0.20, cy - hh * 0.22),
                                                (cx + ww * 0.04, cy - hh * 0.28),
                                                (cx + ww * 0.26, cy - hh * 0.10),
                                                (cx + ww * 0.30, cy + hh * 0.14),
                                                (cx + ww * 0.06, cy + hh * 0.26)])),
        ("gem", lambda hh, ww: _ell(hh, ww, cx + ww * 0.06, cy - hh * 0.06,
                                    ww * 0.110, hh * 0.090)),
        ("gem", lambda hh, ww: _ell(hh, ww, cx - ww * 0.15, cy + hh * 0.10,
                                    ww * 0.070, hh * 0.057)),
        ("gem", lambda hh, ww: _ell(hh, ww, cx + ww * 0.18, cy + hh * 0.12,
                                    ww * 0.052, hh * 0.042)),
    ]
    return render(specs, size)


def barrel(size=32):
    h = w = size
    cx = w / 2
    specs = [
        ("wood", lambda hh, ww: _ell(hh, ww, cx, hh * 0.52, ww * 0.235, hh * 0.335)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.230, hh * 0.430,
                                      cx + ww * 0.230, hh * 0.446)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.230, hh * 0.600,
                                      cx + ww * 0.230, hh * 0.616)),
        ("metal", lambda hh, ww: _rect(hh, ww, cx - ww * 0.242, hh * 0.330,
                                       cx + ww * 0.242, hh * 0.368)),
        ("metal", lambda hh, ww: _rect(hh, ww, cx - ww * 0.242, hh * 0.660,
                                       cx + ww * 0.242, hh * 0.698)),
    ]
    return render(specs, size)


def torch(size=32):
    """火把：木柄 + 布缠头 + 内外两层火焰（外橙内黄）。"""
    h = w = size
    cx = w / 2
    specs = [
        # 木柄
        ("wood", lambda hh, ww: _rect(hh, ww, cx - ww * 0.062, hh * 0.40,
                                      cx + ww * 0.062, hh * 0.95)),
        # 柄上缠绳
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.062, hh * 0.62,
                                      cx + ww * 0.062, hh * 0.640)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.062, hh * 0.74,
                                      cx + ww * 0.062, hh * 0.760)),
        # 布缠头
        ("cream", lambda hh, ww: _ell(hh, ww, cx, hh * 0.385, ww * 0.105, hh * 0.070)),
        # 外焰
        ("body", lambda hh, ww: _poly(hh, ww, [(cx, hh * 0.040),
                                               (cx + ww * 0.135, hh * 0.230),
                                               (cx + ww * 0.060, hh * 0.360),
                                               (cx - ww * 0.060, hh * 0.360),
                                               (cx - ww * 0.135, hh * 0.230)])),
        # 内焰
        ("gold", lambda hh, ww: _poly(hh, ww, [(cx, hh * 0.130),
                                               (cx + ww * 0.070, hh * 0.245),
                                               (cx, hh * 0.350),
                                               (cx - ww * 0.070, hh * 0.245)])),
    ]
    return render(specs, size)


def bomb(size=32):
    h = w = size
    cx, cy = w / 2, h * 0.60
    specs = [
        ("dark", lambda hh, ww: _ell(hh, ww, cx, cy, ww * 0.245, hh * 0.245)),
        ("cream", lambda hh, ww: _ell(hh, ww, cx - ww * 0.095, cy - hh * 0.095,
                                      ww * 0.062, hh * 0.052)),
        ("wood", lambda hh, ww: _rect(hh, ww, cx - ww * 0.030, hh * 0.28,
                                      cx + ww * 0.030, hh * 0.38)),
        ("gold", lambda hh, ww: _poly(hh, ww, [(cx, hh * 0.10),
                                               (cx + ww * 0.075, hh * 0.20),
                                               (cx, hh * 0.27),
                                               (cx - ww * 0.075, hh * 0.20)])),
    ]
    return render(specs, size)


def shield(size=32):
    h = w = size
    cx, cy = w / 2, h * 0.48
    specs = [
        ("metal", lambda hh, ww: _poly(hh, ww, [(cx - ww * 0.245, cy - hh * 0.225),
                                                (cx + ww * 0.245, cy - hh * 0.225),
                                                (cx + ww * 0.225, cy + hh * 0.100),
                                                (cx, cy + hh * 0.320),
                                                (cx - ww * 0.225, cy + hh * 0.100)])),
        ("gold", lambda hh, ww: _rect(hh, ww, cx - ww * 0.034, cy - hh * 0.160,
                                      cx + ww * 0.034, cy + hh * 0.185)),
        ("gold", lambda hh, ww: _rect(hh, ww, cx - ww * 0.160, cy - hh * 0.030,
                                      cx + ww * 0.160, cy + hh * 0.042)),
    ]
    return render(specs, size)


def axe(size=32):
    """斧头：竖直木柄 + 向右凸的月牙斧刃 + 左侧斧背。

    画法要点：刃 = 大椭圆 - 偏左的小椭圆（挖出月牙），
    既不是整块扇形（像旗子），也不要镂空孔。
    """
    h = w = size
    cx = w / 2
    cy = h * 0.40

    def blade(hh, ww):
        outer = _ell(hh, ww, cx + ww * 0.135, cy, ww * 0.215, hh * 0.190)
        inner = _ell(hh, ww, cx + ww * 0.030, cy, ww * 0.180, hh * 0.165)
        return outer & ~inner

    def poll(hh, ww):
        return _ell(hh, ww, cx - ww * 0.020, cy, ww * 0.085, hh * 0.105)

    specs = [
        ("wood", lambda hh, ww: _rect(hh, ww, cx - ww * 0.042, hh * 0.10,
                                      cx + ww * 0.042, hh * 0.94)),
        ("metal", poll),
        ("metal", blade),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.042, hh * 0.66,
                                      cx + ww * 0.042, hh * 0.685)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.042, hh * 0.77,
                                      cx + ww * 0.042, hh * 0.795)),
    ]
    return render(specs, size)


def staff(size=32):
    """法杖：木柄 + 金托环 + 大宝石 + 杖头两侧小尖。"""
    h = w = size
    cx = w / 2
    specs = [
        ("wood", lambda hh, ww: _rect(hh, ww, cx - ww * 0.040, hh * 0.34,
                                      cx + ww * 0.040, hh * 0.95)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.040, hh * 0.58,
                                      cx + ww * 0.040, hh * 0.598)),
        ("dark", lambda hh, ww: _rect(hh, ww, cx - ww * 0.040, hh * 0.75,
                                      cx + ww * 0.040, hh * 0.768)),
        # 金托环（包住宝石下半）
        ("gold", lambda hh, ww: _ell(hh, ww, cx, hh * 0.325, ww * 0.105, hh * 0.060)),
        # 杖头两侧小尖
        ("gold", lambda hh, ww: _poly(hh, ww, [(cx - ww * 0.100, hh * 0.300),
                                               (cx - ww * 0.150, hh * 0.175),
                                               (cx - ww * 0.060, hh * 0.255)])),
        ("gold", lambda hh, ww: _poly(hh, ww, [(cx + ww * 0.100, hh * 0.300),
                                               (cx + ww * 0.150, hh * 0.175),
                                               (cx + ww * 0.060, hh * 0.255)])),
        # 大宝石
        ("gem", lambda hh, ww: _ell(hh, ww, cx, hh * 0.235, ww * 0.120, hh * 0.125)),
    ]
    return render(specs, size)


KINDS = {
    "potion": potion, "sword": sword, "chest": chest, "gem": gem, "coin": coin,
    "tree": tree, "flower": flower, "mushroom": mushroom, "key": key,
    "book": book, "scroll": scroll, "apple": apple, "bread": bread,
    "ore": ore, "barrel": barrel, "torch": torch, "bomb": bomb,
    "shield": shield, "axe": axe, "staff": staff,
}


def make(kind: str, size: int = 32):
    fn = KINDS.get(kind)
    if fn is None:
        raise ValueError(f"没有这个物件类型：{kind}（可选 {list(KINDS)}）")
    return fn(size)


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/pixelizer")
    from PIL import Image

    from pixelizer import idx_to_rgba

    od = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(od, exist_ok=True)
    size = 48
    imgs = []
    for k in KINDS:
        idx, pal = make(k, size)
        im = idx_to_rgba(idx, pal)
        im.save(os.path.join(od, f"proc_{k}.png"))
        imgs.append(im)
    S = 5
    W = (size + 2) * len(imgs)
    sheet = Image.new("RGBA", (W, size), (255, 255, 255, 255))
    for i, im in enumerate(imgs):
        sheet.paste(im, (i * (size + 2), 0))
    sheet.resize((W * S, size * S), Image.NEAREST).save(os.path.join(od, "proc_gallery.png"))
    print("OK", os.path.join(od, "proc_gallery.png"), len(KINDS), "种")
