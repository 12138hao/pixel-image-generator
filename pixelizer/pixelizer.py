#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pixelizer —— 架构文档 §5.2 的七步像素化后处理（确定性、无随机）。

步骤：
  0. 去背景        —— 识别纯色/棋盘假背景，边界洪水填充成透明
  1. 降采样        —— 探测假像素块大小 k；按「原图:网格」整数倍或按块降采样
  2. 色板反提取    —— 中位切分 + 确定性 k-means 精修，得 24–48 色实际色板
  3. 色板量化      —— Lab 空间最近色映射，杜绝溢出
  4. 边缘清理      —— 去孤立杂色、合并颜色相近的小碎块、去孤岛、填洞
  5. 抖动（可选）  —— 仅当色阶不足时启用，默认关闭
  6. 描边施加      —— 最后加 1px 描边（内描边=压暗本色；外描边=向外扩）
  7. 网格对齐输出  —— 索引色矩阵(-1/0..N-1) + 实际色板 + PNG/GPL

相同输入逐字节相同输出。
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, deque

import numpy as np
from PIL import Image

# ---------------------------------------------------------------- 颜色空间


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb: (...,3) float 0..1 -> Lab (...,3)"""
    rgb = np.asarray(rgb, dtype=np.float64)
    mask = rgb > 0.04045
    lin = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T
    white = np.array([0.95047, 1.0, 1.08883])
    xyz = xyz / white
    d = 6.0 / 29.0
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4.0 / 29.0)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float64)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200
    d = 6.0 / 29.0

    def finv(t):
        return np.where(t > d, t ** 3, 3 * d * d * (t - 4.0 / 29.0))

    xyz = np.stack([finv(fx), finv(fy), finv(fz)], axis=-1) * np.array([0.95047, 1.0, 1.08883])
    m_inv = np.linalg.inv(np.array([[0.4124564, 0.3575761, 0.1804375],
                                    [0.2126729, 0.7151522, 0.0721750],
                                    [0.0193339, 0.1191920, 0.9503041]]))
    lin = np.clip(xyz @ m_inv.T, 0, 1)
    out = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(out, 0, 1)


# ---------------------------------------------------------------- 0. 去背景


def _flood_bg(cand: np.ndarray) -> np.ndarray:
    """从边界做 4 邻域洪水填充，返回与边界连通的候选背景掩码。"""
    h, w = cand.shape
    out = np.zeros_like(cand, dtype=bool)
    dq = deque()
    for x in range(w):
        for y in (0, h - 1):
            if cand[y, x] and not out[y, x]:
                out[y, x] = True
                dq.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if cand[y, x] and not out[y, x]:
                out[y, x] = True
                dq.append((y, x))
    while dq:
        y, x = dq.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and cand[ny, nx] and not out[ny, nx]:
                out[ny, nx] = True
                dq.append((ny, nx))
    return out


def detect_background(rgb: np.ndarray, tol: int = 26) -> tuple[np.ndarray, str]:
    """返回 (背景掩码, 描述)。支持纯色背景与生成的棋盘格假透明。

    rgb 为 0..1 浮点；内部统一换到 0..255 再比容差。
    """
    b = rgb * 255.0
    border = np.concatenate([b[0], b[-1], b[:, 0], b[:, -1]], axis=0)
    q = (border // 4).astype(np.int32)
    keys = [tuple(int(v) for v in row) for row in q]
    common = Counter(keys).most_common(4)

    top_key, top_cnt = common[0]
    if top_cnt / len(keys) > 0.40:
        center = np.array(top_key, dtype=np.float64) * 4 + 1.5
        cand = np.abs(b - center).max(axis=-1) <= tol
        mask = _flood_bg(cand)
        if mask.mean() > 0.05:
            return mask, f"plain bg rgb≈{center.astype(int).tolist()} connected={mask.mean():.1%}"

    if len(common) >= 2:
        c1 = np.array(common[0][0], dtype=np.float64) * 4 + 1.5
        c2 = np.array(common[1][0], dtype=np.float64) * 4 + 1.5
        if np.abs(c1 - c2).max() > 8:
            d1 = np.abs(b - c1).max(axis=-1) <= tol
            d2 = np.abs(b - c2).max(axis=-1) <= tol
            top_row = (np.abs(b[0] - c1).max(-1) <= tol) | (np.abs(b[0] - c2).max(-1) <= tol)
            if top_row.mean() > 0.8:
                mask = _flood_bg(d1 | d2)
                if mask.mean() > 0.15:
                    return mask, (f"checker bg {c1.astype(int).tolist()}/{c2.astype(int).tolist()} "
                                  f"connected={mask.mean():.1%}")

    corners = np.stack([b[0, 0], b[0, -1], b[-1, 0], b[-1, -1]])
    center = corners.mean(axis=0)
    cand = np.abs(b - center).max(axis=-1) <= tol
    mask = _flood_bg(cand)
    return mask, f"fallback bg rgb≈{center.astype(int).tolist()} connected={mask.mean():.1%}"


# ---------------------------------------------------------------- 1. 块探测


def _run_length_score(rgb: np.ndarray, maxk: int = 40) -> tuple[int, list[float]]:
    """沿行/列统计颜色几乎不变的连续段长度，取众数作块大小参考。"""
    h, w, _ = rgb.shape
    diffs = []

    def collect(arr):
        d = np.abs(np.diff(arr, axis=1)).max(axis=-1)
        for row in d:
            run = 1
            for v in row:
                if v <= 6.0:
                    run += 1
                else:
                    if 1 < run <= maxk:
                        diffs.append(run)
                    run = 1
            if 1 < run <= maxk:
                diffs.append(run)

    step = max(1, h // 256)
    collect(rgb[::step])
    collect(rgb.transpose(1, 0, 2)[::step])
    if not diffs:
        return 1, []
    cnt = Counter(diffs)
    hist = [cnt.get(k, 0) for k in range(maxk + 1)]
    best = max(range(2, maxk + 1),
               key=lambda k: cnt.get(k, 0) + cnt.get(k * 2, 0) * 0.5 + cnt.get(k * 3, 0) * 0.33)
    return best, hist


def _recon_err(rgb: np.ndarray, k: int) -> float:
    """降 k 倍再最近邻升回，测重建误差（0..255 尺度均方根）。"""
    h, w, _ = rgb.shape
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    small = im.resize((max(1, w // k), max(1, h // k)), Image.BOX)
    back = np.asarray(small.resize((w, h), Image.NEAREST), dtype=np.float64) / 255.0
    return float(np.sqrt(((back - rgb) ** 2).mean()) * 255)


def detect_block(rgb: np.ndarray, maxk: int = 32, tol: float = 3.0) -> tuple[int, dict]:
    """探测假像素块大小：误差曲线在「块大小」处出现拐点，取拐点前最大的 k。"""
    k_run, hist = _run_length_score(rgb, maxk)
    errors = {k: round(_recon_err(rgb, k), 2) for k in range(1, maxk + 1)}
    best_k, best_jump = 1, -1.0
    for k in range(2, maxk):
        jump = errors[k + 1] - errors[k]
        if jump > best_jump:
            best_jump, best_k = jump, k
    # 判定：拐点处的误差要足够低。纯平滑图（无网格）误差会一路都高，
    # 真网格图在拐点处会出现明显凹陷（典型是 8px 块 + 抗锯齿噪声）。
    e_best = errors.get(best_k, 999)
    med = float(np.median(list(errors.values())))
    if e_best > tol and not (e_best < med * 0.85 and e_best < 16.0):
        best_k = 1
    detail = {"block": best_k, "run_length_mode": k_run,
              "err_at_block": errors.get(best_k), "jump": round(best_jump, 2),
              "err_profile": {k: v for k, v in errors.items() if k <= 20}}
    return best_k, detail


def drop_grey_ground(rgb: np.ndarray, mask: np.ndarray, sat_max: float = 0.18,
                     val_max: float = 0.92) -> tuple[np.ndarray, str]:
    """去掉"灰色地面/投影"：低饱和 + 偏暗 + 与图像边缘连通的区域判为地面。

    模型经常给角色脚下画一块灰色底座，它和背景不同色，普通抠底抠不掉。
    """
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    greyish = (sat < sat_max) & (mx < val_max)
    if not greyish.any():
        return mask, 'no grey ground'
    conn = _flood_bg(greyish & mask)
    dropped = int(conn.sum())
    if conn.mean() >= 0.0005:
        mask = mask & ~conn
    # 再按连通块处理：贴底部的灰色平台往往不与画面边缘相连
    solid = mask
    ys, xs = np.where(solid)
    if len(ys) == 0:
        return mask, 'empty'
    y_bottom = ys.max()
    h = solid.shape[0]
    seen = np.zeros_like(solid, dtype=bool)
    extra = 0
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        comp = []
        dq = deque([(y0, x0)])
        seen[y0, x0] = True
        while dq:
            cy, cx = dq.popleft()
            comp.append((cy, cx))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < solid.shape[1] and not seen[ny, nx] and solid[ny, nx]:
                    seen[ny, nx] = True
                    dq.append((ny, nx))
        if len(comp) < 0.002 * solid.size:
            continue
        cb = max(c[0] for c in comp)
        ct = min(c[0] for c in comp)
        if cb < y_bottom - h * 0.02 and y_bottom - cb > 4:
            continue
        colors = rgb[[c[0] for c in comp], [c[1] for c in comp]]
        mx2 = colors.max(axis=-1)
        mn2 = colors.min(axis=-1)
        sat2 = np.where(mx2 > 1e-6, (mx2 - mn2) / np.maximum(mx2, 1e-6), 0.0)
        if sat2.mean() < 0.18 and 0.35 < mx2.mean() < 0.85 and (cb - ct) < h * 0.25:
            for cy, cx in comp:
                solid[cy, cx] = False
            extra += len(comp)
    # 最后一遍：底部若干行如果整行都是低饱和灰，当平台删掉（平台常和脚连在一起）
    ys2, _ = np.where(solid)
    if len(ys2):
        yb = ys2.max()
        top = ys2.min()
        span = yb - top
        removed_rows = 0
        for y in range(yb, max(top, yb - int(span * 0.14)) - 1, -1):
            row = np.where(solid[y])[0]
            if len(row) < 8:
                break
            px = rgb[y, row]
            mxr = px.max(axis=-1)
            mnr = px.min(axis=-1)
            satr = np.where(mxr > 1e-6, (mxr - mnr) / np.maximum(mxr, 1e-6), 0.0)
            if (satr < 0.18).mean() > 0.6 and 0.30 < mxr.mean() < 0.88:
                solid[y, row] = False
                removed_rows += 1
            else:
                break
        if removed_rows:
            return solid, f'row-strip grey platform {removed_rows} rows (total {dropped + extra + removed_rows})'
    if extra:
        return solid, f'dropped grey ground {dropped + extra} px'
    if dropped:
        return mask, f'dropped grey ground {dropped} px'
    return mask, 'no grey ground'


def clear_grey_runs(solid: np.ndarray, rgb: np.ndarray, run_frac: float = 0.22,
                    sat_max: float = 0.16) -> tuple[np.ndarray, str]:
    """清掉底部"灰色平台"：底部 20% 里，横向很长的低饱和连续段整段删掉。

    平台的特征是又宽又灰，而脚掌是橙色（有饱和）→ 按饱和度和宽度双条件筛，不会误删脚。
    """
    ys, xs = np.where(solid)
    if len(ys) == 0:
        return solid, 'empty'
    yb, yt = ys.max(), ys.min()
    span = max(1, yb - yt)
    W = xs.max() - xs.min() + 1
    out = solid.copy()
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    removed = 0
    for y in range(yb, max(yt, yb - int(span * 0.20)) - 1, -1):
        row = np.where(out[y])[0]
        if len(row) < W * 0.25:
            continue
        run_start = None
        for x in range(row.min(), row.max() + 2):
            inside = x <= row.max() and out[y, x]
            grey = inside and sat[y, x] < sat_max and 0.28 < mx[y, x] < 0.90
            if grey and run_start is None:
                run_start = x
            elif not grey and run_start is not None:
                if x - run_start >= W * run_frac:
                    out[y, run_start:x] = False
                    removed += x - run_start
                run_start = None
        if run_start is not None and row.max() + 1 - run_start >= W * run_frac:
            out[y, run_start:row.max() + 1] = False
            removed += row.max() + 1 - run_start
    return out, (f'cleared grey platform {removed} px' if removed else 'no wide grey runs')


def drop_bottom_grey(idx: np.ndarray, pal: np.ndarray, sat_max: float = 0.20,
                     val_lo: float = 0.25, val_hi: float = 0.90,
                     max_h_frac: float = 0.18) -> tuple[np.ndarray, str]:
    """删掉贴着精灵底边、低饱和的灰色块（模型的"地面/底座"在像素域的残留）。

    脚掌是橙色（有饱和度）→ 不会被删；灰底座正好是低饱和且贴在底边。
    """
    solid = idx >= 0
    ys, xs = np.where(solid)
    if len(ys) == 0:
        return idx, "empty"
    y_bot = int(ys.max())
    y_top = int(ys.min())
    max_h = max(2, int((y_bot - y_top + 1) * max_h_frac))

    # 调色板里哪些色算"灰"
    mx = pal.max(axis=-1)
    mn = pal.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    grey_colors = {i for i in range(len(pal))
                   if sat[i] < sat_max and val_lo < mx[i] < val_hi}
    if not grey_colors:
        return idx, "no grey in palette"

    out = idx.copy()
    h, w = idx.shape
    seen = np.zeros_like(solid, dtype=bool)
    removed = 0
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0] or int(out[y0, x0]) not in grey_colors:
            continue
        comp = []
        dq = deque([(y0, x0)])
        seen[y0, x0] = True
        while dq:
            cy, cx = dq.popleft()
            comp.append((cy, cx))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if (0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and out[ny, nx] >= 0
                        and int(out[ny, nx]) in grey_colors):
                    seen[ny, nx] = True
                    dq.append((ny, nx))
        cb = max(c[0] for c in comp)
        ct = min(c[0] for c in comp)
        touches_bottom = (y_bot - cb) <= 1
        if touches_bottom and (cb - ct + 1) <= max_h:
            for cy, cx in comp:
                out[cy, cx] = -1
            removed += len(comp)
    # 最后：脚底最下面 3 行里凡是低饱和的都删（接触阴影通常就压在脚底这几行）
    mxc = pal.max(axis=-1)
    mnc = pal.min(axis=-1)
    satc = np.where(mxc > 1e-6, (mxc - mnc) / np.maximum(mxc, 1e-6), 0.0)
    greyish_ids = [i for i in range(len(pal)) if satc[i] < 0.18 and 0.20 < mxc[i] < 0.95]
    if greyish_ids:
        for y in range(max(y_top, y_bot - 2), y_bot + 1):
            row = np.where(out[y] >= 0)[0]
            if not len(row):
                continue
            kill = [x for x in row if int(out[y, x]) in greyish_ids]
            for x in kill:
                out[y, x] = -1
            removed += len(kill)

    if removed:
        return out, f"dropped bottom grey {removed} px"
    return idx, "no bottom grey"


def drop_platform_color(idx: np.ndarray, pal: np.ndarray, sat_max: float = 0.32,
                        bottom_frac: float = 0.30) -> tuple[np.ndarray, str]:
    """把"只出现在底部的中性灰"整色删掉（模型的地面/底座在像素域的最后一道清理）。

    判据：某个色板颜色的饱和度 < sat_max，且它所有像素的 y 都落在精灵底部 bottom_frac 范围内。
    这样不会误删角色身上的灰色部件（它们会出现在中上部）。
    """
    solid = idx >= 0
    ys, _ = np.where(solid)
    if len(ys) == 0:
        return idx, "empty"
    y_top, y_bot = int(ys.min()), int(ys.max())
    h = y_bot - y_top + 1
    cutoff = y_bot - int(h * bottom_frac)
    mx = pal.max(axis=-1)
    mn = pal.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    out = idx.copy()
    removed = 0
    for ci in range(len(pal)):
        if sat[ci] >= sat_max:
            continue
        if not (0.20 < mx[ci] < 0.95):
            continue
        ys_c, xs_c = np.where(out == ci)
        if len(ys_c) == 0:
            continue
        if ys_c.min() >= cutoff:
            out[ys_c, xs_c] = -1
            removed += len(ys_c)
    return out, (f"dropped platform color {removed} px" if removed else "none")


def best_offset(rgb: np.ndarray, k: int) -> tuple[int, int, float]:
    """在 k×k 网格里搜最佳对齐偏移（块内方差最小）。

    只在「最佳偏移明显好于 (0,0)」时才采用，避免无意义裁边。返回 (ox, oy, 相对增益)。
    """
    h, w, _ = rgb.shape
    scores = {}
    for oy in range(k):
        for ox in range(k):
            hh = (h - oy) // k
            ww = (w - ox) // k
            if hh < 4 or ww < 4:
                continue
            a = rgb[oy:oy + hh * k, ox:ox + ww * k].reshape(hh, k, ww, k, 3)
            scores[(oy, ox)] = float(np.abs(a - a.mean(axis=(1, 3), keepdims=True)).mean())
    if not scores:
        return 0, 0, 1.0
    (oy, ox), var = min(scores.items(), key=lambda kv: kv[1])
    base = scores.get((0, 0), var)
    gain = var / base if base > 1e-9 else 1.0
    if gain > 0.9:
        return 0, 0, 1.0
    return ox, oy, gain


# ---------------------------------------------------------------- 2. 反提取


def median_cut(pixels: np.ndarray, n: int) -> np.ndarray:
    """中位切分取色板。pixels: Nx3 float 0..1"""
    boxes = [pixels]
    while len(boxes) < n:
        pick = max(range(len(boxes)),
                   key=lambda i: (boxes[i].max(axis=0) - boxes[i].min(axis=0)).max() * len(boxes[i]))
        box = boxes.pop(pick)
        if len(box) < 2:
            boxes.append(box)
            if all(len(b) < 2 for b in boxes):
                break
            continue
        rng = box.max(axis=0) - box.min(axis=0)
        ch = int(np.argmax(rng))
        box = box[np.argsort(box[:, ch])]
        mid = len(box) // 2
        boxes.append(box[:mid])
        boxes.append(box[mid:])
    return np.array([b.mean(axis=0) for b in boxes if len(b)])


def extract_palette(rgb: np.ndarray, mask: np.ndarray, n_colors: int,
                    seed_pixels: int = 30000) -> np.ndarray:
    pts = rgb.reshape(-1, 3)[mask.reshape(-1)]
    if len(pts) == 0:
        return np.zeros((1, 3))
    if len(pts) > seed_pixels:
        step = len(pts) // seed_pixels + 1
        pts = pts[::step]
    pts = pts.astype(np.float64)
    pal = median_cut(pts, n_colors)
    lab_pts = srgb_to_lab(np.clip(pts, 0, 1))
    for _ in range(2):
        d = ((lab_pts[:, None, :] - srgb_to_lab(np.clip(pal, 0, 1))[None, :, :]) ** 2).sum(-1)
        near = d.argmin(axis=1)
        for i in range(len(pal)):
            sel = near == i
            if sel.any():
                pal[i] = pts[sel].mean(axis=0)
    return np.clip(pal, 0, 1)


def quantize(rgb: np.ndarray, mask: np.ndarray, pal: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    idx = np.full((h, w), -1, dtype=np.int32)
    if not mask.any():
        return idx
    lab = srgb_to_lab(rgb[mask])
    plab = srgb_to_lab(pal)
    d = ((lab[:, None, :] - plab[None, :, :]) ** 2).sum(-1)
    idx[mask] = d.argmin(axis=1).astype(np.int32)
    return idx


def apply_ramp(idx: np.ndarray, pal: np.ndarray, k_materials: int = 5, bands: int = 3
               ) -> tuple[np.ndarray, np.ndarray, dict]:
    """按「材质 × 明暗带」重建色板，模拟手绘 sprite 的有限色阶（ramp）。

    1. 把现有色板按色相(a,b)聚成 K 个材质（身体黄、肚皮奶油、脚/描边棕、绿斑…）；
    2. 每个材质内部把亮度 L 分成 B 档，取该档的均值亮度；
    3. 新色板 = 材质均值(a,b) + 档位均值 L，共 K×B 色；原像素按 (材质, 档) 重映射。
    这样平色区会变成干净的 2-4 阶明暗，而不是量化噪声。
    """
    n = len(pal)
    lab = srgb_to_lab(pal)                      # n x 3
    if n <= k_materials:
        return idx, pal, {"materials": n, "bands": 1}

    # 只用色相聚类（亮度不参与），避免把同一材质的亮暗拆成不同材质
    chroma = lab[:, 1:]
    # 确定性 k-means
    order = np.argsort(chroma[:, 0] ** 2 + chroma[:, 1] ** 2)
    centers = chroma[order[np.linspace(0, n - 1, k_materials).astype(int)]]
    for _ in range(12):
        d = ((chroma[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        assign = d.argmin(axis=1)
        for k in range(k_materials):
            sel = assign == k
            if sel.any():
                centers[k] = chroma[sel].mean(axis=0)

    new_colors = []
    key_map = {}
    for k in range(k_materials):
        sel = np.where(assign == k)[0]
        if len(sel) == 0:
            continue
        Ls = lab[sel, 0]
        # 按亮度分档
        band_idx = np.zeros(len(sel), dtype=int)
        if bands > 1 and len(sel) > 1:
            qs = np.quantile(Ls, np.linspace(0, 1, bands + 1)[1:-1])
            band_idx = np.searchsorted(qs, Ls)
        for b in range(bands):
            sub = sel[band_idx == b]
            if len(sub) == 0:
                continue
            L = float(lab[sub, 0].mean())
            a = float(centers[k, 0])
            bb = float(centers[k, 1])
            new_i = len(new_colors)
            new_colors.append([L, a, bb])
            for old_i in sub:
                key_map[int(old_i)] = new_i

    new_pal = np.clip(lab_to_srgb(np.array(new_colors, dtype=np.float64)), 0, 1)
    out = idx.copy()
    solid = idx >= 0
    flat = idx[solid]
    remap = np.array([key_map.get(int(v), 0) for v in range(n)], dtype=np.int32)
    out[solid] = remap[flat]
    return out, new_pal, {"materials": k_materials, "bands": bands,
                          "palette_out": len(new_pal)}


# ---------------------------------------------------------------- 4. 清理


def _neighbors(idx: np.ndarray, y: int, x: int) -> list[int]:
    h, w = idx.shape
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                out.append(int(idx[ny, nx]))
    return out


def cleanup(idx: np.ndarray, passes: int = 2) -> np.ndarray:
    """去孤立杂色（8 邻域一律不同色 → 取多数色）；不动形状外的 -1。"""
    out = idx.copy()
    for _ in range(passes):
        changed = 0
        h, w = out.shape
        for y in range(h):
            for x in range(w):
                c = out[y, x]
                nb = _neighbors(out, y, x)
                if sum(1 for v in nb if v == c) == 0 and nb:
                    cnt = Counter(v for v in nb if v != -1)
                    if cnt:
                        nv = cnt.most_common(1)[0][0]
                        if nv != c:
                            out[y, x] = nv
                            changed += 1
        if changed == 0:
            break
    return out


def merge_small_regions(idx: np.ndarray, pal: np.ndarray, min_px: int = 3,
                        max_de: float = 18.0, passes: int = 2) -> np.ndarray:
    """合并小碎块：同色连通区域小于 min_px 且与邻居颜色接近（ΔE < max_de）时并过去。"""
    out = idx.copy()
    plab = srgb_to_lab(pal)
    h, w = out.shape
    for _ in range(passes):
        seen = np.zeros_like(out, dtype=bool)
        changed = False
        for y in range(h):
            for x in range(w):
                if seen[y, x] or out[y, x] < 0:
                    continue
                c = int(out[y, x])
                comp = []
                dq = deque([(y, x)])
                seen[y, x] = True
                while dq:
                    cy, cx = dq.popleft()
                    comp.append((cy, cx))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and out[ny, nx] == c:
                            seen[ny, nx] = True
                            dq.append((ny, nx))
                if len(comp) >= min_px:
                    continue
                cnt = Counter()
                de = {}
                for cy, cx in comp:
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and out[ny, nx] >= 0 and out[ny, nx] != c:
                            nv = int(out[ny, nx])
                            cnt[nv] += 1
                            de[nv] = float(np.sqrt(((plab[nv] - plab[c]) ** 2).sum()))
                if not cnt:
                    continue
                cand = [v for v in cnt if de.get(v, 999) <= max_de]
                if not cand:
                    continue
                nv = max(cand, key=lambda v: cnt[v])
                for cy, cx in comp:
                    out[cy, cx] = nv
                changed = True
        if not changed:
            break
    return out


def mode_filter(idx: np.ndarray, min_majority: int = 6, passes: int = 1) -> np.ndarray:
    """索引图上的众数滤波：3×3 邻域里有 >=min_majority 个同色时，中心改成那个色。

    平色区里的杂点会被抹平；真正的边缘（两侧各占一半）不会被改，所以不会糊。
    """
    out = idx.copy()
    h, w = idx.shape
    for _ in range(passes):
        changed = 0
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                c = out[y, x]
                blk = out[y - 1:y + 2, x - 1:x + 2].ravel()
                cnt = Counter(int(v) for v in blk if v >= 0)
                if not cnt:
                    continue
                v, n = cnt.most_common(1)[0]
                if n >= min_majority and v != c:
                    out[y, x] = v
                    changed += 1
        if changed == 0:
            break
    return out


def despeckle_alpha(idx: np.ndarray, min_island: int = 4, fill_holes: int = 2) -> np.ndarray:
    """去小于 min_island 的孤立不透明岛；填小于 fill_holes 的透明洞。"""
    h, w = idx.shape
    solid = idx >= 0
    seen = np.zeros_like(solid, dtype=bool)
    out = idx.copy()
    for y in range(h):
        for x in range(w):
            if solid[y, x] and not seen[y, x]:
                comp = []
                dq = deque([(y, x)])
                seen[y, x] = True
                while dq:
                    cy, cx = dq.popleft()
                    comp.append((cy, cx))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            dq.append((ny, nx))
                if len(comp) < min_island:
                    for cy, cx in comp:
                        out[cy, cx] = -1
    for _ in range(fill_holes):
        holes = []
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if out[y, x] < 0:
                    nb = [out[y - 1, x], out[y + 1, x], out[y, x - 1], out[y, x + 1]]
                    if all(v >= 0 for v in nb):
                        holes.append((y, x))
        if not holes:
            break
        for y, x in holes:
            nb = [out[y - 1, x], out[y + 1, x], out[y, x - 1], out[y, x + 1]]
            out[y, x] = Counter(nb).most_common(1)[0][0]
    return out


# ---------------------------------------------------------------- 5. 抖动


def bayer4() -> np.ndarray:
    return np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                    dtype=np.float64) / 16.0


def apply_dither(idx: np.ndarray, pal: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """有序抖动：仅在两个最接近色之间做阈值偏移，强度很轻。"""
    h, w = idx.shape
    plab = srgb_to_lab(pal)
    out = idx.copy()
    bay = bayer4()
    for y in range(h):
        for x in range(w):
            c = out[y, x]
            if c < 0:
                continue
            d = ((plab - plab[c]) ** 2).sum(-1)
            d[c] = np.inf
            j = int(np.argmin(d))
            thr = (bay[y % 4, x % 4] - 0.5) * strength
            if thr > 0.25 and plab[j][0] < plab[c][0]:
                out[y, x] = j
    return out


# ---------------------------------------------------------------- 6. 描边


def pick_outline_index(idx: np.ndarray, pal: np.ndarray, min_share: float = 0.02) -> int:
    """选描边色：在占比够高的色里取最暗的，避免把罕见的眼睛纯黑当描边。"""
    solid = idx[idx >= 0]
    lum = pal @ np.array([0.2126, 0.7152, 0.0722])
    if len(solid) == 0:
        return int(np.argmin(lum))
    counts = np.bincount(solid, minlength=len(pal))
    share = counts / counts.sum()
    cand = [i for i in range(len(pal)) if share[i] >= min_share]
    if not cand:
        return int(np.argmin(lum))
    return int(min(cand, key=lambda i: lum[i]))


def pick_or_add_outline_color(idx: np.ndarray, pal: np.ndarray,
                              darken: float = 0.30, max_merge_de: float = 18.0
                              ) -> tuple[np.ndarray, int]:
    """描边色 = 主体主色在 Lab 空间压到很暗（保留色相），色板里没有就新增一条。"""
    solid = idx[idx >= 0]
    lum = pal @ np.array([0.2126, 0.7152, 0.0722])
    if len(solid) == 0:
        return pal, int(np.argmin(lum))
    counts = np.bincount(solid, minlength=len(pal))
    dominant = int(np.argmax(counts))
    lab = srgb_to_lab(pal[dominant][None, :])[0]
    lab[0] = max(6.0, lab[0] * darken)
    target = lab_to_srgb(lab[None, :])[0]
    plab = srgb_to_lab(pal)
    d = np.sqrt(((plab - lab[None, :]) ** 2).sum(-1))
    best = int(np.argmin(d))
    if d[best] <= max_merge_de:
        return pal, best
    return np.vstack([pal, np.clip(target, 0, 1)]), len(pal)


def inner_outline_soft(idx: np.ndarray, pal: np.ndarray, darken: float = 0.45
                       ) -> tuple[np.ndarray, np.ndarray]:
    """内描边（软）：轮廓 1px 用本色的压暗版，亮边仍偏亮、暗边更暗。"""
    n = len(pal)
    lab = srgb_to_lab(pal)
    lab_d = lab.copy()
    lab_d[:, 0] = np.maximum(4.0, lab[:, 0] * darken)
    pal_ext = np.vstack([pal, np.clip(lab_to_srgb(lab_d), 0, 1)])

    out = idx.copy()
    solid = idx >= 0
    h, w = idx.shape
    mask = np.zeros_like(solid)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        mask |= np.roll(solid, (dy, dx), axis=(0, 1)) & solid
    ys, xs = np.where(mask & solid)
    for y, x in zip(ys, xs):
        if y in (0, h - 1) or x in (0, w - 1) or not (
                solid[y - 1, x] and solid[y + 1, x] and solid[y, x - 1] and solid[y, x + 1]):
            out[y, x] = n + int(idx[y, x])
    return out, pal_ext


def inner_outline(idx: np.ndarray, color_index: int) -> np.ndarray:
    """内描边（硬）：把轮廓最外一圈像素换成指定描边色（尺寸不变，1px）。"""
    out = idx.copy()
    solid = idx >= 0
    h, w = idx.shape
    for y in range(h):
        for x in range(w):
            if not solid[y, x]:
                continue
            edge = False
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if not (0 <= ny < h and 0 <= nx < w) or not solid[ny, nx]:
                    edge = True
                    break
            if edge:
                out[y, x] = color_index
    return out


def add_outline(idx: np.ndarray, pal: np.ndarray, color_index: int | None = None
                ) -> tuple[np.ndarray, np.ndarray, int]:
    """向外扩 1px 描边。返回 (新索引图, 新色板, 描边色号)。"""
    h, w = idx.shape
    if color_index is None:
        color_index = pick_outline_index(idx, pal)
    out = np.full((h + 2, w + 2), -1, dtype=np.int32)
    out[1:h + 1, 1:w + 1] = idx
    solid = out >= 0
    ring = np.zeros_like(solid)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ring |= np.roll(solid, (dy, dx), axis=(0, 1))
    ring &= ~solid
    out[ring] = color_index
    return out, pal, color_index


def compact_palette(idx: np.ndarray, pal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """丢掉没用的色号，按使用频次重排（确定性）。"""
    solid = idx[idx >= 0]
    if len(solid) == 0:
        return idx, pal
    counts = np.bincount(solid, minlength=len(pal))
    used = [i for i in range(len(pal)) if counts[i] > 0]
    used.sort(key=lambda i: (-counts[i], i))
    remap = np.full(len(pal), -1, dtype=np.int32)
    for new_i, old_i in enumerate(used):
        remap[old_i] = new_i
    out = np.full(idx.shape, -1, dtype=np.int32)
    solid_mask = idx >= 0
    out[solid_mask] = remap[idx[solid_mask]]
    return out, pal[used]


# ---------------------------------------------------------------- 7. 输出


def fill_rim_band(idx: np.ndarray, pal: np.ndarray, depth: int = 5,
                  lum_min: float = 0.90, sat_max: float = 0.12
                  ) -> tuple[np.ndarray, str]:
    """把轮廓内侧那条"近白色带"用旁边真实的颜色填掉（不是删掉）。

    为什么填而不删：删了会在描边和身体之间留一圈透明缝，边缘变毛糙、像被啃过。
    填成相邻色之后，白边消失、轮廓连贯：
      - 贴着深色描边的白边 → 变成描边的一部分（描边加粗，更像像素画）
      - 贴着身体的白边 → 变成身体色
    """
    solid = idx >= 0
    if not solid.any():
        return idx, "empty"
    mx = pal.max(axis=-1)
    mn = pal.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    # 阈值放宽说明：模型常在角色外缘画一圈**淡蓝/淡暖的柔光**（亮度 0.95、饱和 0.15 左右），
    # 原来的 0.90/0.12 判不出来，这些像素量化后会被映射成色板里的强色（如项圈的青蓝），
    # 结果角色外面套了一圈青蓝色描边。放宽后它们会被填成相邻色。
    bright = (mx >= lum_min) & (sat <= sat_max)
    if not bright.any():
        return idx, "no bright rim color"
    bright_ids = {i for i in range(len(pal)) if bright[i]}

    # 距轮廓 depth 以内的前景像素
    near = np.zeros_like(solid)
    band = _erode(solid, 1) & ~_erode(solid, 2)   # 第二圈（第一圈通常是描边本身）
    near |= band
    for _ in range(depth - 1):
        band = _dilate(band, 1) & solid & ~near
        near |= band

    cand = np.isin(idx, list(bright_ids)) & near
    n0 = int(cand.sum())
    if n0 == 0:
        return idx, "no rim band"
    out = idx.copy()
    filled = np.zeros_like(cand)
    work = cand.copy()
    for _ in range(depth + 2):
        if not work.any():
            break
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nb = np.roll(out, (dy, dx), axis=(0, 1))
            nb_ok = np.roll(solid & ~cand, (dy, dx), axis=(0, 1)) & (nb >= 0)
            take = work & nb_ok
            if take.any():
                out[take] = nb[take]
                filled |= take
                work &= ~take
    return out, f"filled rim band {int(filled.sum())}/{n0} px"


def strip_rim_band(idx: np.ndarray, pal: np.ndarray, depth: int = 4,
                   lum_min: float = 0.90, sat_max: float = 0.12
                   ) -> tuple[np.ndarray, str]:
    """删掉轮廓内侧那条"近白色带"（SDXL 给角色画的白边）。

    它有两个特征：① 很亮、几乎无色；② 紧贴轮廓、只有 2–3 px 宽。
    眼睛高光虽然也很亮，但它在角色内部深处，不在轮廓内侧 → 不会被删。
    """
    solid = idx >= 0
    if not solid.any():
        return idx, "empty"
    h, w = idx.shape
    # 距轮廓 depth 以内的前景像素
    near = np.zeros_like(solid)
    band = solid & ~_erode(solid, 1)      # 最外一圈
    near |= band
    for _ in range(depth - 1):
        band = _dilate(band, 1) & solid & ~near
        near |= band
    mx = pal.max(axis=-1)
    mn = pal.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    bright = (mx >= lum_min) & (sat <= sat_max)
    if not bright.any():
        return idx, "no bright rim color"
    bright_idx = {i for i in range(len(pal)) if bright[i]}
    remove = np.isin(idx, list(bright_idx)) & near
    n = int(remove.sum())
    if n == 0:
        return idx, "no rim band"
    out = idx.copy()
    out[remove] = -1
    return out, f"stripped rim band {n} px"


def drop_neutral_grey(idx: np.ndarray, pal: np.ndarray, sat_max: float = 0.13,
                      lum_lo: float = 0.28, lum_hi: float = 0.88,
                      bottom_only: bool = True, bottom_frac: float = 0.32
                      ) -> tuple[np.ndarray, str]:
    """删掉调色板里的"中性灰"——模型画的地面阴影基本都是它。

    和 drop_platform_color 的区别：不看位置，只看颜色。角色本身是彩色时，
    中性灰几乎只可能是阴影；换过锚色板之后这条特别管用（锚图自带灰）。
    """
    mx = pal.max(axis=-1)
    mn = pal.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    bad = [i for i in range(len(pal)) if sat[i] < sat_max and lum_lo < mx[i] < lum_hi]
    if not bad:
        return idx, "no neutral grey"
    out = idx.copy()
    m = np.isin(out, bad)
    if bottom_only:
        ys0, _ = np.where(out >= 0)
        if len(ys0):
            cut = int(ys0.max()) - int((ys0.max() - ys0.min() + 1) * bottom_frac)
            mm = np.zeros_like(m)
            mm[cut:, :] = True
            m &= mm
    n = int(m.sum())
    if n == 0:
        return idx, "no neutral grey px"
    out[m] = -1
    return out, f"dropped neutral grey {n} px"


def drop_shadow_colors(idx: np.ndarray, pal: np.ndarray, sat_max: float = 0.22,
                       lum_max: float = 0.94, bottom_frac: float = 0.40
                       ) -> tuple[np.ndarray, str]:
    """删掉"只在底部出现、且发灰/发蓝的浅色"——带色偏的地面阴影。

    有些阴影不是纯灰，而是被角色配色带偏的浅蓝/浅紫（实测 192,201,227）。
    判据加位置约束：这个颜色**只在画面底部 40%** 出现才算阴影，
    所以角色身上的浅色（肚皮、高光）不会被误删。
    """
    solid = idx >= 0
    ys, _ = np.where(solid)
    if len(ys) == 0:
        return idx, 'empty'
    y_top, y_bot = int(ys.min()), int(ys.max())
    cutoff = y_bot - int((y_bot - y_top + 1) * bottom_frac)
    mx = pal.max(axis=-1)
    mn = pal.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    out = idx.copy()
    removed = 0
    for ci in range(len(pal)):
        if sat[ci] >= sat_max or mx[ci] >= lum_max:
            continue
        yy, xx = np.where(out == ci)
        if len(yy) == 0:
            continue
        if yy.min() >= cutoff:
            out[yy, xx] = -1
            removed += len(yy)
    return out, (f"dropped shadow color {removed} px" if removed else 'none')


def trim_shadow_below_feet(idx: np.ndarray, pal: np.ndarray, sat_foot: float = 0.35,
                           sat_shadow: float = 0.28) -> tuple[np.ndarray, str]:
    """按"脚底线"清阴影：脚是最下面一行"有彩色"的像素，脚线以下的低饱和像素一律算影子。

    为什么不按颜色删：阴影的颜色可能和眼睛/高光撞色（实测 192,201,227 眼睛也在用），
    按颜色删会把眼睛一起删掉。按"脚线以下 + 低饱和"这个空间规则就安全。
    """
    solid = idx >= 0
    ys, xs = np.where(solid)
    if len(ys) == 0:
        return idx, 'empty'
    mx = pal.max(axis=-1)
    mn = pal.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    sat_map = np.where(solid, sat[np.clip(idx, 0, len(pal) - 1)], 0.0)
    rows = np.where((solid & (sat_map > sat_foot)).any(axis=1))[0]
    if len(rows) == 0:
        return idx, 'no chromatic row'
    foot_y = int(rows.max())
    out = idx.copy()
    # 规则收紧：只处理"脚线以下"，以及"脚线附近且贴着轮廓边缘"的低饱和像素。
    # 之前的"底部 22% + 离彩色像素远"会把肚皮一起吃掉（实测吃出 7965px 和一个洞，
    # 描边绕着那个洞画就成了一个白碗）。
    trans = ~solid
    edge = np.zeros_like(solid)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        edge |= solid & np.roll(trans, (dy, dx), axis=(0, 1))
    low = solid & (sat_map < sat_shadow)
    below = np.zeros_like(solid)
    if foot_y + 1 < solid.shape[0]:
        below[foot_y + 1:, :] = True
    near_foot = np.zeros_like(solid)
    near_foot[max(0, foot_y - 1):foot_y + 1, :] = True
    kill = (below | (near_foot & edge)) & low
    n = int(kill.sum())
    if n:
        out[kill] = -1
    return out, (f'trimmed shadow near feet {n} px' if n else 'none')


def keep_main_component(idx: np.ndarray, min_ratio: float = 0.02) -> tuple[np.ndarray, str]:
    """只保留主体：把远离主体、面积很小的碎块（模型随手画的噪点/文字）删掉。"""
    solid = idx >= 0
    if not solid.any():
        return idx, 'empty'
    h, w = idx.shape
    seen = np.zeros_like(solid, dtype=bool)
    comps = []
    for y0 in range(h):
        for x0 in range(w):
            if not solid[y0, x0] or seen[y0, x0]:
                continue
            dq = deque([(y0, x0)])
            seen[y0, x0] = True
            cells = []
            while dq:
                cy, cx = dq.popleft()
                cells.append((cy, cx))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        dq.append((ny, nx))
            comps.append(cells)
    if len(comps) <= 1:
        return idx, 'single component'
    comps.sort(key=len, reverse=True)
    big = comps[0]
    by0 = min(c[0] for c in big); by1 = max(c[0] for c in big)
    bx0 = min(c[1] for c in big); bx1 = max(c[1] for c in big)
    out = idx.copy()
    dropped = 0
    for cells in comps[1:]:
        cy0 = min(c[0] for c in cells); cy1 = max(c[0] for c in cells)
        cx0 = min(c[1] for c in cells); cx1 = max(c[1] for c in cells)
        area_ratio = len(cells) / len(big)
        # 与主体包围盒相交（且不是细长横条）→ 认为是身体的一部分
        overlap = not (cy1 < by0 or cy0 > by1 or cx1 < bx0 or cx0 > bx1)
        thin = (cy1 - cy0 + 1) < (by1 - by0 + 1) * 0.12
        if area_ratio >= min_ratio or (overlap and not thin):
            continue
        for cy, cx in cells:
            out[cy, cx] = -1
        dropped += len(cells)
    return out, (f'dropped {dropped} stray px' if dropped else 'no stray')


def crop_to_content(idx: np.ndarray) -> np.ndarray:
    ys, xs = np.where(idx >= 0)
    if len(ys) == 0:
        return idx
    return idx[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def mode_downsample(idx: np.ndarray, factor: int) -> np.ndarray:
    """块内取众数色号（忽略 -1，但 -1 占多数则整块透明）。假像素源用它最稳。"""
    h, w = idx.shape
    hh, ww = max(1, h // factor), max(1, w // factor)
    out = np.full((hh, ww), -1, dtype=np.int32)
    for by in range(hh):
        for bx in range(ww):
            blk = idx[by * factor:(by + 1) * factor, bx * factor:(bx + 1) * factor]
            vals = blk[blk >= 0]
            if len(vals) * 2 < blk.size:
                continue
            out[by, bx] = int(np.bincount(vals, minlength=1).argmax())
    return out


def _erode(m: np.ndarray, steps: int) -> np.ndarray:
    out = m.copy()
    for _ in range(steps):
        e = out.copy()
        e[1:, :] &= out[:-1, :]
        e[:-1, :] &= out[1:, :]
        e[:, 1:] &= out[:, :-1]
        e[:, :-1] &= out[:, 1:]
        e[0, :] = False
        e[-1, :] = False
        e[:, 0] = False
        e[:, -1] = False
        out = e
    return out


def _dilate(m: np.ndarray, steps: int) -> np.ndarray:
    out = m.copy()
    for _ in range(steps):
        d = out.copy()
        d[1:, :] |= out[:-1, :]
        d[:-1, :] |= out[1:, :]
        d[:, 1:] |= out[:, :-1]
        d[:, :-1] |= out[:, 1:]
        out = d
    return out


def strip_thin_bg_bands(rgb: np.ndarray, mask: np.ndarray, bg_color: np.ndarray,
                        tol: float = 34.0, thickness: int = 9) -> tuple[np.ndarray, str]:
    """删掉"细长的近背景色带"——模型给角色画的内圈白边属于这一类。

    实测 SDXL 会在角色轮廓内侧再画一条 2–3 格的近白色带（≈252,251,251），
    它被深色描边包着、碰不到背景，所以"从背景往里剥"剥不掉。
    这里换个判据：近背景色 + **够细**（形态学开运算后消失）就删；
    眼睛高光、白肚皮这种"块状"的白色够厚，开运算后还在，不会被误删。
    """
    bg = np.asarray(bg_color, dtype=float)
    near = mask & (np.sqrt(((rgb - bg) ** 2).sum(axis=-1)) < tol)
    if not near.any():
        return mask, "no near-bg band"
    r = max(1, thickness // 2)
    core = _erode(near, r)          # 够厚的部分
    thick = _dilate(core, r) & near  # 还原成块
    thin = near & ~thick
    n = int(thin.sum())
    if n == 0:
        return mask, "no thin band"
    return mask & ~thin, f"stripped thin bg band {n} px"


def strip_bg_halo(rgb: np.ndarray, mask: np.ndarray, bg_color: np.ndarray,
                  tol: float = 34.0, max_passes: int = 16,
                  pale_tol_lum: float = 0.86, pale_tol_sat: float = 0.30
                  ) -> tuple[np.ndarray, str]:
    """剥掉模型给角色画的"白色/近背景色描边"。

    实测：SDXL 常在角色外围画一圈 3px 的近白色边（≈252,251,251），量化后变成一条白带，
    我们的深色描边又包在它外面 → 视觉上就是"白边"，而且每帧强度不同。

    做法：从背景往内逐层剥——凡是「贴着背景」且「颜色离背景色很近」的前景像素，判为背景。
    只剥贴背景的那些，所以角色内部的白色（眼白、高光）不会被误伤。
    """
    bg = np.asarray(bg_color, dtype=float)
    out = mask.copy()
    total = 0
    for _ in range(max_passes):
        trans = ~out
        near_bg = np.sqrt(((rgb - bg) ** 2).sum(axis=-1)) < tol
        touch = np.zeros_like(out)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            touch |= trans & np.roll(out & near_bg, (dy, dx), axis=(0, 1))
        # 注意：roll 的方向决定"谁贴谁"，这里两种方向都试，保证不漏
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            touch |= trans & np.roll(out, (dy, dx), axis=(0, 1)) & near_bg
        stripe = out & near_bg & touch
        n = int(stripe.sum())
        if n == 0:
            break
        out &= ~stripe
        total += n
    return out, (f"stripped bg halo {total} px" if total else "no halo")


def limit_tones_per_family(idx: np.ndarray, pal: np.ndarray, max_tones: int = 4,
                          hue_bucket: int = 30, sat_floor: float = 0.12
                          ) -> tuple[np.ndarray, str]:
    """每个色系最多保留 3 档明度 —— 星露谷/经典像素画的用色方式。

    问题：扩散图会给同一个材质铺 5–6 个相近色阶（阴影/反光/污渍），
    量化后变成一块块看不出结构的脏色。
    做法：按色相分桶（默认 30°一桶），桶里颜色按亮度排序、按使用量加权，
    超过 max_tones 就把次要的并到最近的保留色上。
    低饱和色（描边、灰）和颜色数 ≤3 的桶不动。
    """
    import colorsys
    solid = idx >= 0
    if not solid.any():
        return idx, "empty"
    n = len(pal)
    cnt = np.bincount(idx[solid], minlength=n).astype(float)

    fam = {}
    for ci in range(n):
        r, g, b = pal[ci]
        h, s, v = colorsys.rgb_to_hsv(float(r), float(g), float(b))
        if s < sat_floor or v < 0.16:
            key = ("neutral", 0)
        else:
            key = ("h", int(h * 360 // hue_bucket))
        fam.setdefault(key, []).append(ci)

    out = idx.copy()
    merged = 0
    for key, ids in fam.items():
        if len(ids) <= max_tones:
            continue
        # 按亮度排序，取使用量最高的 max_tones 个做代表（兼顾明暗分布）
        ids_sorted = sorted(ids, key=lambda i: float(pal[i].max()))
        keep = set(ids_sorted[:1] + ids_sorted[-1:])           # 最暗 + 最亮必留
        rest = [i for i in ids_sorted[1:-1]]
        rest.sort(key=lambda i: -cnt[i])
        for i in rest[:max_tones - len(keep)]:
            keep.add(i)
        keep = sorted(keep)
        for ci in ids:
            if ci in keep:
                continue
            m = out == ci
            if not m.any():
                continue
            d = ((pal[keep] - pal[ci]) ** 2).sum(axis=-1)
            out[m] = keep[int(d.argmin())]
            merged += int(m.sum())
    return out, (f"tone-limit merged {merged} px" if merged else "tones ok")


def drop_bg_remnant(idx: np.ndarray, pal: np.ndarray, sat_max: float = 0.22,
                    lum_lo: float = 0.28, lum_hi: float = 0.97,
                    min_frac: float = 0.04) -> tuple[np.ndarray, str]:
    """清掉"背景残留"：贴着包围盒边缘的大块低饱和色。

    典型症状（实测）：史莱姆背后留了一块灰色矩形、蛇身下留了一片淡紫影子。
    这些色块和"角色的白肚皮"的区别是——**它们贴着包围盒的边**（因为本来是背景/地板），
    而肚皮在角色内部。所以判据是"够大 + 贴边"，不用颜色空间硬猜。
    """
    h, w = idx.shape          # 先把尺寸取出来（后面 flood 要用，之前漏了）
    solid = idx >= 0
    if not solid.any():
        return idx, "empty"
    ys, xs = np.where(solid)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    total = float(solid.sum())
    mx = pal.max(axis=-1)
    mn = pal.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    out = idx.copy()
    removed = 0
    for ci in range(len(pal)):
        ok_mid = sat[ci] < sat_max and lum_lo < mx[ci] < lum_hi
        # 极亮档（V≥0.90 且几乎无饱和）：实测带翼角色翅膀后面会留一片**近白**的残影，
        # 上一版只判 0.28~0.92，把它漏掉了。
        ok_light = sat[ci] < 0.16 and mx[ci] >= 0.88
        if not (ok_mid or ok_light):
            continue
        m = out == ci
        n = int(m.sum())
        # 极亮档更容易是"高光"而不是"背景"，门槛抬高一点，避免误删角色的白肚皮
        need = total * (min_frac * 2 if (sat[ci] < 0.10 and mx[ci] >= 0.90) else min_frac)
        if n < need:
            continue
        yy, xx = np.where(m)
        # 贴边：至少两个方向贴到包围盒边缘
        edges = 0
        if yy.min() <= y0 + 1 or yy.max() >= y1 - 1:
            edges += 1
        if xx.min() <= x0 + 1 or xx.max() >= x1 - 1:
            edges += 1
        # 大面积（>10%）的底色块只要**一个方向**贴边就够——
        # 实测带翼角色那片淡色底影只贴底边（左右被翅膀框住），要求两个方向会漏掉它。
        need_edges = 2
        if edges < need_edges:
            continue
        # 只删**贴边的那一块**，不要整色删——
        # 带翼角色的"翅膀后白影"和"奶油肚皮"是同一个色号，
        # 整色删会把肚皮也一起删掉（安全阀会撤销，结果白影留着）。
        keep_mask = np.zeros_like(solid)
        start = []
        for yy, xx in zip(*np.where(m)):
            if yy <= y0 + 1 or yy >= y1 - 1 or xx <= x0 + 1 or xx >= x1 - 1:
                start.append((yy, xx))
        if not start:
            continue
        from collections import deque as _dq
        visited = np.zeros_like(solid)
        dq = _dq()
        for sy, sx in start:
            if not visited[sy, sx]:
                visited[sy, sx] = True
                dq.append((sy, sx))
        while dq:
            cy, cx = dq.popleft()
            keep_mask[cy, cx] = True
            for dy2, dx2 in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy2, cx + dx2
                if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    dq.append((ny, nx))
        cnt_rm = int(keep_mask.sum())
        if cnt_rm <= 0:
            continue
        out[keep_mask] = -1
        removed += cnt_rm
    return out, (f"dropped bg remnant {removed} px" if removed else "no bg remnant")


def clean_outline(idx: np.ndarray, pal: np.ndarray) -> tuple[np.ndarray, str]:
    """把描边规整成"整齐 1px"。

    实测问题：调色板里那条最暗的深棕同时被用作**描边**和**身体暗部**，
    结果轮廓看起来忽粗忽细（四足兽实测描边像素 789，而边界只有 275）。
    做法：
      1) 算出真正的 1px 边界（不透明像素，4 邻域有空）；
      2) 边界像素统一刷成描边色；
      3) **内部**用了描边色的像素，改成最接近的非描边暗色（保留暗部结构，但不再像粗描边）。
    """
    solid = idx >= 0
    if not solid.any():
        return idx, "empty"
    h, w = idx.shape
    lum = pal @ np.array([0.2126, 0.7152, 0.0722])
    oi = int(np.argmin(lum))

    adj_empty = np.zeros_like(solid)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        sh = np.roll(solid, (dy, dx), axis=(0, 1))
        if dy == 1:
            sh[0, :] = False
        elif dy == -1:
            sh[-1, :] = False
        elif dx == 1:
            sh[:, 0] = False
        elif dx == -1:
            sh[:, -1] = False
        adj_empty |= ~sh & solid

    out = idx.copy()
    # 3) 先把内部误用描边色的像素改成其它暗色
    inner_outline = (out == oi) & ~adj_empty
    if inner_outline.any():
        others = [i for i in range(len(pal)) if i != oi]
        if others:
            # 选最接近的（亮度越接近越好）
            target = max(others, key=lambda i: lum[i])
            # 取所有非描边色里、比主体暗但比描边亮的中间色
            cand = [i for i in others if lum[i] < 0.55]
            if cand:
                target = max(cand, key=lambda i: lum[i])
            out[inner_outline] = target
    # 2) 边界统一成描边色
    out[adj_empty] = oi
    changed = int(((idx != out) & solid).sum())
    return out, f"outline cleaned {changed} px"


def smooth_silhouette(idx: np.ndarray, passes: int = 2) -> tuple[np.ndarray, str]:
    """轮廓平滑：去掉 1px 尖刺、填掉 1px 小洞。

    扩散图降采样后，边缘常带一圈随机毛刺（一个像素凸出来），
    放大看就是"锯齿+噪点"，很伤观感。像素画的轮廓应该是平滑的阶梯。

    做法（只动边界，不动内部色块）：
      1. **去尖刺**：不透明像素若在 8 邻域里只有 ≤1 个不透明邻居，删掉；
      2. **填小洞**：透明像素若 4 邻域全是实的，补上（取邻居颜色）。
    """
    out = idx.copy()
    h, w = idx.shape
    spikes = 0
    holes = 0
    for _ in range(passes):
        solid = out >= 0
        # 1) 去尖刺
        nb = np.zeros((h, w), dtype=np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb += np.roll(np.roll(solid, dy, axis=0), dx, axis=1).astype(np.int32)
        spike = solid & (nb <= 1)
        if spike.any():
            spikes += int(spike.sum())
            out[spike] = -1
        # 2) 填小洞
        solid = out >= 0
        up = np.roll(solid, 1, axis=0)
        dn = np.roll(solid, -1, axis=0)
        lf = np.roll(solid, 1, axis=1)
        rt = np.roll(solid, -1, axis=1)
        hole = (~solid) & up & dn & lf & rt
        hole[0, :] = False
        hole[-1, :] = False
        hole[:, 0] = False
        hole[:, -1] = False
        ys, xs = np.where(hole)
        for y, x in zip(ys, xs):
            out[y, x] = out[y - 1, x]
            holes += 1
    return out, f"smooth silhouette: -{spikes} spikes, +{holes} holes"


def despeckle(idx: np.ndarray, passes: int = 1, min_ratio: float = 0.55
              ) -> tuple[np.ndarray, str]:
    """去斑点：把 3×3 邻域里的"少数派"像素换成邻居的众数。

    量化/合并色阶之后经常出现零散单像素（像噪点/抖动），
    像素画里这种碎点是脏，不是风格。只替换明显是少数派的像素，边缘不受影响。
    """
    out = idx.copy()
    h, w = idx.shape
    changed = 0
    for _ in range(passes):
        src = out.copy()
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                v = src[y, x]
                if v < 0:
                    continue
                neigh = src[y-1:y+2, x-1:x+2].ravel()
                neigh = neigh[neigh >= 0]
                if len(neigh) < 6:
                    continue
                vals, cnts = np.unique(neigh, return_counts=True)
                k = int(np.argmax(cnts))
                if vals[k] != v and cnts[k] / len(neigh) >= min_ratio:
                    out[y, x] = vals[k]
                    changed += 1
    return out, (f"despeckle {changed} px" if changed else "clean")


def harmonize_palette(idx: np.ndarray, pal: np.ndarray, v_max: float = 0.90,
                      s_max: float = 0.86, v_min: float = 0.18,
                      merge_de: float = 9.0) -> tuple[np.ndarray, np.ndarray, str]:
    """调色板整形：压掉过曝/过饱和，把描边改成"主色的暗版"。

    扩散图出来的色板常见三个毛病（实测）：主色 V=0.97 S=0.97（刺眼）、
    描边是紫红（和主色不是一个色系）、还有两条几乎一样的中间色。
    星露谷那类像素画的规律是：最亮 V≈0.88、主色 S≈0.75–0.85、描边是同色系的暗版。
    """
    import colorsys
    solid = idx >= 0
    if not solid.any() or len(pal) == 0:
        return idx, pal, "empty"
    cnt = np.bincount(idx[solid], minlength=len(pal)).astype(float)
    hsv = np.array([colorsys.rgb_to_hsv(*[float(c) for c in p]) for p in pal])
    # 主色（按像素量加权、只算有饱和度的）
    mask = (hsv[:, 1] > 0.20) & (cnt > 0)
    if mask.any():
        w = cnt[mask]
        ang = hsv[mask, 0] * 2 * np.pi
        dom_h = (np.arctan2((np.sin(ang) * w).sum(), (np.cos(ang) * w).sum())
                 / (2 * np.pi)) % 1.0
    else:
        dom_h = 0.0

    new = hsv.copy()
    # 1) 压亮度/饱和度
    new[:, 2] = np.clip(new[:, 2], v_min, v_max)
    new[:, 1] = np.clip(new[:, 1], 0.0, s_max)
    # 2) 描边（最暗那条）改成主色的暗版：色相往主色拉 65%，饱和度降到 0.55
    lum = pal @ np.array([0.2126, 0.7152, 0.0722])
    oi = int(np.argmin(lum))
    if new[oi, 1] > 0.25:
        dh = (dom_h - new[oi, 0] + 0.5) % 1.0 - 0.5
        new[oi, 0] = (new[oi, 0] + dh * 0.65) % 1.0
        new[oi, 1] = min(new[oi, 1], 0.55)
        new[oi, 2] = min(new[oi, 2], 0.26)
    out_pal = np.array([colorsys.hsv_to_rgb(*[float(v) for v in row]) for row in new])
    out_pal = np.clip(out_pal, 0.0, 1.0)
    # 3) 合并几乎一样的颜色
    keep, merged_map = [], np.zeros(len(out_pal), dtype=np.int32)
    for i in range(len(out_pal)):
        if cnt[i] <= 0:
            merged_map[i] = keep[0] if keep else i
            continue
        d = [np.sqrt(((out_pal[i] - out_pal[k]) ** 2).sum()) for k in keep]
        if d and min(d) < merge_de / 100.0:
            merged_map[i] = keep[int(np.argmin(d))]
        else:
            merged_map[i] = i
            keep.append(i)
    if not keep:
        return idx, pal, "empty"
    out_idx = np.where(idx >= 0, merged_map[np.clip(idx, 0, len(pal) - 1)], -1)
    # 手动压紧：只留下真正用到的颜色，索引重排
    used = [c for c in np.unique(out_idx) if c >= 0]
    remap = {int(c): k for k, c in enumerate(used)}
    final_pal = out_pal[[int(c) for c in used]]
    final_idx = np.full_like(out_idx, -1)
    for c, k in remap.items():
        final_idx[out_idx == c] = k
    return final_idx, final_pal, f"harmonized ({len(pal)}→{len(final_pal)} 色)"


def clean_dirty_colors(idx: np.ndarray, pal: np.ndarray, max_frac: float = 0.10,
                       sat_max: float = 0.13, lum_lo: float = 0.30,
                       lum_hi: float = 0.80) -> tuple[np.ndarray, str]:
    """把"脏色"像素并到最近的干净色上。

    脏色 = 低饱和 + 中等亮度（灰、青灰这类），而且是**少数派**（占用 < max_frac）。
    暗的（描边）和亮的（高光）不算脏；主体本身就是灰的也不算（占比会超阈值）。
    """
    solid = idx >= 0
    if not solid.any():
        return idx, "empty"
    cnt = np.bincount(idx[solid], minlength=len(pal)).astype(float)
    total = max(1.0, cnt.sum())
    mx = pal.max(axis=-1)
    mn = pal.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    dirty = (sat < sat_max) & (mx > lum_lo) & (mx < lum_hi) & (cnt / total < max_frac)
    if not dirty.any():
        return idx, "no dirty color"
    clean = ~dirty
    if clean.sum() == 0:
        return idx, "all dirty, skipped"
    out = idx.copy()
    clean_ids = np.where(clean)[0]
    for ci in np.where(dirty)[0]:
        m = out == ci
        if not m.any():
            continue
        d = ((pal[clean_ids] - pal[ci]) ** 2).sum(axis=-1)
        out[m] = int(clean_ids[int(d.argmin())])
    n = int((idx != out).sum())
    return out, f"merged dirty colors {n} px"


def pixelize_frames(items, grid_w: int, grid_h: int, n_colors: int = 32,
                    outline: bool = True, outline_mode: str = "outer",
                    foot_margin: int = 1, verbose: bool = True,
                    palette_from=None, palette_colors: int = 0,
                    drop_cold_pale: bool = True, harmonize: bool = True):
    """多帧统一处理：共用色板、共用缩放、按"脚底中心"对齐 → 动画不抖不跳。

    items: [(image, tag), ...] 或 [path, ...]
    返回 list[dict]，每个含 index/palette/log/png。

    为什么要统一：逐帧各自 crop+缩放+居中，会导致大帧小帧位置/大小都不同，
    播放起来就是"乱跳"。这里改成：
      1) 每帧先各自降采样到原生网格（尺寸一样）；
      2) 所有帧共用一个缩放系数（按并集包围盒算），谁都不单独放大缩小；
      3) 用"脚底中心"（最底一行的水平中点）定位到固定锚点。
    """
    # ---- 实现说明（2026-11-26 重写）----
    # 旧实现：每帧先 pixelize(outline=False)，再做一长串自定义清理
    # （limit_tones → despeckle → harmonize → 自己描边 → smooth …）。
    # 实测这条链会把 16 色压成 8 色，并把**外缘那一圈抗锯齿灰**映射成色板里最接近的
    # 强色——小狗项圈的青蓝因此扩散成"整圈青蓝描边"（青色像素 49 → 729）。
    #
    # 新实现：每帧直接跑**单图路径** pixelize(outline=True)，也就是界面「生成」按钮
    # 用的同一条链（那条链是回归验证过的）；然后只做两件事：
    #   1. 把各帧色号重映射到首帧共用色板（帧间颜色不漂）
    #   2. 按"脚底中心"对齐到同一画布
    # 实测：青色 729 → 49（恢复正常），色数 8 → 25，观感与单图一致。

    items = list(items)
    prepared = []
    for it in items:
        if isinstance(it, (tuple, list)):
            img, tag = it
        else:
            img, tag = Image.open(it), os.path.splitext(os.path.basename(str(it)))[0]
        res = pixelize(img, grid_w, grid_h, n_colors=n_colors, outline=True,
                       outline_mode=outline_mode, auto_block=True,
                       pre_quantize=True, fit=False, verbose=False)
        prepared.append((tag, res))
    if not prepared:
        return []

    # 共用色板：默认首帧；给了 palette_from（角色锚）就用锚的
    pal = prepared[0][1]["palette"]
    if palette_from:
        try:
            anchor_img = (palette_from if not isinstance(palette_from, str)
                          else Image.open(palette_from))
            ares = pixelize(anchor_img, grid_w, grid_h, n_colors=n_colors,
                            outline=True, auto_block=True, pre_quantize=True,
                            fit=False, verbose=False)
            pal = ares["palette"]
            if palette_colors and len(pal) > palette_colors:
                pal = pal[:palette_colors]
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 锚色板提取失败，退回首帧色板：{e}")

    out = []
    for tag, res in prepared:
        idx = res["index"]
        pal_i = res["palette"]
        if pal_i.shape != pal.shape or not np.array_equal(pal_i, pal):
            d = ((pal_i[:, None, :] - pal[None, :, :]) ** 2).sum(axis=-1)
            remap = d.argmin(axis=1).astype(np.int32)
            solid = idx >= 0
            idx = np.where(solid, remap[np.clip(idx, 0, len(pal_i) - 1)], -1)

        ys, xs = np.where(idx >= 0)
        if len(ys) == 0:
            out.append({"index": np.full((grid_h, grid_w), -1, np.int32),
                        "palette": pal, "log": res["log"], "tag": tag})
            continue

        crop = idx[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        ch, cw = crop.shape
        max_w = grid_w - 2
        max_h = grid_h - 2 - foot_margin
        if cw > max_w or ch > max_h:
            f = min(max_w / cw, max_h / ch)
            nw, nh = max(1, int(round(cw * f))), max(1, int(round(ch * f)))
            yi = (np.arange(nh) * (ch / nh)).astype(int).clip(0, ch - 1)
            xi = (np.arange(nw) * (cw / nw)).astype(int).clip(0, cw - 1)
            crop = crop[np.ix_(yi, xi)]
            ch, cw = crop.shape

        bottom = np.where(crop[-1] >= 0)[0]
        foot_cx = (bottom.min() + bottom.max()) / 2 if len(bottom) else cw / 2
        canvas = np.full((grid_h, grid_w), -1, np.int32)
        x0 = int(round(grid_w / 2 - foot_cx))
        x0 = max(1, min(grid_w - cw - 1, x0))
        y0 = max(1, grid_h - foot_margin - ch)
        canvas[y0:y0 + ch, x0:x0 + cw] = crop
        out.append({"index": canvas, "palette": pal, "log": res["log"], "tag": tag})
    return out


def place_in_frame(idx: np.ndarray, bw: int, bh: int, align: str = "bottom") -> np.ndarray:
    """把 sprite 摆进固定画板，水平居中；bottom=底对齐并留 1px 边距。"""
    ch, cw = idx.shape
    if cw > bw or ch > bh:
        raise ValueError(f"sprite {cw}x{ch} 大于画板 {bw}x{bh}")
    out = np.full((bh, bw), -1, dtype=np.int32)
    x0 = (bw - cw) // 2
    if align == "bottom":
        y0 = max(0, bh - ch - 1)
    elif align == "top":
        y0 = min(1, max(0, bh - ch))
    else:
        y0 = (bh - ch) // 2
    out[y0:y0 + ch, x0:x0 + cw] = idx
    return out


def rgba_to_index(img: "Image.Image"):
    """把一张索引色 PNG 还原成 (idx, pal)，供变形动画使用。"""
    im = img.convert("RGBA")
    a = np.asarray(im)
    colors = {}
    idx = np.full((a.shape[0], a.shape[1]), -1, dtype=np.int32)
    for y in range(a.shape[0]):
        row = a[y]
        for x in range(a.shape[1]):
            if row[x, 3] < 128:
                continue
            key = (int(row[x, 0]), int(row[x, 1]), int(row[x, 2]))
            ci = colors.get(key)
            if ci is None:
                ci = len(colors)
                colors[key] = ci
            idx[y, x] = ci
    pal = np.array([[c / 255.0 for c in k] for k in colors], dtype=np.float64)
    return idx, pal


def idx_to_rgba(idx: np.ndarray, pal: np.ndarray) -> Image.Image:
    h, w = idx.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    solid = idx >= 0
    if solid.any():
        c = np.clip(pal[np.clip(idx, 0, len(pal) - 1)] * 255, 0, 255).astype(np.uint8)
        rgba[solid, :3] = c[solid]
        rgba[solid, 3] = 255
    return Image.fromarray(rgba, "RGBA")


def checker_bg(w: int, h: int, s: int = 4) -> Image.Image:
    a = np.zeros((h, w, 3), dtype=np.uint8) + 255
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((yy // s) + (xx // s)) % 2 == 0
    a[m] = 205
    return Image.fromarray(a, "RGB").convert("RGBA")


def upscale_preview(idx: np.ndarray, pal: np.ndarray, factor: int) -> Image.Image:
    im = idx_to_rgba(idx, pal)
    h, w = idx.shape
    bg = checker_bg(w * factor, h * factor, max(2, factor // 2))
    fg = im.resize((w * factor, h * factor), Image.NEAREST)
    bg.alpha_composite(fg)
    return bg


def save_palette_gpl(pal: np.ndarray, path: str, name: str = "M0 palette") -> None:
    lines = ["GIMP Palette", f"Name: {name}", "Columns: 8", "#"]
    for i, c in enumerate(pal):
        r, g, b = (np.clip(c, 0, 1) * 255).round().astype(int)
        lines.append(f"{r:3d} {g:3d} {b:3d}\tidx{i}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- 主流程


def pixelize(img: Image.Image, grid_w: int, grid_h: int, n_colors: int = 32,
             block: int | None = None, outline: bool = True, dither: bool = False,
             dither_strength: float = 0.5, min_island: int = 4, align: str = "bottom",
             force_factor: int | None = None, outline_mode: str = "inner",
             downsample: str = "median", pre_quantize: bool = False,
             align_grid: bool = True, auto_block: bool = False,
             merge_min: int = 3, merge_de: float = 18.0,
             mode_pass: int = 1, mode_majority: int = 6,
             ramp: tuple[int, int] | None = None,
             force_palette: np.ndarray | None = None, drop_grey: bool = True,
             drop_bottom: bool = True, fit: bool = True, drop_neutral: bool = True,
             verbose: bool = True) -> dict:
    im = img.convert("RGBA")
    arr = np.asarray(im, dtype=np.float64) / 255.0
    alpha = arr[:, :, 3]

    log = {}
    if (alpha < 0.5).mean() > 0.02:
        mask = alpha >= 0.5
        bgdesc = f"alpha channel used (transparent {1 - mask.mean():.0%})"
        rgb_full = arr[:, :, :3]
    else:
        rgb_full = arr[:, :, :3]
        bgmask, bgdesc = detect_background(rgb_full)
        mask = ~bgmask
        # 剥掉模型画的"近背景色描边"（白边），必须在量化之前
        bg_color = rgb_full[bgmask].mean(axis=0) if bgmask.any() else np.ones(3)
        mask, hdesc = strip_bg_halo(rgb_full, mask, bg_color)
        mask, tdesc = strip_thin_bg_bands(rgb_full, mask, bg_color)
        bgdesc += " / " + hdesc + " / " + tdesc
        if drop_grey:
            mask, gdesc = drop_grey_ground(rgb_full, mask)
            mask, gdesc2 = clear_grey_runs(mask, rgb_full)
            bgdesc += " / " + gdesc + " / " + gdesc2
        rgb_full = rgb_full.copy()
        bgmask = bgmask | ~mask
        rgb_full[bgmask] = 1.0
    log["background"] = bgdesc

    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise RuntimeError("没有检测到前景内容")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb = rgb_full[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1]
    log["content_bbox"] = [int(x0), int(y0), int(x1), int(y1)]

    # 1) 块探测 + 降采样倍数
    orig_h, orig_w = rgb_full.shape[:2]
    k, kdet = detect_block(rgb)
    auto_factor = max(1, round(min(orig_w / grid_w, orig_h / grid_h)))
    if force_factor:
        factor = force_factor
    elif auto_block and k > 1:
        factor = k
    else:
        factor = auto_factor
    log["block_detect"] = kdet
    log["downsample_factor"] = factor
    log["factor_rule"] = ("force" if force_factor else
                          ("block(探测到的模型块)" if auto_block and k > 1 else "grid(原图/网格)"))
    log["block_vs_factor"] = ("对齐(1 输出像素 = 1 模型块)" if k == factor
                              else f"不对齐：模型块 {k}px / 降 {factor}x → "
                                   f"1 输出像素 ≈ {factor / max(1, k):.2f} 块")

    # 1.5) 网格偏移对齐
    if align_grid and factor > 1 and k > 1:
        oy, ox, gain = best_offset(rgb, factor)
        if oy or ox:
            rgb = rgb[oy:, ox:]
            m = m[oy:, ox:]
        log["grid_offset"] = [int(ox), int(oy), round(gain, 4)]
    else:
        log["grid_offset"] = "skipped"

    hh = max(1, rgb.shape[0] // factor)
    ww = max(1, rgb.shape[1] // factor)
    if downsample == "median":
        H, W = hh * factor, ww * factor
        a = rgb[:H, :W].reshape(hh, factor, ww, factor, 3)
        rgb_ds = np.median(a, axis=(1, 3))
        m_ds = m[:H, :W].reshape(hh, factor, ww, factor).mean(axis=(1, 3)) >= 0.5
    else:
        rgb_ds = np.asarray(Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
                            .resize((ww, hh), Image.BOX), dtype=np.float64) / 255.0
        m_ds = np.asarray(Image.fromarray((m.astype(np.uint8) * 255))
                          .resize((ww, hh), Image.BOX), dtype=np.uint8) >= 128
    log["downsampled"] = [int(ww), int(hh)]
    log["downsample_mode"] = downsample

    if force_palette is not None and len(force_palette) > 0:
        # 动画多帧共用首帧色板：硬保证调色板一致
        pal = np.asarray(force_palette, dtype=np.float64)
        if pre_quantize:
            idx = mode_downsample(quantize(rgb, m, pal), factor)
        else:
            idx = quantize(rgb_ds, m_ds, pal)
        log["order"] = "forced_palette（沿用指定色板）"
    elif pre_quantize:
        pal = extract_palette(rgb, m, n_colors)
        idx_full = quantize(rgb, m, pal)
        idx = mode_downsample(idx_full, factor)
        log["order"] = "pre_quantize（先量化→块内众数降采样）"
    else:
        pal = extract_palette(rgb_ds, m_ds, n_colors)
        idx = quantize(rgb_ds, m_ds, pal)
        log["order"] = "post_quantize（先降采样→再反提取色板量化）"
    log["palette_extracted"] = len(pal)

    # 3.5) 按「材质 × 明暗带」重建色阶（可选，模拟手绘有限色阶）
    if ramp:
        idx, pal, rlog = apply_ramp(idx, pal, k_materials=int(ramp[0]), bands=int(ramp[1]))
        log["ramp"] = rlog

    # 4) 清理
    idx = cleanup(idx, passes=2)
    # 4.1) 先清掉底部的灰底座/地面阴影——必须在"填边带"之前，
    #      否则阴影会被当成"贴着轮廓的浅色带"填成身体色，变成一条奶油色横杠
    if drop_bottom:
        idx, pdesc = drop_platform_color(idx, pal)
        log["platform_color"] = pdesc
        total = 0
        for _ in range(4):
            idx, bdesc = drop_bottom_grey(idx, pal)
            if "dropped" not in bdesc:
                break
            total += int(bdesc.split()[3])
        log["bottom_grey"] = f"dropped bottom grey {total} px" if total else "none"
    # 4.2) 剥掉轮廓内侧的"近背景色带状边"（SDXL 常画一圈白边，量化后成了一条白带）
    idx, rdesc = fill_rim_band(idx, pal)
    log["rim_band"] = rdesc
    # 4.3) 单张也要清：中性灰（地面阴影）+ 脚边阴影。多帧路径在像素化后另有一次，
    #      这里做一次是为了让「生成」出来的单张 sprite 同样干净。
    if drop_neutral:
        idx, ndesc = drop_neutral_grey(idx, pal)
        log["neutral_grey"] = ndesc
        idx, sdesc = trim_shadow_below_feet(idx, pal)
        log["shadow_trim"] = sdesc
    if merge_min >= 2 and pre_quantize:
        idx = merge_small_regions(idx, pal, min_px=merge_min, max_de=merge_de)
    if mode_pass and pre_quantize:
        # 同上：只对"假像素"源做，真网格源的小色块是作者画的
        idx = mode_filter(idx, min_majority=mode_majority, passes=mode_pass)
    idx = despeckle_alpha(idx, min_island=min_island)
    log["colors_used_after_cleanup"] = int(len(np.unique(idx[idx >= 0])))

    # 5) 抖动（默认关）
    if dither:
        idx = apply_dither(idx, pal, dither_strength)

    # 5.6) 去掉远离主体的碎块（模型爱在角落画噪点/文字）
    idx, mdesc = keep_main_component(idx)
    log["main_component"] = mdesc

    # 缩放进画板（保持长宽比，最近邻，不引入新色）
    crop = crop_to_content(idx)
    ch, cw = crop.shape
    max_w, max_h = grid_w - 2, grid_h - 2
    ratio = min(max_w / cw, max_h / ch)
    if fit and ratio < 1:
        nw = max(1, int(cw * ratio))
        nh = max(1, int(ch * ratio))
        ys2 = (np.arange(nh) * (ch / nh)).astype(int).clip(0, ch - 1)
        xs2 = (np.arange(nw) * (cw / nw)).astype(int).clip(0, cw - 1)
        crop = crop[np.ix_(ys2, xs2)]
        log["rescaled_to"] = [int(nw), int(nh)]

    # 6) 描边
    log["outline_mode"] = outline_mode if outline else "none"
    if outline and outline_mode == "inner":
        crop, pal = inner_outline_soft(crop, pal, 0.45)
        log["outline"] = "软内描边：轮廓 1px 取本色压暗 45%（保留色相）"
    elif outline and outline_mode == "outer":
        pal, oc = pick_or_add_outline_color(crop, pal)
        log["outline_index"] = oc
        log["outline_color"] = "#%02x%02x%02x" % tuple(int(v * 255) for v in pal[oc])
        crop, pal, oc = add_outline(crop, pal, oc)
        if fit and (crop.shape[0] > max_h or crop.shape[1] > max_w):
            log["outline_note"] = "描边后超出画板，二次缩放进画板"
            ch, cw = crop.shape
            ratio = min((grid_w - 2) / cw, (grid_h - 2) / ch)
            nw, nh = max(1, int(cw * ratio)), max(1, int(ch * ratio))
            ys2 = (np.arange(nh) * (ch / nh)).astype(int).clip(0, ch - 1)
            xs2 = (np.arange(nw) * (cw / nw)).astype(int).clip(0, cw - 1)
            crop = crop[np.ix_(ys2, xs2)]

    # 7) 网格对齐输出
    if fit:
        final = place_in_frame(crop, grid_w, grid_h, align=align)
    else:
        # 不缩放模式：直接返回内容本身（供多帧统一归一化，避免每帧各自缩放）
        final = crop
    final, pal = compact_palette(final, pal)
    log["final_grid"] = [int(grid_w), int(grid_h)]
    log["sprite_bbox_size"] = [int(crop.shape[1]), int(crop.shape[0])]
    log["palette_out"] = [f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
                          for r, g, b in pal]
    log["colors_in_final"] = int(len(np.unique(final[final >= 0])))

    if verbose:
        for key in ("background", "block_detect", "downsample_factor", "block_vs_factor",
                    "downsampled", "order", "palette_extracted", "colors_used_after_cleanup",
                    "sprite_bbox_size", "colors_in_final"):
            print(f"  {key}: {log.get(key)}")

    return {"index": final, "palette": pal, "log": log}


def main():
    ap = argparse.ArgumentParser(description="Pixelizer：像素化后处理")
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--grid", default="64x64", help="原生像素板 WxH")
    ap.add_argument("--colors", type=int, default=32)
    ap.add_argument("--block", type=int, default=None, help="强制降采样倍数")
    ap.add_argument("--no-outline", action="store_true")
    ap.add_argument("--outline-mode", default="inner", choices=["inner", "outer", "none"])
    ap.add_argument("--downsample", default="median", choices=["median", "box"])
    ap.add_argument("--pre-quantize", action="store_true")
    ap.add_argument("--auto-block", action="store_true")
    ap.add_argument("--ramp", default=None,
                    help="按材质×明暗带重建色阶，格式 KxB（如 5x3）")
    ap.add_argument("--palette-from", default=None,
                    help="沿用另一个结果的色板（传它的 *_px.json），动画多帧共用首帧色板")
    ap.add_argument("--dither", action="store_true")
    ap.add_argument("--align", default="bottom", choices=["bottom", "center", "top"])
    ap.add_argument("--preview-factor", type=int, default=8)
    args = ap.parse_args()

    gw, gh = (int(v) for v in args.grid.lower().split("x"))
    os.makedirs(args.outdir, exist_ok=True)
    img = Image.open(args.input)
    print(f"[{args.tag}] {args.input} {img.size} -> grid {gw}x{gh}, colors={args.colors}")
    ramp = None
    if args.ramp:
        k, b = args.ramp.lower().split("x")
        ramp = (int(k), int(b))
    force_pal = None
    if args.palette_from:
        with open(args.palette_from, encoding="utf-8") as f:
            meta = json.load(f)
        hexes = meta.get("palette") or (meta.get("log") or {}).get("palette_out") or []
        if not hexes:
            raise SystemExit("指定的 json 里没有色板")
        force_pal = np.array([[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)]
                              for h in hexes], dtype=np.float64) / 255.0
        print(f"  沿用色板：{len(force_pal)} 色（来自 {os.path.basename(args.palette_from)}）")
    res = pixelize(img, gw, gh, n_colors=args.colors, block=args.block,
                   outline=not args.no_outline, outline_mode=args.outline_mode,
                   dither=args.dither, align=args.align, downsample=args.downsample,
                   pre_quantize=args.pre_quantize, auto_block=args.auto_block, ramp=ramp,
                   force_palette=force_pal)
    idx, pal, log = res["index"], res["palette"], res["log"]

    png = os.path.join(args.outdir, f"{args.tag}.png")
    prev = os.path.join(args.outdir, f"{args.tag}_x{args.preview_factor}.png")
    gpl = os.path.join(args.outdir, f"{args.tag}.gpl")
    jsn = os.path.join(args.outdir, f"{args.tag}.json")

    idx_to_rgba(idx, pal).save(png)
    upscale_preview(idx, pal, args.preview_factor).save(prev)
    save_palette_gpl(pal, gpl, args.tag)
    with open(jsn, "w", encoding="utf-8") as f:
        json.dump({"tag": args.tag, "source": args.input, "grid": [gw, gh],
                   "palette": log.get("palette_out"), "log": log,
                   "index": idx.tolist()}, f, ensure_ascii=False)
    print(f"[OK] {png}\n     {prev}\n     {gpl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

def nearest_palette(rgb, pal):
    """把 0~255 的 RGB 图映射到调色板索引（-1 表示接近纯白=透明）。

    注意：rgba_to_index 返回的 pal 是 **0~1 浮点**，不是 0~255。
    直接拿 0~255 的像素去比会全落到最暗色（这个坑踩过两次，B/C 两轮结果因此作废）。
    """
    import numpy as np

    pal_arr = np.asarray(pal, dtype=np.float64)
    if pal_arr.ndim > 1:
        pal_arr = pal_arr[:, :3]
    if pal_arr.max() <= 1.0:
        pal_arr = pal_arr * 255.0
    pal_arr = pal_arr.astype(np.int32)

    a = np.asarray(rgb, dtype=np.int32)[:, :, :3]
    h, w = a.shape[:2]
    flat = a.reshape(-1, 3)
    d = ((flat[:, None, :] - pal_arr[None, :, :]) ** 2).sum(axis=2)
    near = d.argmin(axis=1).reshape(h, w)
    arr = np.asarray(rgb)
    transparent = np.zeros((h, w), dtype=bool)
    if arr.ndim == 3 and arr.shape[2] == 4:      # RGBA：透明就是透明
        transparent = arr[:, :, 3] < 128
    white = flat.min(axis=1).reshape(h, w) > 232
    return np.where(transparent | white, -1, near).astype(np.int32)
