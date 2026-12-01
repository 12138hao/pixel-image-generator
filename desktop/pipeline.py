#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在进程内跑「结构线 → ControlNet → 像素化」全流程。

为什么不用 subprocess 调 sketch.py / control_forge.py：
打包成 exe 后 sys.executable 指向的是 exe 自己，再 spawn 就会把界面又开一遍。
所以桌面版走这条进程内路径；命令行仍用原来的脚本。
"""
from __future__ import annotations

import os
import shutil

import numpy as np
from PIL import Image


def _paths():
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in (os.path.join(root, "app"), os.path.join(root, "pixelizer")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return root


def _flood_frac(near_):
    """边框泛洪，返回覆盖比例（内部工具）。"""
    from collections import deque
    h, w = near_.shape
    reach = np.zeros((h, w), dtype=bool)
    dq = deque()
    for x in range(w):
        for y in (0, h - 1):
            if near_[y, x] and not reach[y, x]:
                reach[y, x] = True
                dq.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if near_[y, x] and not reach[y, x]:
                reach[y, x] = True
                dq.append((y, x))
    while dq:
        cy, cx = dq.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and near_[ny, nx] and not reach[ny, nx]:
                reach[ny, nx] = True
                dq.append((ny, nx))
    return float(reach.mean())


def flatten_bg_dominant(path, tol: float = 40.0, max_rounds: int = 4,
                        min_share: float = 0.015, out_path=None):
    """迭代式抠底：反复把"占比大且贴边"的主色区域刷白。

    这是对"两层背景"最稳的办法：不依赖从边框取样（边框可能是白边，
    真正的底板在它里面），而是直接找**画面里最大的那块均匀色**，
    并且要求它贴到画布边缘（说明它是背景而不是角色身体）。
    每一轮刷掉一块，最多 3 轮，正好覆盖"白边 + 画框 + 底板"。
    """
    import numpy as np
    from PIL import Image as _I
    from collections import deque
    im = _I.open(str(path)).convert("RGB")
    a = np.asarray(im).astype(np.float32)
    h, w = a.shape[:2]
    out = a.copy()
    removed_log = []
    for _round in range(max_rounds):
        q = (np.round(out / 24.0) * 24.0).reshape(-1, 3)
        keys = (q[:, 0].astype(int) * 10000 + q[:, 1].astype(int) * 100
                + q[:, 2].astype(int))
        vals, cnts = np.unique(keys, return_counts=True)
        order = np.argsort(-cnts)
        did = False
        # 候选要看多个：白边可能只占 2%，被量化分桶后连前 6 都进不去
        for oi in order[:20]:
            share = cnts[oi] / float(h * w)
            if share < min_share:
                break
            k = int(vals[oi])
            r0, g0, b0 = k // 10000, (k // 100) % 100, k % 100
            sd = np.array([r0, g0, b0], dtype=np.float32)
            near = np.sqrt(((out - sd) ** 2).sum(axis=-1)) < tol
            # 判据：贴着画布边框，**或者**贴着已经被刷白的区域。
            # 后者是必须的——"画框 + 底板"这种情况，底板并不贴画布边，
            # 但它贴着上一轮已经刷白的那层（实测没这条会一块都删不掉）。
            # 注意：真实图片的"白边"往往只有 251 左右，用 >=254 判会一个都匹配不到
            white = (out[:, :, 0] >= 238) & (out[:, :, 1] >= 238) & (out[:, :, 2] >= 238)
            white_adj = white.copy()
            # 白色区和下一层之间往往隔着一圈抗锯齿过渡色，必须膨胀几像素才"挨得上"
            for _ in range(5):
                grow = white_adj.copy()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    grow |= np.roll(white_adj, (dy, dx), axis=(0, 1))
                white_adj = grow
            near_border = near[0].any() or near[-1].any() or near[:, 0].any() or near[:, -1].any()
            if not (near_border or (near & white_adj).any()):
                continue
            reach = np.zeros((h, w), dtype=bool)
            dq = deque()
            ys, xs = np.where(near)
            for y, x in zip(ys, xs):
                at_border = (y in (0, h - 1) or x in (0, w - 1))
                if (at_border or white_adj[y, x]) and not reach[y, x]:
                    reach[y, x] = True
                    dq.append((y, x))
            if not dq:
                continue
            while dq:
                cy, cx = dq.popleft()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and near[ny, nx] and not reach[ny, nx]:
                        reach[ny, nx] = True
                        dq.append((ny, nx))
            frac = float(reach.mean())
            if frac < 0.008:
                continue
            # 安全阀：删完以后主体不能小于 6%，否则说明删过头了，撤销这一层
            remain = float((~(reach | white)).mean())
            if remain < 0.06:
                continue
            out[reach] = (255.0, 255.0, 255.0)
            removed_log.append((tuple(int(v) for v in sd), round(frac, 3)))
            did = True
            break
        if not did:
            break
    dst = out_path or str(path)
    _I.fromarray(out.astype(np.uint8), "RGB").save(dst)
    total = float((out[:, :, 0] >= 254).mean())
    return total, removed_log


def flatten_bg_multicolor(path, tol: float = 58.0, out_path=None):
    """多色泛洪抠底：从四条边出发，把"和边框同色系"的区域全刷白。

    比单色泛洪强的地方：模型经常给**两层背景**——外圈浅色画框 + 里面深色底板。
    单色只能刷掉一层，另一层就被当成角色了。这里按边框上的主要颜色分成 ≤3 组，
    每组单独泛洪再合并。
    """
    import numpy as np
    from PIL import Image as _I
    from collections import deque, Counter
    im = _I.open(str(path)).convert("RGB")
    a = np.asarray(im).astype(np.float32)
    h, w = a.shape[:2]
    ring = []
    ring += [tuple(map(int, a[0, x])) for x in range(0, w, 3)]
    ring += [tuple(map(int, a[h - 1, x])) for x in range(0, w, 3)]
    ring += [tuple(map(int, a[y, 0])) for y in range(0, h, 3)]
    ring += [tuple(map(int, a[y, w - 1])) for y in range(0, h, 3)]
    # 量化到 32 级再统计，取前 3 个主色
    q = Counter((r // 16 * 16 + 8, g // 16 * 16 + 8, b // 16 * 16 + 8)
                for r, g, b in ring)
    seeds = [np.array(c, dtype=np.float32) for c, _ in q.most_common(3)]

    reach = np.zeros((h, w), dtype=bool)
    for sd in seeds:
        near = np.sqrt(((a - sd) ** 2).sum(axis=-1)) < tol
        dq = deque()
        for x in range(w):
            for y in (0, h - 1):
                if near[y, x] and not reach[y, x]:
                    reach[y, x] = True
                    dq.append((y, x))
        for y in range(h):
            for x in (0, w - 1):
                if near[y, x] and not reach[y, x]:
                    reach[y, x] = True
                    dq.append((y, x))
        while dq:
            cy, cx = dq.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and near[ny, nx] and not reach[ny, nx]:
                    reach[ny, nx] = True
                    dq.append((ny, nx))
    out = a.copy()
    out[reach] = (255.0, 255.0, 255.0)
    dst = out_path or str(path)
    _I.fromarray(out.astype(np.uint8), "RGB").save(dst)
    return float(reach.mean()), [tuple(int(v) for v in s) for s in seeds]


def flatten_bg_by_variance(path, std_thresh: float = 9.0, win: int = 5,
                           out_path=None):
    """按"局部方差"抠底：均匀区域 = 背景，有纹理的地方 = 主体。

    为什么需要这个：模型经常画"带框的精灵图"——最外圈浅色边、里面一大块
    深棕底板、树长在底板中间。按颜色泛洪进不去（边和底板不是一个色），
    但底板是**均匀**的，树是**有噪点/抖动**的，方差能分开。
    """
    import numpy as np
    from PIL import Image as _I
    from collections import deque
    im = _I.open(str(path)).convert("RGB")
    a = np.asarray(im).astype(np.float32)
    h, w = a.shape[:2]
    lum = a @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    # 局部标准差（积分图，向量化；之前手写索引算错了，var 全是天文数字）
    k = int(win)
    off = k // 2
    pad = np.pad(lum, off, mode="edge").astype(np.float64)
    ii = np.zeros((pad.shape[0] + 1, pad.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = pad.cumsum(0).cumsum(1)
    ii2 = np.zeros_like(ii)
    ii2[1:, 1:] = (pad ** 2).cumsum(0).cumsum(1)

    def boxsum(I):
        return (I[k:, k:] - I[:-k, k:] - I[k:, :-k] + I[:-k, :-k])

    n = float(k * k)
    s1 = boxsum(ii)
    s2 = boxsum(ii2)
    m1 = s1 / n
    var = np.maximum(0.0, s2 / n - m1 ** 2)
    std = np.sqrt(var)
    # std 的尺寸比原图多 1（积分图取窗造成的），裁回原尺寸再算
    std = std[:h, :w] if std.shape[0] >= h and std.shape[1] >= w else std
    flat_area = std < std_thresh
    # 闭运算：把"平坦区"里的细缝补上。
    # 实测模型出的图在画框和底板之间有一圈 JPEG 振铃（方差很大），
    # 泛洪会卡在那圈上只刷掉外边一点点（覆盖 3% 而不是 40%）。
    def _dil(m):
        o = m.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            o |= np.roll(m, (dy, dx), axis=(0, 1))
        return o

    def _ero(m):
        o = m.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            o &= np.roll(m, (dy, dx), axis=(0, 1))
        return o

    flat_area = _ero(_dil(_dil(flat_area)))

    reach = np.zeros((h, w), dtype=bool)
    dq = deque()
    for x in range(w):
        for y in (0, h - 1):
            if flat_area[y, x] and not reach[y, x]:
                reach[y, x] = True
                dq.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if flat_area[y, x] and not reach[y, x]:
                reach[y, x] = True
                dq.append((y, x))
    while dq:
        cy, cx = dq.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and flat_area[ny, nx] and not reach[ny, nx]:
                reach[ny, nx] = True
                dq.append((ny, nx))
    out = a.copy()
    out[reach] = (255.0, 255.0, 255.0)
    dst = out_path or str(path)
    _I.fromarray(out.astype(np.uint8), "RGB").save(dst)
    return float(reach.mean()), dst


def flatten_bg_to_white(path, tol: float = 52.0, out_path=None):
    """把渲染图的背景强制压成纯白。

    扩散模型经常把背景画成棕色/灰色/带纹理（尤其是 img2img 继承之后），
    抠底算法认不出来就会把整张图当角色，成品直接废掉。
    这里用"从边框泛洪"的方式做一次规范化：从四条边出发，把与边框中位色
    相差 < tol 的连通区域全刷白，剩下的就是角色。
    """
    import numpy as np
    from PIL import Image as _I
    p = str(path)
    im = _I.open(p).convert("RGB")
    a = np.asarray(im).astype(np.float32)
    # 先裁掉"画框"：模型有时给一张带白边的深色面板（实测画树就是），
    # 从外面泛洪进不去面板内部，只会刷掉 4% 的白边。
    for _ in range(40):
        if a.shape[0] < 32 or a.shape[1] < 32:
            break
        top = a[0].max(0) - a[0].min(0)
        bot = a[-1].max(0) - a[-1].min(0)
        lef = a[:, 0].max(0) - a[:, 0].min(0)
        rig = a[:, -1].max(0) - a[:, -1].min(0)
        if max(top.max(), bot.max()) < 6:
            a = a[1:]
            continue
        if max(lef.max(), rig.max()) < 6:
            a = a[:, 1:]
            continue
        break
    h, w = a.shape[:2]
    ring = np.concatenate([a[:8, :].reshape(-1, 3), a[-8:, :].reshape(-1, 3),
                           a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    diff = np.sqrt(((a - bg) ** 2).sum(axis=-1))
    # 背景经常是"带纹理的一片色"，单一 tol 覆盖不了 → 自动选一个合适的阈值：
    # 目标是把画布 20%~80% 刷成白（低于 20% 说明没认出来，高于 80% 说明吃掉了角色）。
    best = None
    for t in (28, 40, 52, 66, 82, 100, 120, 145):
        f = _flood_frac(near_=diff < t)
        if 0.20 <= f <= 0.80:
            best = t
            if f >= 0.35:
                break
    tol = best if best is not None else tol
    near = diff < tol
    # 从边框泛洪
    from collections import deque
    reach = np.zeros((h, w), dtype=bool)
    dq = deque()
    for x in range(w):
        for y in (0, h - 1):
            if near[y, x] and not reach[y, x]:
                reach[y, x] = True
                dq.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if near[y, x] and not reach[y, x]:
                reach[y, x] = True
                dq.append((y, x))
    while dq:
        cy, cx = dq.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and near[ny, nx] and not reach[ny, nx]:
                reach[ny, nx] = True
                dq.append((ny, nx))
    out = a.copy()
    out[reach] = (255.0, 255.0, 255.0)
    frac = float(reach.mean())
    dst = out_path or p
    _I.fromarray(out.astype(np.uint8), "RGB").save(dst)
    return frac, tuple(int(v) for v in bg)


def _stats_of(path):
    """一张图的主体统计：平均色、面积占比、色相分布。用来判断"这帧画崩了没有"。"""
    import numpy as np
    from pixelizer import detect_background
    if not path or not os.path.exists(path):
        return None
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float64) / 255.0
    bgmask, _ = detect_background(arr)
    fg = ~bgmask
    if fg.sum() < 50:
        return None
    px = arr[fg]
    mean = px.mean(axis=0)
    # 色相（用简单的 RGB→HSV 近似）
    mx = px.max(axis=1)
    mn = px.min(axis=1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    hue = np.zeros(len(px))
    m = (mx - mn) > 1e-6
    idx = (mx == r) & m
    hue[idx] = ((g[idx] - b[idx]) / (mx[idx] - mn[idx])) % 6
    idx = (mx == g) & m
    hue[idx] = ((b[idx] - r[idx]) / (mx[idx] - mn[idx])) + 2
    idx = (mx == b) & m
    hue[idx] = ((r[idx] - g[idx]) / (mx[idx] - mn[idx])) + 4
    hue = hue * 60.0
    # 只统计"有饱和度"的像素的色相，避免灰阴影把均值拉偏
    chroma = sat > 0.25
    h_mean = float(np.median(hue[chroma])) if chroma.any() else 0.0
    # 颜色集中度：主体主色占比。干净的像素画主色占比高（大色块），
    # 画糊了会碎成很多小色块 → 主色占比低。这是"脏"的直接指标。
    px_u = (np.round(px * 24).astype(np.int32))
    keys = px_u[:, 0] * 625 + px_u[:, 1] * 25 + px_u[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    top_share = float(counts.max() / max(1, counts.sum()))
    n_major = int((counts / counts.sum() > 0.03).sum())

    bg_lum = float(arr[bgmask].mean()) if bgmask.any() else 0.0
    bg_frac = float(bgmask.mean())
    # 大连通块数量：模型有时给一张"零件表/多视图拼图"，
    # 整张当角色就废了。用连通域数量来判断（实测拼图 9 块、正常角色 1 块）。
    _seen = np.zeros_like(fg, dtype=bool)
    _sizes = []
    fh, fw = fg.shape
    for _y in range(fh):
        for _x in range(fw):
            if not fg[_y, _x] or _seen[_y, _x]:
                continue
            _st = [(_y, _x)]
            _seen[_y, _x] = True
            _n = 0
            while _st:
                _cy, _cx = _st.pop()
                _n += 1
                for _dy, _dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    _ny, _nx = _cy + _dy, _cx + _dx
                    if 0 <= _ny < fh and 0 <= _nx < fw and fg[_ny, _nx] and not _seen[_ny, _nx]:
                        _seen[_ny, _nx] = True
                        _st.append((_ny, _nx))
            _sizes.append(_n)
    n_big = len([n for n in _sizes if n >= max(_sizes or [1]) * 0.15])

    ys, xs = np.where(fg)
    bw = int(xs.max() - xs.min() + 1) if len(xs) else 1
    bh = int(ys.max() - ys.min() + 1) if len(ys) else 1
    compact = float(fg.sum()) / max(1, bw * bh)
    return {"mean": mean, "area": float(fg.mean()), "hue": h_mean,
            "sat": float(sat[chroma].mean()) if chroma.any() else 0.0,
            "size": im.size, "aspect": bw / max(1, bh), "compact": compact,
            "bw": bw, "bh": bh, "top_share": top_share, "n_major": n_major,
            "bg_lum": bg_lum, "bg_frac": bg_frac, "n_big_comp": n_big}


def _abs_judge(st) -> tuple[bool, str]:
    """绝对质量门禁：没有参照物时也能判断这帧能不能用。

    依据的是像素游戏精灵的硬常识：
      * 背景要干净（亮度高、占比大）——背景发暗说明模型画了场景；
      * 主体占画面 15%~75%；
      * 主色占比不能太低（画糊了会碎成很多小色块）。
    """
    if st is None:
        return False, "没检测到主体"
    fails = []
    # 0.70 太严：实测一张**非常好的**小鸟（bg_lum 0.65）都被打回，白跑一次渲染。
    # 真正废掉的帧 bg_lum 在 0.16~0.37，0.55 足够分开。
    if st["bg_lum"] < 0.55:
        fails.append(f"背景偏暗 {st['bg_lum']:.2f}")
    if st["bg_frac"] < 0.25:
        fails.append(f"背景占比小 {st['bg_frac']:.0%}")
    if not (0.15 <= st["area"] <= 0.80):
        fails.append(f"主体占比 {st['area']:.0%}")
    # 这个指标一次次调低：0.18 → 0.12 → 0.06。
    # 实测"很好的蛇/小鸟"主色只占 6~11%（图案和明暗多），
    # 而真正的废图（零件表）只占 4%。配合 n_big_comp 判据已经够了。
    if st["top_share"] < 0.05:
        fails.append(f"主色占比低 {st['top_share']:.0%}")
    if st.get("n_big_comp", 1) >= 3:
        fails.append(f"像零件表（{st['n_big_comp']} 块大小相近的主体）")
    if fails:
        return False, "；".join(fails)
    return True, f"bg {st['bg_lum']:.2f}/{st['bg_frac']:.0%} 主色 {st['top_share']:.0%}"


def _abs_score(st) -> float:
    if st is None:
        return -1.0
    return (st["bg_lum"] * 1.2 + st["bg_frac"] * 1.0 + st["top_share"] * 1.5
            - abs(st["area"] - 0.45))


def _score(st, anchor):
    """越高越好。没有锚时给个中性分。"""
    if st is None:
        return 0.0
    if anchor is None:
        return 1.0
    import numpy as np
    d = float(np.abs(np.asarray(st["mean"]) - np.asarray(anchor["mean"])).mean())
    dh = abs(st["hue"] - anchor["hue"])
    dh = min(dh, 360 - dh) / 180.0
    da = abs(st["area"] - anchor["area"]) / max(1e-3, anchor["area"])
    return 1.0 / (1.0 + d * 3.0 + dh * 1.5 + da)


def _judge(st, anchor, strict: bool = False):
    """ok / retry 判定。strict=True 时（用首帧当基准）阈值收紧。"""
    import numpy as np
    if st is None:
        return "retry", "没检测到主体"
    if anchor is None:
        return "ok", "无锚可对比"
    d = float(np.abs(np.asarray(st["mean"]) - np.asarray(anchor["mean"])).mean())
    dh = abs(st["hue"] - anchor["hue"])
    dh = min(dh, 360 - dh)
    da = abs(st["area"] - anchor["area"]) / max(1e-3, anchor["area"])
    if strict:
        # 同一角色的不同帧，色差 0.04 已经肉眼可见地"变脏"
        # 分档：真崩了才重画。0.04~0.10 之间属于"同色系但略有深浅差"，
        # 之前一律重画，结果一帧要跑 2~3 次（实测 2 帧花了 423 秒，大头全在重试）。
        if d > 0.10:
            return "retry", f"色差 {d:.3f} 明显偏色"
        if d > 0.04:
            return "ok", f"接受（色差 {d:.3f} 轻微，不重画省时间）"
        if dh > 30:
            return "retry", f"色相偏 {dh:.0f}°（严格）"
        if da > 0.6:
            return "retry", f"面积差 {da:.0%}（严格）"
        if "top_share" in anchor and st.get("top_share", 0) < anchor["top_share"] * 0.70:
            return "retry", (f"画面太碎（主色占比 {st['top_share']:.0%} vs 基准 "
                             f"{anchor['top_share']:.0%}）")
        return "ok", f"严格: 色差 {d:.3f} 色相 {dh:.0f}° 面积 {da:.0%}"
    if d > 0.22:
        return "retry", f"平均色差 {d:.2f} 太大"
    if dh > 55:
        return "retry", f"色相偏了 {dh:.0f}°"
    if da > 1.2:
        return "retry", f"面积差 {da:.0%}"
    if "aspect" in anchor:
        dAspect = abs(st["aspect"] - anchor["aspect"]) / max(0.2, anchor["aspect"])
        if dAspect > 0.55:
            return "retry", f"长宽比变了 {dAspect:.0%}"
        # 紧实度按「相对锚」判断，不用绝对值（锚自己可能也就 0.3 出头）
        if anchor.get("compact") and st["compact"] < anchor["compact"] * 0.55:
            return "retry", f"形状太散（紧实度 {st['compact']:.2f} vs 锚 {anchor['compact']:.2f}）"
    return "ok", (f"色差 {d:.2f} 色相 {dh:.0f}° 面积 {da:.0%} "
                   f"紧实 {st['compact']:.2f}")


def run_pose(out_dir, poses=None, cycle=None, frames=4, seed=3401, size=768,
             grid=(96, 96), steps=22, style="creature", subject="yellow bird creature",
             anchor_name=None, denoise=0.58, cn=0.78, colors=16, log=print,
             comfy_input=None, custom_pose=None, extra_prompt="",
             use_ipa=True, ipa_weight=0.70, ipa_weight_type="ease in-out",
             unify_faces=True, retries=2, use_openpose=False, plan="auto",
             inherit_first=True, inherit_denoise=0.62, slim=1.0):
    """返回 {"pngs": [...], "px": [...], "sheet": path}。"""
    _paths()
    import control_forge as CF
    import sketch as SK
    import art_styles
    from pixelizer import pixelize_frames, idx_to_rgba, upscale_preview, save_palette_gpl

    comfy_input = comfy_input or os.environ.get("COMFY_INPUT", r"D:\ai\ComfyUI\input")
    os.makedirs(out_dir, exist_ok=True)
    sk_dir = os.path.join(out_dir, "sk")
    os.makedirs(sk_dir, exist_ok=True)
    px_dir = os.path.join(out_dir, "px")
    os.makedirs(px_dir, exist_ok=True)

    # 1) 结构线稿：循环帧 + 单帧动作 一起出（之前只出循环，多选被吞掉）
    pose_list = []
    names = []
    if cycle:
        fn = SK.CYCLES.get(cycle)
        if fn is None:
            raise ValueError(f"没有这个循环：{cycle}")
        for i in range(frames):
            t = i / frames
            pose_list.append(fn(t))
            names.append(f"{cycle}_t{t:.2f}")
    for name in (poses or []):
        if name == "custom":
            pose_list.append(custom_pose or SK.make_pose())
            names.append("custom")
        else:
            pose_list.append(SK.POSE_PRESETS.get(name, SK.make_pose()))
            names.append(name)
    if not pose_list:
        pose_list = [SK.POSE_PRESETS.get("stand", SK.make_pose())]
        names = ["stand"]

    sketches = []
    cn_name = CF.CN_SCRIBBLE
    if use_openpose:
        # OpenPose 路线：只给关节点，四肢位置由骨架定，anatomy 交给模型
        import pose_draw as PD
        cn_name = CF.CN_OPENPOSE
        for i, name in enumerate(names):
            kind = "walk"
            for k in PD.CYCLE_POSES:
                if name.startswith(k):
                    kind = k
                    break
            if name not in PD.CYCLE_POSES:
                kind = name if name in PD.CYCLE_POSES else "walk"
            im = PD.make_pose_frames(kind, 1, size, size)[0]
            fname = f"sk_{i:02d}.png"
            im.save(os.path.join(comfy_input, fname))
            im.save(os.path.join(sk_dir, f"sk_{i:02d}_{name}.png"))
            sketches.append(fname)
            log(f"骨架 {i:02d} {name}（{kind}）")
    else:
        # 先判断体型：人形才画手画腿，鸟只画翅膀+腿，蛇画成一条，团状什么都不长
        try:
            import bodyplan as BP
            the_plan, conf, why = BP.classify(subject or "")
            if plan and plan != "auto":
                the_plan = BP.plan_of(plan)
                conf, why = 1.0, "用户指定"
            log(f"体型：{the_plan.label}（{why}，置信 {conf:.2f}）")
        except Exception as e:  # noqa: BLE001
            log(f"体型判断失败，按人形画：{e}")
            the_plan = None
        for i, (name, pose) in enumerate(zip(names, pose_list)):
            variant = SK.pick_variant(the_plan.key, subject) if the_plan else ""
            img = SK.draw_sketch(128, 128, pose, lw=2,
                                 plan=the_plan.key if the_plan else "humanoid",
                                 slim=slim, variant=variant)
            img.save(os.path.join(sk_dir, f"sk_{i:02d}_{name}.png"))
            big = img.resize((128 * 8, 128 * 8), Image.NEAREST)
            fname = f"sk_{i:02d}.png"
            big.save(os.path.join(comfy_input, fname))
            sketches.append(fname)
            log(f"结构线 {i:02d} {name}")

    # 1.5) 物件/植物走**程序化生成**，不过扩散模型。
    #     实测药水渲染成"带横条纹的蛋"（round 12），而物件本来就是能算出来的：
    #     形状由几何定、明暗由光源定 → 100% 可控、零随机、毫秒级。
    try:
        import bodyplan as BP
        plan_key = plan if (plan and plan != "auto") else BP.classify(subject or "")[0].key
        import procgfx as PG
        import sketch as _SK
        variant = _SK.pick_variant(plan_key, subject or "")
        # 物件/植物的变体名和 procgfx 的 kind 基本一一对应，直接查表
        proc_kind = variant if (plan_key in ("object", "plant") and variant in PG.KINDS) else None
        if proc_kind is None and plan_key == "object":
            proc_kind = "chest"
        if proc_kind:
            import rig as RG
            from pixelizer import idx_to_rgba
            size_px = max(int(grid[0]), int(grid[1]))
            base_idx, base_pal = PG.make(proc_kind, size_px)
            # 居中放进目标网格
            canvas = np.full((grid[1], grid[0]), -1, dtype=np.int32)
            bh_, bw_ = base_idx.shape
            y0 = (grid[1] - bh_) // 2
            x0 = (grid[0] - bw_) // 2
            canvas[y0:y0 + bh_, x0:x0 + bw_] = base_idx
            kind_anim = "plant" if plan_key == "plant" else "object"
            frames_idx = RG.make_frames(canvas, "walk", n=max(2, frames), plan=kind_anim)
            pngs, px = [], []
            for i, f in enumerate(frames_idx):
                im = idx_to_rgba(f, base_pal)
                pp = os.path.join(out_dir, f"f{i:02d}.png")
                im.save(pp)
                pngs.append(pp)
                px.append(pp)
            log(f"程序化生成：{proc_kind}（{len(frames_idx)} 帧，未使用扩散模型）")
            sheet_png = _make_sheet(px, out_dir, "proc", scale=6, fps=8)
            return {"pngs": pngs, "px": px, "sheet": sheet_png, "procedural": True}
    except Exception as e:  # noqa: BLE001
        log(f"程序化生成失败，回退到扩散：{e}")

    # 2) ControlNet 上色
    # IP-Adapter 的 CLIP 只看 RGB，透明图的底色会把颜色带偏（实测会变棕），
    # 所以喂之前先把透明锚铺到白底上。
    ipa_name = None
    if use_ipa and anchor_name:
        src = os.path.join(comfy_input, anchor_name)
        if os.path.exists(src):
            ipa_name = f"ipa_{os.path.splitext(anchor_name)[0]}.png"
            dst = os.path.join(comfy_input, ipa_name)
            try:
                im = Image.open(src).convert("RGBA")
                if (np.asarray(im)[:, :, 3] < 250).any():
                    flat = Image.new("RGBA", im.size, (255, 255, 255, 255))
                    flat.alpha_composite(im)
                    flat.convert("RGB").save(dst)
                    log("角色锚有透明通道，已铺白底再送 IP-Adapter")
                else:
                    im.convert("RGB").save(dst)
            except Exception as e:  # noqa: BLE001
                log(f"锚图预处理失败，直接用原图：{e}")
                ipa_name = anchor_name

    prompt = art_styles.build_prompt(style, subject, "sketch")
    if extra_prompt:
        # 自定义动作描述：直接追加到提示词（模型会尽量照做，但结构还是靠线稿）
        prompt += ", " + extra_prompt.strip()
    prompt += ", plain white background, no shadow, no ground, full body, single character"
    neg = (art_styles.style_negative(style)
           + ", shadow, ground, platform, multiple characters"
           # 实测：画树/房子时模型容易给出"森林/夜景"背景，整个画面变暗 → 抠底失败
           + ", dark background, night, scenery, landscape, forest, sky, soil, grass field"
           + ", scenery, background art, frame, border")

    # 锚的统计特征（用来判断某一帧是不是"画崩了"）
    anchor_stats = _stats_of(os.path.join(comfy_input, ipa_name or anchor_name)) \
        if (ipa_name or anchor_name) else None
    # 没有锚时，**用第一帧自己当基准**：后面每帧都跟首帧比颜色/形状，
    # 漂移过大的就换种子重画。否则多帧之间会"一帧一点点变灰"。
    self_ref = anchor_stats is None

    pngs = []
    first_raw_name = None
    for i, sk in enumerate(sketches):
        CF.free_if_tight()
        raw = os.path.join(out_dir, f"raw_{i:02d}.png")
        log(f"上色 {i:02d}（{sk}）…")
        # 有角色锚就用 IP-Adapter 注入形象（结构交给线稿），不再靠 img2img 保像素
        ipa = ipa_name if (use_ipa and ipa_name) else None
        best = None
        attempts = max(1, int(retries) + 1)
        if i == 0:
            attempts = max(attempts, 3)      # 首帧没有参照物，多给几次机会
        if i == 0:
            anchor_stats = None if self_ref else anchor_stats
        # 后续帧继承首帧的画法：把首帧当作 img2img 起点（低 denoise）
        # + IP-Adapter 参考。这样模型做的是"改姿势"，不是"重新画一遍"，
        # 阴影/高光/配色能直接继承下来。
        init_name_i = anchor_name if not ipa else None
        denoise_i = denoise
        ipa_i = ipa
        if inherit_first and i > 0 and first_raw_name:
            init_name_i = first_raw_name
            denoise_i = inherit_denoise
            ipa_i = first_raw_name if not ipa_name else ipa
        for k in range(attempts):
            seed_k = seed + k * 7919
            cur = os.path.join(out_dir, f"raw_{i:02d}_try{k}.png")
            p, secs = CF.run_one(sk, prompt, neg, seed_k, steps, 7.0, cn, cur,
                                 size=size, init_name=init_name_i,
                                 denoise=denoise_i, ipa_image=ipa_i, ipa_weight=ipa_weight,
                                 ipa_weight_type=ipa_weight_type, cn_name=cn_name)
            # 先把背景强制刷白（模型经常给深色/带纹理背景，抠底会整张当角色）
            try:
                # 迭代式主色抠底：能处理"外圈白边 + 画框 + 深色底板"这种多层背景
                frac, bgb = flatten_bg_dominant(cur)
                if frac < 0.15:
                    log(f"  警告：背景只刷白 {frac:.0%}，模型给的背景可能太花")
            except Exception as e:  # noqa: BLE001
                log(f"  白底规范化失败：{e}")
            st = _stats_of(cur)
            abs_ok, abs_why = _abs_judge(st)
            if not abs_ok:
                verdict, why = "retry", f"绝对门禁: {abs_why}"
            else:
                if self_ref and anchor_stats is None and st is not None:
                    anchor_stats = st          # 首帧成为基准
                verdict, why = _judge(st, anchor_stats, strict=self_ref)
            log(f"  第 {k+1} 次 {secs}s → {verdict}（{why}）")
            score = _score(st, anchor_stats) * max(0.1, _abs_score(st))
            if best is None or score > best[0]:
                best = (score, cur, st)
            if verdict == "ok":
                break
        shutil.copy(best[1], raw)
        if i == 0:
            first_raw_name = f"inherit_{os.path.basename(out_dir)}.png"
            shutil.copy(best[1], os.path.join(comfy_input, first_raw_name))
            log(f"首帧已作为后续帧的画法基准（denoise {inherit_denoise}）")
        pngs.append(raw)
        if attempts > 1:
            log(f"  采用分数最高的一版：{best[0]:.3f}")

    # 3) 多帧统一像素化
    # 角色锚给了就把它的调色板套到所有帧上（颜色向锚看齐，抑制 IPA 的颜色漂移）
    anchor_path = None
    if anchor_name:
        cand = os.path.join(comfy_input, anchor_name)
        if os.path.exists(cand):
            anchor_path = cand
    results = pixelize_frames(pngs, grid[0], grid[1], n_colors=colors, outline=True,
                              palette_from=anchor_path)
    if unify_faces and len(results) > 1:
        results = _unify_faces(results)
        log("已把首帧的脸对齐贴到后续帧（帧间五官一致）")
    outs = []
    for i, r in enumerate(results):
        tag = f"f{i:02d}"
        png = os.path.join(px_dir, f"{tag}.png")
        idx_to_rgba(r["index"], r["palette"]).save(png)
        upscale_preview(r["index"], r["palette"], 8).save(os.path.join(px_dir, f"{tag}_x8.png"))
        save_palette_gpl(r["palette"], os.path.join(px_dir, f"{tag}.gpl"), tag)
        outs.append(png)
        log(f"像素化 {tag}: {len(r['palette'])} 色, block={r['log']['block_detect']['block']}")

    # 4) sheet + gif
    sheet_png = None
    try:
        import sheet as SH
        rc = SH.main  # 不用它的 CLI，直接自己拼，避免 sys.argv 污染
    except Exception:
        pass
    try:
        sheet_png = _make_sheet(outs, out_dir, "pose", scale=6, fps=8)
        log(f"sheet: {sheet_png}")
    except Exception as e:  # noqa: BLE001
        log(f"拼 sheet 失败（不影响单帧）：{e}")

    return {"pngs": pngs, "px": outs, "sheet": sheet_png}


def make_transparent(src_path, dst_path=None, tol: int = 26, log=print,
                     edge_band_px: int = 6):
    """把一张图做成透明底——只动"背景"和"贴着轮廓的一圈"，不碰角色内部。

    之前的版本用了 strip_thin_bg_bands（见细带就删），会把角色内部的白色高光、
    白肚皮、白眼球一起删掉。现在：
      1) 只做背景连通区（从画布边缘 flood）；
      2) 白边剥离限制在"距轮廓 edge_band_px 以内"的一圈；
      3) 不再做"底部灰条/灰块"清理（那是出图管线的事，抠图不该动角色本体）。
    """
    _paths()
    import numpy as np
    from pixelizer import detect_background, _erode, _dilate

    src_path = str(src_path)
    if dst_path is None:
        root, _ext = os.path.splitext(src_path)
        dst_path = root + "_alpha.png"

    im = Image.open(src_path).convert("RGBA")
    arr = np.asarray(im, dtype=np.float64) / 255.0
    rgb = arr[:, :, :3]

    if (arr[:, :, 3] < 0.5).mean() > 0.02:
        # 已经是透明图，直接返回
        if dst_path != src_path:
            im.save(dst_path)
        log("源图已有透明通道，直接用")
        return dst_path

    bgmask, desc = detect_background(rgb, tol=tol)
    mask = ~bgmask
    bg_color = rgb[bgmask].mean(axis=0) if bgmask.any() else np.ones(3)

    # 只剥"贴着透明区"的那一圈近背景色像素
    near_bg = np.sqrt(((rgb - bg_color) ** 2).sum(axis=-1)) < 34.0
    for _ in range(edge_band_px):
        trans = ~mask
        edge = np.zeros_like(mask)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            edge |= np.roll(trans, (dy, dx), axis=(0, 1))
        # 白边本身可能 2-3px 厚，所以"距边缘 edge_band_px 以内"都算
        zone = _dilate(trans, 3) & ~trans
        kill = mask & near_bg & zone & edge
        if not kill.any():
            break
        mask &= ~kill

    # 清掉与主体不相连的碎块（背景漏网的边角）
    solid = mask
    seen = np.zeros_like(solid)
    h, w = solid.shape
    comps = []
    from collections import deque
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
    if comps:
        comps.sort(key=len, reverse=True)
        keep = {id(c) for c in comps if len(c) >= len(comps[0]) * 0.02}
        out_mask = np.zeros_like(solid)
        for c in comps:
            if len(c) >= len(comps[0]) * 0.02:
                for cy, cx in c:
                    out_mask[cy, cx] = True
        mask = out_mask
        _ = keep

    log(f"抠底：{desc} / 保留 {100 * mask.mean():.1f}% 像素（内部白色不动）")

    out = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    out[:, :, :3] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    out[:, :, 3] = np.where(mask, 255, 0).astype(np.uint8)
    Image.fromarray(out, "RGBA").save(dst_path)
    log(f"透明图：{dst_path}")
    return dst_path


def _unify_faces(results):
    """把首帧的"脸"贴到后续帧，保证多帧五官一致。

    帧与帧之间模型各画各的眼睛，尺寸对不齐就露馅。身体比例一致、只是上下浮动，
    所以按「精灵包围盒顶部 + 水平中心」对齐，贴首帧的脸部矩形（精灵高度的 5%~38%）。
    """
    base = results[0]
    idx0 = base["index"]
    ys, xs = np.where(idx0 >= 0)
    if len(ys) == 0:
        return results
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h = y1 - y0
    fy0 = y0 + int(h * 0.05)
    fy1 = y0 + int(h * 0.38)
    patch = idx0[fy0:fy1, x0:x1].copy()
    mask = patch >= 0
    cx0 = (x0 + x1) / 2

    for r in results[1:]:
        idx = r["index"]
        ys2, xs2 = np.where(idx >= 0)
        if len(ys2) == 0:
            continue
        y0b = int(ys2.min())
        x0b, x1b = int(xs2.min()), int(xs2.max()) + 1
        cxb = (x0b + x1b) / 2
        dy = y0b - y0
        dx = int(round(cxb - cx0))
        ty0, ty1 = fy0 + dy, fy1 + dy
        tx0, tx1 = x0 + dx, x1 + dx
        if ty0 < 0 or ty1 > idx.shape[0] or tx0 < 0 or tx1 > idx.shape[1]:
            continue
        region = idx[ty0:ty1, tx0:tx1]
        # 只贴首帧不透明的部分，且不覆盖缩放不同导致的对不齐区域
        if region.shape != patch.shape:
            continue
        region[mask] = patch[mask]
        idx[ty0:ty1, tx0:tx1] = region
        r["index"] = idx
    return results


def _make_sheet(pngs, out_dir, name, scale=6, fps=8):
    ims = [Image.open(p).convert("RGBA") for p in pngs if os.path.exists(p)]
    if not ims:
        return None
    w, h = ims[0].size
    sheet = Image.new("RGBA", (w * len(ims), h), (0, 0, 0, 0))
    for i, im in enumerate(ims):
        sheet.paste(im, (i * w, 0))
    p = os.path.join(out_dir, f"{name}_sheet.png")
    sheet.save(p)
    sheet.resize((sheet.width * scale, sheet.height * scale), Image.NEAREST).save(
        os.path.join(out_dir, f"{name}_sheet_x{scale}.png"))
    if len(ims) > 1:
        # 统一用 gifout.save_gif：每帧独立、disposal=2、统一调色板。
        # 之前直接拿 RGBA 存，PIL 默认做差值累积 → 帧会一帧帧叠上去，
        # 旧帧透在下面（用户看到的就是"堆叠"）。
        try:
            import gifout
            gifout.save_gif(ims, os.path.join(out_dir, f"{name}.gif"), fps=fps, scale=scale)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] GIF 保存失败：{e}")
    return p
