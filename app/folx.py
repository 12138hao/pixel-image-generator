# -*- coding: utf-8 -*-
"""打击感特效：残影 + 闪白。

原则：**只用调色板里已有的颜色**。
    半透明叠加 / 整体提亮都会产生新颜色，直接毁掉"18 色真像素"这个优势。
    所以闪白 = 把整只角色换成调色板最亮的色；
           残影 = 用调色板最暗的色画前一帧的剪影（往后偏移几像素）。
"""
import numpy as np


def _solid(f):
    return f >= 0


def _luma(pal):
    p = np.asarray(pal, dtype=np.float64)
    if p.ndim > 1:
        p = p[:, :3]
    if p.max() <= 1.0:
        p = p * 255.0
    return p @ np.array([0.299, 0.587, 0.114])


def lightest_index(pal) -> int:
    return int(np.argmax(_luma(pal)))


def darkest_index(pal) -> int:
    return int(np.argmin(_luma(pal)))


def _boundary(mask):
    """剪影的 1px 边界（用来画描边）。"""
    m = mask.astype(bool)
    if not m.any():
        return m
    er = m.copy()
    for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
        er &= np.roll(m, shift, axis=axis)
    return m & ~er


def _shift_mask(mask, dx, dy):
    h, w = mask.shape
    out = np.zeros_like(mask)
    ys = slice(max(0, dy), h + min(0, dy))
    xs = slice(max(0, dx), w + min(0, dx))
    ys2 = slice(max(0, -dy), h + min(0, -dy))
    xs2 = slice(max(0, -dx), w + min(0, -dx))
    out[ys, xs] = mask[ys2, xs2]
    return out


def hit_flash(frames, pal, idxs=(1, 2), color_idx=None, outline_idx=None):
    """受击闪白：身体填最亮色，**保留一圈描边**（否则就是一块没有轮廓的色块）。"""
    if not frames:
        return frames
    fill = lightest_index(pal) if color_idx is None else int(color_idx)
    edge = darkest_index(pal) if outline_idx is None else int(outline_idx)
    out = list(frames)
    for i in idxs:
        if 0 <= i < len(out):
            f = out[i].copy()
            solid = _solid(f)
            if not solid.any():
                continue
            rim = _boundary(solid)
            f[solid] = fill
            f[rim] = edge
            out[i] = f
    return out


def motion_trail(frames, dx=-5, dy=0, color_idx=None, pal=None, back=2):
    """残影：画前一帧剪影的**描边**（不是实心块）。

    实心块看起来就是一团脏东西（实测），描边才像挥砍留下的轨迹。
    """
    if not frames or pal is None:
        return frames
    c = darkest_index(pal) if color_idx is None else int(color_idx)
    out = [frames[0].copy()]
    for i in range(1, len(frames)):
        cur = frames[i].copy()
        src = frames[max(0, i - back)]
        ps = _solid(src)
        if not ps.any():
            out.append(cur)
            continue
        ghost_edge = _boundary(_shift_mask(ps, dx, dy))
        # 不盖住本体，也不能贴着本体（否则看起来像变胖）
        grown = _solid(cur).copy()
        for _ in range(2):
            g = grown.copy()
            g[1:, :] |= grown[:-1, :]
            g[:-1, :] |= grown[1:, :]
            g[:, 1:] |= grown[:, :-1]
            g[:, :-1] |= grown[:, 1:]
            grown = g
        place = ghost_edge & ~grown
        cur[place] = c
        out.append(cur)
    return out



def invert_flash(frames, pal, idxs=(1, 2)):
    """受击反色闪：每个色号换成"亮度取反后最接近"的色号。

    比"整只涂成最亮色"好：细节、描边都还在，只是明暗反过来，
    读起来就是"被打白了"，而不是变成一块色块。
    """
    import numpy as np

    if not frames:
        return frames
    luma = _luma(pal)
    lo, hi = float(luma.min()), float(luma.max())
    mapping = {}
    for i, l in enumerate(luma):
        target = (lo + hi) - l          # 亮度取反
        mapping[i] = int(np.argmin(np.abs(luma - target)))
    out = list(frames)
    for k in idxs:
        if 0 <= k < len(out):
            f = out[k].copy()
            solid = _solid(f)
            for src, dst in mapping.items():
                if src == dst:
                    continue
                f[solid & (out[k] == src)] = dst
            # 反色后如果整体变暗（浅色角色会变黑块，实测过），
            # 退回"身体填最亮色 + 保留描边"的方案
            before = float(luma[np.clip(out[k][solid], 0, len(luma) - 1)].mean()) if solid.any() else 0.0
            after = float(luma[np.clip(f[solid], 0, len(luma) - 1)].mean()) if solid.any() else 0.0
            # 不管反色是亮是暗，只要"变化不明显"或"变暗"，就直接做高亮闪。
            # 1px 描边在 96px 下几乎看不见（实测是奶白色一块），所以描边加粗到 2px。
            if after < before + 8.0:
                fill = lightest_index(pal)
                edge = darkest_index(pal)
                f[solid] = fill
                rim = _boundary(solid)
                for _ in range(2):
                    grown = rim.copy()
                    grown[1:, :] |= rim[:-1, :]
                    grown[:-1, :] |= rim[1:, :]
                    grown[:, 1:] |= rim[:, :-1]
                    grown[:, :-1] |= rim[:, 1:]
                    rim = grown & solid
                f[rim] = edge
            out[k] = f
    return out

def apply_hit_fx(frames, pal, kind):
    """按动作类型挂特效。

    只保留了"受击反色闪"：
      - 纯涂白会丢描边，看起来像色块；反色闪保留全部细节
      - 攻击拖影试过描边式和实心式，两种都像"飘着的装饰线"，否掉
    """
    if kind == "hit":
        # 只闪 1 帧：闪 2 帧看起来像换了只角色（实测）
        return invert_flash(frames, pal, idxs=(1,))
    return frames
