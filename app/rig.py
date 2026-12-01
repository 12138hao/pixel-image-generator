#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分件骨骼动画（cut-out rig）：把 sprite 拆成头/身/手/脚，绕关节旋转。

为什么不是"整体形变"
--------------------
整体压扁拉伸只会让角色像橡皮，动作是假的。
现代 2D 游戏（Spine / DragonBones / Unity 2D）用的都是 cut-out：
把角色拆成几块，每块绕自己的关节转，**四肢真的在动**。

实现
----
1. 按几何把 sprite 拆件（chibi 角色版式，见 `segment_parts`）；
2. 每帧给每个部件一个旋转角 + 位移；
3. 部件绕锚点旋转（最近邻采样），再按 z 序合成；
4. 合成后重新描边（可选），保持像素风。

坐标：索引图 idx（-1 = 透明），palette 原样复用。
"""
from __future__ import annotations

import math

import numpy as np


def content_bbox(idx: np.ndarray):
    ys, xs = np.where(idx >= 0)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def segment_parts(idx: np.ndarray, head_frac=0.42, hip_frac=0.78, plan="humanoid"):
    """按几何拆件。返回 {name: (mask, anchor_xy)}。

    - head  : bbox 顶部 42%
    - torso : 42%~78%
    - arm_l / arm_r : 躯干带里和主体**不相连**的左右两侧小块（用连通性判断，不硬切）
    - leg_l / leg_r : 髋线以下、按中线左右分
    """
    bb = content_bbox(idx)
    if bb is None:
        return {}
    y0, y1, x0, x1 = bb
    h = y1 - y0 + 1
    w = x1 - x0 + 1
    cx = (x0 + x1) / 2.0
    y_head = y0 + int(h * head_frac)
    y_hip = y0 + int(h * hip_frac)

    solid = idx >= 0
    parts = {}

    m = np.zeros_like(solid)
    m[y0:y_head, :] = solid[y0:y_head, :]
    parts["head"] = (m, (cx, y_head))

    torso_band = np.zeros_like(solid)
    torso_band[y_head:y_hip, :] = solid[y_head:y_hip, :]

    # ---- 拆手臂：找出躯干带的"核心宽度"，超出核心的部分就是伸在外面的手臂 ----
    # 用逐行宽度推断：核心半宽 = 躯干带上半部分的宽度中位数。
    band = solid[y_head:y_hip, :]
    widths = []
    for r in range(band.shape[0]):
        xs_r = np.where(band[r])[0]
        if len(xs_r):
            widths.append(xs_r.max() - xs_r.min() + 1)
    core_half = 0
    if widths:
        widths.sort()
        core_half = int(round(widths[len(widths) // 2] / 2.0))
    arm_mask_l = np.zeros_like(solid)
    arm_mask_r = np.zeros_like(solid)
    if core_half > 0:
        for y in range(y_head, y_hip):
            row = np.where(solid[y])[0]
            for x in row:
                if x < cx - core_half:
                    arm_mask_l[y, x] = True
                elif x > cx + core_half:
                    arm_mask_r[y, x] = True
    # 禽鸟/带翼的翅膀是**贴着身体**的（不会伸出去），所以强制切两侧一条，
    # 否则部件只拆出几个像素，翅膀根本扇不动。
    if plan in ("bird", "winged") and core_half > 0:
        arm_zone = max(2, int(round(core_half * 0.34)))
        arm_mask_l[:] = False
        arm_mask_r[:] = False
        for y in range(y_head, y_hip):
            for x in range(max(0, int(cx) - core_half), max(0, int(cx) - core_half + arm_zone)):
                if solid[y, x]:
                    arm_mask_l[y, x] = True
            for x in range(int(cx) + core_half - arm_zone, min(solid.shape[1], int(cx) + core_half)):
                if solid[y, x]:
                    arm_mask_r[y, x] = True

    # 关键：肢体掩码往躯干里多给 2px。
    # 之前手臂是一层薄片，绕肩一转就和躯干分开，碎成一片片飘在旁边
    # （实测攻击/挥手那几帧右侧全是碎块）。多给一圈重叠，转 60° 也还连着。
    def _grow_toward_body(mask, steps=2):
        out = mask.copy()
        for _ in range(steps):
            nxt = out.copy()
            nxt[1:, :] |= out[:-1, :]
            nxt[:-1, :] |= out[1:, :]
            nxt[:, 1:] |= out[:, :-1]
            nxt[:, :-1] |= out[:, 1:]
            out = nxt & solid
        return out

    arm_mask_l = _grow_toward_body(arm_mask_l)
    arm_mask_r = _grow_toward_body(arm_mask_r)

    has_arms = arm_mask_l.any() or arm_mask_r.any()

    if has_arms:
        shoulder_y = y_head + max(1, int((y_hip - y_head) * 0.22))
        parts["arm_l"] = (arm_mask_l, (cx - core_half, shoulder_y))
        parts["arm_r"] = (arm_mask_r, (cx + core_half, shoulder_y))
        parts["torso"] = (torso_band & ~arm_mask_l & ~arm_mask_r, (cx, y_hip))
    else:
        parts["torso"] = (torso_band, (cx, y_hip))

    if plan == "quadruped":
        # 四足：把底部按 x 四等分，前两格=前腿，后两格=后腿
        spans = [(x0, x0 + int(w * 0.30)), (x0 + int(w * 0.28), x0 + int(w * 0.50)),
                 (x0 + int(w * 0.50), x0 + int(w * 0.72)), (x0 + int(w * 0.70), x1 + 1)]
        for name, (a, b) in zip(("leg_l", "leg_r", "leg_l2", "leg_r2"), spans):
            mm = np.zeros_like(solid)
            mm[y_hip:y1 + 1, a:b] = solid[y_hip:y1 + 1, a:b]
            if name in parts:
                parts[name] = (parts[name][0] | mm, parts[name][1])
            else:
                parts[name] = (mm, (cx, y_hip))
        return parts

    for side, sel in (("leg_l", slice(x0, int(cx) + 1)), ("leg_r", slice(int(cx) + 1, x1 + 1))):
        mm = np.zeros_like(solid)
        mm[y_hip:y1 + 1, sel] = solid[y_hip:y1 + 1, sel]
        # 腿也一样：往上多给 2px 重叠，髋部旋转后才不会和身体分开
        overlap = max(1, int(round((y1 - y_hip + 1) * 0.25)))
        mm[max(0, y_hip - overlap):y1 + 1, sel] |= solid[max(0, y_hip - overlap):y1 + 1, sel]
        # 两条腿共用同一个髋部枢轴（身体中心线），转动时才不会和躯干脱开
        parts[side] = (mm, (cx, y_hip))
    return parts


def _rotate_layer(layer_idx: np.ndarray, anchor, deg: float, dx=0.0, dy=0.0):
    """把某一层绕 anchor 旋转 deg 度，最近邻采样。返回新画布（同尺寸）。"""
    h, w = layer_idx.shape
    out = np.full((h, w), -1, dtype=np.int32)
    if abs(deg) < 0.01 and abs(dx) < 0.01 and abs(dy) < 0.01:
        return layer_idx.copy()
    r = math.radians(deg)
    ca, sa = math.cos(r), math.sin(r)
    ax, ay = anchor
    ys, xs = np.mgrid[0:h, 0:w]
    # 目标点 → 源点（逆变换）
    px = xs - ax - dx
    py = ys - ay - dy
    sx = ax + px * ca + py * sa
    sy = ay - px * sa + py * ca
    sxi = np.round(sx).astype(int)
    syi = np.round(sy).astype(int)
    ok = (sxi >= 0) & (sxi < w) & (syi >= 0) & (syi < h)
    out[ok] = layer_idx[syi[ok], sxi[ok]]
    return out


# ---------------------------------------------------------------- 动作


def _walk(t: float):
    """走路：腿前后摆 + 躯干反向轻摆 + 头微摆。大图上这套最稳。"""
    s = math.sin(2 * math.pi * t)
    c = math.cos(2 * math.pi * t)
    swing = 21 * s
    return {
        "leg_l": (-swing, 0.0, -max(0.0, -s) * 2.0),   # (旋转, dx, dy)
        "leg_r": (+swing, 0.0, -max(0.0, s) * 2.0),
        "arm_l": (+26 * s, 0.0, 0.0),                  # 手臂/翅膀反相摆
        "arm_r": (-26 * s, 0.0, 0.0),
        "torso": (-2.5 * c, 0.8 * s, -1.0 * abs(s)),
        "head": (1.5 * c, -0.5 * s, -0.8 * abs(s)),
    }


def _idle(t: float):
    """待机呼吸：上下 2px + 头 1px 反向，幅度要够机器/肉眼都能看出来。"""
    s = math.sin(2 * math.pi * t)
    return {"head": (1.6 * s, 0.0, -1.6 * s), "torso": (0.0, 0.0, -1.2 * s),
            "arm_l": (5 * s, 0, 0), "arm_r": (-5 * s, 0, 0),
            "leg_l": (0, 0, 0), "leg_r": (0, 0, 0)}


def _attack(t: float):
    k = math.sin(math.pi * min(1.0, t * 1.3))
    return {"torso": (6 * k, 2.5 * k, 0.0), "head": (4 * k, 1.5 * k, 0.0),
            "arm_r": (-55 * k, 2 * k, -2 * k), "arm_l": (12 * k, 0.0, 0.0),
            "leg_l": (-6 * k, 0, 0), "leg_r": (6 * k, 0, 0)}


def _jump(t: float):
    if t < 0.3:
        k = t / 0.3
        return {"torso": (0, 0, 1.5 * k), "head": (0, 0, 1.0 * k),
                "arm_l": (15 * k, 0, 1.0 * k), "arm_r": (-15 * k, 0, 1.0 * k),
                "leg_l": (8 * k, 0, 0), "leg_r": (-8 * k, 0, 0)}
    if t < 0.65:
        k = (t - 0.3) / 0.35
        return {"torso": (0, 0, -3.0 * k), "head": (0, 0, -2.0 * k),
                "arm_l": (50 * k, 0, -2.0 * k), "arm_r": (-50 * k, 0, -2.0 * k),
                "leg_l": (-10 * k, 0, -2.0 * k), "leg_r": (10 * k, 0, -2.0 * k)}
    k = (t - 0.65) / 0.35
    return {"torso": (0, 0, -3.0 + 3.0 * k), "head": (0, 0, -2.0 + 2.0 * k),
            "arm_l": (50 - 50 * k, 0, -2.0 + 2.0 * k), "arm_r": (-50 + 50 * k, 0, -2.0 + 2.0 * k),
            "leg_l": (-10 + 10 * k, 0, -2.0 + 2.0 * k), "leg_r": (10 - 10 * k, 0, -2.0 + 2.0 * k)}


def _run(t: float):
    """跑：腿摆更大、身体前倾、手臂大幅摆动。"""
    s = math.sin(2 * math.pi * t)
    c = math.cos(2 * math.pi * t)
    swing = 26 * s
    return {
        "leg_l": (-swing, 0.0, -max(0.0, -s) * 3.0),
        "leg_r": (+swing, 0.0, -max(0.0, s) * 3.0),
        "arm_l": (+34 * s, 0.0, -1.0),
        "arm_r": (-34 * s, 0.0, -1.0),
        "torso": (-6.0, 1.2 * s, -1.8 * abs(s)),
        "head": (4.0, -0.6 * s, -1.2 * abs(s)),
    }


def _sit(t: float):
    """坐下/休息：身体下沉、腿收起一点。"""
    s = math.sin(2 * math.pi * t)
    return {
        "leg_l": (0.0, 0.0, -3.0),
        "leg_r": (0.0, 0.0, -3.0),
        "arm_l": (10.0 * s, 0.0, 1.0 + 0.6 * s),
        "arm_r": (-10.0 * s, 0.0, 1.0 + 0.6 * s),
        "torso": (0.0, 0.0, 3.0 + 0.8 * s),
        "head": (1.2 * s, 0.0, 1.5 + 1.2 * s),
    }


CYCLES = {"walk": _walk, "idle": _idle, "attack": _attack, "jump": _jump,
          "run": _run, "sit": _sit}
FRAMES = {"walk": 6, "idle": 4, "attack": 4, "jump": 6, "run": 6, "sit": 4}
Z_ORDER = ["leg_l2", "leg_r2", "leg_l", "leg_r", "arm_l", "arm_r", "torso", "head"]


def _bb(idx):
    ys, xs = np.where(idx >= 0)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def _shift(idx, dx, dy):
    out = np.full_like(idx, -1)
    h, w = idx.shape
    ys, xs = np.where(idx >= 0)
    ny = ys + dy
    nx = xs + dx
    ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
    out[ny[ok], nx[ok]] = idx[ys[ok], xs[ok]]
    return out


def _largest_ratio(idx):
    solid = idx >= 0
    h, w = solid.shape
    seen = np.zeros_like(solid, dtype=bool)
    best = 0
    total = int(solid.sum())
    for y0 in range(h):
        for x0 in range(w):
            if not solid[y0, x0] or seen[y0, x0]:
                continue
            stack = [(y0, x0)]
            seen[y0, x0] = True
            n = 0
            while stack:
                cy, cx = stack.pop()
                n += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            best = max(best, n)
    return best / max(1, total)


def _shift_rows(idx: np.ndarray, offs) -> np.ndarray:
    """按行水平平移（蛇形游走用）。"""
    h, w = idx.shape
    out = np.full_like(idx, -1)
    for y in range(h):
        d = int(round(offs[y] if hasattr(offs, "__len__") else offs))
        if d == 0:
            out[y] = idx[y]
            continue
        row = idx[y]
        dst = np.full(w, -1, dtype=idx.dtype)
        if d > 0:
            dst[d:] = row[:w - d]
        else:
            dst[:w + d] = row[-d:]
        out[y] = dst
    return out


def _slither(idx: np.ndarray, t: float, amp: float = None) -> np.ndarray:
    """蛇形游走：沿身体长轴传播正弦横移。这是蛇类的正确动法。

    振幅按体宽自动算（约体宽的 18%），并且两端振幅衰减，头尾不会甩出画面。
    """
    h, w = idx.shape
    solid = idx >= 0
    ys, xs = np.where(solid)
    if len(ys) == 0:
        return idx.copy()
    y0, y1 = ys.min(), ys.max()
    span = max(1, y1 - y0)
    if amp is None:
        amp = max(1.0, (xs.max() - xs.min()) * 0.18)
    offs = np.zeros(h)
    phase = 2 * math.pi * t
    for y in range(h):
        if y < y0 or y > y1:
            continue
        u = (y - y0) / span
        # 两端衰减，避免头尾跳变
        taper = min(1.0, min(u, 1 - u) * 6 + 0.25)
        offs[y] = amp * taper * math.sin(2 * math.pi * u * 1.15 - phase)
    out = _shift_rows(idx, offs)
    # 抵消整体平移：蛇身可以左右扭，但**包围盒中心不该漂**
    ys2, xs2 = np.where(out >= 0)
    ys1, xs1 = np.where(idx >= 0)
    if len(xs2) and len(xs1):
        dx = int(round((xs2.min() + xs2.max()) / 2 - (xs1.min() + xs1.max()) / 2))
        if dx:
            out = _shift_rows(out, np.full(out.shape[0], -dx))
    return out


def _sway(idx: np.ndarray, t: float, amp: float = None) -> np.ndarray:
    """植物迎风摆：越靠上摆得越大，根部不动。树/花/灌木用这个。"""
    h, w = idx.shape
    solid = idx >= 0
    ys, xs = np.where(solid)
    if len(ys) == 0:
        return idx.copy()
    y0, y1 = int(ys.min()), int(ys.max())
    span = max(1, y1 - y0)
    if amp is None:
        amp = max(1.0, w * 0.050)
    offs = np.zeros(h)
    phase = 2 * math.pi * t
    for y in range(y0, y1 + 1):
        u = (y1 - y) / span          # 0=底部 1=顶部
        offs[y] = amp * (u ** 1.6) * math.sin(phase)
    return _shift_rows(idx, offs)


def _static_bob(idx: np.ndarray, t: float) -> np.ndarray:
    """建筑/道具：1px 上下微动 + 1px 左右轻摆。

    只用上下 1px 的时候，细长物件（法杖、火把）整帧只有 0.8% 像素变化，
    检测会判成"没动作"。加一点水平摆动就够动了。
    """
    s = math.sin(2 * math.pi * t)
    dy = int(round(0.9 * s))
    dx = int(round(0.9 * math.cos(2 * math.pi * t)))
    out = _vshift(idx, dy)
    if dx:
        h, w = out.shape
        moved = np.full_like(out, -1)
        if dx > 0:
            moved[:, dx:] = out[:, :w - dx]
        else:
            moved[:, :w + dx] = out[:, -dx:]
        out = moved
    return out


def _vshift(idx: np.ndarray, dy: int) -> np.ndarray:
    if dy == 0:
        return idx.copy()
    h, w = idx.shape
    out = np.full_like(idx, -1)
    if dy > 0:
        out[dy:, :] = idx[:h - dy, :]
    else:
        out[:h + dy, :] = idx[-dy:, :]
    return out


def _squash_bob(idx: np.ndarray, t: float) -> np.ndarray:
    """团状体能用的动法：整体压扁回弹 + 上下浮。史莱姆/浮游生物就吃这套。

    用**反向映射**（目标像素找源像素）——正向映射会留下空洞，
    之前那版就是因为这个导致"断件 3%"。
    """
    h, w = idx.shape
    solid = idx >= 0
    ys, xs = np.where(solid)
    if len(ys) == 0:
        return idx.copy()
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    ch, cw = y1 - y0 + 1, x1 - x0 + 1
    cx = (x0 + x1) / 2.0

    s = math.sin(2 * math.pi * t)
    sy = 1.0 + 0.11 * s          # 纵向：+11% 拉长 / -11% 压扁
    sx = 1.0 - 0.07 * s          # 横向反相补偿（体积守恒）
    bob = -1.5 * s

    th = max(2.0, ch * sy)
    bottom = y1 + bob
    top = bottom - (th - 1)
    out = np.full_like(idx, -1)
    for y in range(h):
        dv = (y - top) / max(1e-9, (th - 1))
        if dv < 0.0 or dv > 1.0:
            continue
        src_y = y0 + dv * (ch - 1)
        sy_i = min(y1, max(y0, int(round(src_y))))
        for x in range(w):
            sx_i = int(round(cx + (x - cx) / max(1e-6, sx)))
            if 0 <= sx_i < w and idx[sy_i, sx_i] >= 0:
                out[y, x] = idx[sy_i, sx_i]
    return out


def _repair_connectivity(frames, min_ratio: float = 0.18):
    """每帧只保留主连通块（小的碎块删掉）。

    实测：有些 sprite 本身自带一个分离的小块（尾巴/脚和身体差 1px），
    拆件做动作后会被检测判成"断件"。这里兜底：小碎块直接删掉，
    比留着让整条动画不可用要好。
    """
    import numpy as np

    out = []
    for f in frames:
        solid = f >= 0
        if not solid.any():
            out.append(f)
            continue
        h, w = f.shape
        seen = np.zeros_like(solid, dtype=bool)
        comps = []
        for y0 in range(h):
            for x0 in range(w):
                if not solid[y0, x0] or seen[y0, x0]:
                    continue
                st = [(y0, x0)]
                seen[y0, x0] = True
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
            out.append(f)
            continue
        comps.sort(key=len, reverse=True)
        keep = set()
        for c in comps:
            if len(c) >= len(comps[0]) * min_ratio:
                keep.update(c)
        g = f.copy()
        for y0 in range(h):
            for x0 in range(w):
                if solid[y0, x0] and (y0, x0) not in keep:
                    g[y0, x0] = -1
        out.append(g)
    return out


def _motion_ratio(frames):
    """帧间最大差异比例。"""
    if len(frames) < 2:
        return 0.0
    # 注意：要用**掩码**差异，不能用色号差异——
    # 检测器（anim_check）算的是 (帧0实心) != (帧N实心)，
    # 之前这里比的是色号，导致"颜色微变但形状没动"被判成有动作，兜底不触发。
    a = frames[0] >= 0
    total = float(a.size)      # 按**整幅画布**归一，和 anim_check 的算法保持一致
    best = 0.0
    for f in frames[1:]:
        m = f >= 0
        best = max(best, float((a != m).sum()) / total)
    return best


def _body_anchor_x(idx):
    """上半身重心 x —— 用来当"身体不横移"的锚点。

    为什么不用整个包围盒中心：走路时腿会向外摆，包围盒左边被腿撑出去，
    中心就被带偏了（实测四足 6px、人形 3.5px），检测判"水平偏"。
    上半身（头/躯干）在走路时基本不动，拿它当锚最稳。
    """
    import numpy as np

    solid = idx >= 0
    ys, xs = np.where(solid)
    if len(ys) == 0:
        return None
    y0, y1 = ys.min(), ys.max()
    cut = y0 + (y1 - y0) * 0.5
    upper = solid & (np.arange(idx.shape[0])[:, None] <= cut)
    ys2, xs2 = np.where(upper)
    if len(xs2) == 0:
        return float(xs.mean())
    return float(xs2.mean())


def _stabilize_cx(frames, ref_x=None, max_shift: int = 12):
    """把每帧按"上半身重心"对齐，消掉走路时的整体横移。"""
    import numpy as np

    if not frames:
        return frames
    if ref_x is None:
        ref_x = _body_anchor_x(frames[0])
    if ref_x is None:
        return frames
    import numpy as np

    def _bbox_cx(it):
        m = it >= 0
        if not m.any():
            return None
        _ys, _xs = np.where(m)
        return (_xs.min() + _xs.max()) / 2.0

    # 注意：这里要对齐**包围盒中心**，不要用上半身重心——
    # 实测人形第 3 帧抬手臂，上半身重心偏了 3px，按重心纠反而把整体推歪了 3.5px。
    # 引擎和检测器都按包围盒判位置，那就按包围盒对齐。
    base_cx = _bbox_cx(frames[0]) if ref_x is None else None
    out = []
    for f in frames:
        ax = _bbox_cx(f)
        if ax is None:
            out.append(f)
            continue
        target = base_cx if base_cx is not None else ref_x
        dx = int(round(target - ax))
        dx = max(-max_shift, min(max_shift, dx))
        if dx == 0:
            out.append(f)
            continue
        g = np.full_like(f, -1)
        h, w = f.shape
        xs = slice(max(0, dx), w + min(0, dx))
        xs2 = slice(max(0, -dx), w + min(0, -dx))
        g[:, xs] = f[:, xs2]
        out.append(g)
    return out


def _bridge_islands(idx: np.ndarray, min_ratio: float = 0.02) -> np.ndarray:
    """把和主体分离的小碎块**架一条 1px 的桥**接回去。

    为什么不是删掉：删了肢体就"少一块"，用户看到的就是"崩坏"。
    架桥之后形状还在、连通性也有了（像素画里 1px 连接完全够用）。
    """
    out = idx.copy()
    h, w = out.shape
    solid = out >= 0
    if not solid.any():
        return out
    seen = np.zeros((h, w), bool)
    comps = []
    for y0 in range(h):
        for x0 in range(w):
            if not solid[y0, x0] or seen[y0, x0]:
                continue
            st = [(y0, x0)]
            seen[y0, x0] = True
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
    if len(comps) <= 1:
        return out
    comps.sort(key=len, reverse=True)
    main = comps[0]
    main_set = set(main)
    for c in comps[1:]:
        if len(c) < 3:
            continue
        # 找碎块和主体最近的一对像素
        best = None
        for (cy, cx) in c:
            for (my, mx) in main:
                d = abs(cy - my) + abs(cx - mx)
                if best is None or d < best[0]:
                    best = (d, (cy, cx), (my, mx))
        if best is None:
            continue
        _d, (ay, ax), (by, bx) = best
        # 用 Bresenham 画一条 1px 线，颜色取碎块的颜色
        col = out[ay, ax]
        steps = max(abs(by - ay), abs(bx - ax))
        for k in range(steps + 1):
            yy = int(round(ay + (by - ay) * k / max(1, steps)))
            xx = int(round(ax + (bx - ax) * k / max(1, steps)))
            if 0 <= yy < h and 0 <= xx < w and out[yy, xx] < 0:
                out[yy, xx] = col
    return out


def _fill_holes(idx: np.ndarray, max_rounds: int = 4) -> np.ndarray:
    """把**内部空洞**全部填上。

    部件转动/位移后，部件和躯干之间、裙子内侧会留下一圈透明缝，
    放大看就是"割裂/崩坏"。做法：从画布四边往里 flood 一遍透明像素，
    flood 不到的透明像素就是被实体包住的洞 → 用最近的实体颜色补掉。
    """
    out = idx.copy()
    h, w = out.shape
    for _ in range(max_rounds):
        solid = out >= 0
        if solid.all():
            break
        # 从边界 flood
        reach = np.zeros((h, w), dtype=bool)
        stack = []
        for x in range(w):
            if not solid[0, x]:
                stack.append((0, x))
            if not solid[h - 1, x]:
                stack.append((h - 1, x))
        for y in range(h):
            if not solid[y, 0]:
                stack.append((y, 0))
            if not solid[y, w - 1]:
                stack.append((y, w - 1))
        for y, x in stack:
            reach[y, x] = True
        while stack:
            cy, cx = stack.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not solid[ny, nx] and not reach[ny, nx]:
                    reach[ny, nx] = True
                    stack.append((ny, nx))
        hole = (~solid) & (~reach)
        if not hole.any():
            break
        # 安全阀：待填面积超过画布 25% 说明洞判断错了
        # （角色贴边时 flood 到不了外面，整个背景都会被当成洞 → 面积暴涨 180%）
        # 判断标准改成"洞 相对 实体 的占比"：
        # 真正的接缝只有几十个像素；而边框型 sprite（中空）内部本身就是个大洞，
        # 填了会把面积翻倍（实测 an_0 面积 180%）。
        if int(hole.sum()) > max(64, int(solid.sum()) * 0.4):
            break
        ys, xs = np.where(hole)
        changed = False
        for y, x in zip(ys, xs):
            for dy, dx in ((0, -1), (-1, 0), (0, 1), (1, 0), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and out[ny, nx] >= 0:
                    out[y, x] = out[ny, nx]
                    changed = True
                    break
        if not changed:
            break
    return out


def _apply_whole(idx: np.ndarray, dx: float = 0.0, dy: float = 0.0,
                 flip: bool = False, squash: float = 1.0,
                 rot: float = 0.0) -> np.ndarray:
    """整帧的位移 / 左右翻转 / 横向压缩（转身的中间帧用）。

    这层不依赖拆件，任何 sprite 都一定能生效——
    所以"动作看得出区别"至少有这一层保底。
    """
    out = idx
    if squash < 0.999:
        h, w = out.shape
        solid = out >= 0
        if solid.any():
            ys, xs = np.where(solid)
            cx = (xs.min() + xs.max()) / 2.0
            new_w = max(1, int(round((xs.max() - xs.min() + 1) * squash)))
            x0 = int(round(cx - new_w / 2.0))
            canvas = np.full_like(out, -1)
            xi = np.clip((np.arange(new_w) / max(1e-6, squash)).astype(int)
                         + int(xs.min()), 0, w - 1)
            crop = out[:, xi]
            x0 = max(0, min(w - new_w, x0))
            canvas[:, x0:x0 + new_w] = crop
            out = canvas
    if abs(rot) >= 0.5:
        # 整帧绕**脚底中心**旋转：整体倾斜不会产生接缝（只有切件才会撕裂）
        solid = out >= 0
        if solid.any():
            ys, xs = np.where(solid)
            cx = (xs.min() + xs.max()) / 2.0
            base_y = float(ys.max())
            out = _rotate_layer(out, (cx, base_y), float(rot), 0.0, 0.0)
    if flip:
        out = out[:, ::-1].copy()
    if abs(dx) >= 0.5 or abs(dy) >= 0.5:
        # 位移必须夹住：整帧往上跳 7px 会把头切出画布（实测头盔被切出一个白洞）
        solid = out >= 0
        if solid.any():
            ys, xs = np.where(solid)
            h, w = out.shape
            ddx = int(round(dx))
            ddy = int(round(dy))
            ddx = max(-int(xs.min()), min(w - 1 - int(xs.max()), ddx))
            ddy = max(-int(ys.min()), min(h - 1 - int(ys.max()), ddy))
        else:
            ddx, ddy = int(round(dx)), int(round(dy))
        if ddx or ddy:
            out = _shift(out, ddx, ddy)
    return out






def close_small_gaps(idx, max_gap=4):
    """把轮廓上 <=max_gap 像素的小缺口补上（横向+纵向各扫一遍）。

    分段旋转 / 肢体平移之后，交界处的轮廓常出现 1~3px 的凹口。
    这里做形态学"闭运算"的横竖版本：一行里两个实心段之间的短空隙直接填，
    颜色取左段最右那个像素。只影响很小的缺口，不会把角色的自然凹形填平。
    """
    import numpy as np

    out = idx.copy()
    solid = out >= 0
    h, w = out.shape

    for _ in range(2):
        solid = out >= 0
        changed = False
        # 横向
        for y in range(h):
            xs = np.where(solid[y])[0]
            if len(xs) < 2:
                continue
            for a, b in zip(xs[:-1], xs[1:]):
                if 1 < b - a <= max_gap + 1:
                    out[y, a + 1:b] = out[y, a]
                    changed = True
        # 纵向
        solid = out >= 0
        for x in range(w):
            ys = np.where(solid[:, x])[0]
            if len(ys) < 2:
                continue
            for a, b in zip(ys[:-1], ys[1:]):
                if 1 < b - a <= max_gap + 1:
                    out[a + 1:b, x] = out[a, x]
                    changed = True
        if not changed:
            break
    return out

def fill_limb_gap(idx, parts, pose, limb_names=("arm_l", "arm_r")):
    """补"肩窝/胯窝"：肢体移开后留下的缺口，用身体色填上。

    为什么需要：小短手的大肚子角色，手臂一抬，肩关节那块就露出一个内凹缺口
    （实测骑士抬手臂时肩部有个明显的凹）。那其实应该是**肩膀**，不是空气。

    做法：
      1. 未移动的部件合成 body_mask（躯干+头+腿）
      2. 每个移动过的肢体：原始位置 - 移动后位置 = 腾出来的像素
      3. 只补"贴着身体"的那部分（离身体 2px 内），远处的是真正甩出去的空间，不能补
      4. 用身体的众数颜色填，天然和周围一致
    """
    import numpy as np

    body = np.zeros_like(idx, dtype=bool)
    for name, (mask, _anchor) in parts.items():
        if name in limb_names:
            continue
        rot, dx, dy = pose.get(name, (0.0, 0.0, 0.0))
        if abs(rot) < 0.01 and abs(dx) < 0.01 and abs(dy) < 0.01:
            body |= mask
    if not body.any():
        return None

    vals = idx[body]
    if len(vals) == 0:
        return None
    counter = {}
    for v in vals:
        counter[int(v)] = counter.get(int(v), 0) + 1
    body_color = max(counter, key=counter.get)

    # 身体膨胀 2px
    grown = body.copy()
    for _ in range(2):
        nxt = grown.copy()
        nxt[1:, :] |= grown[:-1, :]
        nxt[:-1, :] |= grown[1:, :]
        nxt[:, 1:] |= grown[:, :-1]
        nxt[:, :-1] |= grown[:, 1:]
        grown = nxt

    # 注意：必须是 -1（透明），不能是 0——0 是调色板第 0 号色，
    # 一填就把整个背景染成深色（踩过一次，整张图背景变深棕）
    patch = np.full_like(idx, -1)
    any_patch = False
    for name in limb_names:
        if name not in parts:
            continue
        mask, anchor = parts[name]
        rot, dx, dy = pose.get(name, (0.0, 0.0, 0.0))
        if abs(rot) < 0.5 and abs(dx) < 0.5 and abs(dy) < 0.5:
            continue
        # 移动后的位置：旋转也要算进去（只按平移算的话，旋转腾出的楔形缺口补不到）
        layer = np.where(mask, 1, -1).astype(np.int32)
        rot_layer = _rotate_layer(layer, anchor, rot, dx, dy)
        moved = rot_layer >= 0
        vacated = mask & ~moved & grown
        if vacated.any():
            patch[vacated] = body_color
            any_patch = True
    return patch if any_patch else None



def fit_padding(idx, ratio: float = 0.12):
    """保证角色四周至少留 ratio 比例的空白（Rika 的 padding 规则）。

    为什么要做：动作会让四肢伸出原包围盒，没有留白就会顶到画布边上被裁掉。
    做法：内容超出可动区时，整体等比缩小（最近邻，色号不变）。
    """
    import numpy as np

    solid = idx >= 0
    if not solid.any():
        return idx
    h, w = idx.shape
    ys, xs = np.where(solid)
    cw = xs.max() - xs.min() + 1
    ch = ys.max() - ys.min() + 1
    avail_w = w * (1 - 2 * ratio)
    avail_h = h * (1 - 2 * ratio)
    if cw <= avail_w and ch <= avail_h:
        # 位置也居中一下
        cx = (xs.min() + xs.max()) / 2
        cy = (ys.min() + ys.max()) / 2
        dx = int(round(w / 2 - cx))
        dy = int(round(h / 2 - cy))
        return _shift(idx, dx, dy) if (dx or dy) else idx
    # 需要缩小
    f = min(avail_w / cw, avail_h / ch)
    nw, nh = max(1, int(cw * f)), max(1, int(ch * f))
    from PIL import Image as _Im

    tmp = idx[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    pil = _Im.fromarray(np.where(tmp >= 0, (tmp + 1).astype(np.int32), 0),
                        mode="I")
    pil = pil.resize((nw, nh), _Im.NEAREST)
    a = np.asarray(pil).astype(np.int32)
    small = np.where(a > 0, a - 1, -1).astype(np.int32)
    out = np.full_like(idx, -1)
    x0 = (w - nw) // 2
    y0 = (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def close_loop(frames, tol=0.02):
    """首尾闭合：把第一帧补到末尾。

    如果最后一帧本来就等于第一帧（循环在 n 帧内已闭合），
    再补一帧会变成"多停一帧"，实测 idle 帧间序列末尾会出现 0.0。
    """
    import numpy as np

    if not frames:
        return frames
    last, first = frames[-1], frames[0]
    if last.shape == first.shape and np.array_equal(last, first):
        return list(frames)
    diff = float(np.mean(np.abs(last.astype(np.float64) - first.astype(np.float64))))
    if diff <= tol:
        return list(frames)
    return list(frames) + [frames[0].copy()]


def detect_facing(idx) -> int:
    """判断角色朝右(+1) 还是朝左(-1)：看上半身质量偏向哪边。

    和 fxrun.detect_facing 同一套判断，放这里是为了不循环依赖。
    """
    import numpy as np

    solid = idx >= 0
    ys, xs = np.where(solid)
    if len(xs) == 0:
        return 1
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    h = y1 - y0 + 1
    top = y0 + max(1, int(h * 0.45))
    sub = solid[y0:top, :]
    sxs = np.where(sub)[1]
    if len(sxs) == 0:
        return 1
    center = (x0 + x1) / 2.0
    return 1 if (sxs.max() - center) >= (center - sxs.min()) else -1


def mirror_pose(pose: dict) -> dict:
    """左右镜像部件姿势：旋转角取反、dx 取反、dy 不变。"""
    out = {}
    for name, v in (pose or {}).items():
        rot, dx, dy = (list(v) + [0.0, 0.0, 0.0])[:3]
        out[name] = (-rot, -dx, dy)
    return out


def mirror_whole(w):
    """左右镜像整帧动作。"""
    dx, dy, flip, squash = w[0], w[1], w[2], w[3]
    rot = w[4] if len(w) > 4 else 0.0
    return (-dx, dy, flip, squash, -rot)


def ground_lock(frames, ground=None, skip=("jump", "defeated")):
    """把所有帧的最低点对齐到同一条地线（脚踩住，不飘）。

    为什么需要：腿绕髋旋转会把脚甩到地面以下，整帧起伏会让脚离地。
    跳跃/战败本来就该离开地面，单独跳过。
    """
    import numpy as np

    if not frames:
        return frames, None
    if ground is None:
        bots = []
        for f in frames:
            ys, _xs = np.where(f >= 0)
            if len(ys):
                bots.append(int(ys.max()))
        ground = max(bots) if bots else None
    if ground is None:
        return frames, None
    out = []
    for f in frames:
        ys, _xs = np.where(f >= 0)
        if not len(ys):
            out.append(f)
            continue
        dy = ground - int(ys.max())
        out.append(_vshift(f, dy) if dy else f)
    return out, ground



REF_HEIGHT = 72.0     # 参考角色高度（像素）：以此为 1.0 倍


def motion_scale(idx) -> float:
    """按角色高度算动作幅度倍率。

    同一套像素幅度（手臂 2px、腿 3px）用在 64px 角色上偏大、
    用在 128px 角色上偏小。旋转角本身与尺度无关，只有位移需要缩放。
    """
    solid = idx >= 0
    ys, _xs = np.where(solid)
    if not len(ys):
        return 1.0
    h = float(ys.max() - ys.min() + 1)
    return max(0.55, min(2.0, h / REF_HEIGHT))


def scale_pose(pose: dict, k: float, limb_boost: float = 1.0) -> dict:
    """缩放位移（dx/dy），旋转角保持不变。

    k          按身高缩放（整体幅度）
    limb_boost 按肢体长度补偿：短手臂的角色（鸟、团状）位移要相对更大，
               否则"手臂摆幅/身高"会低到看不见。
    """
    if abs(k - 1.0) < 0.02 and abs(limb_boost - 1.0) < 0.02:
        return pose
    out = {}
    kx = k * limb_boost
    for name, v in (pose or {}).items():
        rot, dx, dy = (list(v) + [0.0, 0.0, 0.0])[:3]
        ndx = float(int(round(dx * kx))) if abs(dx) >= 0.5 else dx * kx
        ndy = float(int(round(dy * k))) if abs(dy) >= 0.5 else dy * k
        out[name] = (rot, ndx, ndy)
    return out


def scale_whole(w, k: float):
    """整帧位移同样缩放；旋转不变。"""
    dx, dy, flip, squash = w[0], w[1], w[2], w[3]
    rot = w[4] if len(w) > 4 else 0.0
    if abs(k - 1.0) < 0.02:
        return w
    return (float(int(round(dx * k))) if abs(dx) >= 0.5 else dx * k,
            float(int(round(dy * k))) if abs(dy) >= 0.5 else dy * k,
            flip, squash, rot)


def limb_boost_for(parts) -> float:
    """按手臂宽度算位移补偿：参考宽度 9px，短则放大（上限 1.8）。"""
    widths = []
    for nm in ("arm_l", "arm_r"):
        if nm in (parts or {}):
            ys, xs = np.where(parts[nm][0])
            if len(xs):
                widths.append(float(xs.max() - xs.min() + 1))
    if not widths:
        return 1.0
    w = sum(widths) / len(widths)
    return max(0.75, min(1.8, 9.0 / max(2.0, w)))

def infer_plan(idx) -> str:
    """按**图像本身**推断体型（别再靠文字描述猜）。

    实测 7 个不同尺寸/形状的素材，segment_parts(humanoid) 全都能拆出四肢，
    四肢占比 18%~33%。而按文字推断会把没写描述的角色全判成 blob，
    结果只会挤压弹跳、完全没有手脚动作。
    """
    h, w = idx.shape
    solid = int((idx >= 0).sum())
    if solid < 12:
        return "object"
    # 极扁或极长的，按蛇形处理
    bw = bh = 0
    try:
        x0, x1, y0, y1 = content_bbox(idx)
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
    except Exception:  # noqa: BLE001
        pass
    if bw and bh:
        if bw >= bh * 2.2:
            return "serpent"
        if bh >= bw * 2.6:
            return "humanoid"      # 细长人形（比如长身角色）
    try:
        parts = segment_parts(idx, plan="humanoid")
        limbs = sum(int(parts[k][0].sum()) for k in ("arm_l", "arm_r", "leg_l", "leg_r")
                    if k in parts)
        if "leg_l" in parts:
            _ys, _xs = np.where(parts["leg_l"][0])
            leg_h = int(_ys.max() - _ys.min() + 1) if len(_ys) else 0
        else:
            leg_h = 0
        if limbs / max(1, solid) >= 0.08 and leg_h >= 4:
            return "humanoid"
    except Exception:  # noqa: BLE001
        pass
    return "blob"


def _leg_foot_x(mask, anchor, rot, dx, dy):
    """腿旋转后，脚底（掩码最低几行）的水平中心。"""
    layer = np.where(mask, 1, -1).astype(np.int32)
    moved = _rotate_layer(layer, anchor, rot, dx, dy) >= 0
    ys, xs = np.where(moved)
    if not len(ys):
        return None
    bottom = ys.max()
    sel = ys >= bottom - 2
    return float(xs[sel].mean())


def plant_feet(parts, pose, max_comp=6.0):
    """支撑脚补偿：把**支撑腿**的脚底水平位置拉回原位。

    只补偿"抬得最少的那条腿"（支撑相），摆动腿不动。
    试过"双腿各自补偿"（v2）：奔跑单调性反而从 0.81 掉到 0.76，
    因为两条腿同时被拉回会抵消摆动。已回退到 v1。
    """
    legs = [n for n in ("leg_l", "leg_r") if n in (parts or {})]
    if len(legs) != 2:
        return pose
    out = {k: tuple(v) for k, v in (pose or {}).items()}
    lifts = {n: out.get(n, (0.0, 0.0, 0.0))[2] for n in legs}
    if lifts[legs[0]] == lifts[legs[1]]:
        return pose
    support = max(legs, key=lambda n: lifts[n])
    mask, anchor = parts[support]
    rot, dx, dy = out.get(support, (0.0, 0.0, 0.0))
    base_x = _leg_foot_x(mask, anchor, 0.0, 0.0, 0.0)
    cur_x = _leg_foot_x(mask, anchor, rot, dx, dy)
    if base_x is None or cur_x is None:
        return pose
    comp = max(-max_comp, min(max_comp, base_x - cur_x))
    if abs(comp) < 0.5:
        return pose
    out[support] = (rot, dx + comp, dy)
    return out



def compose_planted(idx, parts, pose, support):
    """support 可以是单条腿，也可以是它们的列表（双脚同时贴地时用）。"""
    """合成时让**支撑腿绕脚底旋转**（脚不动、髋在动），其余部件正常。

    此前两条 IK 思路都失败：
      v1 绕髋转 + 事后平移补偿：走路单调性 0.57
      v2 双腿都补偿：奔跑反而掉到 0.76
    这一版直接换支点：脚是支点，腿"踩住地面转"，这才是走路的真实力学。
    """
    legs = [support] if isinstance(support, str) else list(support)
    pose2 = {k: tuple(v) for k, v in (pose or {}).items()}
    for lname in legs:
        pose2[lname] = (0.0, 0.0, 0.0)
    canvas = _compose(idx, parts, pose2)
    for lname in legs:
        if lname not in parts:
            continue
        mask, _anchor = parts[lname]
        ys, xs = np.where(mask)
        if not len(ys):
            continue
        foot = (float(xs.mean()), float(ys.max()))
        rot, dx, dy = (pose or {}).get(lname, (0.0, 0.0, 0.0))
        layer = np.where(mask, idx, -1)
        moved = _rotate_layer(layer, foot, rot, dx, dy)
        canvas[moved >= 0] = moved[moved >= 0]
    return canvas

def make_action_frames(idx: np.ndarray, text: str = "", n: int | None = None,
                       plan: str = "humanoid", loop: bool = False,
                       padding: bool = True, facing: int | None = None,
                       pal=None, hit_fx: bool = False):
    """按**用户写的一句话**出动作帧。

    返回 (frames, spec)，spec 里有 name/n/note 供界面回显。

    和旧 make_frames 的区别：
      - 动作由文字解析（actions.parse），不再受固定选项限制
      - 帧数由用户指定（2~12）
      - 动作照做，不再"动不了就退化成呼吸"；接缝和空洞由 _fill_seams/_fill_holes 补
    """
    import actions as ACT

    spec = ACT.parse(text, n or 6, plan)
    frames_n = spec["n"]
    if padding:
        try:
            idx = fit_padding(idx, 0.12)
        except Exception:  # noqa: BLE001
            pass
    parts = {}
    if plan in ("humanoid", "bird", "quadruped", "winged"):
        try:
            parts = segment_parts(idx, plan=plan)
        except Exception:  # noqa: BLE001
            parts = {}

    # 非四肢体型先按自己的基础律动出一版，再叠整帧动作
    base_frames = None
    if plan == "serpent":
        base_frames = [_slither(idx, i / max(1, frames_n)) for i in range(frames_n)]
    elif plan == "blob":
        base_frames = [_squash_bob(idx, i / max(1, frames_n)) for i in range(frames_n)]
    elif plan == "plant":
        base_frames = [_sway(idx, i / max(1, frames_n)) for i in range(frames_n)]
    elif plan in ("object", "building"):
        base_frames = [idx.copy() for _ in range(frames_n)]

    # 朝向：用户指定优先（左右对称的正面角色会被启发式误判，必须能覆盖）
    _facing = int(facing) if facing in (1, -1) else detect_facing(idx)
    _mscale = motion_scale(idx)
    _lboost = limb_boost_for(parts) if parts else 1.0
    _warp = spec.get("warp")
    out = []
    for i in range(frames_n):
        t = i / max(1, frames_n)
        if _warp:
            t = float(_warp(t))
        if base_frames is not None:
            canvas = base_frames[i]
        elif parts:
            _pose = scale_pose(spec["pose"](t), _mscale, _lboost)
            if _facing < 0:
                _pose = mirror_pose(_pose)
            # 走路/奔跑：支撑腿绕脚底旋转（脚踩住）
            canvas = None
            if spec.get("name") in ("walk", "run") and parts:
                try:
                    _legs = [n for n in ("leg_l", "leg_r") if n in parts]
                    if len(_legs) == 2:
                        _lifts = {n: _pose.get(n, (0.0, 0.0, 0.0))[2] for n in _legs}
                        _lo = min(_lifts.values())
                        # 两脚都贴地（差 < 2px）→ 两脚各自绕自己的脚底转，
                        # 平滑掉支撑脚切换那一帧的跳变
                        _grounded = [n for n in _legs if _lifts[n] <= _lo + 2.0]
                        canvas = compose_planted(idx, parts, _pose, _grounded)
                except Exception:  # noqa: BLE001
                    canvas = None
            if canvas is None:
                canvas = _compose(idx, parts, _pose)
        else:
            canvas = idx.copy()
        _w = scale_whole(spec["whole"](t), _mscale)
        if _facing < 0:
            _w = mirror_whole(_w)
        dx, dy, flip, squash = _w[0], _w[1], _w[2], _w[3]
        _rot = _w[4] if len(_w) > 4 else 0.0
        canvas = _apply_whole(canvas, dx, dy, flip, squash, _rot)
        # 关节修补：旋转会把手臂从原位转走，露出楔形缺口。
        # 原来这里只做了 _fill_seams（补边），缺口没补 —— 实测肩部有 1~2px 断层。
        if parts:
            try:
                _pp = scale_pose(spec["pose"](t), _mscale, _lboost)
                if _facing < 0:
                    _pp = mirror_pose(_pp)
                _patch = fill_limb_gap(canvas, parts, _pp)
                if _patch is not None:
                    _hole = (_patch >= 0) & (canvas < 0)
                    canvas[_hole] = _patch[_hole]
            except Exception:  # noqa: BLE001
                pass
        canvas = _fill_seams(canvas, depth=3)
        canvas = _bridge_islands(canvas)
        canvas = _fill_holes(canvas)
        out.append(canvas)
    # 锁地线：除了跳跃/战败，其余动作脚必须踩住（实测会飘 2~8px）。
    # 地线统一取**角色原图**的底边，这样 7 个状态切换时不会上下跳。
    # 只有跳跃该离开地面；战败要倒**在地板上**，不能沉下去（实测沉了 12px）
    _skip = ("jump",)
    if spec.get("name") not in _skip:
        _ys0 = np.where(idx >= 0)[0]
        _ground = int(_ys0.max()) if len(_ys0) else None
        out, _g = ground_lock(out, ground=_ground)

    # 冻结帧（hit-stop）：把前一帧复制一帧，动作瞬间"停住"
    _holds = spec.get("holds") or ()
    for _h in _holds:
        if 0 < _h < len(out):
            out[_h] = out[_h - 1].copy()

    # 打击感：受击闪白、攻击/连击拖影（只用调色板已有颜色，不破坏像素纯度）
    if hit_fx:
        try:
            import folx
            out = folx.apply_hit_fx(out, pal, spec.get("name"))
        except Exception:  # noqa: BLE001
            pass
    if loop:
        out = close_loop(out)
        spec = dict(spec)
        spec["loop"] = True
        spec["note"] = spec.get("note", "") + "（首尾闭合）"
    return out, spec


def make_frames(idx: np.ndarray, kind: str = "walk", n: int | None = None,
                plan: str = "humanoid"):
    """按体型选动法。

    humanoid / bird / quadruped / winged → 部件骨骼（拆件绕关节转）
    serpent → 沿身体传播正弦波的游走
    blob    → 压扁回弹 + 上下浮
    """
    n = n or FRAMES.get(kind, 6)
    if kind in ("attack", "jump"):
        n = FRAMES.get(kind, n)
    if plan == "serpent":
        base_n = n if "n" in dir() else FRAMES.get("walk", 6)
        return [_slither(idx, i / max(1, base_n)) for i in range(base_n)]
    if plan == "blob":
        base_n = n
        return [_squash_bob(idx, i / max(1, base_n)) for i in range(base_n)]
    if plan == "plant":
        return [_sway(idx, i / max(1, n)) for i in range(n)]
    if plan in ("building", "object"):
        return [_static_bob(idx, i / max(1, n)) for i in range(n)]

    # 统一走新的动作系统（按中文动作名），老调用方传 walk/attack/idle 也能用
    _KIND2TEXT = {"walk": "走路", "run": "跑步", "idle": "待机", "attack": "攻击",
                  "jump": "跳", "sit": "蹲下", "flap": "扇翅", "hit": "受击"}
    frames, _spec = make_action_frames(idx, _KIND2TEXT.get(kind, kind), n, plan=plan)
    return frames

    frames = _make_frames_parts(idx, kind, n, plan)
    frames = _repair_connectivity(frames)
    # 走路/跑：腿摆会把包围盒中心带偏，按上半身重心对齐（攻击是前冲，不纠正）
    if kind in ("walk", "run", "idle"):
        # 参照必须是**原图的包围盒中心**（检测器就是拿它对比的），
        # 之前传的是上半身重心，导致整组帧统一偏了 6~9px。
        _ys0, _xs0 = np.where(idx >= 0)
        _ref_cx = ((_xs0.min() + _xs0.max()) / 2.0) if len(_xs0) else None
        frames = _stabilize_cx(frames, ref_x=_ref_cx)
    return frames


def _make_frames_parts(idx: np.ndarray, kind: str = "walk", n: int | None = None,
                       plan: str = "humanoid"):
    """生成动作帧。

    两道保险：
      1. **稳定化**：每帧把包围盒底边对齐回原 sprite、水平中心也拉回原位，
         否则躯干旋转会把整个人推歪（实测 attack 横移 2.5px）。
      2. **连通性兜底**：旋转腿可能让部件和身体断开；一旦最大连通块 < 92%，
         就把腿改成"只平移不旋转"，宁可动作小一点也不出断件。
    """
    n = n or FRAMES.get(kind, 6)
    fn = CYCLES.get(kind, _walk)
    parts = segment_parts(idx, plan=plan)
    if not parts:
        return [idx.copy()]
    base = _bb(idx)
    out = []
    for i in range(n):
        t = i / n
        pose = fn(t)
        # 以前这里会在"断件"时把旋转一步步归零——结果所有动作都退化成同一套
        # 躯干微动（用户看到的就是"每个选项都是同一套呼吸帧"）。
        # 现在动作照做，只在**接缝**上补救：补缝 + 填掉所有内部空洞。
        canvas = _fill_seams(_compose(idx, parts, pose))
        canvas = _fill_holes(canvas)
        # 稳定化
        bb = _bb(canvas)
        if bb and base:
            dx = int(round((base[2] + base[3]) / 2 - (bb[2] + bb[3]) / 2))
            dy = int(round(base[1] - bb[1]))
            if dx or dy:
                canvas = _shift(canvas, dx, dy)
        out.append(canvas)
    return out


def _fill_seams(idx: np.ndarray, depth: int = 2) -> np.ndarray:
    """填接缝：部件转动后会在交界处拉开 1-2px 的透明缝，看起来像"断件"。

    规则：某个透明像素，如果**上下都有不透明像素**（或左右都有），就用上/左那个的颜色补上。
    只补很窄的缝（depth 像素内），不会把背景吃掉。
    """
    out = idx.copy()
    h, w = idx.shape
    for _ in range(depth):
        solid = out >= 0
        add_mask = np.zeros_like(solid)
        for y in range(h):
            for x in range(w):
                if solid[y, x]:
                    continue
                up = y - 1
                while up >= 0 and not solid[up, x] and y - up <= depth:
                    up -= 1
                dn = y + 1
                while dn < h and not solid[dn, x] and dn - y <= depth:
                    dn += 1
                if up >= 0 and dn < h and solid[up, x] and solid[dn, x]:
                    add_mask[y, x] = True
                    continue
                lf = x - 1
                while lf >= 0 and not solid[y, lf] and x - lf <= depth:
                    lf -= 1
                rt = x + 1
                while rt < w and not solid[y, rt] and rt - x <= depth:
                    rt += 1
                if lf >= 0 and rt < w and solid[y, lf] and solid[y, rt]:
                    add_mask[y, x] = True
        if not add_mask.any():
            break
        ys, xs = np.where(add_mask)
        for y, x in zip(ys, xs):
            # 用上方/左方的颜色补
            src = None
            for dy, dx in ((-1, 0), (0, -1), (1, 0), (0, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and out[ny, nx] >= 0:
                    src = out[ny, nx]
                    break
            if src is not None:
                out[y, x] = src
    return out


def _compose(idx, parts, pose):
    canvas = np.full_like(idx, -1)
    for name in Z_ORDER:
        if name not in parts:
            continue
        mask, anchor = parts[name]
        layer = np.where(mask, idx, -1)
        rot, dx, dy = pose.get(name, (0.0, 0.0, 0.0))
        moved = _rotate_layer(layer, anchor, rot, dx, dy)
        canvas[moved >= 0] = moved[moved >= 0]
    return canvas


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/pixelizer")
    from PIL import Image

    from pixelizer import idx_to_rgba

    if len(sys.argv) < 2:
        print("用法: python rig.py <sprite_png> [kind] [frames]")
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
    od = os.path.dirname(src)
    for i, f in enumerate(make_frames(idx, kind, n)):
        idx_to_rgba(f, pal).save(os.path.join(od, f"rig_{kind}_{i:02d}.png"))
    print(f"OK → {od}")
