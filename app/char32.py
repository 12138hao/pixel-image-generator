#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""星露谷风小尺寸角色生成（程序化、确定性）。

为什么另起一条路
----------------
星露谷的角色是 **16×32** 的小 sprite，不是 128×128 的大图。
小尺寸下"可读性"压倒一切：轮廓清楚、色块简单、头大身小、明暗只分两三档。
这个尺寸完全可以用代码精确控制——每个像素放哪都是决定的，
所以能做到 **100% 可用率 + 动作绝对一致**，而这正是扩散模型做不到的。

坐标系：画布 CW×CH（默认 32×32），角色居中站在底部。
输出：索引图 idx（-1=透明）+ 调色板 pal（0..1 浮点 RGB）。
"""
from __future__ import annotations

import numpy as np

# 调色板序号（固定顺序，方便导出）
OUTLINE, SKIN, SKIN_S, HAIR, HAIR_L, HAIR_S, EYE, SHIRT, SHIRT_S, PANTS, PANTS_S, SHOE, WHITE = range(13)

DEFAULT_PAL = {
    OUTLINE: (0.16, 0.12, 0.12),
    SKIN: (0.98, 0.82, 0.66),
    SKIN_S: (0.86, 0.66, 0.50),
    HAIR: (0.42, 0.26, 0.14),
    HAIR_L: (0.60, 0.40, 0.22),
    HAIR_S: (0.28, 0.16, 0.09),
    EYE: (0.18, 0.14, 0.20),
    SHIRT: (0.35, 0.55, 0.78),
    SHIRT_S: (0.24, 0.40, 0.62),
    PANTS: (0.30, 0.30, 0.38),
    PANTS_S: (0.20, 0.20, 0.28),
    SHOE: (0.24, 0.16, 0.12),
    WHITE: (0.98, 0.98, 0.98),
}

CW, CH = 32, 32


def _px(a, x, y, v):
    if 0 <= y < a.shape[0] and 0 <= x < a.shape[1]:
        a[y, x] = v


def _rect(a, x0, y0, x1, y1, v):
    """闭区间填充。"""
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            _px(a, x, y, v)


def _hline(a, x0, x1, y, v):
    for x in range(x0, x1 + 1):
        _px(a, x, y, v)


def _vline(a, x, y0, y1, v):
    for y in range(y0, y1 + 1):
        _px(a, x, y, v)


def outline_pass(idx: np.ndarray, color=OUTLINE) -> np.ndarray:
    """给不透明区域加 1px 外描边（只描外轮廓，不描内部交界）。"""
    out = idx.copy()
    solid = idx >= 0
    h, w = idx.shape
    for y in range(h):
        for x in range(w):
            if solid[y, x]:
                continue
            near = False
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and solid[ny, nx]:
                    near = True
                    break
            if near:
                out[y, x] = color
    return out


# ---------------------------------------------------------------- 身体构件

def _draw_legs(a, cx, leg_top, leg_h, frame, pal, leg_w=3, gap=1):
    """两条腿 + 鞋。walk: 0/2 站直，1 抬左腿，3 抬右腿。"""
    left_x1 = cx - (gap + 1) // 2
    left_x0 = left_x1 - leg_w + 1
    right_x0 = left_x1 + gap + 1
    right_x1 = right_x0 + leg_w - 1
    for side, x0, x1 in (("l", left_x0, left_x1), ("r", right_x0, right_x1)):
        lift = 0
        if frame % 4 == 1 and side == "l":
            lift = 1
        if frame % 4 == 3 and side == "r":
            lift = 1
        h = leg_h - lift * 2
        _rect(a, x0, leg_top, x1, leg_top + h - 1, PAL_PANTS)
        _vline(a, x1, leg_top, leg_top + h - 1, PAL_PANTS_S)
        # 鞋：比腿宽 1px，落在最下面（两脚之间同样留 1px 缝）
        sy = leg_top + h
        sx0 = x0 - 1 if side == "l" else x0
        sx1 = x1 if side == "l" else x1 + 1
        _hline(a, sx0, sx1, sy, PAL_SHOE)


def _draw_body(a, cx, top, body_w, body_h, pal, frame):
    x0 = cx - body_w // 2
    x1 = x0 + body_w - 1
    _rect(a, x0, top, x1, top + body_h - 1, PAL_SHIRT)
    _vline(a, x1, top, top + body_h - 1, PAL_SHIRT_S)
    # 领口（露出脖子皮肤）
    _hline(a, cx - 1, cx + 1, top, PAL_SKIN)
    _px(a, cx, top, PAL_SKIN_S)


def _draw_arms(a, cx, top, body_w, arm_len, frame):
    x0 = cx - body_w // 2
    x1 = x0 + body_w - 1
    swing = [0, 1, 0, -1][frame % 4]
    # 手臂和身体之间留 1px 空隙，描边会把两边都描出来 → 手臂才看得见
    for side, ax in (("l", x0 - 2), ("r", x1 + 2)):
        dy = swing if side == "l" else -swing
        _vline(a, ax, top + 1 + dy, top + arm_len - 1 + dy, PAL_SHIRT)
        _px(a, ax, top + arm_len + dy, PAL_SKIN)     # 手


def _draw_head(a, cx, top, head_w, head_h, dirn, pal, frame):
    x0 = cx - head_w // 2
    x1 = x0 + head_w - 1
    y0 = top
    y1 = top + head_h - 1
    _rect(a, x0, y0, x1, y1, PAL_SKIN)
    # 四角削圆（去掉 4 个角像素，脑袋才不是方块）
    for (qx, qy) in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        _px(a, qx, qy, -1)
    # 脸右侧阴影
    _vline(a, x1 - 1, y0 + 1, y1, PAL_SKIN_S)

    if dirn == "up":
        # 背面：整个脑袋都是头发
        _rect(a, x0, y0, x1, y1 - 1, PAL_HAIR)
        _hline(a, x0, x1, y0, PAL_HAIR_L)
        _hline(a, x0, x1, y1 - 1, PAL_HAIR_S)
        return

    hair_rows = max(3, head_h // 3)
    ey = y0 + hair_rows + 1

    if dirn == "down":
        # 正面：顶部头发 + 两侧鬓角
        _rect(a, x0, y0, x1, y0 + hair_rows - 1, PAL_HAIR)
        _hline(a, x0 + 1, x1 - 2, y0, PAL_HAIR_L)
        _vline(a, x0, y0, y0 + hair_rows + 1, PAL_HAIR)
        _vline(a, x1, y0, y0 + hair_rows, PAL_HAIR)
        _px(a, x0, y0 + hair_rows + 2, PAL_HAIR)
        _px(a, x1, y0 + hair_rows + 1, PAL_HAIR)
        _px(a, cx - 2, ey, PAL_EYE)
        _px(a, cx + 1, ey, PAL_EYE)
        _px(a, cx - 1, ey + 2, PAL_SKIN_S)
        _px(a, cx, ey + 2, PAL_SKIN_S)
        return

    # 侧面：后脑一大片头发 + 前脸一块皮肤 + 鼻子凸出 1px
    if dirn == "right":
        back_x0, back_x1 = x0, cx            # 头发盖后脑（左半边）
        face_x0, face_x1 = cx + 1, x1
        nose_x = x1 + 1
        eye_x = cx + 1
    else:
        back_x0, back_x1 = cx + 1, x1
        face_x0, face_x1 = x0, cx
        nose_x = x0 - 1
        eye_x = cx - 1
    _rect(a, back_x0, y0, back_x1, y1 - 1, PAL_HAIR)
    _hline(a, back_x0, back_x1, y0, PAL_HAIR_L)
    _vline(a, back_x1 if dirn == "right" else back_x0, y0, y1 - 1, PAL_HAIR_S)
    # 额头一小撮头发压到脸上
    _hline(a, face_x0, face_x1, y0, PAL_HAIR)
    _px(a, face_x0 if dirn == "right" else face_x1, y0 + 1, PAL_HAIR)
    # 眼睛
    _px(a, eye_x, ey, PAL_EYE)
    # 鼻子（凸出轮廓 1px）
    _px(a, nose_x, ey + 1, PAL_SKIN)
    _px(a, nose_x, ey + 1, PAL_SKIN)
    _px(a, face_x1 if dirn == "right" else face_x0, ey + 2, PAL_SKIN_S)


def build_character(dirn="down", frame=0, pal=None, cw=CW, ch=CH) -> np.ndarray:
    """画一帧：竖着分 头 / 身 / 腿 三段，比例接近星露谷（瘦高）。"""
    global PAL_SKIN, PAL_SKIN_S, PAL_HAIR, PAL_HAIR_L, PAL_HAIR_S, PAL_EYE
    global PAL_SHIRT, PAL_SHIRT_S, PAL_PANTS, PAL_PANTS_S, PAL_SHOE, PAL_OUTLINE
    PAL_OUTLINE, PAL_SKIN, PAL_SKIN_S, PAL_HAIR, PAL_HAIR_L, PAL_HAIR_S, PAL_EYE, \
        PAL_SHIRT, PAL_SHIRT_S, PAL_PANTS, PAL_PANTS_S, PAL_SHOE, PAL_WHITE = range(13)

    a = np.full((ch, cw), -1, dtype=np.int32)
    cx = cw // 2

    head_w = max(9, round(cw * 0.36))     # 32 → 12
    head_h = max(8, round(ch * 0.29))     # 32 → 9
    body_w = max(7, round(cw * 0.28))     # 32 → 9
    body_h = max(6, round(ch * 0.29))     # 32 → 9
    leg_h = max(4, round(ch * 0.17))      # 32 → 5
    arm_len = body_h - 1

    ground = ch - 3
    leg_top = ground - leg_h - 1
    body_top = leg_top - body_h
    head_top = body_top - head_h + 1

    _draw_legs(a, cx, leg_top, leg_h, frame, pal, leg_w=max(2, body_w // 3), gap=1)
    _draw_body(a, cx, body_top, body_w, body_h, pal, frame)
    # 脖子（1 行皮肤，露出一点才不像头粘在身上）
    _hline(a, cx - 1, cx + 1, body_top - 1, PAL_SKIN)
    _px(a, cx + 1, body_top - 1, PAL_SKIN_S)
    _draw_arms(a, cx, body_top, body_w, arm_len, frame)
    _draw_head(a, cx, head_top, head_w, head_h, dirn, pal, frame)
    return outline_pass(a)


# ---------------------------------------------------------------- 输出

def to_rgba(idx: np.ndarray, pal=DEFAULT_PAL) -> np.ndarray:
    h, w = idx.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    for ci, rgb in pal.items():
        m = idx == ci
        if m.any():
            out[m, 0] = int(rgb[0] * 255)
            out[m, 1] = int(rgb[1] * 255)
            out[m, 2] = int(rgb[2] * 255)
            out[m, 3] = 255
    return out


DIRECTIONS = ("down", "left", "right", "up")
WALK_FRAMES = 4

if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/pixelizer")
    from PIL import Image

    od = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(od, exist_ok=True)
    scale = 10
    tiles = []
    for d in DIRECTIONS:
        row = []
        for f in range(WALK_FRAMES):
            idx = build_character(d, f)
            im = Image.fromarray(to_rgba(idx), "RGBA")
            im.resize((im.width * scale, im.height * scale), Image.NEAREST).save(
                os.path.join(od, f"char_{d}_{f}.png"))
            row.append(im)
        tiles.append(row)
    # 拼一张 4 方向 × 4 帧的检查图
    W, H = tiles[0][0].size
    sheet = Image.new("RGBA", (W * 4, H * 4), (240, 240, 240, 255))
    for r, row in enumerate(tiles):
        for c, im in enumerate(row):
            sheet.paste(im, (c * W, r * H), im)
    sheet.resize((sheet.width * 4, sheet.height * 4), Image.NEAREST).save(
        os.path.join(od, "char_sheet.png"))
    print(f"OK → {os.path.join(od, 'char_sheet.png')}")
