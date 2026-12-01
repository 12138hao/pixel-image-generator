# -*- coding: utf-8 -*-
"""从 icon_src.png 生成应用图标（icon.png / icon.ico）。

为什么要这个脚本：图标是抠图 + 多尺寸导出得到的，重跑一遍就能复现，
不用手工作图。

用法：
    python desktop\\make_icon.py
输入：desktop/icon_src.png（原图，灰底）
输出：desktop/icon.png（512×512，透明）
      desktop/icon.ico（16~256 多尺寸）
"""
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "icon_src.png")
OUT_PNG = os.path.join(HERE, "icon.png")
OUT_ICO = os.path.join(HERE, "icon.ico")

BG = np.array([172, 170, 171], dtype=np.int16)   # 原图灰底
TOL = 26          # 判定为背景的容差
TOL_EDGE = 52     # 紧邻背景的抗锯齿像素放宽一点，去掉灰边


def remove_background(im: Image.Image) -> Image.Image:
    """从四边洪水填充去掉与四角同色的背景。"""
    a = np.asarray(im.convert("RGBA")).copy()
    h, w = a.shape[:2]
    dist = np.abs(a[:, :, :3].astype(np.int16) - BG).max(axis=2)
    bg_like = dist <= TOL

    visited = np.zeros((h, w), dtype=bool)
    stack = []
    for x in range(w):
        for y in (0, h - 1):
            if bg_like[y, x]:
                stack.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if bg_like[y, x]:
                stack.append((y, x))

    while stack:
        y, x = stack.pop()
        if visited[y, x] or not bg_like[y, x]:
            continue
        visited[y, x] = True
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and bg_like[ny, nx]:
                stack.append((ny, nx))

    # 边缘清理：贴着透明区、颜色仍接近背景的像素也清掉
    near = np.zeros((h, w), dtype=bool)
    near[1:, :] |= visited[:-1, :]
    near[:-1, :] |= visited[1:, :]
    near[:, 1:] |= visited[:, :-1]
    near[:, :-1] |= visited[:, 1:]
    visited |= near & (dist <= TOL_EDGE)

    a[:, :, 3] = np.where(visited, 0, 255).astype(np.uint8)
    return Image.fromarray(a, "RGBA")


def to_square(im: Image.Image, margin: float = 1.12) -> Image.Image:
    """裁到内容，再放到正方形画布上（留边距）。"""
    solid = np.asarray(im)[:, :, 3] > 0
    ys, xs = np.where(solid)
    crop = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    side = int(max(crop.size) * margin)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return canvas


def main():
    if not os.path.exists(SRC):
        raise SystemExit(f"找不到原图：{SRC}")
    im = to_square(remove_background(Image.open(SRC)))
    im.resize((512, 512), Image.LANCZOS).save(OUT_PNG)
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    im.resize((256, 256), Image.LANCZOS).save(OUT_ICO, format="ICO", sizes=sizes)
    print("已生成：", OUT_PNG)
    print("已生成：", OUT_ICO)


if __name__ == "__main__":
    main()
