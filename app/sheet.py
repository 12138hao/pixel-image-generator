#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把多帧像素 PNG 拼成 sprite sheet 长条 + sheet.json + 放大预览。

用法：
  py app/sheet.py --pngs a.png b.png c.png --out dir --name hero [--layout horizontal|vertical|grid]
                  [--cols 2] [--scale 4] [--fps 8] [--loop loop|pingpong|once]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image


def checker_bg(w, h, s=8):
    a = np.zeros((h, w, 3), dtype=np.uint8) + 255
    yy, xx = np.mgrid[0:h, 0:w]
    a[((yy // s) + (xx // s)) % 2 == 0] = 205
    return Image.fromarray(a, "RGB").convert("RGBA")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pngs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="sprite")
    ap.add_argument("--layout", default="horizontal", choices=["horizontal", "vertical", "grid"])
    ap.add_argument("--cols", type=int, default=0, help="grid 布局的列数（0=自动接近正方形）")
    ap.add_argument("--pad", type=int, default=0, help="帧间距（原生像素）")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--loop", default="loop", choices=["loop", "pingpong", "once"])
    ap.add_argument("--gif", action="store_true", help="额外导出动图预览")
    args = ap.parse_args()

    frames = [Image.open(p).convert("RGBA") for p in args.pngs]
    fw = max(f.width for f in frames)
    fh = max(f.height for f in frames)
    n = len(frames)

    if args.layout == "horizontal":
        cols, rows = n, 1
    elif args.layout == "vertical":
        cols, rows = 1, n
    else:
        cols = args.cols or int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))

    pad = args.pad
    W = cols * fw + (cols - 1) * pad
    H = rows * fh + (rows - 1) * pad
    sheet = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for i, f in enumerate(frames):
        c, r = i % cols, i // cols
        x = c * (fw + pad)
        y = r * (fh + pad)
        sheet.alpha_composite(f, (x, y))
    os.makedirs(args.out, exist_ok=True)
    sheet_path = os.path.join(args.out, f"{args.name}_sheet.png")
    sheet.save(sheet_path)

    # 放大预览（棋盘底）
    z = max(1, args.scale)
    bg = checker_bg(W * z, H * z, max(4, 4 * z // 2))
    bg.alpha_composite(sheet.resize((W * z, H * z), Image.NEAREST))
    prev_path = os.path.join(args.out, f"{args.name}_sheet_x{z}.png")
    bg.convert("RGB").save(prev_path)

    meta = {
        "name": args.name,
        "frame_width": fw,
        "frame_height": fh,
        "frame_count": n,
        "layout": args.layout,
        "columns": cols,
        "rows": rows,
        "padding": pad,
        "fps": args.fps,
        "loop_mode": args.loop,
        "durations": [round(1000 / max(1, args.fps))] * n,
        "images": [os.path.basename(p) for p in args.pngs],
        "sheet": os.path.basename(sheet_path),
    }
    meta_path = os.path.join(args.out, f"{args.name}_sheet.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    gif_path = None
    if args.gif:
        # GIF 预览：透明区域压在浅灰底上（GIF 只支持 1bit 透明，预览用不折腾）
        g = max(1, args.scale)
        frames_rgb = []
        for f in frames:
            bg = Image.new("RGBA", f.size, (235, 235, 235, 255))
            bg.alpha_composite(f)
            frames_rgb.append(bg.convert("RGB").resize((fw * g, fh * g), Image.NEAREST))
        gif_path = os.path.join(args.out, f"{args.name}.gif")
        frames_rgb[0].save(gif_path, save_all=True, append_images=frames_rgb[1:],
                           duration=int(1000 / max(1, args.fps)), loop=0, optimize=False)

    print(f"[OK] {sheet_path}  {W}x{H}  ({n} 帧 {fw}x{fh}, {cols}列×{rows}行)")
    print(f"     {prev_path}")
    print(f"     {meta_path}")
    if gif_path:
        print(f"     {gif_path}")


if __name__ == "__main__":
    main()
