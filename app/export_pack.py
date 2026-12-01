#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键导出整套角色资源（游戏里直接能用的那种）。

产物（同一个文件夹里）：
  sprite.png       原尺寸精灵（已透明）
  sheet.png        所有动作横排在一张图上（引擎切片用）
  sheet_x6.png     6 倍放大预览（给人看）
  anim.gif         循环动画预览
  palette.gpl      GIMP/Aseprite 能直接导入的调色板
  meta.json        网格尺寸、帧数、动作名、fps、体型、调色板十六进制
  README.txt       怎么用（中文）

为什么需要它：之前每次都是散落一堆文件，拿去引擎里还得手动数格子。
导出成"一个文件夹 + 一份 meta.json"，引擎侧可以直接照 meta 切帧。
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image


def _palette_hex(pal: np.ndarray) -> list:
    return ["#%02x%02x%02x" % tuple(int(round(float(v) * 255)) for v in c[:3]) for c in pal]


def write_gpl(pal: np.ndarray, path: str, name: str = "pixelimagegen") -> str:
    lines = ["GIMP Palette", f"Name: {name}", "Columns: 8", "#"]
    for i, c in enumerate(pal):
        r, g, b = [int(round(float(v) * 255)) for v in c[:3]]
        lines.append(f"{r:3d} {g:3d} {b:3d}\tcolor_{i:02d}  #{r:02x}{g:02x}{b:02x}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def export_pack(out_dir: str, frames: list, pal: np.ndarray, *, plan: str = "humanoid",
                fps: int = 8, scale: int = 6, action: str = "walk") -> dict:
    """frames: [(tag, idx_array), ...]，全部同尺寸。返回产物路径字典。"""
    os.makedirs(out_dir, exist_ok=True)
    from pixelizer import idx_to_rgba

    imgs = []
    for _tag, idx in frames:
        im = idx_to_rgba(idx, pal)
        imgs.append(im)
    if not imgs:
        raise ValueError("没有帧可导出")

    gw, gh = imgs[0].width, imgs[0].height
    n = len(imgs)

    # 单帧
    imgs[0].save(os.path.join(out_dir, "sprite.png"))

    # 横排 sheet
    sheet = Image.new("RGBA", (gw * n, gh), (0, 0, 0, 0))
    for i, im in enumerate(imgs):
        sheet.paste(im, (i * gw, 0))
    sheet.save(os.path.join(out_dir, "sheet.png"))

    # 放大预览
    sheet_x = sheet.resize((sheet.width * scale, sheet.height * scale), Image.NEAREST)
    sheet_x.save(os.path.join(out_dir, f"sheet_x{scale}.png"))

    # GIF
    gif = os.path.join(out_dir, "anim.gif")
    try:
        import gifout
        gif = gifout.save_gif(imgs, gif, fps=fps, scale=scale) or ""
    except Exception:  # noqa: BLE001
        gif = ""

    # 调色板
    gpl = write_gpl(pal, os.path.join(out_dir, "palette.gpl"), name=f"pixelimagegen_{action}")

    meta = {
        "generator": "像素绘画图生成器 / PixelImageGenerator",
        "action": action,
        "body_plan": plan,
        "grid": [gw, gh],
        "frames": n,
        "fps": fps,
        "layout": "horizontal",
        "sheet": "sheet.png",
        "sprite": "sprite.png",
        "gif": os.path.basename(gif) if gif else None,
        "palette": _palette_hex(pal),
        "frame_boxes": [[i * gw, 0, gw, gh] for i in range(n)],
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    readme = f"""像素绘画图生成器导出包
================
动作       : {action}
体型       : {plan}
单帧尺寸   : {gw} x {gh}（网格单位，不是像素放大后的尺寸）
帧数       : {n}
建议帧率   : {fps} fps
排列方式   : 横排，从左到右 = 第 0 帧到第 {n - 1} 帧

文件说明
--------
sprite.png     单帧精灵（已抠成透明底）
sheet.png      全部帧横排（引擎按 meta.json 的 frame_boxes 切）
sheet_x{scale}.png  {scale} 倍放大预览，只给人看
anim.gif       循环预览
palette.gpl    Aseprite / GIMP 可直接导入的调色板
meta.json      机器可读的元信息（网格、帧数、帧框、色板）

引擎里怎么用
------------
1) 把 sheet.png 导入；2) 按 meta.json 的 grid 设单帧宽高；
3) 横排从左往右切 {n} 帧；4) 播放速度设 {fps} fps。
注意：像素画**不要**开线性过滤/抗锯齿，用最近邻(Nearest)采样。
"""
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write(readme)

    return {"dir": out_dir, "sprite": os.path.join(out_dir, "sprite.png"),
            "sheet": os.path.join(out_dir, "sheet.png"), "gif": gif, "gpl": gpl,
            "meta": os.path.join(out_dir, "meta.json"),
            "readme": os.path.join(out_dir, "README.txt")}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "pixelizer"))
    import rig  # noqa: E402
    from pixelizer import rgba_to_index  # noqa: E402

    src = sys.argv[1]
    od = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(src)
    plan = sys.argv[3] if len(sys.argv) > 3 else "humanoid"
    idx, pal = rgba_to_index(Image.open(src))
    frames = [(f"f{i}", f) for i, f in enumerate(rig.make_frames(idx, "walk", plan=plan))]
    print(export_pack(od, frames, pal, plan=plan, action="walk"))
