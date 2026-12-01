# -*- coding: utf-8 -*-
"""动画质量量尺：给任何一个动画（我们的、别人的、截图导出的）算同一套指标。

用法：
    python app\bench_anim.py <目录 | GIF 文件>

目录里按文件名顺序取 png 当帧；GIF 会逐帧拆开。

输出指标（都是客观量，不靠眼睛）：
    frames        帧数
    size          单帧尺寸
    colors        每帧色数（像素感：越少越"像素"）
    sharp         边缘锐度（相邻像素灰度差均值；越高越硬边）
    motion        帧间平均差异（动作幅度）
    loop_gap      首尾帧差异（循环是否闭合，越小越闭合）
    drift         每帧与第一帧的差异（角色是否漂移）
"""
import json
import os
import sys

import numpy as np
from PIL import Image


def load_frames(target):
    if os.path.isdir(target):
        import re
        # 只收"逐帧"文件（f00.png / 00.png / walk_0.png），
        # 别把 sheet.png / atlas.png 也当帧（会把指标带偏，实测过）
        names = []
        for f in os.listdir(target):
            if not f.lower().endswith((".png", ".webp")):
                continue
            if any(k in f.lower() for k in ("sheet", "atlas", "preview")):
                continue
            names.append(f)

        def _key(n):
            m = re.findall(r"(\d+)", n)
            return (int(m[-1]) if m else 0, n)

        names.sort(key=_key)
        return [Image.open(os.path.join(target, n)).convert("RGBA") for n in names], "dir"
    im = Image.open(target)
    if getattr(im, "n_frames", 1) > 1:
        out = []
        for i in range(im.n_frames):
            im.seek(i)
            out.append(im.convert("RGBA"))
        return out, "gif"
    return [im.convert("RGBA")], "single"


def rsize(im, size=None):
    if size and (im.width, im.height) != size:
        return im.resize(size, Image.NEAREST)
    return im


def metrics(imgs):
    if not imgs:
        raise SystemExit("没有帧")
    size = imgs[0].size
    imgs = [rsize(i, size) for i in imgs]
    rgbs = [np.asarray(i.convert("RGB"), dtype=np.float32) for i in imgs]

    colors, sharp = [], []
    for im in imgs:
        rgba = np.asarray(im)
        vis = rgba[:, :, 3] >= 128 if rgba.shape[2] == 4 else np.ones(rgba.shape[:2], bool)
        a = rgba[:, :, :3][vis]
        # 只数"看得见"的像素，否则透明区会被当成一种颜色（和 anim_check 对不上）
        colors.append(int(len(np.unique(a.reshape(-1, 3), axis=0))) if a.size else 0)
        g = np.asarray(im.convert("L"), dtype=np.float32)
        sharp.append(float(np.abs(np.diff(g, axis=1)).mean()))

    diffs = [float(np.abs(rgbs[i] - rgbs[i + 1]).mean()) for i in range(len(rgbs) - 1)]
    loop_gap = float(np.abs(rgbs[-1] - rgbs[0]).mean()) if len(rgbs) > 1 else 0.0
    drift = [float(np.abs(a - rgbs[0]).mean()) for a in rgbs]

    return {
        "frames": len(imgs),
        "size": list(size),
        "colors": colors,
        "colors_mean": round(float(np.mean(colors)), 1),
        "sharp_mean": round(float(np.mean(sharp)), 2),
        "motion_mean": round(float(np.mean(diffs)) if diffs else 0.0, 2),
        "motion_max": round(float(max(diffs)) if diffs else 0.0, 2),
        "loop_gap": round(loop_gap, 2),
        "drift_max": round(float(max(drift)) if drift else 0.0, 2),
    }


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    target = sys.argv[1]
    imgs, kind = load_frames(target)
    m = metrics(imgs)
    m["source"] = os.path.abspath(target)
    m["kind"] = kind
    print(json.dumps(m, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
