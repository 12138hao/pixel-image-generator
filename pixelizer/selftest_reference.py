#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pixelizer 自检：拿参考图（8 倍放大）做往返测试。

思路：参考图是 8× 放大的 64×64 帧。把它当「生成原图」喂给 Pixelizer，
看能不能还原出接近原生 64×64 的结果。若能还原，说明后处理链路是可信的，
后面 AI 出图不行那就是模型的问题，不是后处理的问题。
"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pixelizer import pixelize, idx_to_rgba, upscale_preview, detect_block  # noqa: E402

REF = r"D:\h\my-game-picture\assets\naiwa_sheet.png"
OUT = r"D:\豆包产物\12_像素画生成软件\pixelizer\selftest"
FRAME = 0


def ground_truth_native(frame: np.ndarray, factor: int = 8) -> tuple[np.ndarray, int]:
    """找出最佳对齐偏移，按 factor 最近邻取样得到原生网格。"""
    h, w, _ = frame.shape
    best = None
    for oy in range(factor):
        for ox in range(factor):
            ys = np.arange(oy, h, factor)
            xs = np.arange(ox, w, factor)
            sample = frame[np.ix_(ys, xs)]
            # 用块内方差衡量对齐好坏
            var = 0.0
            cnt = 0
            for dy in range(0, factor, 2):
                for dx in range(0, factor, 2):
                    yy = ys + dy
                    xx = xs + dx
                    yy = yy[yy < h]
                    xx = xx[xx < w]
                    if len(yy) == 0 or len(xx) == 0:
                        continue
                    sub = frame[np.ix_(yy, xx)]
                    var += float(np.abs(sub.astype(np.int16) - sample[:len(yy), :len(xx)].astype(np.int16)).mean())
                    cnt += 1
            score = var / max(1, cnt)
            if best is None or score < best[0]:
                best = (score, ox, oy, sample)
    return best[3], best[1] * 100 + best[2]


def main():
    os.makedirs(OUT, exist_ok=True)
    sheet = Image.open(REF).convert("RGBA")
    W, H = sheet.size
    fw = W // 4
    frame0 = sheet.crop((FRAME * fw, 0, (FRAME + 1) * fw, H))
    frame_path = os.path.join(OUT, f"ref_frame{FRAME}.png")
    frame0.save(frame_path)
    arr = np.asarray(frame0)
    print(f"参考帧: {frame0.size}")

    # 1) 块探测（对自己的检测器做一次体检）
    rgb = arr[:, :, :3].astype(np.float64) / 255.0
    k, det = detect_block(rgb)
    print(f"块探测: block={k}  err={det['err_at_block']}  jump={det['jump']}  run_mode={det['run_length_mode']}")

    # 2) 原生真值（8 倍最近邻取样）
    gt, code = ground_truth_native(arr, 8)
    print(f"真值原生网格: {gt.shape[1]}x{gt.shape[0]}  (对齐偏移 code={code})")
    Image.fromarray(gt, "RGBA").save(os.path.join(OUT, "gt_native_64.png"))

    # 3) 过 Pixelizer
    res = pixelize(frame0, 64, 64, n_colors=32, block=None, outline=True, dither=False, align="bottom")
    idx, pal, log = res["index"], res["palette"], res["log"]
    idx_to_rgba(idx, pal).save(os.path.join(OUT, "pixelizer_roundtrip_64.png"))
    upscale_preview(idx, pal, 8).save(os.path.join(OUT, "pixelizer_roundtrip_x8.png"))

    # 4) 比对：把真值和对齐后的结果都裁到内容再比
    def bbox(a):
        ys, xs = np.where(a[:, :, 3] > 128)
        return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    gy0, gy1, gx0, gx1 = bbox(gt)
    gt_c = gt[gy0:gy1, gx0:gx1]
    print(f"真值内容框: {gt_c.shape[1]}x{gt_c.shape[0]}")

    ys, xs = np.where(idx >= 0)
    ours = idx[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    print(f"Pixelizer 内容框: {ours.shape[1]}x{ours.shape[0]}")

    gt_rgba = Image.fromarray(gt_c, "RGBA")
    ours_rgba = idx_to_rgba(ours, pal)
    pad_h = max(gt_rgba.height, ours_rgba.height) + 8
    pad_w = gt_rgba.width + ours_rgba.width + 24
    canvas = Image.new("RGBA", (pad_w, pad_h), (245, 245, 245, 255))
    canvas.alpha_composite(gt_rgba, (8, pad_h - 4 - gt_rgba.height))
    canvas.alpha_composite(ours_rgba, (gt_rgba.width + 16, pad_h - 4 - ours_rgba.height))
    canvas.resize((canvas.width * 8, canvas.height * 8), Image.NEAREST).save(
        os.path.join(OUT, "selftest_side_by_side_x8.png"))
    print(f"[OK] 自检图 -> {os.path.join(OUT, 'selftest_side_by_side_x8.png')}")

    # 5) 若尺寸一致，算逐像素一致率
    if gt_c.shape[:2] == ours.shape[:2]:
        gt_idx = np.full(ours.shape, -1, dtype=np.int32)
        # 把真值最近匹配到我们的色板，避免色板差异干扰形状比较
        from pixelizer import quantize, srgb_to_lab
        lab = srgb_to_lab(gt_c[:, :, :3].astype(np.float64) / 255.0)
        m = gt_c[:, :, 3] > 128
        plab = srgb_to_lab(pal)
        d = ((lab.reshape(-1, 1, 3) - plab.reshape(1, -1, 3)) ** 2).sum(-1)
        gt_idx = d.argmin(axis=1).reshape(gt_c.shape[:2])
        gt_idx[~m] = -1
        same = (gt_idx == ours)
        print(f"逐像素一致率（形状+色号）: {same.mean():.1%}")
        print(f"不透明像素一致率: {same[ours >= 0].mean():.1%}")

    print("\n--- log ---")
    for kk, vv in log.items():
        if kk == "palette_out":
            print(f"  {kk}: {len(vv)} 色")
        else:
            print(f"  {kk}: {vv}")


if __name__ == "__main__":
    main()
