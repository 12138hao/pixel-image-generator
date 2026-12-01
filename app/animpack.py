# -*- coding: utf-8 -*-
"""把一个角色的**多个动作**打成一个包，交给游戏引擎直接读。

和 export_pack 的区别：
    export_pack 只管一次生成的单个动作（sprite/sheet/gif/meta）。
    这里管"同一个角色的 7 个状态"：每个状态一套帧 + 一张横排 sheet +
    一张总 atlas，外加 manifest.json（状态名、帧数、fps、是否循环、每帧在 atlas 里的位置）。

manifest 结构（引擎侧按 state 取帧即可）：
{
  "character": "cand_00",
  "grid": [96, 96],
  "atlas": "atlas.png",
  "states": {
    "walk": {"frames": 7, "fps": 10, "loop": true,
             "sheet": "walk/sheet.png",
             "files": ["walk/f00.png", ...],
             "atlas_rows": [0, 0, 0, ...]}   # 每帧在 atlas 的哪一行
  }
}
"""
import json
import os

import numpy as np
from PIL import Image


def export_states(states: dict, out_dir: str, character: str = "character",
                  scale: int = 4) -> dict:
    """states: {state_key: {"frames": [png_path,...], "fps": int, "loop": bool}}"""
    os.makedirs(out_dir, exist_ok=True)
    clean = {}
    rows = []          # atlas 行（每行一个状态）
    for key, st in states.items():
        paths = [p for p in (st.get("frames") or []) if os.path.exists(p)]
        if not paths:
            continue
        imgs = [Image.open(p).convert("RGBA") for p in paths]
        gw, gh = imgs[0].size
        sd = os.path.join(out_dir, key)
        os.makedirs(sd, exist_ok=True)

        files = []
        for i, im in enumerate(imgs):
            p = os.path.join(sd, f"f{i:02d}.png")
            im.save(p)
            files.append(os.path.relpath(p, out_dir).replace("\\", "/"))

        sheet = Image.new("RGBA", (gw * len(imgs), gh), (0, 0, 0, 0))
        for i, im in enumerate(imgs):
            sheet.paste(im, (i * gw, 0))
        sheet_path = os.path.join(sd, "sheet.png")
        sheet.save(sheet_path)
        sheet.resize((sheet.width * scale, sheet.height * scale), Image.NEAREST).save(
            os.path.join(sd, f"sheet_x{scale}.png"))

        # 每状态一个 GIF 预览
        try:
            import gifout
            gifout.save_gif(imgs, os.path.join(sd, "anim.gif"),
                            fps=int(st.get("fps", 10)), scale=scale)
        except Exception:  # noqa: BLE001
            pass

        clean[key] = {
            "frames": len(imgs),
            "fps": int(st.get("fps", 10)),
            "loop": bool(st.get("loop", False)),
            "sheet": os.path.relpath(sheet_path, out_dir).replace("\\", "/"),
            "files": files,
        }
        rows.append((key, imgs, gw, gh))

    if not rows:
        raise ValueError("没有可导出的状态")

    # 总 atlas：每个状态一行，列数按最长状态对齐
    max_cols = max(len(imgs) for _, imgs, _, _ in rows)
    gw, gh = rows[0][2], rows[0][3]
    atlas = Image.new("RGBA", (gw * max_cols, gh * len(rows)), (0, 0, 0, 0))
    for r, (key, imgs, _gw, _gh) in enumerate(rows):
        for c, im in enumerate(imgs):
            atlas.paste(im, (c * gw, r * gh))
        clean[key]["atlas_row"] = r
        clean[key]["atlas_cols"] = len(imgs)
    atlas.save(os.path.join(out_dir, "atlas.png"))
    atlas.resize((atlas.width * scale, atlas.height * scale), Image.NEAREST).save(
        os.path.join(out_dir, f"atlas_x{scale}.png"))

    # 全局调色板：所有帧用到的颜色取并集（透明度 >=128 的像素才算）
    # 写进 manifest 后，anim_check 的"纯度"就能精确比对，而不是只看色数上限。
    pal_set = set()
    for _key, imgs, _gw, _gh in rows:
        for im in imgs:
            arr = np.asarray(im)
            m = arr[:, :, 3] >= 128
            if m.any():
                pal_set |= set(map(tuple, arr[:, :, :3][m].reshape(-1, 3).tolist()))
    palette = [list(c) for c in sorted(pal_set)]

    manifest = {
        "generator": "像素绘画图生成器 / PixelImageGenerator",
        "character": character,
        "grid": [gw, gh],
        "palette": palette,
        "atlas": "atlas.png",
        "atlas_layout": "one state per row, frames left to right",
        "states": clean,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    lines = ["像素绘画图生成器 · 动作包", "=" * 30, f"角色: {character}", "",
             f"{'状态':<10}{'帧数':<6}{'fps':<6}{'循环'}"]
    for k, v in clean.items():
        lines.append(f"{k:<10}{v['frames']:<6}{v['fps']:<6}{'是' if v['loop'] else '否'}")
    lines += ["", "引擎里怎么用：读 manifest.json → states[名] → files / sheet / atlas_row"]
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return {"manifest": os.path.join(out_dir, "manifest.json"),
            "atlas": os.path.join(out_dir, "atlas.png"),
            "states": list(clean)}
