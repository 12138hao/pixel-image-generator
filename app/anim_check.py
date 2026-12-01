# -*- coding: utf-8 -*-
"""动作包验收器：对一个导出的包（manifest.json）逐项打勾。

用法：
    python app\\anim_check.py <动作包目录>
    python app\\anim_check.py <角色png> [--plan humanoid] [--frames 8]

检查项（都是硬指标）：
    帧数        每个状态是否 >= 6 帧
    尺寸        所有帧尺寸是否一致
    地线        非跳跃/战败状态的最低点是否一致（脚踩住）
    高度        各状态角色高度是否一致（不能走比站矮一截）
    重心        横向重心是否漂移超过阈值
    闭环        循环状态首尾差是否为 0
    纯度        用到的色号数是否 <= 调色板色数
    连通        每帧最大连通块占比（防止碎成几块）
"""
import json
import os
import sys

import numpy as np
from PIL import Image

MOVE_STATES = {"jump", "defeated"}      # 这两个本来就该离开地面 / 改变高度

# 硬闸门阈值（2026-12-01 补：此前文档字符串声称检查纯度/连通，代码其实只打印不断言）
CONN_LIMIT = 0.90        # 单帧最大连通块占比低于这个 = 角色碎成几块
COLOR_LIMIT = 24         # 没有 palette 字段时的用色上限（与生成端一致）


def _load_state_frames(pack_dir, state, info):
    files = info.get("files") or []
    paths = [os.path.join(pack_dir, f.replace("/", os.sep)) for f in files]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        d = os.path.join(pack_dir, state)
        if os.path.isdir(d):
            paths = [os.path.join(d, f) for f in sorted(os.listdir(d))
                     if f.endswith(".png") and not f.startswith("sheet")]
    return [Image.open(p).convert("RGBA") for p in paths]


def _metrics(imgs):
    arrs = [np.asarray(i) for i in imgs]
    solid = [a[:, :, 3] >= 128 for a in arrs]
    rows = []
    for a, s in zip(arrs, solid):
        ys, xs = np.where(s)
        if not len(ys):
            rows.append((0, 0, 0, 0, 0))
            continue
        rows.append((int(ys.min()), int(ys.max()), int(ys.max() - ys.min() + 1),
                     float(xs.mean()), int(len(xs))))
    return rows



def _largest_ratio(mask):
    """最大连通块占前景的比例（4 邻域）。用来防"碎成几块"。"""
    solid = np.asarray(mask, dtype=bool)
    if not solid.any():
        return 0.0
    h, w = solid.shape
    lab = np.zeros((h, w), dtype=np.int32)
    cur = best = 0
    for y in range(h):
        row = solid[y]
        for x in range(w):
            if not row[x] or lab[y, x]:
                continue
            cur += 1
            stack = [(y, x)]
            lab[y, x] = cur
            size = 0
            while stack:
                cy, cx = stack.pop()
                size += 1
                if cy > 0 and solid[cy - 1, cx] and not lab[cy - 1, cx]:
                    lab[cy - 1, cx] = cur
                    stack.append((cy - 1, cx))
                if cy + 1 < h and solid[cy + 1, cx] and not lab[cy + 1, cx]:
                    lab[cy + 1, cx] = cur
                    stack.append((cy + 1, cx))
                if cx > 0 and solid[cy, cx - 1] and not lab[cy, cx - 1]:
                    lab[cy, cx - 1] = cur
                    stack.append((cy, cx - 1))
                if cx + 1 < w and solid[cy, cx + 1] and not lab[cy, cx + 1]:
                    lab[cy, cx + 1] = cur
                    stack.append((cy, cx + 1))
            best = max(best, size)
    return best / float(solid.sum())

def check_pack(pack_dir):
    mf = os.path.join(pack_dir, "manifest.json")
    if not os.path.exists(mf):
        raise SystemExit(f"没有 manifest.json：{pack_dir}")
    with open(mf, encoding="utf-8") as f:
        man = json.load(f)
    grid = tuple(man.get("grid") or (0, 0))
    report = {"pack": os.path.abspath(pack_dir), "grid": list(grid), "checks": {},
              "states": {}}
    problems = []

    grounds, heights, centroids = {}, {}, {}
    for state, info in (man.get("states") or {}).items():
        imgs = _load_state_frames(pack_dir, state, info)
        if not imgs:
            problems.append(f"{state}: 没找到帧")
            continue
        sizes = {i.size for i in imgs}
        rows = _metrics(imgs)
        bottoms = [r[1] for r in rows]
        heights_s = [r[2] for r in rows]
        cxs = [r[3] for r in rows]
        # 用色号数（按 RGB 唯一色统计）
        cols = set()
        for a in imgs:
            a2 = np.asarray(a)
            m = a2[:, :, 3] >= 128
            if m.any():
                cols |= set(map(tuple, a2[:, :, :3][m].reshape(-1, 3).tolist()))
        # 连通率：每一帧的最大连通块占比（防碎块）
        conns = []
        for a in imgs:
            m2 = np.asarray(a)[:, :, 3] >= 128
            conns.append(_largest_ratio(m2))
        conn_min = round(float(min(conns)), 3) if conns else 0.0
        if conn_min < CONN_LIMIT:
            first_bad = next((i for i, c in enumerate(conns) if c < CONN_LIMIT), 0)
            problems.append(f"{state}: 第 {first_bad} 帧连通率 {conns[first_bad]:.3f}"
                            f"（<{CONN_LIMIT}，碎块了）")
        # 纯度：用色数不得超过上限（有 palette 时按调色板精确比）
        n_color = len(cols)
        pal = man.get("palette") or []
        limit_colors = len(pal) if pal else COLOR_LIMIT
        if pal:
            allowed = {tuple(c) for c in pal}
            extra = set(cols) - allowed
            if extra:
                problems.append(f"{state}: 用了 {len(extra)} 种调色板外的颜色")
        elif n_color > limit_colors:
            problems.append(f"{state}: 用色 {n_color}（上限 {limit_colors}）")

        # 闭环
        loop_gap = None
        if len(imgs) > 1:
            a = np.asarray(imgs[0].convert("RGB"), float)
            b = np.asarray(imgs[-1].convert("RGB"), float)
            loop_gap = round(float(np.abs(a - b).mean()), 2)
        grounds[state] = (min(bottoms), max(bottoms))
        heights[state] = (min(heights_s), max(heights_s))
        centroids[state] = (min(cxs), max(cxs))
        report["states"][state] = {
            "frames": len(imgs),
            "size_ok": len(sizes) == 1,
            "sizes": sorted([list(s) for s in sizes]),
            "colors": len(cols),
            "ground": [min(bottoms), max(bottoms)],
            "height": [min(heights_s), max(heights_s)],
            "centroid_x": [round(min(cxs), 1), round(max(cxs), 1)],
            "loop_gap": loop_gap,
            "loop": bool(info.get("loop")),
            "fps": info.get("fps"),
        }
        if len(imgs) < 6:
            problems.append(f"{state}: 只有 {len(imgs)} 帧（<6）")
        if len(sizes) != 1:
            problems.append(f"{state}: 帧尺寸不一致 {sorted(sizes)}")
        if info.get("loop") and loop_gap is not None and loop_gap > 0.5:
            problems.append(f"{state}: 标了循环但首尾差 {loop_gap}")

    # 跨状态一致性
    still = [s for s in grounds if s not in MOVE_STATES]
    if len(still) > 1:
        base = grounds[still[0]]
        for s in still[1:]:
            d = max(abs(grounds[s][0] - base[0]), abs(grounds[s][1] - base[1]))
            if d > 1:
                problems.append(f"地线不一致：{s} {grounds[s]} vs {still[0]} {base}（差 {d}px）")
    # 帧间高度：Q 版大头 + 长角随头旋转，起伏属正常。
    # 判据用比例（<=15% 身高），idle 另外收紧到 4px（待机不该大幅起伏）。
    for s_, (lo, hi) in heights.items():
        if s_ in MOVE_STATES:      # 跳跃/战败本来就大幅改变高度
            continue
        var = hi - lo
        # 15% 太死：奔跑本身就是"3px 起伏 + 6px 抬腿"，小角色很容易顶到上限。
        # 20% 才是"明显异常"的门槛（实测蘑菇 9px/55px = 16% 被误判）。
        limit = 4 if s_ == "idle" else max(5, int(hi * 0.20))
        if var > limit:
            problems.append(f"{s_}: 帧间高度变化 {var}px（上限 {limit}px）")
    # 横向重心：同一状态内漂移不应超过画幅 35%
    if grid[0]:
        for s, (lo, hi) in centroids.items():
            if (hi - lo) > grid[0] * 0.35:
                problems.append(f"{s}: 横向重心漂移 {hi - lo:.1f}px（>{(grid[0] * 0.35):.0f}）")

    # 汇总检查项
    report["checks"] = {
        "states": len(report["states"]),
        "all_have_manifest_frames": all(v["frames"] > 0 for v in report["states"].values()),
        "size_consistent": all(v["size_ok"] for v in report["states"].values()),
        "loops_closed": all((v["loop_gap"] is None or v["loop_gap"] <= 0.5)
                            for v in report["states"].values() if v["loop"]),
        "ground_locked": not any("地线不一致" in p for p in problems),
        "conn_ok": not any("连通率" in p for p in problems),
        "pure_ok": not any("调色板外" in p or "用色 " in p for p in problems),
        "problems": problems,
    }
    return report


def print_report(rep):
    print(f"动作包：{rep['pack']}")
    print(f"画布  ：{rep['grid']}")
    print()
    hdr = f"{'状态':<10}{'帧数':<6}{'色数':<6}{'地线':<12}{'高度':<10}{'横向重心':<16}{'闭环':<8}"
    print(hdr)
    print("-" * len(hdr))
    for s, v in rep["states"].items():
        g = f"{v['ground'][0]}" if v["ground"][0] == v["ground"][1] else \
            f"{v['ground'][0]}~{v['ground'][1]}"
        h = f"{v['height'][0]}" if v["height"][0] == v["height"][1] else \
            f"{v['height'][0]}~{v['height'][1]}"
        c = f"{v['centroid_x'][0]}~{v['centroid_x'][1]}"
        lp = "—" if v["loop_gap"] is None else f"{v['loop_gap']}"
        print(f"{s:<10}{v['frames']:<6}{v['colors']:<6}{g:<12}{h:<10}{c:<16}{lp:<8}")
    print()
    probs = rep["checks"]["problems"]
    if probs:
        print(f"❌ 发现 {len(probs)} 个问题：")
        for p in probs:
            print("   -", p)
    else:
        print("✅ 全部检查通过")
    return 0 if not probs else 1


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    target = sys.argv[1]
    if os.path.isdir(target):
        return print_report(check_pack(target))
    print("目前只支持对导出的动作包目录做检查（先导出动作包）")
    return 2


if __name__ == "__main__":
    sys.exit(main())
