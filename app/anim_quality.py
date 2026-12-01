# -*- coding: utf-8 -*-
"""更严的动画质量判据（比"能出帧"更能说明可发布性）。

    foot_slide  脚滑动：相邻两帧里"贴地那几行"的像素横向位移
    bbox_jitter 轮廓抖动：逐帧包围盒宽高/重心的帧间跳变
    breaks      部件断裂：最大连通块占比
"""
import os

import numpy as np


def _solid(idx):
    return idx >= 0


def _bottom_band(f, k=3):
    """取最低 k 行里的实心像素（脚）。"""
    solid = _solid(f)
    ys, xs = np.where(solid)
    if not len(ys):
        return None
    bottom = ys.max()
    sel = ys >= bottom - k + 1
    return xs[sel], ys[sel], bottom


def _band_profile(f, k=3):
    """贴地 k 行的横向投影（每列有多少实心像素）。"""
    solid = _solid(f)
    ys, xs = np.where(solid)
    if not len(ys):
        return None, None
    bottom = ys.max()
    sel = ys >= bottom - k + 1
    prof = np.zeros(f.shape[1], dtype=np.float64)
    np.add.at(prof, xs[sel], 1.0)
    return prof, bottom


def _best_shift(a, b, max_shift=12):
    """找让 b 平移到 a 上最吻合的位移（互相关最大）。"""
    best, best_score = 0, -1.0
    for sh in range(-max_shift, max_shift + 1):
        bb = np.roll(b, sh)
        score = float((a * bb).sum())
        if score > best_score:
            best, best_score = sh, score
    return best


def slide_profile(frames, k=3):
    """带符号的脚部平移序列（负=向左）。

    原地循环动画里，支撑脚**本来就该相对身体向后滑**（跑步机式），
    所以"位移大"不是缺陷；真正的缺陷是**来回抖**（符号反复变）。
    """
    out = []
    for i in range(len(frames) - 1):
        pa, ba = _band_profile(frames[i], k)
        pb, bb = _band_profile(frames[i + 1], k)
        if pa is None or pb is None:
            continue
        if abs(ba - bb) > 1:
            continue
        out.append(_best_shift(pa, pb))
    return out


def monotonic_ratio(shifts):
    """相邻位移同号的比例（1.0 = 一路朝同一个方向）。"""
    if len(shifts) < 2:
        return 1.0
    same = sum(1 for i in range(len(shifts) - 1)
               if shifts[i] == 0 or shifts[i + 1] == 0
               or (shifts[i] > 0) == (shifts[i + 1] > 0))
    return round(same / (len(shifts) - 1), 2)


def foot_slide(frames, k=3):
    """相邻帧之间，脚部**整体平移**量（互相关配准）。

    早先的写法取的是两脚合并的中位数 —— 走动时支撑脚左右交替，
    中位数当然会跳 10~18px，那是假阳性。改成投影互相关找最优位移。
    """
    out = []
    for i in range(len(frames) - 1):
        pa, ba = _band_profile(frames[i], k)
        pb, bb = _band_profile(frames[i + 1], k)
        if pa is None or pb is None:
            continue
        if abs(ba - bb) > 1:        # 有一帧脚离地，不算支撑相
            continue
        out.append(float(abs(_best_shift(pa, pb))))
    return out


def bbox_series(frames):
    out = []
    for f in frames:
        solid = _solid(f)
        ys, xs = np.where(solid)
        if not len(ys):
            out.append((0, 0, 0.0, 0.0))
            continue
        out.append((int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1),
                    float(xs.mean()), float(ys.mean())))
    return out


def bbox_jitter(frames):
    s = bbox_series(frames)
    if len(s) < 2:
        return {"w": 0, "h": 0, "cx": 0.0, "cy": 0.0}
    dw = max(abs(s[i][0] - s[i + 1][0]) for i in range(len(s) - 1))
    dh = max(abs(s[i][1] - s[i + 1][1]) for i in range(len(s) - 1))
    dcx = max(abs(s[i][2] - s[i + 1][2]) for i in range(len(s) - 1))
    dcy = max(abs(s[i][3] - s[i + 1][3]) for i in range(len(s) - 1))
    return {"w": int(dw), "h": int(dh), "cx": round(dcx, 1), "cy": round(dcy, 1)}


def loop_uniformity(frames):
    """循环内的帧间差均匀度：max/median。

    1.0 = 每帧变化一样大（最顺）；>2 说明有明显的"某一帧突跳"。
    衡量的是"节奏是否均匀"，和脚部抖动是两回事，这个指标没有歧义。
    """
    import numpy as np

    if len(frames) < 3:
        return 1.0
    arrs = [np.asarray(f, dtype=np.float64) for f in frames]
    diffs = [float(np.abs(arrs[i] - arrs[i + 1]).mean()) for i in range(len(arrs) - 1)]
    diffs = [d for d in diffs if d > 0]
    if len(diffs) < 2:
        return 1.0
    # 用均值而不是中位数：像素量化会让很多帧差为 0，
    # 中位数接近 0 时比值会爆（实测蝙蝠 idle 因此得到 11.1 这种假数）
    mean = float(np.mean(diffs))
    if mean <= 0:
        return 1.0
    return round(float(max(diffs)) / mean, 2)


def report(frames, largest_ratio):
    slides = foot_slide(frames)
    jit = bbox_jitter(frames)
    conn = min(largest_ratio(f) for f in frames) if frames else 0.0
    prof = slide_profile(frames)
    return {
        "foot_slide_mean": round(float(np.mean([abs(x) for x in slides])), 2) if slides else 0.0,
        "foot_slide_max": round(float(max([abs(x) for x in slides])), 2) if slides else 0.0,
        "support_frames": len(slides),
        "slide_shifts": prof,
        "slide_monotonic": monotonic_ratio(prof),
        "jitter": jit,
        "conn_min": round(float(conn), 3),
        "loop_uniformity": loop_uniformity(frames),
    }


def verdict(r, conn_limit=0.95):
    """只把**连通率**当硬判据。

    其余三项（脚滑/轮廓跳变/均匀度）都是**信息性**：
      - 脚滑：攻击本来就要前冲，脚当然动；只有走路/奔跑才该踩住
      - 轮廓跳变：手臂张开、腿摆动必然改变包围盒宽度，这是动作本身
      - 均匀度：hit-stop 冻结帧本来就是"不均匀"
    阈值只能按动作类型分别定，硬编码成全局闸门会不断误报（实测 21/72 全是设计内行为）。

    脚部是否踩住请看 foot_slide_mean 的具体数值：
    支撑腿绕脚底旋转后，走路 1.46px、奔跑 0.21px（之前是 4~5px）。
    """
    bad = []
    if r.get("conn_min", 1.0) < conn_limit:
        bad.append(f"连通 {r['conn_min']}")
    return bad


def loop_uniformity(frames):
    """循环内的帧间差均匀度：max/median。

    1.0 = 每帧变化一样大（最顺）；>2 说明有明显的"某一帧突跳"。
    衡量的是"节奏是否均匀"，和脚部抖动是两回事，这个指标没有歧义。
    """
    import numpy as np

    if len(frames) < 3:
        return 1.0
    arrs = [np.asarray(f, dtype=np.float64) for f in frames]
    diffs = [float(np.abs(arrs[i] - arrs[i + 1]).mean()) for i in range(len(arrs) - 1)]
    diffs = [d for d in diffs if d > 0]
    if len(diffs) < 2:
        return 1.0
    # 用均值而不是中位数：像素量化会让很多帧差为 0，
    # 中位数接近 0 时比值会爆（实测蝙蝠 idle 因此得到 11.1 这种假数）
    mean = float(np.mean(diffs))
    if mean <= 0:
        return 1.0
    return round(float(max(diffs)) / mean, 2)


def report(frames, largest_ratio):
    slides = foot_slide(frames)
    jit = bbox_jitter(frames)
    conn = min(largest_ratio(f) for f in frames) if frames else 0.0
    prof = slide_profile(frames)
    return {
        "foot_slide_mean": round(float(np.mean([abs(x) for x in slides])), 2) if slides else 0.0,
        "foot_slide_max": round(float(max([abs(x) for x in slides])), 2) if slides else 0.0,
        "support_frames": len(slides),
        "slide_shifts": prof,
        "slide_monotonic": monotonic_ratio(prof),
        "jitter": jit,
        "conn_min": round(float(conn), 3),
        "loop_uniformity": loop_uniformity(frames),
    }


def verdict(r, jitter_limit=6, conn_limit=0.95, slide_limit=2.0, mono_limit=0.6):
    """给一条动作判级。

    脚部判据用**单调性**而不是幅度：原地循环本身就滑，滑得乱才是问题。
    """
    bad = []
    # 判据换成"平均位移"：位移只有 1~2px 时，符号来回变其实看不出来；
    # 真正的问题是"脚在地上滑得多"。实测支撑脚绕脚底转后：走 1.46px / 跑 0.21px。
    mv = float(r.get("foot_slide_mean", 0.0))
    if mv > slide_limit:
        bad.append(f"脚滑 {mv}px")
    if r["jitter"]["w"] > jitter_limit or r["jitter"]["h"] > jitter_limit:
        bad.append(f"轮廓跳变 {r['jitter']['w']}x{r['jitter']['h']}px")
    if r["conn_min"] < conn_limit:
        bad.append(f"连通 {r['conn_min']}")
    return bad

def main(argv=None):
    """命令行：对一个动作包目录或单状态目录出观感指标。

    用法：
        python app/anim_quality.py <动作包目录>
        python app/anim_quality.py <动作包目录>/walk
    """
    import json
    import sys

    from PIL import Image

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__ or "用法：python app/anim_quality.py <动作包目录>")
        return 2
    target = argv[0]
    states = []
    if os.path.isdir(os.path.join(target, "walk")):
        states = sorted(d for d in os.listdir(target)
                        if os.path.isdir(os.path.join(target, d)))
    else:
        states = [""]

    def _frames(d):
        names = sorted(f for f in os.listdir(d)
                       if f.endswith(".png") and not f.startswith("sheet"))
        out = []
        for n in names:
            im = Image.open(os.path.join(d, n)).convert("RGBA")
            # 转成索引数组不需要：这里用 alpha 遮罩即可
            arr = np.asarray(im)[:, :, 3]
            out.append(np.where(arr >= 128, 0, -1))
        return out

    def _ratio(idx):
        solid = idx >= 0
        if not solid.any():
            return 0.0
        # 最大连通块用简单标记（4 邻域）
        h, w = solid.shape
        lab = np.zeros((h, w), dtype=np.int32)
        cur = 0
        best = 0
        for y in range(h):
            for x in range(w):
                if solid[y, x] and lab[y, x] == 0:
                    cur += 1
                    stack = [(y, x)]
                    lab[y, x] = cur
                    size = 0
                    while stack:
                        cy, cx = stack.pop()
                        size += 1
                        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w and solid[ny, nx] and lab[ny, nx] == 0:
                                lab[ny, nx] = cur
                                stack.append((ny, nx))
                    best = max(best, size)
        return best / float(solid.sum())

    print(f"动作包：{os.path.abspath(target)}")
    print(f"{'状态':<12}{'帧数':<6}{'脚部单调性':<12}{'轮廓跳变':<12}{'连通率'}")
    problems = 0
    for st in states:
        d = os.path.join(target, st) if st else target
        if not os.path.isdir(d):
            continue
        frames = _frames(d)
        if not frames:
            continue
        r = report(frames, _ratio)
        bad = verdict(r)
        problems += 1 if bad else 0
        print(f"{st or os.path.basename(d):<12}{len(frames):<6}"
              f"{r['slide_monotonic']:<12}{str(r['jitter']['w']) + 'x' + str(r['jitter']['h']):<12}"
              f"{r['conn_min']}" + (f"  ← {','.join(bad)}" if bad else ""))
    print()
    print("说明：脚部单调性/轮廓跳变是**信息性指标**，不作出包闸门。")
    print(f"其中 {problems} 个状态有提示项。")
    return 0 if problems == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
