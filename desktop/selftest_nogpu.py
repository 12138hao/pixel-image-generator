#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""不依赖 GPU 的管线自测：把 ControlNet 上色替换成"复制一张现成图"，
验证「多选动作合并 / 自定义动作 / 统一像素化 / 拼 sheet」这些逻辑。

用途：GPU 不可用或不想等 5 分钟/帧时，先确认代码路径是通的。
"""
from __future__ import annotations

import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "desktop"))
sys.path.insert(0, os.path.join(ROOT, "app"))

import pipeline  # noqa: E402


def main():
    # 拿一张现成的 768 渲染图冒充 ControlNet 的输出
    src_candidates = [
        os.path.join(ROOT, "M0_v2", "raw", "w9_00.png"),
        os.path.join(ROOT, "M0_v2", "raw", "sdxl_v3_b1_1.png"),
        os.path.join(ROOT, "M0_v2", "raw", "char_anchor.png"),
    ]
    src = next((p for p in src_candidates if os.path.exists(p)), None)
    if not src:
        print("找不到可用的替换图，跳过")
        return 1

    import control_forge as CF
    calls = []

    def fake_run_one(image_name, prompt, neg, seed, steps, cfg, cn_strength, out_png,
                     cn_start=0.0, cn_end=1.0, size=1024, init_name=None, denoise=1.0,
                     ipa_image=None, ipa_weight=0.85, ipa_weight_type="linear"):
        calls.append({"sketch": image_name, "prompt": prompt, "init": init_name,
                      "denoise": denoise, "ipa": ipa_image})
        shutil.copy(src, out_png)
        return out_png, 0.0

    CF.run_one = fake_run_one
    CF.free_if_tight = lambda *a, **k: None

    import sketch as SK
    custom = SK.make_pose(arm_r=120, leg_l=20, leg_r=-20, lean=10, bob=0.4)

    out = os.path.join(ROOT, "runs", "selftest_nogpu")
    shutil.rmtree(out, ignore_errors=True)
    res = pipeline.run_pose(
        out, poses=["jump", "custom"], cycle="walk", frames=2, seed=1, size=640,
        grid=(80, 80), steps=6, style="jrpg", subject="test",
        anchor_name="char_anchor.png", denoise=0.58, cn=0.78,
        custom_pose=custom, extra_prompt="wave the right claw",
        log=lambda s: print("  ", s),
    )

    ok = True
    print(f"\n上色调用次数 = {len(calls)}（期望 2 循环帧 + 1 跳跃 + 1 自定义 = 4）")
    if len(calls) != 4:
        ok = False
    print("提示词里是否带上自定义描述:", any("wave the right claw" in c["prompt"] for c in calls))
    if not any("wave the right claw" in c["prompt"] for c in calls):
        ok = False
    # 注：pipeline 会把锚图铺白底再存成 ipa_char_anchor.png，所以按包含关系判断
    ipa_ok = all(c["ipa"] and "char_anchor" in str(c["ipa"]) for c in calls)
    print("每帧都用了角色锚(IP-Adapter):", ipa_ok)
    if not ipa_ok:
        ok = False
    print(f"输出帧数 = {len(res['px'])}")
    if len(res["px"]) != 4:
        ok = False

    # 检查四帧尺寸/脚底是否对齐
    import numpy as np
    from PIL import Image
    boxes = []
    for p in res["px"]:
        a = np.asarray(Image.open(p).convert("RGBA"))
        ys, xs = np.where(a[:, :, 3] > 128)
        boxes.append((int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())))
    print("四帧包围盒:", boxes)
    bottoms = {b[1] for b in boxes}
    print("脚底行是否一致:", len(bottoms) == 1, bottoms)
    if len(bottoms) != 1:
        ok = False

    print("\n结果:", "PASS" if ok else "FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
