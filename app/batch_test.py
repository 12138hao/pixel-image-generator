#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端批量测试：给一串中文描述，走完整条产品链路，最后统计"可用率"。

链路：
  描述 → 体型分类 → 路线选择
      ├ 生物 → 扩散出图（本脚本用已生成好的成品代替，避免每次跑几分钟）
      └ 物件/植物 → 程序化生成（毫秒级）
  → 动作帧（分件骨骼 / 摇摆 / 微动）
  → 逐帧硬检查（见 anim_check）
  → 全过 = 这条描述"可用"

为什么要用现成成品代替生物渲染：一次扩散 1~3 分钟，测 10 个生物就要半小时。
本脚本测的是**后段**（像素化、拆件、出帧、判定）的稳定性；
前段（扩散出图）的可用率由 `_abs_judge` 在生成时实时卡。
"""
from __future__ import annotations

import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "pixelizer"))

import anim_check  # noqa: E402
import bodyplan  # noqa: E402
import procgfx  # noqa: E402
import rig  # noqa: E402
from pixelizer import idx_to_rgba, rgba_to_index  # noqa: E402

# 生物用已有成品（每个体型挑一张验证过的）
CREATURE_SPRITES = {
    "humanoid": os.path.join(ROOT, "runs", "dragon_walk", "px", "f00.png"),
    "bird": os.path.join(ROOT, "runs", "bird_gate", "px", "f00.png"),
    "quadruped": os.path.join(ROOT, "runs", "plan_quadruped", "px", "f00.png"),
    "serpent": os.path.join(ROOT, "runs", "plan_serpent", "px", "f00.png"),
    "blob": os.path.join(ROOT, "runs", "plan_blob", "px", "f00.png"),
    "winged": os.path.join(ROOT, "runs", "plan_winged", "px", "f00.png"),
}

DESCRIPTIONS = [
    # 生物（6）
    "圆滚滚胖乎乎的黄色小龙", "一只圆滚滚的黄色小鸟", "一条绿色的小蛇",
    "蓝色史莱姆", "一只紫色的带翼生物", "一个勇者，穿铠甲",
    # 物件（14）
    "一瓶红色药水", "一把钢铁长剑", "一个木质宝箱", "一颗紫色宝石",
    "一枚金币", "一把黄金钥匙", "一本魔法书", "一个卷轴",
    "一个红苹果", "一块矿石", "一个木桶", "一支火把", "一个盾牌", "一把斧头",
    # 植物（3）
    "一棵大树", "一朵红色的花", "一个蘑菇",
]


def run_case(desc: str, tmpdir: str):
    """返回 (是否可用, 说明)。"""
    plan, conf, why = bodyplan.classify(desc)
    variant = ""
    if plan.key in ("object", "plant"):
        import sketch as SK
        variant = SK.pick_variant(plan.key, desc)
    # 路线 1：程序化
    if plan.key in ("object", "plant") and variant in procgfx.KINDS:
        idx, pal = procgfx.make(variant, 64)
        p = os.path.join(tmpdir, f"{variant}.png")
        idx_to_rgba(idx, pal).save(p)
        kinds = ("walk",)
        good, fails = anim_check.check_sprite(p, kinds=kinds, plan=plan.key)
        return good, f"程序化 {variant}", fails
    # 路线 2：生物（用现成成品）
    src = CREATURE_SPRITES.get(plan.key)
    if not src or not os.path.exists(src):
        return False, f"生物 {plan.key}", ["没有测试用成品"]
    kinds = ("walk",) if plan.key == "serpent" else ("walk", "idle", "attack")
    good, fails = anim_check.check_sprite(src, kinds=kinds, plan=plan.key)
    return good, f"骨骼 {plan.key}", fails


def main():
    import tempfile
    tmpdir = tempfile.mkdtemp(prefix="pf_batch_")
    ok = 0
    rows = []
    for desc in DESCRIPTIONS:
        good, route, fails = run_case(desc, tmpdir)
        ok += 1 if good else 0
        rows.append((desc, route, good, fails))
    print(f"{'描述':22s} {'路线':16s} 结果")
    print("-" * 60)
    for desc, route, good, fails in rows:
        mark = "✅" if good else "❌"
        print(f"{desc:22s} {route:16s} {mark}  {('' if good else fails[:2])}")
    rate = ok / len(rows)
    print("-" * 60)
    print(f"端到端可用率：{ok}/{len(rows)} = {rate:.1%}")
    return 0 if rate >= 0.95 else 1


if __name__ == "__main__":
    sys.exit(main())
