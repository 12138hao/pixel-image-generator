#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""体型分类：先判断"这是什么身体结构"，再决定线稿怎么画、动画怎么动。

为什么必须先分体型
------------------
之前把人形骨架（头/躯干/双手/双腿）套到所有生物上：
小鸡被加上人手人腿，效果猎奇；蛇、史莱姆这种本来就没有四肢的完全没法处理。
正确做法是先定 body plan，再各用一套画法和动法。

六种体型
--------
humanoid  人形      头/躯干/双臂/双腿      → 四肢骨骼摆动
bird      禽鸟      头/身体/双翅/双腿      → 翅膀扇动 + 交替迈步
quadruped 四足      头/躯干/四条腿/尾巴    → 对角步态（左前+右后 同步）
serpent   蛇形      头 + 若干体节          → 沿身体传播正弦波（游走）
blob      团状      一整团（可带眼）       → 压扁回弹 + 上下浮动
winged    带翼      身体 + 双翼            → 扇翅 + 悬浮

分类靠关键词，认不出来就按"圆滚滚 = blob、有腿 = humanoid"兜底，
并在结果里返回置信度，界面上允许人工改。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Plan:
    key: str
    label: str
    humanoid_limbs: bool
    anim: str
    keywords: tuple = field(default_factory=tuple)


PLANS = {
    "humanoid": Plan("humanoid", "人形", True, "limbs",
                     ("人", "勇者", "骑士", "法师", "村民", "少女", "少年", "士兵",
                      "human", "knight", "warrior", "villager", "hero")),
    "bird": Plan("bird", "禽鸟", False, "flap_steps",
                 ("鸟", "鸡", "鸭", "鹅", "鸽", "猫头鹰", "鹰", "雏",
                  "bird", "chick", "duck", "owl", "eagle", "chicken")),
    "quadruped": Plan("quadruped", "四足兽", False, "diagonal_gait",
                      ("龙", "狼", "狗", "猫", "狐", "虎", "狮", "牛", "马", "羊",
                       "熊", "豹", "鼠", "兔", "兽",
                       "dragon", "wolf", "dog", "cat", "fox", "tiger", "lion",
                       "horse", "bear", "rabbit", "beast")),
    "serpent": Plan("serpent", "蛇形", False, "slither",
                    ("蛇", "蟒", "蚯蚓", "触手", "虫", "鳗",
                     "snake", "serpent", "worm", "eel", "tentacle")),
    "blob": Plan("blob", "团状", False, "squash_bob",
                 ("史莱姆", "果冻", "团子", "球", "浮游", "幽灵", "魂",
                  "slime", "blob", "jelly", "orb", "spirit", "ghost")),
    # ---- 非生物：树/花/房子/道具。它们**不该长四肢**，也不该按人形画 ----
    "plant": Plan("plant", "植物", False, "sway",
                   ("树", "大树", "小树", "花", "草", "灌木", "藤", "盆栽", "向日葵",
                    "树桩", "蘑菇", "仙人掌", "玫瑰", "郁金香",
                    "tree", "flower", "bush", "grass", "plant", "mushroom", "cactus")),
    "building": Plan("building", "建筑", False, "static_bob",
                      ("房子", "房屋", "小屋", "木屋", "塔", "城堡", "帐篷", "棚", "店铺",
                       "教堂", "井", "桥", "大门",
                       "house", "hut", "tower", "castle", "tent", "shop", "well", "bridge")),
    "object": Plan("object", "道具", False, "static_bob",
                    ("宝箱", "箱子", "药水", "药瓶", "剑", "刀", "盾牌", "盾", "宝石",
                     "水晶", "金币", "钥匙", "书", "卷轴", "法杖", "弓", "炸弹",
                     "苹果", "面包", "矿石", "木桶", "桶", "火把", "斧头", "斧",
                     "杯子", "灯", "蘑菇", "铁锤", "锤",
                     "chest", "potion", "sword", "shield", "gem", "coin", "key",
                     "book", "scroll", "staff", "bow", "bomb", "apple", "bread",
                     "ore", "barrel", "torch", "axe", "lantern")),
    "winged": Plan("winged", "带翼", False, "hover_flap",
                   ("龙", "蝙蝠", "恶魔", "妖精", "天使", "飞龙", "翼",
                    "dragon", "bat", "demon", "fairy", "angel", "wyvern")),
}

# 判"有翅膀"的强特征
WING_WORDS = ("翅膀", "双翼", "羽翼", "翼", "wing", "wings")

# 判"没有四肢"的强特征
NO_LIMB_WORDS = ("没有手脚", "没有四肢", "无四肢", "无腿", "没有腿", "蛇形", "游",
                 "no limbs", "limbless")


def classify(desc: str) -> tuple[Plan, float, str]:
    """返回 (体型, 置信度 0~1, 判断依据)。

    顺序很重要：先排除"无四肢"，再看"有翅膀"，再看具体物种，最后兜底。
    """
    d = (desc or "").lower()
    if not d.strip():
        return PLANS["blob"], 0.3, "空描述 → 兜底团状"

    # 非生物优先：树/花/房子/道具不能被当成"人形"画
    for key in ("plant", "building", "object"):
        plan = PLANS[key]
        hit = [kw for kw in plan.keywords if kw in d]
        if hit:
            return plan, min(0.95, 0.6 + 0.1 * len(hit)), f"命中{plan.label}词{hit[:3]}"

    for kw in NO_LIMB_WORDS:
        if kw in d:
            if any(k in d for k in ("蛇", "snake", "serpent", "虫", "worm")):
                return PLANS["serpent"], 0.95, f"命中无四肢+蛇形（{kw}）"
            return PLANS["blob"], 0.85, f"命中无四肢（{kw}）"

    # 有翅膀：龙/蝙蝠/妖精 优先带翼
    if any(w in d for w in WING_WORDS):
        if any(k in d for k in PLANS["quadruped"].keywords):
            return PLANS["winged"], 0.85, "命中翅膀 + 兽类词 → 带翼生物"
        return PLANS["winged"], 0.8, "命中翅膀"

    # 具体物种
    scores = {}
    for key in ("serpent", "bird", "quadruped", "humanoid", "blob"):
        plan = PLANS[key]
        hit = [kw for kw in plan.keywords if kw in d]
        if hit:
            scores[key] = hit
    if scores:
        # 命中关键词最多的胜出
        key = max(scores, key=lambda k: len(scores[k]))
        return PLANS[key], min(0.95, 0.6 + 0.1 * len(scores[key])), f"命中{scores[key][:3]}"

    # 兜底：提到"圆/胖/团"就团状，否则人形（最常见的需求）
    if any(k in d for k in ("圆", "胖", "团", "球")):
        return PLANS["blob"], 0.4, "只命中形状词 → 团状"
    return PLANS["humanoid"], 0.35, "认不出 → 默认人形"


def plan_of(key: str) -> Plan:
    return PLANS.get(key, PLANS["humanoid"])


if __name__ == "__main__":
    tests = [
        "一只圆滚滚的黄色小鸟，奶油色肚皮，橙色小嘴和脚",
        "圆滚滚胖乎乎的黄色小龙，无棱角的大头",
        "一条绿色的小蛇，吐着信子",
        "蓝色史莱姆",
        "勇者，穿铠甲",
        "黑色的蝙蝠，展开翅膀",
        "会飞的猫",
        "没有四肢的圆球怪物",
    ]
    for t in tests:
        plan, conf, why = classify(t)
        print(f"{t[:24]:26s} → {plan.label:4s} 置信 {conf:.2f}  {why}")
