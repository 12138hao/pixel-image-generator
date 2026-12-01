#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""中文 → 英文（生图模型只认英文）。优先本地缓存，其次 MyMemory 免费接口，最后退回关键词表。"""
import json
import os
import re
import urllib.parse
import urllib.request

CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "translate_cache.json")
CJK = re.compile(r"[\u4e00-\u9fff]")

# 离线兜底：常见像素/角色词，够把提示词主干说清楚
# 结构化词表：
#   物种（决定"是什么"）> 部位（决定"长什么样"）> 颜色 > 动作
# 原来的做法是把命中的词按字典顺序拼成 "red, white, pixel, mushroom"，
# 整句描述的结构（谁、有什么、在做什么）全丢了 —— 蘑菇因此被画成红白砖块。
FALLBACK = {
    # 颜色
    "红色": "red", "红": "red", "白色": "white", "白": "white", "灰色": "grey",
    "灰": "grey", "黑": "black", "蓝色": "blue", "蓝": "blue", "绿色": "green",
    "绿": "green", "黄色": "yellow", "黄": "yellow", "紫色": "purple",
    "紫": "purple", "橙色": "orange", "橙": "orange", "棕色": "brown",
    "棕色": "brown", "金色": "gold", "银色": "silver", "粉色": "pink",
    # 物种
    "蘑菇": "mushroom", "小狼": "wolf cub", "狼": "wolf", "蝙蝠": "bat",
    "法师": "wizard", "水母": "jellyfish", "机器人": "robot", "恐龙": "dinosaur",
    "小鸟": "bird", "鸟": "bird", "骑士": "knight", "史莱姆": "slime",
    "蛇": "snake", "猫": "cat", "狗": "dog", "兔子": "rabbit", "青蛙": "frog",
    "章鱼": "octopus", "螃蟹": "crab", "蜘蛛": "spider", "幽灵": "ghost",
    "骷髅": "skeleton", "树": "tree", "花": "flower", "石头": "rock",
    "宝箱": "chest", "药水": "potion", "剑": "sword", "盾": "shield",
    # 部位 / 特征
    "伞盖": "wide round cap", "菌柄": "thin stem", "斑点": "spots",
    "圆斑": "round spots", "短腿": "short legs", "长腿": "long legs",
    "尖耳朵": "pointed ears", "耳朵": "ears", "尾巴": "tail", "翅膀": "wings",
    "触手": "tentacles", "眼睛": "eyes", "单只眼睛": "one single eye",
    "单眼": "one single eye", "角": "horns", "尖角": "sharp horns",
    "盔甲": "armor", "帽子": "hat", "尖帽": "pointed hat", "长袍": "robe",
    "披风": "cape", "胡子": "beard", "白胡子": "white beard",
    "木杖": "wooden staff", "法杖": "magic staff", "头发": "hair",
    "履带": "treads", "生锈": "rusty", "胸口": "chest", "肚皮": "belly",
    # 动作 / 姿态
    "会走路": "walking", "走路": "walking", "飞行": "flying", "飞": "flying",
    "漂浮": "floating", "发光": "glowing", "张开": "spread", "站立": "standing",
    "四足": "four-legged", "半透明": "translucent", "像素": "pixel art",
    "像素风": "pixel art",
}

# 拼句时要按这个顺序排，读起来才是自然英语
_ORDER = ["species", "shape", "part", "color", "detail", "action"]

SPECIES_WORDS = ["蘑菇", "小狼", "狼", "蝙蝠", "法师", "水母", "机器人", "恐龙",
                 "小鸟", "鸟", "骑士", "史莱姆", "蛇", "猫", "狗", "兔子",
                 "青蛙", "章鱼", "螃蟹", "蜘蛛", "幽灵", "骷髅", "宝箱",
                 "药水", "剑", "盾", "花", "树", "石头"]
ACTION_WORDS = ["会走路", "走路", "飞行", "飞", "漂浮", "发光", "张开", "站立"]


def _load_cache():
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_cache(c):
    try:
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(c, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


def _mymemory(text, timeout=20):
    q = urllib.parse.quote(text)
    url = f"https://api.mymemory.translated.net/get?q={q}&langpair=zh-CN|en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.load(r)
    out = (j.get("responseData") or {}).get("translatedText") or ""
    return out if out and not out.lower().startswith(("query", "please", "mymemory")) else ""


def _fallback(text):
    """结构化拼句：物种 + 部位 + 颜色 + 动作。

    原来是"命中的词按字典顺序拼"，读起来是 `red, white, pixel, mushroom`，
    模型只能看到颜色和物种名词，看不到"伞盖/斑点/短腿"这些真正决定形状的词。
    """
    species, shapes, parts, colors, details, actions = [], [], [], [], [], []
    # 先摘动作和物种（长词优先）
    for w in ACTION_WORDS:
        if w in text and FALLBACK.get(w):
            actions.append(FALLBACK[w])
            text = text.replace(w, "，")
    for w in SPECIES_WORDS:
        if w in text and FALLBACK.get(w):
            species.append(FALLBACK[w])
            text = text.replace(w, "，", 1)
    # 剩余按标点分段，逐段找部位/颜色/其他名词
    for seg in text.replace("，", ",").replace("。", ",").split(","):
        seg = seg.strip()
        if not seg:
            continue
        hit_part = False
        for zh, en in FALLBACK.items():
            if zh in seg and zh not in SPECIES_WORDS and zh not in ACTION_WORDS:
                if en in ("red", "white", "grey", "black", "blue", "green",
                          "yellow", "purple", "orange", "brown", "gold",
                          "silver", "pink"):
                    if en not in colors:
                        colors.append(en)
                else:
                    if en.endswith("cap") or "stem" in en or "legs" in en:
                        shapes.append(en)
                    elif en not in parts:
                        parts.append(en)
                hit_part = True
        if not hit_part and seg not in details:
            details.append(seg)

    bits = []
    if species:
        bits.append(species[0])
    if shapes:
        bits.append("with " + ", ".join(shapes[:3]))
    if parts:
        bits.append("with " + ", ".join(parts[:4]))
    if colors:
        bits.append(", ".join(colors[:3]) + " colored")
    if actions:
        bits.append(", ".join(actions[:2]))
    out = ", ".join(b for b in bits if b)
    return out


def translate_cn(text, use_network=True):
    """含中文才翻。返回 (英文文本, 来源)。"""
    if not CJK.search(text):
        return text, "none"
    cache = _load_cache()
    if text in cache:
        return cache[text], "cache"
    if use_network:
        try:
            en = _mymemory(text)
            if en:
                cache[text] = en
                _save_cache(cache)
                return en, "mymemory"
        except Exception:
            pass
    en = _fallback(text)
    return (en or text), "fallback"


if __name__ == "__main__":
    import sys
    for s in sys.argv[1:]:
        print(translate_cn(s))
