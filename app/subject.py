#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""主体解析 + 提示词编译：解决"说了圆滚滚还被画成西方龙"的问题。

原理：SDXL 对**物种名词**的先验极强（"龙" → 角、翅膀、鳞片、蜥蜴脸），
单纯在提示词里写"圆滚滚"压不住它。有效的做法是把描述**重排**：
  1. 先写形状（round blob / no sharp edges），物种往后放，让形状成为主句主语；
  2. 把"刻板特征"直接写进负向词（horns, wings, scales...）；
  3. 颜色/材质单独抽出来，避免被物种先验覆盖。

这个模块只做"文本编译"，不碰图像，纯函数、可单测。
"""
from __future__ import annotations

import re

# 形状词 → 英文形状短语（越靠前越"去棱角"）
SHAPE_WORDS = [
    (("圆滚滚", "胖乎乎", "圆润", "圆胖", "胖胖", "浑圆"), "round plump blob-shaped body"),
    (("无棱角", "没有棱角", "光滑", "柔和", "圆角"), "soft rounded silhouette, no sharp edges"),
    (("大头", "脑袋大", "头大"), "oversized round head"),
    (("短腿", "小短腿", "腿短"), "short stubby legs"),
    (("小翅膀", "短翅膀"), "tiny stubby wings"),
    (("大眼睛", "大眼"), "big round eyes"),
    (("小眼睛",), "small dot eyes"),
]

# 物种 → (中文别名, 刻板负向特征)
SPECIES = [
    (("小龙", "龙", "dragon"),
     "dragon-kin creature",
     "horns, wings, scales, spikes, long snout, lizard head, reptile, sharp teeth, armor plates"),
    (("小鸟", "鸡", "鸟", "chick", "bird"),
     "bird creature",
     "realistic bird, feathers everywhere, long beak, sparrow"),
    (("史莱姆", "slime"),
     "slime creature",
     "eyes on stalks, jelly transparency, humanoid"),
    (("猫", "cat"),
     "cat creature",
     "whiskers, long tail, realistic fur, pointed ears"),
    (("狗", "dog"),
     "dog creature",
     "snout, realistic fur, long tail"),
    (("机器人", "robot"),
     "robot creature",
     "gears, wires, mechanical joints, sharp edges"),
    (("兔", "rabbit"),
     "rabbit creature",
     "long ears, realistic fur, buck teeth"),
    # 人形职业（骑士/法师/村民…）：不补这些的话描述会被整句丢掉，
    # 只剩一个 "creature"，模型就自由发挥了
    (("骑士", "勇者", "战士", "knight", "warrior", "hero", "paladin"),
     "chibi armored knight",
     "realistic armor, detailed face, adult proportions"),
    (("法师", "巫师", "术士", "wizard", "mage", "sorcerer"),
     "chibi robed wizard",
     "realistic beard, detailed robe, adult proportions"),
    (("村民", "农夫", "村民", "villager", "farmer"),
     "chibi villager",
     "realistic face, detailed clothes, adult proportions"),
    (("机器人", "robot", "android"),
     "chibi robot",
     "gears, wires, panels, sharp edges"),
    (("幽灵", "鬼", "ghost", "spirit"),
     "chibi ghost",
     "scary face, realistic cloth, long arms"),
]

# 常见游戏角色模板：命中就用"装备词 + 默认配色 + 体型"直接拼出主体，
# 比"把玩家原句塞进去"稳得多（实测原句里常带形容词噪声，模型会抓错重点）
ARCHETYPES = {
    "knight": {
        "keys": ("骑士", "勇者", "战士", "knight", "warrior", "hero", "paladin"),
        "subject": "a chibi knight in round helmet and plate armor, holding a short sword",
        "colors": "steel grey and royal blue",
        "neg": "realistic armor, detailed face, adult proportions, giant weapon",
    },
    "wizard": {
        "keys": ("法师", "巫师", "术士", "wizard", "mage", "sorcerer"),
        "subject": "a chibi wizard in pointed hat and long robe, holding a wooden staff",
        "colors": "deep purple and gold trim",
        "neg": "realistic beard, detailed robe, adult proportions",
    },
    "villager": {
        "keys": ("村民", "农夫", "villager", "farmer"),
        "subject": "a chibi villager in simple tunic and straw hat",
        "colors": "warm brown and cream",
        "neg": "realistic face, detailed clothes, adult proportions",
    },
    "archer": {
        "keys": ("弓箭手", "猎人", "archer", "hunter", "ranger"),
        "subject": "a chibi archer in hooded cloak, holding a small bow",
        "colors": "forest green and leather brown",
        "neg": "realistic armor, giant bow, adult proportions",
    },
    "merchant": {
        "keys": ("商人", "店主", "merchant", "shopkeeper", "trader"),
        "subject": "a chibi merchant with a coin pouch and apron",
        "colors": "mustard yellow and brown",
        "neg": "realistic clothes, adult proportions",
    },
}

COLOR_WORDS = [
    (("黄",), "golden yellow"), (("红",), "red"), (("蓝",), "blue"), (("绿",), "green"),
    (("紫",), "purple"), (("橙",), "orange"), (("粉",), "pink"), (("白",), "white"),
    (("黑",), "black"), (("灰",), "grey"), (("棕",), "brown"), (("青",), "teal"),
]

# 背景写在前、写得具体：实测"plain white background"放句尾压不住，
# 模型照样给画框/底板/地板影子（树那张就是"浅色画框 + 深色底板"）。
BASE_TAIL = ("clean 1px dark outline, cel shading, limited palette, full body, "
             "single character isolated on pure white background, centered, "
             "no frame, no border, no panel, no ground, no shadow")


def parse(desc: str) -> dict:
    """把中文描述拆成 形状 / 物种 / 颜色。"""
    d = (desc or "").strip()
    shapes = []
    for keys, phrase in SHAPE_WORDS:
        if any(k in d for k in keys) and phrase not in shapes:
            shapes.append(phrase)
    species, stereo, cn_alias = None, [], None
    for keys, en, neg in SPECIES:
        if any(k in d for k in keys):
            species, stereo = en, [s.strip() for s in neg.split(",")]
            cn_alias = keys[0]
            break
    colors = [en for keys, en in COLOR_WORDS if any(k in d for k in keys)]
    # 去重保序
    colors = list(dict.fromkeys(colors))
    return {"raw": d, "shapes": shapes, "species": species,
            "stereotype": stereo, "colors": colors}


def compile_prompt(desc: str, style_template: str, en_text: str | None = None,
                   switches: dict | None = None) -> str:
    """形状优先的提示词：形状在最前，物种退居其次，颜色单独强调。

    desc 传**中文原文**（要拿它解析形状/物种/颜色）；en_text 是翻译后的整句，
    解析不出物种时用它兜底。
    """
    info = parse(desc)
    if not info["species"] and not info["shapes"] and en_text:
        # 中文没解析出东西（比如用户直接写英文），退回到整句
        info["species"] = en_text.strip().rstrip(".")
    # 注意：**没有形状词就不要强加"圆滚滚"**。
    # 之前这里兜底成 "chubby round cartoon creature"，导致连"龙"都被画成大胖子。
    # 说明：ARCHETYPES 里的模板句式**默认不用**。
    # 实测把"骑士"套成 "chibi knight in round helmet and plate armor, holding a short sword,
    # main colors steel grey and royal blue" 之后，模型反而画成没剑没甲的简单团子；
    # 只给物种词（chibi armored knight）+ 原始描述效果更好。以后要做成界面开关再启用。

    shape_txt = ", ".join(info["shapes"])
    species_txt = info["species"] or (en_text or desc or "creature")

    # 小物件类物种（蘑菇/药水/宝箱/树/石头/花…）**不能直接当主语**：
    # 模型对"mushroom"有强烈的"图块/素材集"先验，会画成一整张蘑菇图块
    # （实测：加了 ONE single character、反网格负向词、完全自定义提示词，全都照样出图块）。
    # 改成"头/身体是 X 的生物"之后，同一模型出的是单个蘑菇怪 —— 这是唯一有效的解法。
    OBJECT_SPECIES = {
        "mushroom", "potion", "chest", "flower", "tree", "rock", "sword",
        "shield", "gem", "crystal", "book", "key", "coin", "barrel", "crate",
    }
    # subject.parse 的物种词表很小（蘑菇/狼都认不出，species 常是 None），
    # 所以用**译文的第一段**当物种：translate._fallback 的输出第一段就是物种。
    # 只看第一段，不要看整句 —— 狼的"胸口"会被译成 chest，看整句会误判。
    # 判定用**中文原文**：译文会走缓存（有时是网络译文），head 会变成
    # "a wooden treasure chest" 之类，句首匹配就失效（宝箱实测踩过）。
    CN_OBJECT = {
        "蘑菇": "mushroom", "药水": "potion", "宝箱": "chest", "花": "flower",
        "树": "tree", "石头": "rock", "剑": "sword", "盾": "shield",
        "宝石": "gem", "水晶": "crystal",
    }
    _obj_hit = next((v for k, v in CN_OBJECT.items() if k in (desc or "")), None)
    # 改写时必须**完全避开物种原词**：留着 "mushroom" 模型照旧画图块
    # （实测：说 "whose head is a mushroom" 仍出整张蘑菇图块；
    #   换成纯形状描述 "whose head is a wide red dome covered with spots" 才出单个蘑菇怪）
    OBJECT_SHAPE = {
        "mushroom": "wide round dome covered with white spots and a cream stem body",
        "potion": "round glass bottle body with a cork on top",
        "chest": "wooden box body with a hinged lid",
        "flower": "round blossom head with petals and a green stem body",
        "tree": "leafy round canopy head on a brown trunk body",
        "rock": "chunky grey boulder body with two stubby legs",
        "sword": "long blade body with a cross guard hilt",
        "shield": "round shield body with a metal boss in the middle",
        "gem": "faceted crystal body that glows from inside",
        "crystal": "faceted crystal body that glows from inside",
    }
    if _obj_hit:
        _shape = OBJECT_SHAPE.get(_obj_hit, "a rounded body with a domed head")
        species_txt = (f"cute small walking creature whose head is a {_shape}, "
                       f"monster character with two tiny eyes and two short legs")
        # 原句里凡是提到物种词的部分都不要
        if en_text:
            _keep = [x.strip() for x in str(en_text).split(",")
                     if x.strip() and _obj_hit not in x.lower()]
            en_text = ", ".join(_keep)
    color_txt = (" , ".join(info["colors"]) + " colored") if info["colors"] else ""
    # 小物件改写时不要再套形状前缀（会出现 "a short stubby legs cute small walking creature..."）
    if _obj_hit:
        subject = f"a {species_txt}"
    else:
        subject = f"a {shape_txt} {species_txt}" if shape_txt else f"a {species_txt}"
    # 把整句英文也带上：subject 只抽出"形状+物种+颜色"，
    # 玩家写的细节（头盔、长剑、披风）会被丢掉。
    # 实测「一个圆滚滚的骑士，蓝色外衣」只保留抽出词 → 画成蓝团子；
    # 而写全的英文描述（带 helmet/tunic/sword）效果好得多。
    if en_text:
        _en = str(en_text).strip().rstrip(".")
        if _obj_hit:
            # 小物件改写时，把原句里重复的物种词剔掉：
            # 否则后面又出现 "mushroom, with wide round cap..."，
            # 会把"头部是蘑菇的生物"这个框架冲掉，模型照旧画图块（实测）
            _parts = [x.strip() for x in _en.split(",")]
            _parts = [x for x in _parts if _obj_hit not in x.lower()]
            _en = ", ".join([x for x in _parts if x])
        if len(_en) > 8 and _en.lower() not in subject.lower():
            subject = f"{subject}, {_en}"
    # 注意：species_txt 在认不出物种时已经是整句英文/原文，
    # 不能退化成 "creature"——那样等于把玩家的描述整句扔掉（实测骑士被画成机器人）。
    if color_txt:
        subject += f", {color_txt}"
    if info["colors"]:
        subject += f", main body color {' and '.join(info['colors'])}"
    # 2026-12-02：去掉这句。它把什么都往"吉祥物人形站姿"上推
    # （用户反馈：生成的图千篇一律正面站立）。
    # 改为只在描述里出现"圆润/可爱"时才加。
    _low_all = (desc or "")
    _wants_cute = any(k in _low_all for k in ("圆润", "可爱", "圆滚滚", "萌", "Q版", "q版"))
    if _wants_cute or _sw(switches, "mascot"):
        subject += ", cute mascot proportion, simplified anatomy"
    if _obj_hit:
        # 小物件**必须用极简尾巴**：实测带上 "cute mascot proportion, simplified anatomy"
        # 和重复的颜色短语时，模型照样画成整张图块；
        # 去掉之后同一 seed 出的是单个蘑菇怪（这是本轮唯一跑通的组合）。
        # 颜色必须带上：极简尾巴把颜色一起丢掉时，蘑菇被画成了绿色史莱姆
        _col = (" ".join(info["colors"]) + " colored") if info["colors"] else ""
        _mid = f", {_col}," if _col else ","
        return (f"pixel art sprite of a {species_txt}"
                + _mid +
                " full body, centered, plain white background, flat colors, "
                "clean dark outline, limited palette, one single character")
    out = style_template.format(subject=subject)
    tail = []
    if _sw(switches, "white_bg"):
        tail.append("single character isolated on pure white background, centered")
    if _sw(switches, "no_frame"):
        tail.append("no frame, no border, no panel, no ground, no shadow")
    tail.append("clean 1px dark outline, cel shading, limited palette, full body")
    return out + ", " + ", ".join(tail)


# 提示词附加项：界面上以中文开关呈现，用户可逐项关掉。
# 键名 → (中文名, 说明)；具体控制哪些片段见 compile_prompt / compile_negative。
SWITCHES = {
    "white_bg": ("白底单角色", "single character isolated on pure white background, centered"),
    "no_frame": ("无边框 / 无地面 / 无影子", "no frame, no border, no panel, no ground, no shadow"),
    "sheet_neg": ("负向：角色图集", "character sheet, reference sheet, sprite sheet, grid layout, tiled"),
    "bg_neg": ("负向：边框背景", "frame, border, panel, vignette, gradient/grey background, backdrop, floor, scenery, wall"),
    "stereo_neg": ("负向：物种刻板特征", "龙的 horns/wings/scales 等（你明确要求时会自动放过）"),
    "angular_neg": ("负向：尖角棱角", "sharp edges, spikes, angular geometry"),
    "mascot": ("吉祥物比例（默认关）", "cute mascot proportion, simplified anatomy"),
}
DEFAULT_SWITCHES = {k: (k != "mascot") for k in SWITCHES}


def _sw(switches, key):
    """开关是否打开（没传就用默认）。"""
    if not switches:
        return DEFAULT_SWITCHES.get(key, True)
    return bool(switches.get(key, DEFAULT_SWITCHES.get(key, True)))


# 用户明确要求的特征 → 对应的负向词必须放过。
# 背景：SPECIES 表给每种生物配了"刻板负向词"（龙的 horns/wings/scales…），
# 本意是防止"圆滚滚的龙"被画成写实巨龙；
# 但以前是无条件生效——用户写"巨大的翅膀、锋利的牙齿"，
# 负向词里却禁止 wings / sharp teeth，等于自己跟自己打架（2026-12-02 发现）。
REQUEST_RULES = {
    "wings": ("翅膀", "翼", "wing"),
    "horns": ("角", "horn"),
    "scales": ("鳞", "scale"),
    "spikes": ("刺", "spike"),
    "sharp teeth": ("牙", "齿", "tooth", "teeth"),
    "long snout": ("长嘴", "吻部", "snout"),
    "lizard head": ("蜥蜴",),
    "reptile": ("爬行", "reptile"),
    "armor plates": ("盔甲", "甲片", "armor"),
    "realistic bird": (),
    "feathers everywhere": ("羽毛", "feather"),
    "whiskers": ("胡须", "whisker"),
    "long tail": ("尾巴", "尾", "tail"),
    "pointed ears": ("尖耳朵", "耳", "ear"),
    "snout": ("嘴", "吻", "snout"),
    "realistic fur": ("毛", "fur"),
    "long ears": ("耳朵", "耳", "ear"),
    "gears": ("齿轮", "gear"),
    "wires": ("线", "wire"),
    "mechanical joints": ("关节", "joint"),
    "humanoid": ("人形",),
}


_NEG_PREFIX = ("无", "没有", "没", "不", "非", "别")


def _mentions(desc: str, trigger: str) -> bool:
    """描述里是否**正面**提到这个词（排除"无棱角""没有翅膀"这种否定）。"""
    text = (desc or "").lower()
    t = trigger.lower()
    start = 0
    while True:
        i = text.find(t, start)
        if i < 0:
            return False
        head = text[max(0, i - 3):i]
        if not any(p in head for p in _NEG_PREFIX):
            return True
        start = i + len(t)


def _user_wants(term: str, desc: str) -> bool:
    """用户描述里是否明确要了这个特征。"""
    for key, triggers in REQUEST_RULES.items():
        if key in term.lower():
            return any(_mentions(desc, t) for t in triggers if t)
    return False


def compile_negative(desc: str, style_neg: str = "", switches: dict | None = None) -> str:
    """把刻板特征塞进负向词（用户明确要求的除外）。"""
    info = parse(desc)
    parts = [p.strip() for p in (style_neg or "").split(",") if p.strip()]
    # 模型经常把"生成一个角色"理解成画一张**角色设定图**（3×3 多视图），
    # 整张被像素化就废了。从源头用负向词压掉这几个概念，比事后检测可靠。
    parts += ["shadow, ground, platform, multiple characters, blurry, photo, 3d render, text"]
    # 2026-12-02：原来这里把 multiple views / turnaround / front and side view 一起压掉了，
    # 本意是防"角色设定图"，但副作用是**连侧身都不让画**（用户反馈侧视图消失）。
    # 只保留真正指向"设定图/图集"的词。
    if _sw(switches, "sheet_neg"):
        parts += ["character sheet, reference sheet, grid layout, sprite sheet, "
                  "several characters, tiled, multiple panels"]
    # 背景类：模型爱画"带框的精灵图"，正向压不住就再在负向里点名
    if _sw(switches, "bg_neg"):
        parts += ["frame, border, panel, vignette, gradient background, grey background, "
                  "backdrop, floor, scenery, wall"]
    # 只压"用户没要求"的刻板特征：写了"翅膀"就不要再把 wings 放进负向词
    if _sw(switches, "stereo_neg"):
        dropped = [t for t in info["stereotype"] if _user_wants(t, desc)]
        parts += [t for t in info["stereotype"] if t not in dropped]
        if dropped:
            print(f"[负向词] 放过用户明确要求的特征：{', '.join(dropped)}")
    low = (desc or "").lower()
    for name, tpl in ARCHETYPES.items():
        if any(k in low for k in tpl["keys"]):
            parts += [p.strip() for p in tpl["neg"].split(",") if p.strip()]
            break
    # 明确压"棱角"类
    if _sw(switches, "angular_neg"):
        parts += ["sharp edges", "spikes", "angular geometry"]
    seen, out = set(), []
    for p in parts:
        k = p.lower()
        if k not in seen:
            seen.add(k)
            out.append(p)
    return ", ".join(out)


if __name__ == "__main__":
    for t in ("圆滚滚胖乎乎的黄色小龙，无棱角的大头",
              "一只圆滚滚的黄色小鸟，奶油色肚皮",
              "蓝色史莱姆，圆润"):
        print("输入:", t)
        print("  解析:", parse(t))
        print("  prompt:", compile_prompt(t, "pixel art sprite of {subject}")[:220])
        print("  neg:", compile_negative(t)[:200])
        print()
