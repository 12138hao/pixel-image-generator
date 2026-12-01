"""动作语法：把用户写的一句话（中文/英文）翻译成一套"怎么动"的参数。

设计要点
--------
1. **不再用固定选项**。用户写什么就解析什么，解析不出就按"轻摆"降级，
   但会明确告诉用户"没认出这个动作"（不再假装成功了）。
2. 每个动作 = 两部分：
   - ``pose(t)``  → 各部件相对关节的旋转/平移（拆件骨骼）
   - ``whole(t)`` → 整帧的位移/翻转/压扁（不依赖拆件，永远有效）
   整帧那部分保证「动作一定看得出区别」，部件那部分负责细节。
3. 帧数由用户给（2~12），动作按 t∈[0,1) 采样，循环动作首尾自然衔接。
"""
import math
import re

FRAME_MIN, FRAME_MAX = 2, 12


# ------------------------------------------------------------------ 工具

def _s(t, cycles=1.0, phase=0.0):
    return math.sin(2 * math.pi * (t * cycles + phase))


def _c(t, cycles=1.0, phase=0.0):
    return math.cos(2 * math.pi * (t * cycles + phase))


def _keyframes(t, keys):
    """分段关键帧插值。

    keys = [(t0, dict), (t1, dict), ...]，值可以是数字或 (a,b,c) 三元组。
    返回 t 时刻的插值结果（dict）。
    """
    # 支持两种用法：值是 dict（部件姿势）或数字（整帧位移）
    if not isinstance(keys[0][1], dict):
        if t <= keys[0][0]:
            return float(keys[0][1])
        if t >= keys[-1][0]:
            return float(keys[-1][1])
        for i in range(len(keys) - 1):
            t0, a = keys[i]
            t1, b = keys[i + 1]
            if t0 <= t <= t1:
                k = (t - t0) / max(1e-9, (t1 - t0))
                k = k * k * (3.0 - 2.0 * k)      # smoothstep：起收更自然
                return float(a) + (float(b) - float(a)) * k
        return float(keys[-1][1])

    if t <= keys[0][0]:
        return dict(keys[0][1])
    if t >= keys[-1][0]:
        return dict(keys[-1][1])
    for i in range(len(keys) - 1):
        t0, a = keys[i]
        t1, b = keys[i + 1]
        if t0 <= t <= t1:
            k = (t - t0) / max(1e-9, (t1 - t0))
            k = k * k * (3.0 - 2.0 * k)      # smoothstep：起收更自然
            out = {}
            for key in set(a) | set(b):
                va, vb = a.get(key), b.get(key)
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    out[key] = va + (vb - va) * k
                elif va is None:
                    out[key] = vb
                elif vb is None:
                    out[key] = va
                else:
                    out[key] = tuple(x + (y - x) * k for x, y in zip(va, vb))
            return out
    return dict(keys[-1][1])


# ------------------------------------------------------------------ 动作表
# pose 函数的返回值：部件名 → (旋转角度, dx, dy)
# whole 函数的返回值：(dx, dy, flip, squash)  squash=1.0 表示不变形

def _walk(t):
    """走路：手臂**绕肩前后摆**（实测旋转到 55° 也不撕裂）。"""
    s = _s(t)
    # 摆动腿明确抬起 5px：抬不够时两脚同时拖地，脚部会来回抖（实测单调性仅 0.43）
    up = 5.0 * max(0.0, s)
    # 起伏只作用在上半身：整帧上下移动会让**脚离地**（实测脚会飘 2px）
    bob = -2.0 * max(0.0, s)          # 连续起伏，避免逐帧硬跳
    return {
        # 腿前后摆（旋转 + 位移）+ 抬脚
        "leg_l": (-14.0 * s, 2.0 * s, -up),
        "leg_r": (14.0 * s, -2.0 * s, -5.0 * max(0.0, -s)),
        # 手臂：旋转 + 前后位移一起给。
        # 纯旋转实测横向只动 1.1px（手臂部件太小），等于没动。
        "arm_l": (-12.0 * s, 2.0 * s, bob),
        "arm_r": (12.0 * s, -2.0 * s, bob),
        "torso": (2.0 * s, 0.0, bob),
        # 头比身体慢半拍：真实走路时头会滞后一点，这就是"活着"的感觉
        "head": (-3.0 * _s(t - 0.08), 0.0, bob if abs(s) > 0.5 else 0.0),
    }


def _walk_whole(t):
    """走路：只左右微摆，**整帧不再上下跳**（上下交给上半身，脚才踩得住）。"""
    s = _s(t, 2.0)
    return (0.8 * s, 0.0, False, 1.0, 0.0)


def _run(t):
    s = _s(t)
    bob = -3.0 * max(0.0, _s(t, 2.0))
    return {
        "leg_l": (-20.0 * s, -1.0 if s > 0 else 1.0, -2.0 if s > 0 else 0.0),
        "leg_r": (20.0 * s, 1.0 if s > 0 else -1.0, 0.0 if s > 0 else -2.0),
        "arm_l": (-20.0 * s, 3.0 * s, bob),
        "arm_r": (20.0 * s, -3.0 * s, bob),
        "torso": (4.0 * s, 1.0 * s, bob),
        "head": (-5.0 * _s(t - 0.12), 0.0, bob),
    }


def _run_whole(t):
    """奔跑：只保留前倾 6°，起伏交给上半身（否则脚离地）。"""
    return (0.0, 0.0, False, 1.0, -6.0)


def _idle(t):
    """待机：呼吸只作用在上半身，幅度 3px（1px 太容易被量化吃掉）。

    实测 2px 起伏在 8 帧里只落到 3 个不同位置，帧间差出现成串的 0.0，
    看起来像"卡住-突然动一下"。3px + 只动上半身能明显均匀些。
    """
    s = _s(t)
    # 用**完整正弦**而不是 max(0,s)：后者只有半个周期在动，
    # 另外 4 帧完全静止 —— 帧间差出现成串 0.0，均匀度爆到 2.6（实测）
    # ±1.5px（总起伏 3px）：呼吸要细微；±3 会让帧间高度变化 6px，超验收上限
    bob = -1.5 * s
    return {"head": (0.0, 0.0, bob),
            "torso": (0.0, 0.0, bob * 0.6),
            "arm_l": (0.0, 0.6 * s, bob * 0.5),
            "arm_r": (0.0, -0.6 * s, bob * 0.5)}


def _idle_whole(t):
    """待机整帧不再上下移动（起伏交给上半身，脚才踩得住）。"""
    return (0.0, 0.0, False, 1.0, 0.0)


def _attack(t):
    """攻击：抬臂 → 劈下 → 收势（手臂只平移，靠整帧前冲+前倾表现力度）。"""
    k = _keyframes(t, [
        (0.00, {"arm_r": (0.0, 0.0, 0.0), "arm_l": (0.0, 0.0, 0.0)}),
        # 抬臂蓄力（绕肩转到 -38°）
        (0.30, {"arm_r": (38.0, 0.0, -2.0), "arm_l": (10.0, 0.0, -1.0)}),
        # 劈下（外甩）
        (0.55, {"arm_r": (-42.0, 3.0, 1.0), "arm_l": (-8.0, -1.0, 0.0)}),
        (0.80, {"arm_r": (14.0, 1.0, 0.0), "arm_l": (0.0, 0.0, 0.0)}),
        (1.00, {"arm_r": (0.0, 0.0, 0.0), "arm_l": (0.0, 0.0, 0.0)}),
    ])
    out = dict(k)
    out["leg_l"] = (0.0, 0.0, 0.0)
    out["leg_r"] = (0.0, 0.0, -1.0 if 0.4 < t < 0.8 else 0.0)
    out["head"] = (0.0, 0.0, -1.0 if 0.3 < t < 0.7 else 0.0)
    return out


def _attack_whole(t):
    """整帧：蓄力后仰 → 前冲 3px + 前倾 7° → 收势。"""
    dx = _keyframes(t, [(0.0, 0.0), (0.30, -2.0), (0.55, 5.0), (0.80, 2.0), (1.0, 0.0)])
    rot = _keyframes(t, [(0.0, 0.0), (0.30, -6.0), (0.55, 11.0), (0.80, 3.0), (1.0, 0.0)])
    return (float(dx), 0.0, False, 1.0, float(rot))


def _jump(t):
    s = _s(t, 0.5)
    up = -1.0 if s > 0 else 0.0
    return {"leg_l": (0.0, 0.0, up),
            "leg_r": (0.0, 0.0, up),
            # 起跳时手臂上举（绕肩 -35°）
            "arm_l": (-22.0 if s > 0 else 0.0, 2.0, -3.0 if s > 0 else 0.0),
            "arm_r": (22.0 if s > 0 else 0.0, -2.0, -3.0 if s > 0 else 0.0)}


def _jump_whole(t):
    """整帧起跳：蹲 → 升 → 落。落地时压扁一下（squash）再弹回。

    没有压扁的跳跃看起来像"整张图上下平移"，加了 squash 才有重量感。
    """
    dy = _keyframes(t, [(0.0, 0.0), (0.22, 3.0), (0.45, -13.0), (0.7, -8.0), (1.0, 0.0)])
    # 落地瞬间（0.78~0.9）压到 0.90，然后回弹到 1.03，最后归 1.0
    sq = _keyframes(t, [(0.0, 1.0), (0.22, 0.94), (0.45, 1.04), (0.7, 1.0),
                        (0.82, 0.90), (0.92, 1.03), (1.0, 1.0)])
    return (0.0, float(dy), False, float(sq), 0.0)


def _crouch(t):
    k = _s(t, 0.5) * 0.5 + 0.5
    return {"head": (0.0, 0.0, 1.0 * k),
            "leg_l": (0.0, 0.0, -2.0 * k), "leg_r": (0.0, 0.0, -2.0 * k)}


def _crouch_whole(t):
    k = _s(t, 0.5) * 0.5 + 0.5
    return (0.0, 3.0 * k, False, 1.0 - 0.05 * k, 0.0)


def _wave(t):
    """挥手：右臂抬起 + 左右摆，同时整个上半身侧倾（手太小的话靠倾斜补）。"""
    lift = _keyframes(t, [(0.0, 0.0), (0.2, -7.0), (0.75, -7.0), (1.0, 0.0)])
    osc = 2.0 * _s(t, 2.0)
    return {"arm_r": (0.0, 2.0 + osc, float(lift)),
            "arm_l": (0.0, -1.0, 0.0),
            "head": (0.0, 1.0 * _s(t, 2.0), -1.0 if t < 0.5 else 0.0)}


def _wave_whole(t):
    # 整帧左右倾斜 ±6°：这是"挥手"和"走路"能一眼分开的关键
    return (0.0, 0.0, False, 1.0, 6.0 * _s(t, 1.0))


def _nod(t):
    return {"head": (0.0, 0.0, 2.0 if _s(t, 2.0) > 0 else 0.0)}


def _shake(t):
    return {"head": (0.0, 2.0 * _s(t, 2.0), 0.0)}


def _shake_whole(t):
    return (1.5 * _s(t, 2.0), 0.0, False, 1.0, 0.0)


def _flap(t):
    s = _s(t)
    return {"arm_l": (0.0, -1.0, -3.0 if s > 0 else 0.0),
            "arm_r": (0.0, 1.0, -3.0 if s > 0 else 0.0),
            "head": (0.0, 0.0, -1.0 if s > 0 else 0.0)}


def _flap_whole(t):
    return (0.0, -2.0 if _s(t) > 0 else 0.0, False, 1.0, 0.0)


def _turn(t):
    return {}


def _turn_whole(t):
    if t < 0.4:
        k = t / 0.4
        return (0.0, 0.0, False, 1.0 - 0.42 * k, 0.0)
    k = (t - 0.4) / 0.6
    return (0.0, 0.0, True, 0.58 + 0.42 * k, 0.0)


def _hit(t):
    k = _keyframes(t, [
        (0.0, {"head": (0.0, 0.0, 0.0), "arm_l": (0.0, 0.0, 0.0), "arm_r": (0.0, 0.0, 0.0)}),
        (0.25, {"head": (0.0, 0.0, 2.0), "arm_l": (-30.0, 0.0, 0.0), "arm_r": (30.0, 0.0, 0.0)}),
        (0.6, {"head": (0.0, 0.0, 1.0), "arm_l": (-14.0, 0.0, 0.0), "arm_r": (14.0, 0.0, 0.0)}),
        (1.0, {"head": (0.0, 0.0, 0.0), "arm_l": (0.0, 0.0, 0.0), "arm_r": (0.0, 0.0, 0.0)})])
    return dict(k)


def _hit_whole(t):
    """受击：整帧后退 3px + 后仰 8°。"""
    dx = _keyframes(t, [(0.0, 0.0), (0.25, -5.0), (0.6, -2.0), (1.0, 0.0)])
    rot = _keyframes(t, [(0.0, 0.0), (0.25, -13.0), (0.6, -5.0), (1.0, 0.0)])
    return (float(dx), 0.0, False, 1.0, float(rot))


def _defeated(t):
    """战败：手臂先扬起再垂下，头最终低下去。"""
    k = _keyframes(t, [(0.0, {}),
                       (0.3, {"head": (0.0, 0.0, 4.0),
                              "arm_l": (-24.0, 2.0, 0.0), "arm_r": (24.0, -2.0, 0.0)}),
                       (0.7, {"head": (0.0, 0.0, 10.0),
                              "arm_l": (12.0, 3.0, 3.0), "arm_r": (-12.0, -3.0, 3.0)}),
                       (1.0, {"head": (0.0, 0.0, 16.0),
                              "arm_l": (20.0, 2.0, 5.0), "arm_r": (-20.0, -2.0, 5.0)})])
    return dict(k)


def _defeated_whole(t):
    """战败：整体下沉 + 倒地角度渐进（绕脚底转，不会飞出去）。"""
    # 大角度旋转会把宽身形角色转成一条楔形（-62° 和 -42° 都试过，都不行）。
    # 改成"压扁 + 下沉 + 小角度歪头"，读起来是"垮掉了"而且不毁形。
    dy = _keyframes(t, [(0.0, 0.0), (0.3, 1.0), (0.7, 3.0), (1.0, 5.0)])
    rot = _keyframes(t, [(0.0, 0.0), (0.3, -4.0), (0.7, -10.0), (1.0, -16.0)])
    dx = _keyframes(t, [(0.0, 0.0), (0.5, 1.0), (1.0, 2.0)])
    sq = _keyframes(t, [(0.0, 1.0), (0.3, 0.96), (0.7, 0.88), (1.0, 0.74)])
    return (float(dx), float(dy), False, float(sq), float(rot))



def _combo(t):
    """三连击：抬 → 劈 → 回收 → 劈 → 回收 → 重劈。"""
    k = _keyframes(t, [
        (0.00, {"arm_r": (0.0, 0.0, 0.0)}),
        (0.12, {"arm_r": (26.0, 0.0, -2.0)}),
        (0.30, {"arm_r": (-34.0, 2.0, 1.0)}),
        (0.45, {"arm_r": (20.0, 0.0, -1.0)}),
        (0.62, {"arm_r": (-38.0, 3.0, 1.0)}),
        (0.76, {"arm_r": (20.0, 0.0, 0.0)}),
        (0.90, {"arm_r": (-42.0, 4.0, 1.0)}),
        (1.00, {"arm_r": (0.0, 0.0, 0.0)}),
    ])
    out = dict(k)
    out["arm_l"] = (0.0, 0.0, 0.0)
    return out


def _combo_whole(t):
    """三次前冲，每次都比上次狠一点。"""
    dx = _keyframes(t, [(0.00, 0.0), (0.12, -2.0), (0.30, 6.0), (0.45, 1.0),
                        (0.62, 7.0), (0.76, 2.0), (0.90, 8.0), (1.00, 0.0)])
    rot = _keyframes(t, [(0.00, 0.0), (0.12, -7.0), (0.30, 12.0), (0.45, 2.0),
                         (0.62, 13.0), (0.76, 3.0), (0.90, 15.0), (1.00, 0.0)])
    return (float(dx), 0.0, False, 1.0, float(rot))


def _breath(t):
    s = _s(t)
    return {"head": (0.0, 0.0, -1.0 if s > 0 else 0.0),
            "arm_l": (0.0, 0.5 * s, 0.0), "arm_r": (0.0, -0.5 * s, 0.0)}


def _breath_whole(t):
    return (0.0, 0.0, False, 1.0 - 0.03 * (_s(t) * 0.5 + 0.5), 0.0)


def _glow(t):
    return {}


def _glow_whole(t):
    return (1.0 * _s(t, 3.0), -1.0 * abs(_s(t, 2.0)), False, 1.0, 0.0)


ACTIONS = {
    "walk":    ("走路 行走 走 迈步 步行 walk walking", _walk, _walk_whole),
    "run":     ("跑 跑步 奔跑 冲刺 run running", _run, _run_whole),
    "idle":    ("待机 站立 静止 idle stand", _idle, _idle_whole),
    "attack":  ("攻击 砍 劈 打 挥砍 挥刀 出招 挥剑 挥 attack hit slash", _attack, _attack_whole),
    "jump":    ("跳 跳跃 起跳 腾空 jump", _jump, _jump_whole),
    "crouch":  ("蹲 下蹲 半蹲 坐下 坐 crouch sit", _crouch, _crouch_whole),
    "wave":    ("挥手 招手 举手 打招呼 示意 wave", _wave, _wave_whole),
    "nod":     ("点头 低头 nod", _nod, lambda t: (0, 0, False, 1.0, 0.0)),
    "shake":   ("摇头 甩头 shake", _shake, _shake_whole),
    "flap":    ("扇翅 展翅 拍翅 翅膀 flap wing", _flap, _flap_whole),
    "turn":    ("转身 回身 转个身 翻转 扭身 turn", _turn, _turn_whole),
    "hit":     ("受击 挨打 被击 后仰 受伤 hurt damage", _hit, _hit_whole),
    "breath":  ("呼吸 起伏 breathe", _breath, _breath_whole),
    "glow":    ("发光 蓄力 施法 抖动 颤 cast", _glow, _glow_whole),
    "defeated": ("战败 倒地 倒下 死亡 倒下不起 被打倒 defeated die death knock",
                 _defeated, _defeated_whole),
    "combo":   ("连击 三连 连续攻击 连打 combo", _combo, _combo_whole),
}

# 7 个标准动作（对齐 Rika AI 的动作集，界面只暴露这一组，避免"什么都能写但什么都不像"）
EXTRA = [
    ("combo", "连击"),
]

CANON7 = [
    ("idle", "待机"),
    ("walk", "行走"),
    ("run", "奔跑"),
    ("attack", "攻击"),
    ("jump", "跳跃"),
    ("hit", "受击"),
    ("defeated", "战败"),
]

# 有循环意义的动作：首尾闭合才有意义
LOOPABLE = {"idle", "walk", "run"}


def _attack_warp(t):
    """攻击的时间重映射：预备快、打击瞬间慢（定格感）、收势正常。

    匀速劈砍没有打击感——动作游戏的标配是"快-停-快"。
    """
    return float(_keyframes(t, [(0.00, 0.00), (0.30, 0.22), (0.42, 0.52),
                                (0.58, 0.60), (0.72, 0.66), (1.00, 1.00)]))


def _combo_warp(t):
    """三连击：三个打击点各停一下。"""
    return float(_keyframes(t, [(0.00, 0.00), (0.25, 0.20), (0.32, 0.30),
                                (0.40, 0.34), (0.60, 0.60), (0.68, 0.66),
                                (0.80, 0.80), (0.90, 0.90), (1.00, 1.00)]))


def parse(text: str, n_frames: int = 6, plan: str = "humanoid"):
    """把一句话解析成动作执行计划。

    返回 dict：
        name    识别到的动作名（没认出来是 None）
        pose(t) / whole(t)
        n       帧数（已按用户输入夹到 2~12）
        note    给用户看的说明（没认出动作时会明说）
    """
    n = int(max(FRAME_MIN, min(FRAME_MAX, n_frames or 6)))
    raw = (text or "").strip()
    low = raw.lower()
    # 去掉虚词再匹配："转个身"→"转身"、"跳一下"→"跳下"
    for _w in ("个", "一", "下", "了", "的", "啦", "呀", "吧", "再", "着", "啊", "呢"):
        low = low.replace(_w, "")

    # 标准动作名直接命中（界面的 7 个按钮传的就是 key，
    # 不走关键词匹配——否则 "hit" 会被 attack 的别名抢走，实测过）
    hit = raw.lower() if raw.lower() in ACTIONS else None
    # 长别名优先（"挥手" 要赢过 "手"）
    cands = []
    for name, (alias, _p, _w) in ([] if hit else ACTIONS.items()):
        for kw in alias.split():
            if kw and kw in low:
                cands.append((len(kw), name))
    if cands:
        cands.sort(reverse=True)
        hit = cands[0][1]

    if hit is None:
        # 退化动作也要有真实位移，别装成"成功"
        def _fallback_pose(t):
            s = _s(t)
            return {"arm_l": (10 * s, 0, 0), "arm_r": (-10 * s, 0, 0),
                    "torso": (0, 0, -1.0 * abs(s))}

        def _fallback_whole(t):
            return (1.5 * _s(t), -1.0 * abs(_s(t)), False, 1.0)

        return {"name": None, "pose": _fallback_pose, "whole": _fallback_whole,
                "n": n,
                "note": f"没认出「{raw or '（空）'}」这个动作，先按轻微摆动出 {n} 帧。"
                        f"可以写：走路/跑步/跳跃/下蹲/攻击/挥手/点头/摇头/扇翅/转身/受击/发光/呼吸。"}

    _alias, pose_fn, whole_fn = ACTIONS[hit]
    note = f"动作识别为「{hit}」，{n} 帧"
    # 体型适配：没有手的（蛇/团状/植物）改用整帧动作
    if plan in ("serpent", "blob", "plant", "object", "building"):
        note += f"（{plan} 体型没有可拆的四肢，用整体动作表现）"
    warp = None
    holds = ()
    if hit == "attack":
        warp = _attack_warp
        # 打击帧冻结：把前一帧原样复制一帧，这才是游戏里的 hit-stop
        holds = (3,)
    elif hit == "combo":
        warp = _combo_warp
        holds = (2, 4, 6)
    return {"name": hit, "pose": pose_fn, "whole": whole_fn, "n": n, "note": note,
            "warp": warp, "holds": holds}


def list_actions():
    return [(k, v[0]) for k, v in ACTIONS.items()]
