#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""结构线草图：先画角色剪影，再取轮廓 + 内部结构线，输出白底黑线线稿。

给 SDXL ControlNet(scribble/lineart) 用。和"平涂底稿"的区别：
  * 只给线，颜色/明暗/像素工艺全交给模型；
  * 线里带结构（腹部弧线、肩线、裆线、翅膀折线），出来的角色更有设计感；
  * 剪影由关节参数驱动，所以能摆姿态（抬手、抬腿、前倾、跳跃）。

坐标：默认 128×128 原生像素，放大 upscale 倍送 ControlNet。
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

# ---------------------------------------------------------------- 姿势


def make_pose(**kw):
    p = {
        "bob": 0.0,          # 整体上下（-1..1，按身高比例）
        "sway": 0.0,         # 整体左右
        "lean": 0.0,         # 前倾角（度）
        "head_tilt": 0.0,    # 头部倾斜
        "arm_l": 18.0,       # 左臂外展角（正=向外抬起）
        "arm_r": 18.0,
        "leg_l": 8.0,        # 左腿前后（正=向前）
        "leg_r": -8.0,
        "lift_l": 0.0,       # 抬脚高度 0..1
        "lift_r": 0.0,
        "scale": 1.0,
    }
    p.update(kw)
    return p


POSE_PRESETS = {
    "stand": make_pose(leg_l=8, leg_r=-8, arm_l=34, arm_r=34),
    "walk_a": make_pose(leg_l=26, leg_r=-18, arm_l=20, arm_r=48, bob=-0.15),
    "walk_b": make_pose(leg_l=2, leg_r=2, arm_l=32, arm_r=32, bob=0.45, lift_r=0.55),
    "walk_c": make_pose(leg_l=-18, leg_r=26, arm_l=48, arm_r=20, bob=-0.15),
    "walk_d": make_pose(leg_l=2, leg_r=2, arm_l=32, arm_r=32, bob=0.45, lift_l=0.55),
    "wave": make_pose(arm_r=105, arm_l=12, head_tilt=-5, lean=-3),
    "jump": make_pose(arm_l=75, arm_r=75, leg_l=16, leg_r=16, bob=1.1, lift_l=0.6, lift_r=0.6),
    "crouch": make_pose(bob=-1.0, lean=7, leg_l=14, leg_r=-14),
    "attack": make_pose(arm_r=115, arm_l=-5, lean=9, leg_l=20, leg_r=-10, head_tilt=3),
    "hurt": make_pose(lean=-12, arm_l=45, arm_r=45, head_tilt=8, bob=-0.4),
    # 有"戏"的动作（扑击/蓄力/扇翅/受击）
    "lunge": make_pose(lean=22, arm_l=15, arm_r=120, leg_l=30, leg_r=-28, bob=-0.5, head_tilt=8),
    "charge": make_pose(lean=-14, arm_l=62, arm_r=62, leg_l=16, leg_r=-16, bob=-0.9, head_tilt=-6),
    "flap": make_pose(arm_l=120, arm_r=120, leg_l=6, leg_r=-6, bob=0.7),
    "hit": make_pose(lean=-20, arm_l=70, arm_r=40, leg_l=22, leg_r=-16, bob=-0.3),
}


def walk_pose(t: float) -> dict:
    """走路循环在相位 t（0..1）处的姿势。

    用正弦驱动，相邻帧必然连续；四帧采样 t=0,0.25,0.5,0.75 就是标准走路循环
    （接触 → 下沉 → 通过 → 上升）。
    """
    w = 2 * math.pi * t
    A = 26.0
    lift_l = max(0.0, math.sin(w)) ** 2 * 0.60
    lift_r = max(0.0, math.sin(w + math.pi)) ** 2 * 0.60
    return make_pose(
        leg_l=A * math.sin(w),
        leg_r=A * math.sin(w + math.pi),
        lift_l=lift_l,
        lift_r=lift_r,
        arm_l=34 - A * 0.55 * math.sin(w),
        arm_r=34 - A * 0.55 * math.sin(w + math.pi),
        bob=0.40 * (-math.cos(2 * w)),
        sway=0.18 * math.sin(w),
    )


def idle_pose(t: float) -> dict:
    s = math.sin(2 * math.pi * t)
    return make_pose(bob=0.30 * s, arm_l=34 + 5 * s, arm_r=34 + 5 * s)


def bounce_walk_pose(t: float) -> dict:
    """正面角色的"弹跳走路"。

    为什么需要它：正面朝向、胖身体的角色，左右迈步会被肚子完全挡住，
    四帧出来几乎一样（实测过）。正面角色通用的做法是**上下弹跳 + 轻微压扁**，
    这样即使腿看不见，动画也读得出来。

    相位 t：0 = 最高点（身体拉长、脚离地），0.25 = 落地（压扁），
            0.5 = 最高点，0.75 = 落地。
    """
    w = 2 * math.pi * t
    up = -math.cos(2 * w)          # 每循环两次起伏：+1 最高、-1 最低
    squash = 1.0 + 0.06 * math.cos(2 * w)   # 落地时压扁一点
    return make_pose(
        bob=0.85 * up,
        scale=squash,
        sway=0.26 * math.cos(w),   # 用 cos：t=0/0.5 一左一右，四帧才不重复
        leg_l=6 + 10 * math.sin(w),
        leg_r=6 - 10 * math.sin(w),
        lift_l=max(0.0, up) * 0.55,
        lift_r=max(0.0, up) * 0.55,
        arm_l=34 + 10 * up,
        arm_r=34 + 10 * up,
    )


def flap_pose(t: float) -> dict:
    s = math.sin(2 * math.pi * t)
    return make_pose(arm_l=34 + 68 * (0.5 + 0.5 * s), arm_r=34 + 68 * (0.5 + 0.5 * s),
                     bob=0.45 * s, leg_l=6, leg_r=-6)


CYCLES = {"walk": bounce_walk_pose, "walk_step": walk_pose,
          "idle": idle_pose, "flap": flap_pose}


# 关键词 → 预设姿势：用户写的自定义动作先用关键词挑一个最接近的骨架，
# 文字本身整段进提示词，让模型照着画。
POSE_KEYWORDS = [
    ("jump", ("跳", "跃", "腾空", "jump", "leap", "hop")),
    ("crouch", ("蹲", "蜷", "趴低", "crouch", "duck")),
    ("attack", ("攻击", "出拳", "挥拳", "冲", "打", "attack", "punch", "strike")),
    ("lunge", ("扑", "冲刺", "猛", "lunge", "dash")),
    ("charge", ("蓄力", "蓄势", "积攒", "charge", "power up")),
    ("hit", ("受击", "受伤", "被打", "hit", "hurt", "damage")),
    ("flap", ("扇翅", "展翅", "拍翅", "飞", "flap", "fly", "wing")),
    ("wave", ("招手", "挥手", "打招呼", "wave", "greet", "hello")),
]


def pose_from_text(text: str) -> dict:
    """把一句中文/英文描述映射成最接近的骨架姿势（匹配不到就站立）。"""
    low = (text or "").lower()
    if not low.strip():
        return POSE_PRESETS["stand"]
    for name, keys in POSE_KEYWORDS:
        for k in keys:
            if k in low:
                return POSE_PRESETS.get(name, POSE_PRESETS["stand"])
    return POSE_PRESETS["stand"]


# ---------------------------------------------------------------- 剪影


# 各体型的剪影画法：signature (draw, w, h, pose, geom) -> None
def _sil_humanoid(d, w, h, pose, G):
    """人形：头/躯干/双臂/双腿。"""
    cx, cy, bw, bh, hw, hy, L = G["cx"], G["cy"], G["bw"], G["bh"], G["hw"], G["hy"], G["L"]
    hip_y = cy + bh * 0.80
    leg_len = h * 0.315
    foot_w = w * 0.105
    for side, fwd_key, lift_key in ((-1, "leg_l", "lift_l"), (1, "leg_r", "lift_r")):
        fwd = pose.get(fwd_key, 0.0) / 20.0
        lift = pose.get(lift_key, 0.0)
        hip_x = cx + side * w * 0.072
        foot_x = hip_x + fwd * w * 0.030
        foot_y = hip_y + leg_len - lift * h * 0.075
        hx, hyy = L(hip_x, hip_y)
        fx, fy = L(foot_x, foot_y)
        d.line([(hx, hyy), (fx, fy)], fill=255, width=max(3, int(w * 0.038)))
        d.ellipse([fx - foot_w * 0.55, fy - h * 0.008, fx + foot_w * 0.55, fy + h * 0.018], fill=255)
    for r_ in ((cx - bw * 0.86, cy - bh * 0.55, cx + bw * 0.86, cy + bh * 0.72),
               (cx - bw * 0.80, cy - bh * 1.05, cx + bw * 0.80, cy + bh * 0.50),
               (cx - bw * 0.60, cy - bh * 1.28, cx + bw * 0.60, cy + bh * 0.20)):
        x0, y0 = L(r_[0], r_[1])
        x1, y1 = L(r_[2], r_[3])
        d.ellipse([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=255)
    for side, akey in ((-1, "arm_l"), (1, "arm_r")):
        ang = math.radians(pose.get(akey, 0.0))
        sh = (cx + side * bw * 0.74, cy - bh * 0.58)
        ln = h * 0.21
        hand = (sh[0] + math.sin(ang) * ln * side, sh[1] + math.cos(ang) * ln)
        a = L(*sh)
        b = L(*hand)
        d.line([a, b], fill=255, width=max(2, int(w * 0.038)))
        d.ellipse([b[0] - w * 0.042, b[1] - w * 0.042, b[0] + w * 0.042, b[1] + w * 0.042], fill=255)
    hx, hy2 = L(cx, hy)
    d.ellipse([hx - hw, hy2 - hw * 0.95, hx + hw, hy2 + hw * 0.95], fill=255)
    bx = hx - hw * 0.90
    d.polygon([(bx + w * 0.012, hy2 - h * 0.028), (bx - w * 0.135, hy2 + h * 0.012),
               (bx + w * 0.012, hy2 + h * 0.042)], fill=255)


def _poly(d, pts, L):
    """按 lean 变换后画多边形。"""
    d.polygon([L(x, y) for (x, y) in pts], fill=255)


def _sil_bird(d, w, h, pose, G):
    """禽鸟：梨形身体 + 后翘尾羽 + 两侧翅膀 + 两条细腿，**没有手**。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    body_rx, body_ry = G["bw"], G["bh"]
    by = cy + h * 0.03 + bob

    # 尾羽（后翘的三角）
    _poly(d, [(cx + body_rx * 0.55, by - body_ry * 0.15),
              (cx + body_rx * 1.30, by - body_ry * 0.55),
              (cx + body_rx * 1.22, by + body_ry * 0.10),
              (cx + body_rx * 0.55, by + body_ry * 0.35)], L)
    # 身体（下宽上窄的梨形）
    for r_ in ((cx - body_rx, by - body_ry * 0.65, cx + body_rx, by + body_ry),
               (cx - body_rx * 0.90, by - body_ry * 1.05, cx + body_rx * 0.90, by + body_ry * 0.55)):
        x0, y0 = L(r_[0], r_[1])
        x1, y1 = L(r_[2], r_[3])
        d.ellipse([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=255)

    # 腿 + 三趾脚
    for side, lift_key in ((-1, "lift_l"), (1, "lift_r")):
        lift = pose.get(lift_key, 0.0)
        hx = cx + side * w * 0.085
        top = by + body_ry * 0.72
        fy = by + body_ry * 1.02 + h * 0.115 - lift * h * 0.060
        a = L(hx, top)
        b = L(hx, fy)
        d.line([a, b], fill=255, width=max(2, int(w * 0.028)))
        for k in (-1, 0, 1):
            t = L(hx + k * w * 0.030, fy + h * 0.012)
            d.line([b, t], fill=255, width=max(2, int(w * 0.022)))

    # 翅膀：水滴形（根部粗、翼尖细），带三个羽尖，角度由 arm_* 控制
    for side, akey in ((-1, "arm_l"), (1, "arm_r")):
        ang = math.radians(pose.get(akey, 25.0) - 25.0)
        sx = cx + side * body_rx * 0.55
        sy = by - body_ry * 0.30
        wl = w * 0.34
        dx = math.cos(ang) * wl * 0.72
        dy = math.sin(ang) * wl * 0.85 + body_ry * 0.50
        tipx = sx + side * dx
        tipy = sy + dy
        # 根部厚度
        r0 = h * 0.075
        pts = []
        for k in range(9):
            a2 = math.pi * k / 8.0
            pts.append((sx + side * r0 * 0.5 * math.cos(a2),
                        sy - r0 * math.sin(a2)))
        # 翼尖三个羽尖（锯齿）
        for k, off in enumerate((0.35, 0.0, -0.35)):
            pts.append((tipx - side * w * 0.045 + side * w * 0.02 * k,
                        tipy + h * 0.030 * off - h * 0.012))
            pts.append((tipx - side * w * 0.020 + side * w * 0.02 * k,
                        tipy + h * 0.030 * off + h * 0.028))
        for k in range(9):
            a2 = math.pi * k / 8.0
            pts.append((sx + side * (dx * 0.10) + side * r0 * 0.5 * math.cos(a2),
                        sy + dy * 0.22 + r0 * math.sin(a2)))
        _poly(d, pts, L)

    # 头 + 喙 + 冠
    hr = w * 0.175
    hx, hy2 = L(cx - w * 0.02, by - body_ry * 1.30)
    d.ellipse([hx - hr, hy2 - hr * 0.95, hx + hr, hy2 + hr * 0.95], fill=255)
    _poly(d, [(hx - hr * 1.00, hy2 - h * 0.030),
              (hx - hr * 1.00, hy2 + h * 0.038),
              (hx - hr * 1.70, hy2 + h * 0.004)], L)


def _sil_quadruped(d, w, h, pose, G):
    """四足：横躺的身体 + 脖子 + 带吻部的头 + 四条腿 + 尾巴。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    brx, bry = w * 0.30, h * 0.175
    by = cy + h * 0.02 + bob

    # 尾巴（向后上方翘的锥形）
    _poly(d, [(cx + brx * 0.86, by - bry * 0.35),
              (cx + brx * 1.45, by - bry * 1.30),
              (cx + brx * 1.28, by - bry * 1.45),
              (cx + brx * 0.72, by - bry * 0.10)], L)
    # 身体
    _poly(d, [(cx - brx, by - bry * 0.25),
              (cx - brx * 0.55, by - bry * 1.05),
              (cx + brx * 0.72, by - bry * 0.95),
              (cx + brx, by - bry * 0.10),
              (cx + brx * 0.60, by + bry),
              (cx - brx * 0.62, by + bry),
              (cx - brx * 1.00, by + bry * 0.55)], L)
    # 四条腿（前左/后左/前右/后右），对角步态
    for i, (sx_frac, key) in enumerate(((-0.72, "leg_l"), (-0.30, "leg_r"),
                                        (0.30, "leg_l"), (0.72, "leg_r"))):
        fwd = pose.get(key, 0.0) / 20.0
        hipx = cx + brx * sx_frac
        top = by + bry * 0.55
        fy = by + bry + h * 0.175
        a = L(hipx, top)
        b = L(hipx + fwd * w * 0.050, fy)
        d.line([a, b], fill=255, width=max(3, int(w * 0.048)))
        d.ellipse([b[0] - w * 0.052, b[1] - h * 0.008, b[0] + w * 0.052, b[1] + h * 0.018], fill=255)
    # 脖子 + 头（朝左），吻部前伸
    nx, ny_ = cx - brx * 0.95, by - bry * 0.75
    hx, hy2 = cx - brx * 1.18, by - bry * 1.30
    d.line([L(nx, ny_), L(hx, hy2)], fill=255, width=max(5, int(w * 0.085)))
    hr = w * 0.160
    d.ellipse([L(hx - hr, hy2 - hr * 0.85)[0], L(hx - hr, hy2 - hr * 0.85)[1],
               L(hx + hr, hy2 + hr * 0.85)[0], L(hx + hr, hy2 + hr * 0.85)[1]], fill=255)
    _poly(d, [(hx - hr * 0.70, hy2 - h * 0.030),
              (hx - hr * 1.62, hy2 + h * 0.006),
              (hx - hr * 0.68, hy2 + h * 0.048)], L)
    # 耳朵
    _poly(d, [(hx + hr * 0.20, hy2 - hr * 0.80),
              (hx + hr * 0.55, hy2 - hr * 1.45),
              (hx + hr * 0.85, hy2 - hr * 0.65)], L)


def _sil_winged(d, w, h, pose, G):
    """带翼：竖的身体 + 一对有翼尖的翅膀 + 两条腿。"""
    cx, cy, bw, bh, L = G["cx"], G["cy"], G["bw"], G["bh"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    by = cy + bob

    # 翅膀（在身体后面画，形成层次）
    for side, akey in ((-1, "arm_l"), (1, "arm_r")):
        ang = math.radians(pose.get(akey, 40.0))
        sx = cx + side * bw * 0.50
        sy = by - bh * 0.45
        reach = w * 0.34
        tipx = sx + side * math.cos(ang) * reach
        tipy = sy - math.sin(ang) * reach * 0.9
        midx = sx + side * math.cos(ang * 0.55) * reach * 0.62
        midy = sy - math.sin(ang * 0.55) * reach * 0.30
        _poly(d, [(sx, sy - bh * 0.30),
                  (midx, midy - h * 0.045),
                  (tipx, tipy),
                  (tipx - side * w * 0.020, tipy + h * 0.070),
                  (midx, midy + h * 0.050),
                  (sx, sy + bh * 0.45)], L)
    # 身体
    for r_ in ((cx - bw * 0.72, by - bh * 0.90, cx + bw * 0.72, by + bh * 0.85),
               (cx - bw * 0.54, by - bh * 1.28, cx + bw * 0.54, by + bh * 0.30)):
        x0, y0 = L(r_[0], r_[1])
        x1, y1 = L(r_[2], r_[3])
        d.ellipse([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=255)
    # 腿
    for side in (-1, 1):
        hx = cx + side * w * 0.070
        a = L(hx, by + bh * 0.70)
        b = L(hx, by + bh * 0.70 + h * 0.175)
        d.line([a, b], fill=255, width=max(3, int(w * 0.040)))
        d.ellipse([b[0] - w * 0.055, b[1] - h * 0.008, b[0] + w * 0.055, b[1] + h * 0.018], fill=255)
    # 头 + 角
    hr = w * 0.155
    hx, hy2 = L(cx, by - bh * 1.52)
    d.ellipse([hx - hr, hy2 - hr * 0.95, hx + hr, hy2 + hr * 0.95], fill=255)
    for side in (-1, 1):
        _poly(d, [(hx + side * hr * 0.30, hy2 - hr * 0.75),
                  (hx + side * hr * 0.55, hy2 - hr * 1.85),
                  (hx + side * hr * 1.05, hy2 - hr * 0.60)], L)


def _sil_serpent(d, w, h, pose, G):
    """蛇形：粗细渐变的 S 形身体 + 头（尾端收细）。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    pts = []
    N = 15
    for i in range(N):
        u = i / (N - 1)
        x = cx - w * 0.28 + w * 0.56 * u
        y = cy + h * 0.26 + bob - h * 0.52 * u + math.sin(u * math.pi * 2.1) * h * 0.052
        pts.append((x, y))
    for i in range(N - 1):
        u = i / (N - 1)
        thick = max(3, int(w * (0.030 + 0.050 * math.sin(math.pi * min(1.0, u * 1.15)))))
        a = L(*pts[i])
        b = L(*pts[i + 1])
        d.line([a, b], fill=255, width=thick)
        for p in (a, b):
            d.ellipse([p[0] - thick / 2, p[1] - thick / 2,
                       p[0] + thick / 2, p[1] + thick / 2], fill=255)
    # 头（前端加宽）
    hr = w * 0.095
    hx, hy2 = L(*pts[-1])
    d.ellipse([hx - hr, hy2 - hr * 0.80, hx + hr * 1.15, hy2 + hr * 0.80], fill=255)


def _sil_blob(d, w, h, pose, G):
    """团状：圆胖的一团，底部略平（像趴在地上），可带小尖角。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    rx, ry = G["bw"] * 1.15, G["bh"] * 1.18
    by = cy + h * 0.02 + bob
    x0, y0 = L(cx - rx, by - ry)
    x1, y1 = L(cx + rx, by + ry)
    d.ellipse([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=255)
    # 底部压平（贴地感）
    x0, y0 = L(cx - rx * 0.92, by + ry * 0.45)
    x1, y1 = L(cx + rx * 0.92, by + ry * 1.02)
    d.rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=255)


PLANT_KEYWORDS_SINGLE = ("花", "玫瑰", "郁金香", "向日葵", "flower", "rose", "tulip")
OBJECT_KEYWORDS = {
    "potion": ("药水", "药瓶", "瓶", "potion", "bottle", "flask"),
    "sword": ("剑", "刀", "sword", "blade", "dagger"),
    "gem": ("宝石", "水晶", "钻石", "gem", "crystal", "diamond"),
    "chest": ("宝箱", "箱子", "chest", "box"),
    "key": ("钥匙", "key"),
    "book": ("书", "book", "tome"),
    "scroll": ("卷轴", "scroll"),
    "apple": ("苹果", "apple"),
    "bread": ("面包", "bread", "loaf"),
    "ore": ("矿石", "矿", "ore"),
    "barrel": ("木桶", "桶", "barrel", "keg"),
    "torch": ("火把", "火炬", "torch"),
    "bomb": ("炸弹", "bomb"),
    "shield": ("盾牌", "盾", "shield"),
    "axe": ("斧头", "斧", "axe"),
    "staff": ("法杖", "杖", "staff"),
    "coin": ("金币", "硬币", "coin"),
}


def pick_variant(plan: str, desc: str) -> str:
    """从描述里挑画法变体（花 vs 树、药水 vs 剑 vs 宝石…）。"""
    d = (desc or "").lower()
    if plan == "plant":
        for kw in ("蘑菇", "mushroom", "菌"):
            if kw in d:
                return "mushroom"
        for kw in PLANT_KEYWORDS_SINGLE:
            if kw in d:
                return "flower"
        return "tree"
    if plan == "object":
        for name, kws in OBJECT_KEYWORDS.items():
            if any(k in d for k in kws):
                return name
        return "box"
    return ""


def _sil_tree(d, w, h, pose, G):
    """树：树干 + 三团重叠的树冠。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    trunk_w = w * 0.075
    trunk_top = cy + h * 0.02 + bob
    trunk_bot = h * 0.92
    _poly(d, [(cx - trunk_w, trunk_top), (cx + trunk_w, trunk_top),
              (cx + trunk_w * 1.35, trunk_bot), (cx - trunk_w * 1.35, trunk_bot)], L)
    cr = w * 0.20
    for (ox, oy, rr) in ((0.0, -0.20, 1.05), (-0.13, -0.09, 0.80), (0.13, -0.09, 0.80)):
        px, py = cx + ox * w, cy + (oy - 0.02) * h + bob
        d.ellipse([px - cr * rr, py - cr * rr * 0.92,
                   px + cr * rr, py + cr * rr * 0.92], fill=255)


def _sil_flower(d, w, h, pose, G):
    """花：花茎 + 一圈花瓣 + 花心。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    top = cy - h * 0.16 + bob
    bot = h * 0.92
    d.line([L(cx, top), L(cx, bot)], fill=255, width=max(2, int(w * 0.030)))
    # 两片叶子
    for side in (-1, 1):
        _poly(d, [(cx, cy + h * 0.20), (cx + side * w * 0.16, cy + h * 0.12),
                  (cx + side * w * 0.04, cy + h * 0.30)], L)
    cr = w * 0.115
    for k in range(6):
        a2 = math.pi * 2 * k / 6
        px = cx + math.cos(a2) * cr * 0.72
        py = top + math.sin(a2) * cr * 0.72
        d.ellipse([px - cr * 0.62, py - cr * 0.62, px + cr * 0.62, py + cr * 0.62], fill=255)
    d.ellipse([cx - cr * 0.55, top - cr * 0.55, cx + cr * 0.55, top + cr * 0.55], fill=255)


def _sil_building(d, w, h, pose, G):
    """建筑：墙体 + 三角屋顶（带出檐）。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    bw = w * 0.30
    wall_top = cy - h * 0.02 + bob
    wall_bot = h * 0.92
    _poly(d, [(cx - bw, wall_top), (cx + bw, wall_top),
              (cx + bw, wall_bot), (cx - bw, wall_bot)], L)
    roof_top = cy - h * 0.30 + bob
    _poly(d, [(cx - bw * 1.28, wall_top + h * 0.015), (cx, roof_top),
              (cx + bw * 1.28, wall_top + h * 0.015)], L)


def _sil_object(d, w, h, pose, G):
    """道具：圆角方箱（宝箱/药水/箱子通用底座）。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    bw, bh = w * 0.26, h * 0.22
    top = cy - bh + bob
    bot = cy + bh + bob
    for r_ in ((cx - bw, top + bh * 0.35, cx + bw, bot),
               (cx - bw * 0.96, top, cx + bw * 0.96, top + bh * 0.95)):
        x0, y0 = L(r_[0], r_[1])
        x1, y1 = L(r_[2], r_[3])
        d.ellipse([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=255)


def _sil_potion(d, w, h, pose, G):
    """药水：圆肚瓶 + 细颈 + 木塞。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    body_rx, body_ry = w * 0.20, h * 0.20
    by = cy + h * 0.10 + bob
    for r_ in ((cx - body_rx, by - body_ry * 0.80, cx + body_rx, by + body_ry),
               (cx - body_rx * 0.92, by - body_ry * 0.20, cx + body_rx * 0.92, by + body_ry * 0.80)):
        x0, y0 = L(r_[0], r_[1])
        x1, y1 = L(r_[2], r_[3])
        d.ellipse([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=255)
    neck_w = w * 0.075
    _poly(d, [(cx - neck_w, by - body_ry * 0.85), (cx + neck_w, by - body_ry * 0.85),
              (cx + neck_w, by - body_ry * 1.55), (cx - neck_w, by - body_ry * 1.55)], L)
    cork_w = w * 0.095
    _poly(d, [(cx - cork_w, by - body_ry * 1.55), (cx + cork_w, by - body_ry * 1.55),
              (cx + cork_w, by - body_ry * 1.95), (cx - cork_w, by - body_ry * 1.95)], L)


def _sil_sword(d, w, h, pose, G):
    """剑：竖直刃 + 十字护手 + 柄 + 圆头。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    top = h * 0.10 + bob
    guard_y = h * 0.62 + bob
    blade_w = w * 0.055
    _poly(d, [(cx - blade_w, guard_y), (cx + blade_w, guard_y),
              (cx + blade_w * 0.55, top + h * 0.06), (cx, top),
              (cx - blade_w * 0.55, top + h * 0.06)], L)
    guard_w = w * 0.185
    _poly(d, [(cx - guard_w, guard_y), (cx + guard_w, guard_y),
              (cx + guard_w, guard_y + h * 0.045), (cx - guard_w, guard_y + h * 0.045)], L)
    grip_w = w * 0.050
    _poly(d, [(cx - grip_w, guard_y + h * 0.045), (cx + grip_w, guard_y + h * 0.045),
              (cx + grip_w, h * 0.86), (cx - grip_w, h * 0.86)], L)
    pr = w * 0.070
    _ell = L(cx, h * 0.885 + bob)
    d.ellipse([_ell[0] - pr, _ell[1] - pr, _ell[0] + pr, _ell[1] + pr], fill=255)


def _sil_gem(d, w, h, pose, G):
    """宝石：六边形菱形（上宽下尖）。"""
    cx, cy, L = G["cx"], G["cy"], G["L"]
    bob = pose.get("bob", 0.0) * h * 0.02
    rw, rh = w * 0.20, h * 0.24
    cy2 = cy + h * 0.02 + bob
    _poly(d, [(cx, cy2 - rh), (cx + rw, cy2 - rh * 0.25), (cx + rw * 0.70, cy2 + rh * 0.30),
              (cx, cy2 + rh), (cx - rw * 0.70, cy2 + rh * 0.30),
              (cx - rw, cy2 - rh * 0.25)], L)


def _sil_flower_v(d, w, h, pose, G):
    """花：细茎 + 五片花瓣 + 花心（比树矮、头部是花不是树冠）。"""
    _sil_flower(d, w, h, pose, G)


SIL_BY_PLAN = {
    "humanoid": _sil_humanoid,
    "bird": _sil_bird,
    "blob": _sil_blob,
    "serpent": _sil_serpent,
    "winged": _sil_winged,
    "quadruped": _sil_quadruped,
    "plant": _sil_tree,
    "building": _sil_building,
    "object": _sil_object,
}

SIL_BY_VARIANT = {
    ("plant", "flower"): _sil_flower_v,
    ("plant", "tree"): _sil_tree,
    ("object", "potion"): _sil_potion,
    ("object", "sword"): _sil_sword,
    ("object", "gem"): _sil_gem,
    ("object", "chest"): _sil_object,
    ("object", "box"): _sil_object,
}


def silhouette_mask(w, h, pose, plan="humanoid", slim: float = 1.0, variant: str = ""):
    """按姿势 + 体型画剪影（255=身体）。每种体型只画自己该有的部件。"""
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)

    s = pose.get("scale", 1.0)
    lean = pose.get("lean", 0.0)
    cx = w * 0.5 + pose.get("sway", 0.0) * w * 0.05
    cy = h * 0.50 - pose.get("bob", 0.0) * h * 0.02

    # 体型比例表：星露谷角色 宽高比≈0.36（瘦高），我们之前 0.86（矮胖）。
    # 注意四足兽本来就横长，不适用瘦高规则。
    PROP = {
        "humanoid": (0.200, 0.215, 0.145),
        "bird": (0.215, 0.230, 0.135),
        "winged": (0.205, 0.225, 0.130),
        "blob": (0.235, 0.245, 0.150),
        "quadruped": (0.300, 0.170, 0.150),
        "serpent": (0.240, 0.200, 0.120),
    }
    pbw, pbh, phw = PROP.get(plan, PROP["humanoid"])
    # slim <1 更瘦更高、>1 更圆胖（对应星露谷那种瘦高 vs 本来的 Q 版团子）
    bw = w * pbw * s * slim
    bh = h * pbh * s
    hw = w * phw * s * slim
    hy = cy - bh * 1.00

    def L(px, py):
        if not lean:
            return px, py
        r = math.radians(lean)
        ox, oy = cx, cy + bh * 0.85
        dx, dy = px - ox, py - oy
        return ox + dx * math.cos(r) - dy * math.sin(r), oy + dx * math.sin(r) + dy * math.cos(r)

    G = {"cx": cx, "cy": cy, "bw": bw, "bh": bh, "hw": hw, "hy": hy, "L": L}
    fn = SIL_BY_VARIANT.get((plan, variant)) or SIL_BY_PLAN.get(plan) or _sil_humanoid
    fn(d, w, h, pose, G)
    return m


def contour(mask_arr):
    """0/1 掩码 → 轮廓（1px）。"""
    a = mask_arr.astype(bool)
    er = a.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        er &= np.roll(a, (dy, dx), axis=(0, 1))
    return a & ~er


def _inner_details(d, w, h, pose, lw, plan, variant=""):
    """五官/结构线：按体型分别画，别让蛇长出鸟嘴。"""
    bob = pose.get("bob", 0.0) * h * 0.02
    cx = w * 0.5 + pose.get("sway", 0.0) * w * 0.05
    cy = h * 0.50 - bob

    def eyes(y, rx, ry, gap, pupil=True):
        for ex in (-gap, gap):
            exx = cx + ex * w
            d.ellipse([exx - w * rx, y - h * ry, exx + w * rx, y + h * ry], outline=0, width=lw)
            if pupil:
                d.ellipse([exx - w * rx * 0.55, y - h * ry * 0.55,
                           exx + w * rx * 0.55, y + h * ry * 0.55], fill=0)

    if plan == "bird":
        body_mid = h * 0.58 - bob
        hx, hy = cx, h * 0.24 - bob
        r = w * 0.20
        d.arc([cx - w * 0.235, body_mid - h * 0.085, cx + w * 0.235, body_mid + h * 0.135],
              start=12, end=168, fill=0, width=lw)
        for side in (-1, 1):
            wx = cx + side * w * 0.175
            d.arc([wx - w * 0.085, body_mid - h * 0.135, wx + w * 0.085, body_mid + h * 0.020],
                  start=205 if side < 0 else 245, end=335 if side < 0 else 15, fill=0, width=lw)
        for ex in (-0.40, 0.40):
            exx = hx + ex * r
            d.ellipse([exx - w * 0.040, hy - w * 0.045, exx + w * 0.040, hy + w * 0.045],
                      outline=0, width=lw)
            d.ellipse([exx - w * 0.022, hy - w * 0.024, exx + w * 0.022, hy + w * 0.024], fill=0)
        bx = hx - r * 0.96
        by = hy + h * 0.010
        d.polygon([(bx + w * 0.012, by - h * 0.040), (bx - w * 0.140, by + h * 0.008),
                   (bx + w * 0.012, by + h * 0.052)], fill=0)
        return

    if plan == "humanoid":
        eyes(cy - h * 0.20, 0.032, 0.038, 0.075)
        d.arc([cx - w * 0.055, cy - h * 0.115, cx + w * 0.055, cy - h * 0.085],
              start=20, end=160, fill=0, width=lw)          # 嘴
        d.arc([cx - w * 0.20, cy - h * 0.06, cx + w * 0.20, cy + h * 0.10],
              start=12, end=168, fill=0, width=lw)          # 胸线
        d.line([(cx - w * 0.155, cy - h * 0.145), (cx + w * 0.155, cy - h * 0.145)],
               fill=0, width=lw)                            # 肩线
        return

    if plan == "blob":
        eyes(cy - h * 0.06, 0.038, 0.045, 0.085)
        d.arc([cx - w * 0.06, cy + h * 0.02, cx + w * 0.06, cy + h * 0.08],
              start=20, end=160, fill=0, width=lw)
        return

    if plan == "serpent":
        d.ellipse([cx - w * 0.075, cy - h * 0.16, cx - w * 0.035, cy - h * 0.12], fill=0)
        for i in range(4):
            u = (i + 1) / 5.0
            d.arc([cx - w * 0.16 + u * w * 0.30, cy - h * 0.06 + u * h * 0.10,
                   cx - w * 0.02 + u * w * 0.30, cy + h * 0.06 + u * h * 0.10],
                  start=250, end=110, fill=0, width=lw)
        return

    if plan == "quadruped":
        d.ellipse([cx - w * 0.20, cy - h * 0.10, cx - w * 0.155, cy - h * 0.055], fill=0)
        d.polygon([(cx - w * 0.255, cy - h * 0.055), (cx - w * 0.315, cy - h * 0.020),
                   (cx - w * 0.250, cy + h * 0.005)], fill=0)
        d.arc([cx - w * 0.10, cy - h * 0.02, cx + w * 0.22, cy + h * 0.12],
              start=10, end=150, fill=0, width=lw)
        return

    if plan == "winged":
        eyes(cy - h * 0.22, 0.032, 0.038, 0.070)
        d.polygon([(cx - w * 0.030, cy - h * 0.155), (cx, cy - h * 0.110),
                   (cx + w * 0.030, cy - h * 0.155)], fill=0)
        for side in (-1, 1):
            wx = cx + side * w * 0.18
            d.arc([wx - w * 0.10, cy - h * 0.22, wx + w * 0.10, cy - h * 0.02],
                  start=200, end=340, fill=0, width=lw)
        return

    if plan == "plant":
        # 树/花：不画五官！画树皮的竖纹和树冠里的叶子分组弧
        d.line([(cx - w * 0.020, cy + h * 0.06), (cx - w * 0.020, h * 0.88)], fill=0, width=lw)
        d.line([(cx + w * 0.020, cy + h * 0.06), (cx + w * 0.020, h * 0.88)], fill=0, width=lw)
        for (ox, oy) in ((-0.10, -0.20), (0.10, -0.20), (0.0, -0.30)):
            px, py = cx + ox * w, cy + oy * h
            d.arc([px - w * 0.075, py - h * 0.045, px + w * 0.075, py + h * 0.045],
                  start=200, end=340, fill=0, width=lw)
        return

    if plan == "building":
        # 门 + 窗 + 屋檐线
        dw = w * 0.065
        d.rectangle([cx - dw, h * 0.68, cx + dw, h * 0.90], outline=0, width=lw)
        d.rectangle([cx - w * 0.20, h * 0.50, cx - w * 0.10, h * 0.62], outline=0, width=lw)
        d.rectangle([cx + w * 0.10, h * 0.50, cx + w * 0.20, h * 0.62], outline=0, width=lw)
        d.line([(cx - w * 0.32, h * 0.505), (cx + w * 0.32, h * 0.505)], fill=0, width=lw)
        return

    if plan == "object":
        if variant == "potion":
            # 液面 + 瓶身高光
            d.line([(cx - w * 0.150, cy + h * 0.075), (cx + w * 0.150, cy + h * 0.075)],
                   fill=0, width=lw)
            d.arc([cx - w * 0.115, cy + h * 0.02, cx + w * 0.115, cy + h * 0.20],
                  start=200, end=340, fill=0, width=lw)
            return
        if variant == "sword":
            # 血槽 + 护手上的宝石
            d.line([(cx, h * 0.20), (cx, h * 0.58)], fill=0, width=lw)
            d.ellipse([cx - w * 0.035, h * 0.615 - h * 0.020,
                       cx + w * 0.035, h * 0.615 + h * 0.020], outline=0, width=lw)
            return
        if variant == "gem":
            # 切面线
            d.line([(cx - w * 0.185, cy - h * 0.055), (cx + w * 0.185, cy - h * 0.055)],
                   fill=0, width=lw)
            d.line([(cx, cy - h * 0.215), (cx, cy + h * 0.215)], fill=0, width=lw)
            return
        # 宝箱：盖子缝 + 锁扣
        d.line([(cx - w * 0.235, cy - h * 0.030), (cx + w * 0.235, cy - h * 0.030)],
               fill=0, width=lw)
        d.rectangle([cx - w * 0.045, cy - h * 0.055, cx + w * 0.045, cy + h * 0.015],
                    outline=0, width=lw)
        return

    # 兜底：只画眼睛（仅生物才会走到这）
    eyes(cy - h * 0.08, 0.035, 0.042, 0.080)


def draw_sketch(w, h, pose=None, lw=2, inner=True, plan="humanoid", slim: float = 1.0,
                variant: str = ""):
    """白底黑线的角色线稿。plan 决定画什么体型。"""
    pose = pose or make_pose()
    mask = silhouette_mask(w, h, pose, plan, slim, variant)
    a = np.asarray(mask) > 127
    edge = contour(a)

    im = Image.new("L", (w, h), 255)
    arr = np.asarray(im).copy()
    arr[edge] = 0
    im = Image.fromarray(arr, "L")

    if lw > 1:
        # 加粗轮廓
        d = ImageDraw.Draw(im)
        ys, xs = np.where(edge)
        for _ in range(lw - 1):
            for y, x in zip(ys, xs):
                d.point([(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)], fill=0)

    d = ImageDraw.Draw(im)

    if inner:
        _inner_details(d, w, h, pose, lw, plan, variant)

    return im


def main():
    import argparse
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--poses", nargs="+", default=None)
    ap.add_argument("--cycle", default=None, help="循环: walk / idle / flap（按相位自动出 N 帧）")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--w", type=int, default=128)
    ap.add_argument("--h", type=int, default=128)
    ap.add_argument("--upscale", type=int, default=8)
    ap.add_argument("--comfy-input", default=r"D:\ai\ComfyUI\input")
    ap.add_argument("--lw", type=int, default=2)
    ap.add_argument("--tag", default="sketch")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tiles = []
    names = []
    poses = []

    if args.cycle:
        fn = CYCLES.get(args.cycle)
        if fn is None:
            raise SystemExit(f"没有这个循环：{args.cycle}（可选 {list(CYCLES)}）")
        for i in range(args.frames):
            t = i / args.frames
            poses.append(fn(t))
            names.append(f"{args.cycle}_t{t:.2f}")
    else:
        for name in (args.poses or ["stand"]):
            poses.append(POSE_PRESETS.get(name, make_pose()))
            names.append(name)

    for i, (name, pose) in enumerate(zip(names, poses)):
        sk = draw_sketch(args.w, args.h, pose, lw=args.lw)
        sk.save(os.path.join(args.out, f"{args.tag}_{i:02d}_{name}.png"))
        big = sk.resize((args.w * args.upscale, args.h * args.upscale), Image.NEAREST)
        big.save(os.path.join(args.comfy_input, f"{args.tag}_{i:02d}.png"))
        tiles.append(sk.resize((args.w * 4, args.h * 4), Image.NEAREST))
        print(f"[ok] {name} -> {args.tag}_{i:02d}.png ({big.size})", flush=True)

    sheet = Image.new("L", (args.w * 4 * len(tiles), args.h * 4), 255)
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * args.w * 4, 0))
    out = os.path.join(args.out, f"{args.tag}s_x4.png")
    sheet.save(out)
    print(f"[OK] {out}", flush=True)


if __name__ == "__main__":
    main()
