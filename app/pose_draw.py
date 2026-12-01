#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenPose 骨架图：把我算出来的关节坐标画成 ControlNet(openpose) 认的格式。

为什么用 openpose 而不是线稿：
  线稿（scribble）是"把形状描出来"，模型只能照着填色，四肢位置被线框死；
  骨架（openpose）只给**关节点和骨骼**，模型自己去补anatomy——
  这才是"同角色、不同姿势"的标准做法（游戏/动画行业都在用）。

格式：COCO 18 关键点，黑底 + 彩色骨骼线 + 彩色点。
"""
from __future__ import annotations

import math

from PIL import Image, ImageDraw

# COCO-18 的配色（OpenPose 标准，RGB）
COLORS = [
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
    (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
    (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
    (255, 0, 255), (255, 0, 170), (255, 0, 85),
]

# COCO 骨架连线（点索引对）
LIMBS = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
]


def draw_openpose(joints: dict, w: int = 768, h: int = 768, stick: int = 8,
                  dot: int = 10, bg=0) -> Image.Image:
    """joints 需要包含（像素坐标）：nose, neck, r_sho, r_elb, r_wri,
    l_sho, l_elb, l_wri, r_hip, r_knee, r_ank, l_hip, l_knee, l_ank。
    缺的点会被跳过。
    """
    im = Image.new("RGB", (w, h), (bg, bg, bg))
    d = ImageDraw.Draw(im)
    order = ["nose", "neck", "r_sho", "r_elb", "r_wri", "l_sho", "l_elb", "l_wri",
             "r_hip", "r_knee", "r_ank", "l_hip", "l_knee", "l_ank",
             "r_eye", "l_eye", "r_ear", "l_ear"]
    pts = {}
    for i, name in enumerate(order):
        p = joints.get(name)
        if p is not None:
            pts[i] = (float(p[0]), float(p[1]))

    for a, b in LIMBS:
        if a in pts and b in pts:
            col = COLORS[a % len(COLORS)]
            d.line([pts[a], pts[b]], fill=col, width=stick)
    for i, p in pts.items():
        col = COLORS[i % len(COLORS)]
        r = dot / 2.0
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=col)
    return im


def joints_for_character(w: int, h: int, pose: dict) -> dict:
    """按一个"直立人形"的比例，把姿势参数解算成 COCO 关节点。

    坐标是画布像素（w×h）。pose 支持：
      bob / sway / lean / arm_l / arm_r / leg_l / leg_r / lift_l / lift_r
    """
    s = pose.get("scale", 1.0) or 1.0
    bob = -pose.get("bob", 0.0) * h * 0.02
    sway = pose.get("sway", 0.0) * w * 0.05
    lean = math.radians(pose.get("lean", 0.0))

    cx = w * 0.5 + sway
    # 垂直比例：头 0.16h，脖子 0.30h，胯 0.58h，脚 0.80h
    nose_y = h * 0.20 + bob
    neck_y = h * 0.30 + bob
    hip_y = h * 0.58 + bob
    foot_y = h * 0.80 + bob

    def rot(px, py):
        if not lean:
            return px, py
        ox, oy = cx, hip_y
        dx, dy = px - ox, py - oy
        return (ox + dx * math.cos(lean) - dy * math.sin(lean),
                oy + dx * math.sin(lean) + dy * math.cos(lean))

    shoulder_dx = w * 0.085 * s
    hip_dx = w * 0.060 * s
    j = {}
    j["nose"] = rot(cx, nose_y)
    j["neck"] = rot(cx, neck_y)
    j["r_sho"] = rot(cx + shoulder_dx, neck_y + h * 0.02)
    j["l_sho"] = rot(cx - shoulder_dx, neck_y + h * 0.02)
    j["r_hip"] = rot(cx + hip_dx, hip_y)
    j["l_hip"] = rot(cx - hip_dx, hip_y)

    # 手臂：外展角（度，0=垂下）
    for side, key in (("r", "arm_r"), ("l", "arm_l")):
        ang = math.radians(pose.get(key, 30.0))
        sh = j[f"{side}_sho"]
        upper = h * 0.13 * s
        fore = h * 0.12 * s
        sign = 1 if side == "r" else -1
        elb = (sh[0] + math.sin(ang) * upper * sign, sh[1] + math.cos(ang) * upper)
        wri = (elb[0] + math.sin(ang) * fore * sign, elb[1] + math.cos(ang) * fore)
        j[f"{side}_elb"] = elb
        j[f"{side}_wri"] = wri

    # 腿：前后摆（度）
    for side, key, lift_key in (("r", "leg_r", "lift_r"), ("l", "leg_l", "lift_l")):
        ang = math.radians(pose.get(key, 0.0))
        hip = j[f"{side}_hip"]
        thigh = h * 0.135 * s
        shin = h * 0.115 * s
        lift = pose.get(lift_key, 0.0) * h * 0.03
        knee = (hip[0] + math.sin(ang) * thigh, hip[1] + math.cos(ang) * thigh)
        ank = (knee[0] + math.sin(ang) * shin, knee[1] + math.cos(ang) * shin - lift)
        j[f"{side}_knee"] = knee
        j[f"{side}_ank"] = ank
    return j


CYCLE_POSES = {
    "walk": lambda t: dict(
        leg_l=26 * math.sin(2 * math.pi * t),
        leg_r=26 * math.sin(2 * math.pi * t + math.pi),
        arm_l=30 - 18 * math.sin(2 * math.pi * t),
        arm_r=30 - 18 * math.sin(2 * math.pi * t + math.pi),
        lift_l=max(0.0, math.sin(2 * math.pi * t)) * 0.55,
        lift_r=max(0.0, math.sin(2 * math.pi * t + math.pi)) * 0.55,
        bob=0.5 * (-math.cos(4 * math.pi * t)),
        sway=0.3 * math.sin(2 * math.pi * t),
    ),
    "run": lambda t: dict(
        leg_l=40 * math.sin(2 * math.pi * t),
        leg_r=40 * math.sin(2 * math.pi * t + math.pi),
        arm_l=55 - 25 * math.sin(2 * math.pi * t),
        arm_r=55 - 25 * math.sin(2 * math.pi * t + math.pi),
        lift_l=max(0.0, math.sin(2 * math.pi * t)) * 0.9,
        lift_r=max(0.0, math.sin(2 * math.pi * t + math.pi)) * 0.9,
        bob=0.9 * (-math.cos(4 * math.pi * t)),
        lean=8,
    ),
    "idle": lambda t: dict(
        arm_l=30 + 4 * math.sin(2 * math.pi * t),
        arm_r=30 + 4 * math.sin(2 * math.pi * t),
        bob=0.35 * math.sin(2 * math.pi * t),
    ),
    "wave": lambda t: dict(arm_r=120, arm_l=30, leg_l=6, leg_r=-6),
    "jump": lambda t: dict(arm_l=70, arm_r=70, leg_l=14, leg_r=14,
                           lift_l=0.6, lift_r=0.6, bob=0.8),
    "attack": lambda t: dict(arm_r=110, arm_l=10, lean=10, leg_l=16, leg_r=-12),
}


def make_pose_frames(kind: str, n: int, w: int = 768, h: int = 768) -> list:
    fn = CYCLE_POSES.get(kind) or CYCLE_POSES["walk"]
    out = []
    for i in range(n):
        t = i / n
        pose = fn(t)
        out.append(draw_openpose(joints_for_character(w, h, pose), w, h))
    return out


if __name__ == "__main__":
    import os
    import sys
    od = sys.argv[1] if len(sys.argv) > 1 else "."
    kind = sys.argv[2] if len(sys.argv) > 2 else "walk"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    os.makedirs(od, exist_ok=True)
    for i, im in enumerate(make_pose_frames(kind, n)):
        im.save(os.path.join(od, f"{kind}_{i:02d}.png"))
    print(f"OK {n} 帧 → {od}")
