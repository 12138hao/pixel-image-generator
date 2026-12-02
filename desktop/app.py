#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""像素绘画图生成器桌面版 —— PySide6 独立窗口应用。

和网页版的区别：
  * 真正的桌面窗口（不是浏览器标签页），可以独立启动、可以打包成 exe 发给别人；
  * 直接调用本地 Python 后端（forge / control_forge / sketch / pixelizer），不经过 HTTP；
  * 界面按架构设计的分区：左侧「提示词 / 风格 / 姿态」，右侧「画布预览 + 帧条」，底部「日志」。

启动：python desktop/app.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback

from PySide6.QtCore import QObject, QRect, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap, QIcon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

def _res(*parts):
    """找随包资源：打包后先在 _MEIPASS / exe 同级找，再退回源码目录。"""
    cands = []
    base = getattr(sys, "_MEIPASS", None)
    if base:
        cands.append(os.path.join(base, *parts))
    cands.append(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), *parts))
    cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), *parts))
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[-1]


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(ROOT, "app")
PIX_DIR = os.path.join(ROOT, "pixelizer")
SELF_DIR = os.path.dirname(os.path.abspath(__file__))
for p in (SELF_DIR, APP_DIR, PIX_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

# 打包后 exe 的同级目录也要能 import（comfy.py 等被打进包里，这里只是兜底）
if getattr(sys, "frozen", False):
    _exe_dir = os.path.dirname(sys.executable)
    if _exe_dir not in sys.path:
        sys.path.insert(0, _exe_dir)

def _base_log_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return ROOT


RUNS = os.path.join(ROOT, "runs")

# 每个预设都对应一套**真能用**的配置（见 start_forge 里的 PRESET_CFG）。
# 之前只有第一个分支有效、其余三个跑默认配置，等于四个选项其实一种效果。
# 只保留**实测能出单角色 sprite** 的两个预设（同种子下成对像素差 50.17）。
# 被移除的三个及原因（实测）：
#   sd15_pixel（Public-Prompts-Pixel-Model）：出的是带树和地面的**场景**，不是单角色
#   flux_fill（Flux Fill 当文生图）：输出带一圈深色边框的压扁块，不能用
#   flux_anchor（FLUX 风格锚定）：ComfyUI 被其他任务占满，900s 超时，未取得样例
# 宁可只有两个能用的，也不放看着有用实际出废图的选项。
PRESETS = [
    ("sdxl_pixel", "SDXL + pixel-art-xl（真网格，推荐）"),
    ("sdxl_hard", "SDXL + px-hard-v2（硬边、色块少）"),
]

# key 必须与 app/art_styles.py 的 STYLES 一致（none/jrpg/mascot/arcade/creature）。
# 之前这里少了 none，而且选中的值从来没传给生成流程，等于切换无效。
STYLES = [
    ("none", "原样（不加风格，最稳）"),
    ("jrpg", "厚涂 JRPG（层次最丰富）"),
    ("mascot", "圆润吉祥物"),
    ("arcade", "街机硬边"),
    ("creature", "细节怪物"),
]

POSES = [
    ("walk_cycle", "走路循环（相位 4 帧）"),
    ("run_cycle", "跑步循环（相位 6 帧）"),
    ("idle_cycle", "待机呼吸（相位 4 帧）"),
    ("sit_cycle", "坐下休息（相位 4 帧）"),
    ("flap_cycle", "扇翅（相位 4 帧）"),
    ("stand", "站立"),
    ("wave", "挥手"),
    ("jump", "跳"),
    ("crouch", "蹲"),
    ("attack", "攻击"),
    ("lunge", "扑击"),
    ("charge", "蓄力"),
    ("flap", "展翅"),
    ("hit", "受击"),
]


# ---------------------------------------------------------------- 画布

class PixelCanvas(QWidget):
    """棋盘底 + 最近邻放大的像素画布。"""

    def __init__(self):
        super().__init__()
        self._img = None          # 源图（RGBA QImage）
        self._zoom = 0            # 0/负数 = 自适应
        self._fit = True
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._drag_start = None
        self._pan_start = (0.0, 0.0)
        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_image(self, path_or_image):
        if path_or_image is None:
            self._img = None
        elif isinstance(path_or_image, QImage):
            self._img = path_or_image
        else:
            im = QImage(path_or_image)
            self._img = im if not im.isNull() else None
        self._fit = True
        self._zoom = 0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.update()

    def _checker(self, w, h, s=8):
        img = QImage(w, h, QImage.Format_RGB32)
        img.fill(QColor(250, 250, 250))
        p = QPainter(img)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(212, 212, 212))
        for y in range(0, h, s):
            for x in range(0, w, s):
                if ((x // s) + (y // s)) % 2 == 0:
                    p.drawRect(x, y, s, s)
        p.end()
        return img

    def paintEvent(self, ev):  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 22, 26))
        if self._img is None:
            p.setPen(QColor(120, 124, 132))
            p.drawText(self.rect(), Qt.AlignCenter, "还没有图。右侧写描述，点「生成」。")
            return
        w, h = self._img.width(), self._img.height()
        if self._fit or self._zoom <= 0:
            self._zoom = self._fit_factor(w, h)
            self._fit = True
        scale = self._zoom
        dw, dh = int(round(w * scale)), int(round(h * scale))
        x0 = (self.width() - dw) // 2 + int(self._pan_x)
        y0 = (self.height() - dh) // 2 + int(self._pan_y)
        rect = QRect(x0, y0, dw, dh)
        p.drawImage(rect, self._checker(max(1, dw), max(1, dh),
                                        max(6, int(scale) // 2)))
        # 放大用最近邻（像素锐利）；缩小到 100% 以下用平滑（否则会丢掉整行像素，看着脏）
        if scale >= 1:
            p.setRenderHint(QPainter.SmoothPixmapTransform, False)
            p.drawImage(rect, self._img.scaled(max(1, dw), max(1, dh),
                                               Qt.IgnoreAspectRatio, Qt.FastTransformation))
        else:
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.drawImage(rect, self._img.scaled(max(1, dw), max(1, dh),
                                               Qt.IgnoreAspectRatio, Qt.SmoothTransformation))
        p.setPen(QColor(110, 116, 126))
        if scale >= 1:
            ztxt = f"×{int(scale)}"
        else:
            ztxt = f"{int(round(scale * 100))}%"
        p.drawText(8, self.height() - 10,
                   f"{w}×{h}  {ztxt}  （滚轮缩放 / 拖动平移 / 双击复位）")

    # -- 缩放 / 平移
    ZOOM_MIN = 0.2      # 最小 20%：大图在没全屏的窗口里也能整张看全
    ZOOM_MAX = 256.0

    def _fit_factor(self, w, h):
        """自适应倍数：能整张塞进窗口就好。

        >=1 时吸附整数（像素画放大必须整数倍，否则像素会不齐）；
        <1 时允许小数（缩小只是预览，20%~99% 连续）。
        """
        avail_w, avail_h = max(1, self.width() - 24), max(1, self.height() - 24)
        f = min(avail_w / max(1, w), avail_h / max(1, h))
        if f >= 1:
            return float(max(1, int(f)))
        return max(self.ZOOM_MIN, f)

    def wheelEvent(self, ev):  # noqa: N802
        if self._img is None:
            return
        delta = ev.angleDelta().y()
        if delta == 0:
            return
        self._fit = False
        up = delta > 0
        z = float(self._zoom) if self._zoom else 1.0
        if z >= 1.0:
            if up:
                z = z + (4 if z >= 20 else 1)
            else:
                z = z - (4 if z > 20 else 1)
                if z < 1.0:
                    z = 0.8           # 从 100% 平滑过渡到小数档
        else:
            z = z * (1.25 if up else 0.8)
            if z >= 1.0:
                z = 1.0
        self._zoom = min(self.ZOOM_MAX, max(self.ZOOM_MIN, z))
        self.update()

    def mousePressEvent(self, ev):  # noqa: N802
        if ev.button() == Qt.LeftButton:
            self._drag_start = ev.position()
            self._pan_start = (self._pan_x, self._pan_y)
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, ev):  # noqa: N802
        if self._drag_start is None:
            return
        d = ev.position() - self._drag_start
        self._pan_x = self._pan_start[0] + d.x()
        self._pan_y = self._pan_start[1] + d.y()
        self.update()

    def mouseReleaseEvent(self, ev):  # noqa: N802
        self._drag_start = None
        self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, ev):  # noqa: N802
        self.reset_view()

    def reset_view(self):
        self._fit = True
        self._zoom = 0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.update()


# ---------------------------------------------------------------- 后台任务

class Worker(QObject):
    log = Signal(str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, kind, params):
        super().__init__()
        self.kind = kind
        self.params = params

    def _run(self):
        try:
            if self.kind == "forge":
                import forge as F
                cfg = dict(self.params["cfg"])
                res = F.forge(self.params["desc"], self.params["out"],
                              cfg=cfg, n=self.params["n"], seed=self.params["seed"],
                              progress=lambda m: self.log.emit(str(m)))
                self.done.emit({"kind": "forge", "result": res, "out": self.params["out"]})
            # 方向视图 / 复杂动作：实测不可用，2026-12-01 按用户要求整块移除
            elif self.kind == "sketch":
                self._run_sketch()
            elif self.kind == "walk":
                self._run_walk()
            else:
                self.failed.emit(f"未知任务 {self.kind}")
        except Exception as e:  # noqa: BLE001
            import urllib.error
            if isinstance(e, urllib.error.URLError) or "URLError" in type(e).__name__:
                self.failed.emit(
                    "连不上生图引擎（ComfyUI）。\n"
                    '窗口左侧「生图引擎」那一栏应该显示 "ComfyUI 运行中"。\n'
                    "没起来就点旁边的「启动」，等就绪再点生成。\n"
                    f"原始错误：{e}")
            else:
                self.failed.emit(traceback.format_exc(limit=6))

    def _run_sketch(self):
        import pipeline
        out = self.params["out"]
        res = pipeline.run_pose(
            out,
            poses=self.params.get("poses"),
            cycle=self.params.get("cycle"),
            frames=self.params.get("frames", 4),
            seed=self.params["seed"],
            size=self.params.get("size", 768),
            grid=(96, 96),
            steps=self.params.get("steps", 22),
            style=self.params.get("style", "creature"),
            subject=self.params.get("subject", "yellow bird creature"),
            anchor_name=self.params.get("anchor"),
            denoise=self.params.get("denoise", 0.58),
            cn=self.params.get("cn", 0.78),
            custom_pose=self.params.get("custom_pose"),
            extra_prompt=self.params.get("extra_prompt", ""),
            retries=self.params.get("retries", 2),
            slim=self.params.get("slim", 1.0),
            log=lambda s: self.log.emit(str(s)),
        )
        self.done.emit({"kind": "frames", "out": out, "tag": "f", "n": len(res["px"]),
                        "sheet": res.get("sheet")})

    def _run_walk(self):
        self._run_sketch()

    def _popen(self, cmd):
        self.log.emit("$ " + " ".join(os.path.basename(c) if i == 0 else c
                                      for i, c in enumerate(cmd[:3])) + " …")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            self.log.emit(line.rstrip())
        if proc.wait() != 0:
            raise RuntimeError("子进程退出码非 0")

    def start(self):
        self._run()


# ---------------------------------------------------------------- 主窗口

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("像素绘画图生成器")
        for _ico in (_res("icon.ico"), _res("desktop", "icon.ico"),
                     _res("icon.png"), _res("desktop", "icon.png")):
            if os.path.exists(_ico):
                try:
                    self.setWindowIcon(QIcon(_ico))
                except Exception:  # noqa: BLE001
                    pass
                break
        self.resize(1280, 820)
        self.anchor_raw = None
        self.last_out = None
        self.frames = []
        self.thread = None
        self.worker = None
        self._build_ui()

    # -- UI
    def _build_ui(self):
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)

        # 左栏 = 画布/帧条/日志；右栏 = 所有操作面板
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(10, 10, 10, 10)

        # 生图引擎状态条（跟操作面板放一起）
        engine_bar = QHBoxLayout()
        lbl_tip = QLabel("生图引擎")
        lbl_tip.setStyleSheet("color:#9fb3c8;font-weight:600;")
        engine_bar.addWidget(lbl_tip)
        self.lbl_engine = QLabel("检测中…")
        self.lbl_engine.setStyleSheet("color:#ffb454;")
        engine_bar.addWidget(self.lbl_engine, 1)
        self.btn_engine = QPushButton("启动")
        self.btn_engine.setFixedWidth(64)
        engine_bar.addWidget(self.btn_engine)
        engine_wrap = QWidget()
        engine_wrap.setLayout(engine_bar)

        # ---- 右栏：操作面板 ----
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(10, 10, 10, 10)
        rv.addWidget(engine_wrap)

        rv.addWidget(QLabel("角色描述（中文即可）"))
        self.desc = QPlainTextEdit("一只圆滚滚的黄色小鸟，奶油色肚皮，橙色小嘴和脚，大眼睛")
        self.desc.setFixedHeight(58)
        rv.addWidget(self.desc)

        g1 = QGroupBox("生成")
        g = QGridLayout(g1)
        g.addWidget(QLabel("模型预设"), 0, 0)
        self.preset = QComboBox()
        for k, v in PRESETS:
            self.preset.addItem(v, k)
        g.addWidget(self.preset, 0, 1)
        g.addWidget(QLabel("美术方向"), 1, 0)
        self.style = QComboBox()
        for k, v in STYLES:
            self.style.addItem(v, k)
        self.style.setCurrentIndex(0)
        g.addWidget(self.style, 1, 1)
        # 视角：默认"自动"不加视角词；想要侧身/背面时明确指定（2026-12-02 新增）
        g.addWidget(QLabel("视角"), 2, 0)
        self.view = QComboBox()
        for _k, _v in (("auto", "自动（按描述）"), ("front", "正面"),
                       ("three_quarter", "四分之三侧"), ("side_l", "侧面朝左"),
                       ("side_r", "侧面朝右"), ("back", "背面")):
            self.view.addItem(_v, _k)
        self.view.setToolTip("生成的朝向。自动 = 不额外指定，让模型按描述自己定；\n"
                             "想要侧身立绘就选侧面，动作帧更自然。")
        g.addWidget(self.view, 2, 1)
        # 提示词附加项：这些以前是写死在代码里的"强制词"，现在可逐项关掉
        self.switch_boxes = {}
        try:
            import subject as _SUBJ
            _sw_defs = list(_SUBJ.SWITCHES.items())
        except Exception:  # noqa: BLE001
            _sw_defs = []
        if _sw_defs:
            gb = QGroupBox("提示词附加项（勾上才加，可逐项关掉）")
            gbv = QGridLayout(gb)
            for _i, (_k, (_cn, _en)) in enumerate(_sw_defs):
                cb = QCheckBox(_cn)
                cb.setChecked(_k != "mascot")
                cb.setToolTip(_en)
                self.switch_boxes[_k] = cb
                gbv.addWidget(cb, _i // 2, _i % 2)
            g.addWidget(gb, 8, 0, 1, 2)
        g.addWidget(QLabel("候选数量"), 3, 0)
        self.n = QSpinBox()
        self.n.setRange(1, 8)
        self.n.setValue(2)
        g.addWidget(self.n, 3, 1)
        g.addWidget(QLabel("随机种子"), 4, 0)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(1234)
        g.addWidget(self.seed, 4, 1)
        rv.addWidget(g1)

        row = QHBoxLayout()
        self.btn_go = QPushButton("生成")
        self.btn_again = QPushButton("换一批")
        row.addWidget(self.btn_go)
        row.addWidget(self.btn_again)
        rv.addLayout(row)

        g2 = QGroupBox("动画（拆件骨骼 · 秒出 · 不重新生成）")
        gv = QVBoxLayout(g2)
        gv.addWidget(QLabel("先在左边点一张「设为角色锚」，然后选动作："))
        # 7 个标准动作（对齐 Rika AI 的动作集）：点一下就出，不用打字
        act7_row = QHBoxLayout()
        act7_row.setSpacing(3)
        try:
            import actions as _ACT
            _canon = _ACT.CANON7
        except Exception:  # noqa: BLE001
            _canon = [("idle", "待机"), ("walk", "行走"), ("run", "奔跑"),
                      ("attack", "攻击"), ("jump", "跳跃"), ("hit", "受击"),
                      ("defeated", "战败")]
        self.canon_buttons = []
        try:
            import actions as _ACT2
            _extras = getattr(_ACT2, "EXTRA", [])
        except Exception:  # noqa: BLE001
            _extras = []
        for _k, _label in list(_canon) + list(_extras):
            _b = QPushButton(_label)
            _b.setFixedHeight(28)
            _b.setToolTip(f"动作：{_label}（点一下直接出帧）")
            _b.clicked.connect(lambda _=False, k=_k: self.make_anim_key(k))
            act7_row.addWidget(_b)
            self.canon_buttons.append(_b)
        gv.addLayout(act7_row)

        loop_row = QHBoxLayout()
        loop_row.addWidget(QLabel("朝向"))
        self.facing_combo = QComboBox()
        self.facing_combo.addItem("自动判断", 0)
        self.facing_combo.addItem("朝右", 1)
        self.facing_combo.addItem("朝左", -1)
        self.facing_combo.setToolTip(
            "左右对称的正面角色会被自动判断误认为朝左，\n出帧动作方向反了就用这个强制指定。")
        loop_row.addWidget(self.facing_combo)
        self.chk_loop = QCheckBox("循环闭合（首尾同帧，走路/待机这类必开）")
        self.chk_loop.setChecked(True)
        self.chk_gate = QCheckBox("导出前必须通过验收")
        self.chk_gate.setChecked(True)
        self.chk_gate.setToolTip(
            "开启后：先导出到临时目录并跑 anim_check，\n"
            "全部通过才落到正式目录；不通过就保留在 _failed 里供排查。")
        loop_row.addWidget(self.chk_gate)

        self.chk_hitfx = QCheckBox("受击反色闪")
        self.chk_hitfx.setChecked(True)
        self.chk_hitfx.setToolTip(
            "受击动作的第 2~3 帧做反色闪（只用调色板已有颜色，不破坏像素纯度）")
        loop_row.addWidget(self.chk_hitfx)
        loop_row.addWidget(self.chk_loop)
        loop_row.addStretch(1)
        gv.addLayout(loop_row)

        gv.addWidget(QLabel("或者自己写一句（会按关键词识别，认不出会如实提示）："))
        act_row = QHBoxLayout()
        self.action_desc = QLineEdit()
        self.action_desc.setPlaceholderText(
            "例如：走路 / 攻击 / 挥手 / 跳跃 / 转身 / 扇翅 / 受击 / 蹲下")
        act_row.addWidget(self.action_desc, 1)
        act_row.addWidget(QLabel("帧数"))
        self.action_frames = QSpinBox()
        self.action_frames.setRange(2, 16)
        self.action_frames.setValue(8)      # Rika 的经验：8 帧起才顺
        self.action_frames.setToolTip("要出几帧（2~12）")
        act_row.addWidget(self.action_frames)
        gv.addLayout(act_row)
        tip = QLabel("① 生成 → 卡片上点「设为角色锚」　② 分件动画 → 导出整套资源")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#7fc7ff;font-size:12px;background:#16202b;"
                          "border:1px solid #24405a;border-radius:4px;padding:4px 6px;")
        gv.addWidget(tip)

        self.btn_deform = QPushButton("① 分件动画（骨骼 · 推荐 · 1~3 秒）")
        gv.addWidget(self.btn_deform)
        self.btn_proc = QPushButton("物件 / 植物专用（程序化 · 0.1 秒 · 不用模型）")
        gv.addWidget(self.btn_proc)
        self.btn_export = QPushButton("导出整套资源（sprite/sheet/gif/调色板/meta）")
        gv.addWidget(self.btn_export)

        # 体型：决定线稿长什么样、动画怎么动。自动识别，也可以手动改。
        plan_row = QHBoxLayout()
        plan_row.addWidget(QLabel("体型"))
        self.plan_combo = QComboBox()
        try:
            import bodyplan as BP
            self.plan_combo.addItem("自动识别", "auto")
            for k, pl in BP.PLANS.items():
                self.plan_combo.addItem(pl.label, k)
        except Exception:  # noqa: BLE001
            self.plan_combo.addItem("人形", "humanoid")
        self.plan_combo.setToolTip(
            "人形才有手和腿；鸟是翅膀+双脚；蛇/史莱姆不长四肢。\n"
            "实测：几何判据（腿部高度/间隙/宽度/底部柱数）没法可靠区分有无腿，\n"
            "所以默认按人形处理。水母、史莱姆、蛇这类请手动选「团状」或「蛇形」，\n"
            "否则会用「人手人腿」去驱动它们。")
        plan_row.addWidget(self.plan_combo, 1)
        gv.addLayout(plan_row)

        # 体型胖瘦：星露谷角色宽高比≈0.36（瘦高），我们的 Q 版团子≈0.7。
        slim_row = QHBoxLayout()
        slim_row.addWidget(QLabel("体型胖瘦"))
        self.slim = QSlider(Qt.Horizontal)
        self.slim.setRange(60, 120)      # 60% ~ 120%
        self.slim.setValue(100)
        self.slim.setToolTip("往左更瘦高（接近星露谷人形比例），往右更圆胖（Q 版团子）")
        self.slim.setMinimumHeight(22)
        self.slim_label = QLabel("100%")
        self.slim_label.setFixedWidth(46)
        self.slim.valueChanged.connect(lambda v: self.slim_label.setText(f"{v}%"))
        slim_row.addWidget(self.slim, 1)
        slim_row.addWidget(self.slim_label)
        gv.addLayout(slim_row)
        _anim_tip = ("「分件动画」不重新生成：按体型拆件后逐帧摆姿势——"
                     "人形拆手腿、禽鸟拆翅膀和脚、蛇走波浪、史莱姆走压扁回弹。"
                     "角色 100% 一致、秒出。")
        self.btn_deform.setToolTip(_anim_tip)
        rv.addWidget(g2)

        # 角色锚 + 透明底
        g5 = QGroupBox("角色锚")
        g5v = QVBoxLayout(g5)
        self.lbl_anchor = QLabel("未选定（在左边候选卡片上点「设为角色锚」）")
        self.lbl_anchor.setWordWrap(True)
        self.lbl_anchor.setStyleSheet("color:#8b95a3;font-size:12px;")
        g5v.addWidget(self.lbl_anchor)
        row5 = QHBoxLayout()
        self.btn_alpha = QPushButton("一键背景透明")
        self.btn_anchor_clear = QPushButton("清除锚")
        row5.addWidget(self.btn_alpha)
        row5.addWidget(self.btn_anchor_clear)
        g5v.addLayout(row5)

        rv.addWidget(g5)

        g_his = QGroupBox("画面历史（点一条就恢复到那个画面）")
        hv = QVBoxLayout(g_his)
        self.btn_back_char = QPushButton("返回角色图")
        self.btn_back_char.setMinimumHeight(30)
        self.btn_back_char.setToolTip("把画布恢复成当前角色锚（生成的动作会覆盖画面，这里是退路）")
        self.btn_back_char.clicked.connect(self.back_to_character)
        hv.addWidget(self.btn_back_char)
        self.history_list = QListWidget()
        self.history_list.setFixedHeight(132)
        self.history_list.setStyleSheet("font-size:11px;")
        self.history_list.itemClicked.connect(self._restore_history)
        hv.addWidget(self.history_list)
        row_h = QHBoxLayout()
        self.btn_his_clear = QPushButton("清空历史")
        self.btn_his_clear.setFixedHeight(24)
        self.btn_his_clear.clicked.connect(self._clear_history)
        row_h.addWidget(self.btn_his_clear)
        self.btn_his_open = QPushButton("打开该次输出")
        self.btn_his_open.setFixedHeight(24)
        self.btn_his_open.clicked.connect(self._open_history_dir)
        row_h.addWidget(self.btn_his_open)
        hv.addLayout(row_h)
        rv.addWidget(g_his)

        self.btn_anim_pack = QPushButton("导出动作包（7 状态 + manifest）")
        self.btn_anim_pack.setMinimumHeight(32)
        self.btn_anim_pack.setToolTip(
            "把这个角色生成过的标准动作打成一个包：\n"
            "每状态一套帧 + 横排 sheet + 总 atlas + manifest.json\n"
            "（游戏引擎读 manifest 就能按状态取帧）")
        self.btn_anim_pack.clicked.connect(self.export_anim_pack)
        rv.addWidget(self.btn_anim_pack)

        self.btn_anim_check = QPushButton("验收动作包（逐项检查）")
        self.btn_anim_check.setMinimumHeight(32)
        self.btn_anim_check.setToolTip(
            "对导出的动作包逐项检查：帧数/尺寸/地线/高度/重心/闭环/色数/连通\n"
            "发布前跑一遍，有问题会直接列出来")
        self.btn_anim_check.clicked.connect(self.check_anim_pack)
        rv.addWidget(self.btn_anim_check)

        self.btn_open = QPushButton("打开输出目录")
        rv.addWidget(self.btn_open)
        rv.addStretch(1)

        # 右栏内容很高，窗口一矮或一拉宽就会被压扁（按钮挤成一条线）。
        # 套进 QScrollArea：空间不够时出现竖向滚动条，控件不会再被压缩。
        right.setMinimumWidth(360)
        panel_scroll = QScrollArea()
        panel_scroll.setWidgetResizable(True)
        panel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        panel_scroll.setWidget(right)
        panel_scroll.setFrameShape(QFrame.NoFrame)
        for _b in (self.btn_go, self.btn_again, self.btn_deform,
                   self.btn_proc, self.btn_export, self.btn_open):
            _b.setMinimumHeight(34)

        # ---- 左：画布 ----
        self.canvas = PixelCanvas()
        lv.addWidget(self.canvas, 1)

        # 帧条区：左边是 GIF 循环播放器，右边是缩略图列表
        strip = QHBoxLayout()
        self.frames_bar = QHBoxLayout()
        self.frames_bar.addStretch(1)
        fw = QWidget()
        fw.setLayout(self.frames_bar)
        self.frames_scroll = QScrollArea()
        self.frames_scroll.setWidgetResizable(True)
        self.frames_scroll.setWidget(fw)
        self.frames_scroll.setFixedHeight(130)
        strip.addWidget(self.frames_scroll, 1)

        # 帧编辑器：复制 / 删除当前选中的那一帧
        # （Rika 的编辑器也有这两个功能，改完直接重出 GIF）
        self.sel_frame_idx = 0
        edit_box = QWidget()
        edit_v = QVBoxLayout(edit_box)
        edit_v.setContentsMargins(4, 0, 4, 0)
        edit_v.setSpacing(3)
        edit_v.addWidget(QLabel("选中的帧"))
        self.btn_dup_frame = QPushButton("复制")
        self.btn_dup_frame.setFixedHeight(26)
        self.btn_dup_frame.setToolTip("复制当前选中的帧（选中：点帧条上的缩略图）")
        self.btn_dup_frame.clicked.connect(self.dup_frame)
        edit_v.addWidget(self.btn_dup_frame)
        self.btn_del_frame = QPushButton("删除")
        self.btn_del_frame.setFixedHeight(26)
        self.btn_del_frame.setToolTip("删除当前选中的帧")
        self.btn_del_frame.clicked.connect(self.del_frame)
        edit_v.addWidget(self.btn_del_frame)
        self.btn_undo_frame = QPushButton("撤销")
        self.btn_undo_frame.setFixedHeight(26)
        self.btn_undo_frame.setToolTip("撤销上一次复制/删除")
        self.btn_undo_frame.clicked.connect(self.undo_frame_edit)
        edit_v.addWidget(self.btn_undo_frame)
        step_row = QHBoxLayout()
        step_row.setSpacing(2)
        self.btn_prev_frame = QPushButton("◀")
        self.btn_prev_frame.setFixedHeight(24)
        self.btn_prev_frame.clicked.connect(lambda: self.step_frame(-1))
        self.btn_next_frame = QPushButton("▶")
        self.btn_next_frame.setFixedHeight(24)
        self.btn_next_frame.clicked.connect(lambda: self.step_frame(1))
        step_row.addWidget(self.btn_prev_frame)
        step_row.addWidget(self.btn_next_frame)
        edit_v.addLayout(step_row)
        self.lbl_sel = QLabel("0 / 0")
        self.lbl_sel.setStyleSheet("font-size:11px;color:#9fb3c8;")
        edit_v.addWidget(self.lbl_sel)
        edit_v.addStretch(1)
        strip.addWidget(edit_box)

        # GIF 播放器放在帧条最右端，下面挂「打开」和「暂停/播放」
        self.gif_label = QLabel()
        self.gif_label.setFixedSize(120, 120)
        self.gif_label.setAlignment(Qt.AlignCenter)
        self.gif_label.setStyleSheet("background:#14161a;border:1px solid #2e3239;border-radius:4px;")
        self.gif_label.setToolTip("生成的动画在这里循环播放（空格键暂停/继续）")
        gif_box = QWidget()
        gif_v = QVBoxLayout(gif_box)
        gif_v.setContentsMargins(0, 0, 0, 0)
        gif_v.setSpacing(4)
        gif_v.addWidget(self.gif_label)
        gif_row = QHBoxLayout()
        gif_row.setSpacing(4)
        self.btn_gif_open = QPushButton("打开")
        self.btn_gif_open.setFixedHeight(24)
        self.btn_gif_open.setToolTip("用系统默认播放器打开这个 GIF 文件")
        self.btn_gif_open.clicked.connect(self.open_gif_file)
        self.btn_gif_play = QPushButton("暂停")
        self.btn_gif_play.setFixedHeight(24)
        self.btn_gif_play.setToolTip("暂停 / 继续播放（快捷键：空格）")
        self.btn_gif_play.clicked.connect(self.toggle_gif_pause)
        gif_row.addWidget(self.btn_gif_open)
        gif_row.addWidget(self.btn_gif_play)
        gif_v.addLayout(gif_row)
        self._gif_path = None
        strip.addWidget(gif_box)
        strip_wrap = QWidget()
        strip_wrap.setLayout(strip)
        strip_wrap.setFixedHeight(160)
        lv.addWidget(strip_wrap)

        # 空格键＝暂停/继续（按钮获得焦点时也能用）
        try:
            from PySide6.QtGui import QKeySequence, QShortcut
            self._sc_pause = QShortcut(QKeySequence("Space"), self)
            self._sc_pause.setContext(Qt.ApplicationShortcut)
            self._sc_pause.activated.connect(self.toggle_gif_pause)
        except Exception:  # noqa: BLE001
            pass

        # 历史：从磁盘恢复（上次的生成记录），并填充列表
        self.history = self._load_history()
        self._refresh_history_list()

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(112)
        lv.addWidget(self.log)

        split.addWidget(left)
        split.addWidget(panel_scroll)
        split.setSizes([900, 460])
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        split.setChildrenCollapsible(False)

        self.btn_go.clicked.connect(self.start_forge)
        self.btn_again.clicked.connect(self.start_forge_random)
        self.btn_open.clicked.connect(self.open_out)
        self.btn_engine.clicked.connect(self.start_engine)
        self.btn_alpha.clicked.connect(self.make_anchor_transparent)
        self.btn_anchor_clear.clicked.connect(self.clear_anchor)
        self.btn_deform.clicked.connect(self.make_deform_anim)
        self.btn_export.clicked.connect(self.export_pack_ui)
        self.btn_proc.clicked.connect(self.make_procedural)
        self._refresh_engine()
        self._engine_timer = QTimer(self)
        self._engine_timer.timeout.connect(self._refresh_engine)
        self._engine_timer.start(5000)

    # -- 引擎状态
    def _refresh_engine(self):
        try:
            import comfy
            port = comfy.load_settings().get("port", 8288)
            ok = comfy.is_up(port)
        except Exception:
            port, ok = 8288, False
        if ok:
            self.lbl_engine.setText(f"ComfyUI 运行中（:{port}）")
            self.lbl_engine.setStyleSheet("color:#5ddc7a;")
            self.btn_engine.setText("重启")
        else:
            self.lbl_engine.setText(f"ComfyUI 未启动（:{port}）")
            self.lbl_engine.setStyleSheet("color:#ff6b6b;")
            self.btn_engine.setText("启动")

    def start_engine(self):
        import comfy
        cfg = comfy.load_settings()
        if comfy.is_up(cfg["port"]):
            QMessageBox.information(self, "已在运行", "ComfyUI 已经在运行了。")
            return
        self.btn_engine.setEnabled(False)
        self.append_log(comfy.start(cfg))
        self.append_log("等待 ComfyUI 就绪…（首次加载模型可能要 1–2 分钟）")

        def _wait():
            ok = comfy.wait_up(cfg["port"], timeout=240,
                               on_tick=lambda s: None)
            self.append_log("ComfyUI 已就绪" if ok else "ComfyUI 启动超时，看 comfyui_launch.log")
            self.btn_engine.setEnabled(True)
            self._refresh_engine()

        QTimer.singleShot(100, lambda: None)
        import threading
        threading.Thread(target=_wait, daemon=True).start()

    def _ensure_engine(self) -> bool:
        """生成前确保引擎在跑；不在跑就自动拉起并等待。"""
        import comfy
        cfg = comfy.load_settings()
        if comfy.is_up(cfg["port"]):
            return True
        self.append_log("ComfyUI 没在运行，正在自动启动…")
        self.append_log(comfy.start(cfg))
        ok = comfy.wait_up(cfg["port"], timeout=240,
                           on_tick=lambda s: self.append_log(f"  等待引擎就绪… {s}s")
                           if s % 10 < 2 else None)
        if not ok:
            self.append_log("启动超时。请点左侧「启动」，或看 comfyui_launch.log。")
        return ok

    # -- 任务
    def _start(self, kind, params):
        if self.thread:
            QMessageBox.information(self, "忙", "上一个任务还在跑，等它完成。")
            return
        if not self._ensure_engine():
            QMessageBox.warning(self, "生图引擎没起来",
                                "ComfyUI 没有在运行，自动启动也没成功。\n"
                                "请点左侧「启动」，或手动运行：\n"
                                r"D:\ai\venv\Scripts\python.exe main.py --port 8288 --disable-cuda-malloc")
            return
        self.log.clear()
        self.thread = QThread()
        self.worker = Worker(kind, params)
        self.worker.moveToThread(self.thread)
        self.worker.log.connect(self.append_log)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_fail)
        self.thread.started.connect(self.worker.start)
        self.thread.start()
        self._set_busy(True)

    def _set_busy(self, b):
        """跑任务期间禁用会互相打架的按钮。

        2026-12-02 修复：删「复杂动作 / WAN」时把 for 循环那行一并删掉了，
        只剩 `w.setEnabled(not b)`、w 未定义 →
        出图线程照跑、文件也写了，但 on_done → _end() 抛 NameError，
        界面永远不刷新（表现为"生成不出图"）。
        """
        names = ("btn_go", "btn_again", "btn_deform", "btn_proc", "btn_export",
                 "btn_anim_pack", "btn_anim_check", "btn_dup_frame",
                 "btn_del_frame", "btn_undo_frame")
        for name in names:
            w = getattr(self, name, None)
            if w is not None:
                w.setEnabled(not b)
        for w in (getattr(self, "canon_buttons", None) or []):
            try:
                w.setEnabled(not b)
            except Exception:  # noqa: BLE001
                pass

    def _end(self):
        self._set_busy(False)
        if self.thread:
            self.thread.quit()
            self.thread.wait(3000)
            self.thread = None
            self.worker = None

    def append_log(self, s):
        self.log.appendPlainText(s)
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def start_forge(self):
        desc = self.desc.toPlainText().strip()
        if not desc:
            return
        jid = time.strftime("gui_%Y%m%d_%H%M%S")
        out = os.path.join(RUNS, jid)
        os.makedirs(out, exist_ok=True)
        self.last_out = out
        import forge as F
        cfg = dict(F.DEFAULT)
        preset = self.preset.currentData()
        view_key = self.view.currentData() if getattr(self, "view", None) else "auto"
        PRESET_CFG = {
            # SDXL 底模 + 像素 LoRA（主力，1024 出图再降到 128 网格）
            "sdxl_pixel": {"route": "checkpoint", "ckpt": "sd_xl_base_1.0.safetensors",
                           "lora": "pixel-art-xl.safetensors", "lora_weight": 0.9,
                           "size": 1024, "steps": 28, "cfg": 7.0,
                           "sampler": "dpmpp_2m", "scheduler": "karras",
                           "colors": 16, "grid": (128, 128), "factor": 8, "face_fix": False},
            # 另一个像素 LoRA：硬边、色块少，适合街机风
            "sdxl_hard": {"route": "checkpoint", "ckpt": "sd_xl_base_1.0.safetensors",
                          "lora": "px-hard-v2.safetensors", "lora_weight": 0.85,
                          "size": 1024, "steps": 26, "cfg": 7.0,
                          "sampler": "dpmpp_2m", "scheduler": "karras",
                          "colors": 12, "grid": (96, 96), "factor": 8, "face_fix": False},
        }
        base = {"server": "http://127.0.0.1:8288"}
        cfg.update(base)
        cfg.update(PRESET_CFG.get(preset, PRESET_CFG["sdxl_pixel"]))
        # 美术方向：真正传进 cfg，forge.build_prompt / style_negative 都会读它
        cfg["art_style"] = self.style.currentData() or "none"
        cfg["view"] = view_key
        cfg["switches"] = {k: cb.isChecked()
                           for k, cb in (getattr(self, "switch_boxes", None) or {}).items()}
        pname = dict(PRESETS).get(preset, preset)
        sname = dict(STYLES).get(cfg["art_style"], cfg["art_style"])
        self.append_log(f"预设：{pname}　美术方向：{sname}　种子：{self.seed.value()}")
        self._start("forge", {"desc": desc, "out": out, "cfg": cfg,
                              "n": self.n.value(), "seed": self.seed.value()})

    def start_forge_random(self):
        import random
        self.seed.setValue(random.randint(0, 999999))
        self.start_forge()

    # -- 回调
    def on_done(self, info):
        self._end()
        if info["kind"] == "forge":
            res = info["result"]
            cands = res.get("candidates") or []
            self.append_log(f"完成：{len(cands)} 张")
            self._show_candidates(cands)
            self._push_history(
                "出图", self.desc.toPlainText().strip(),
                [(c.get("raw") or c.get("png")) for c in cands
                 if (c.get("raw") or c.get("png"))],
                out=info.get("out"),
                thumbs=[c.get("png") for c in cands if c.get("png")])
        else:
            n = info.get("n", 4)
            tag = info.get("tag", "f")
            px = os.path.join(info["out"], "px")
            paths = [os.path.join(px, f"{tag}_{i:02d}.png") for i in range(n)]
            paths = [p for p in paths if os.path.exists(p)]
            self.frames = paths
            if paths:
                self.canvas.set_image(paths[0])
                self._show_frames(paths)
            # GIF 循环播放
            gif = os.path.join(info["out"], "pose.gif")
            gif_ok = gif if os.path.exists(gif) else None
            self._play_gif(gif_ok)
            self._push_history("分件动画", self.action_desc.text().strip(),
                               paths, gif=gif_ok, out=info.get("out"))
            sheet = os.path.join(info["out"], "pose_sheet.png")
            if os.path.exists(sheet):
                self.append_log(f"sheet: {sheet}")

    def _play_gif(self, path):
        """在帧条右侧循环播放生成的 GIF。"""
        from PySide6.QtGui import QMovie
        if getattr(self, "_movie", None) is not None:
            self._movie.stop()
            self._movie = None
        if not path:
            self._gif_path = None
            self.gif_label.setText("无动画")
            if hasattr(self, "btn_gif_play"):
                self.btn_gif_play.setText("暂停")
            return
        self._gif_path = path
        mv = QMovie(path)
        mv.setScaledSize(self.gif_label.size())
        mv.start()
        self.gif_label.setMovie(mv)
        self._movie = mv
        if hasattr(self, "btn_gif_play"):
            self.btn_gif_play.setText("暂停")

    def open_gif_file(self):
        """用系统默认程序打开当前 GIF。"""
        p = getattr(self, "_gif_path", None)
        if not p or not os.path.exists(p):
            QMessageBox.information(self, "还没有动画",
                                    "先点「复杂动作」或「分件动画」生成一段动画。")
            return
        try:
            os.startfile(p)  # noqa: S606
            self.append_log(f"已打开动画：{p}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "打不开", str(e)[:200])

    def toggle_gif_pause(self):
        """暂停 / 继续播放（空格键也绑了这个）。"""
        from PySide6.QtGui import QMovie
        mv = getattr(self, "_movie", None)
        if mv is None:
            return
        if mv.state() == QMovie.Paused:
            mv.setPaused(False)
            self.btn_gif_play.setText("暂停")
        else:
            mv.setPaused(True)
            self.btn_gif_play.setText("播放")

    # ---- 画面历史 ----
    def _history_file(self):
        return os.path.join(RUNS, "_history.json")

    def _load_history(self):
        try:
            import json
            with open(self._history_file(), encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:  # noqa: BLE001
            return []

    def _save_history(self):
        try:
            import json
            os.makedirs(RUNS, exist_ok=True)
            with open(self._history_file(), "w", encoding="utf-8") as f:
                json.dump(self.history[:60], f, ensure_ascii=False, indent=1)
        except Exception as e:  # noqa: BLE001
            self.append_log(f"历史保存失败：{e}")

    def _push_history(self, kind, prompt, paths, gif=None, out=None, thumbs=None):
        """记一条历史：谁、什么时候、什么提示词、产出在哪。

        paths  = **显示用**的图（出图时存 1024 原图，不是 128 像素成品）
        thumbs = 缩略图条用的图（像素成品）
        2026-12-02 修复：以前只存像素成品，点历史时把 128px 放大 6 倍，看着像花了。
        """
        import datetime
        paths = [p for p in (paths or []) if p]
        if not paths and not gif:
            return
        item = {"time": datetime.datetime.now().strftime("%m-%d %H:%M"),
                "kind": kind, "prompt": (prompt or "").strip()[:80],
                "paths": paths, "thumbs": [t for t in (thumbs or []) if t],
                "gif": gif if gif and os.path.exists(gif) else None,
                "out": out}
        self.history.insert(0, item)
        self.history = self.history[:60]
        self._save_history()
        self._refresh_history_list()

    def _refresh_history_list(self):
        if not hasattr(self, "history_list"):
            return
        self.history_list.clear()
        for it in self.history:
            n = len(it.get("paths") or [])
            gif = " GIF" if it.get("gif") else ""
            text = f"[{it.get('time','')}] {it.get('kind','')} · {n}图{gif}\n    {it.get('prompt','')[:28]}"
            QListWidgetItem(text, self.history_list)

    def _restore_history(self, item):
        row = self.history_list.currentRow()
        if row < 0 or row >= len(self.history):
            return
        it = self.history[row]
        paths = [p for p in (it.get("paths") or []) if os.path.exists(p)]
        thumbs = [p for p in (it.get("thumbs") or []) if os.path.exists(p)]
        if paths:
            self.frames = paths
            self.canvas.set_image(paths[0])          # 画布：原图
            self._show_frames(thumbs or paths, set_canvas=False)
        gif = it.get("gif")
        if gif and os.path.exists(gif):
            self._play_gif(gif)
        self.append_log(f"恢复画面：[{it.get('time')}] {it.get('prompt','')}")

    def _clear_history(self):
        if not self.history:
            return
        if QMessageBox.question(self, "清空历史", "只清列表，**不删文件**。确定吗？") \
                != QMessageBox.Yes:
            return
        self.history = []
        self._save_history()
        self._refresh_history_list()

    def _open_history_dir(self):
        row = self.history_list.currentRow()
        if row < 0 or row >= len(self.history):
            QMessageBox.information(self, "先选一条", "在历史列表里点一条，再点这个。")
            return
        out = self.history[row].get("out")
        if out and os.path.isdir(out):
            os.startfile(out)  # noqa: S606
        else:
            QMessageBox.information(self, "没有目录", "这条历史没有记录输出目录。")

    def back_to_character(self):
        """把画面恢复成角色图：画布回到角色锚，缩略图条回到那批候选。"""
        cands = getattr(self, "_last_cands", None)
        if cands:
            self._show_candidates(cands)
        for p in (getattr(self, "sprite_px", None), getattr(self, "anchor_raw", None)):
            if p and os.path.exists(p):
                self.canvas.set_image(p)
                self.frames = []
                self.append_log(f"已返回角色图：{os.path.basename(p)}"
                                + ("（缩略图也回到那批候选）" if cands else ""))
                return
        QMessageBox.information(self, "还没有角色图",
                                "先在候选卡片上点「设为角色锚」，那之后这里就能退回来。")

    def make_anchor_transparent(self):
        if not self.anchor_raw:
            QMessageBox.information(self, "没选角色锚", "先在左边候选卡片上点「设为角色锚」。")
            return
        try:
            import pipeline
            out = pipeline.make_transparent(self.anchor_raw, log=lambda s: self.append_log(str(s)))
            self.anchor_raw = out
            self.append_log(f"已把透明版设为角色锚：{os.path.basename(out)}")
            self._refresh_anchor_label()
            self.canvas.set_image(out)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "抠底失败", str(e)[:300])

    def make_procedural(self):
        """按描述程序化生成物件/植物（不调用扩散模型）。"""
        desc = self.desc.toPlainText().strip()
        try:
            import bodyplan as BP
            import export_pack as EXP
            import procgfx as PG
            import rig
            import sketch as SK
            plan, conf, why = BP.classify(desc)
            variant = SK.pick_variant(plan.key, desc)
            if variant not in PG.KINDS:
                QMessageBox.information(
                    self, "没有这个物件",
                    f"描述被判为「{plan.label}」，但没有对应的程序化画法。\n"
                    f"可用的：{'、'.join(PG.KINDS)}")
                return
            idx, pal = PG.make(variant, 64)
            frames = rig.make_frames(idx, "walk", n=4,
                                     plan="plant" if plan.key == "plant" else "object")
            base = os.path.join(RUNS, time.strftime("proc_%Y%m%d_%H%M%S"))
            all_outs = []
            for i, f in enumerate(frames):
                p = os.path.join(base, f"f{i:02d}.png")
                os.makedirs(base, exist_ok=True)
                from pixelizer import idx_to_rgba
                idx_to_rgba(f, pal).save(p)
                all_outs.append(p)
            EXP.export_pack(os.path.join(base, "pack"),
                            [(f"f{i}", f) for i, f in enumerate(frames)],
                            pal, plan=plan.key, action=variant)
            self.last_out = base
            self._show_frames(all_outs)
            import pipeline as PL
            PL._make_sheet(all_outs, base, "proc", scale=6, fps=8)
            gif = os.path.join(base, "proc.gif")
            self._play_gif(gif if os.path.exists(gif) else None)
            self.append_log(f"程序化生成 {variant}（{plan.label}）→ {base}")
        except Exception as e:  # noqa: BLE001
            self.append_log(traceback.format_exc(limit=4))
            QMessageBox.warning(self, "程序化生成失败", str(e)[:300])

    def export_pack_ui(self):
        """按当前动作描述 + 帧数，导出游戏能直接用的整套资源。"""
        src = getattr(self, "sprite_px", None)
        if not src or not os.path.exists(src):
            QMessageBox.information(self, "没选 sprite", "先在候选卡片上点「设为角色锚」。")
            return
        text = self.action_desc.text().strip()
        n = int(self.action_frames.value())
        try:
            import export_pack as EXP
            import rig
            from PIL import Image as _Img

            from pixelizer import rgba_to_index
            idx, pal = rgba_to_index(_Img.open(src))
            plan_key = None
            try:
                plan_key = self.plan_combo.currentData()
            except Exception:  # noqa: BLE001
                plan_key = None
            if not plan_key or plan_key == "auto":
                import bodyplan as BP
                plan_key = BP.classify(self.desc.toPlainText())[0].key

            frames, spec = rig.make_action_frames(idx, text, n, plan=plan_key)
            self.append_log(spec["note"])
            action = spec["name"] or "anim"
            base = os.path.join(RUNS, time.strftime("pack_%Y%m%d_%H%M%S"))
            d = EXP.export_pack(os.path.join(base, action),
                                [(f"f{i}", f) for i, f in enumerate(frames)],
                                pal, plan=plan_key, action=action)
            self.last_out = base
            self.append_log(f"导出完成：{d['dir']}")
            QMessageBox.information(
                self, "导出完成",
                f"动作：{spec['name'] or '未识别（按轻摆出帧）'}　帧数：{len(frames)}\n"
                f"已导出到：\n{d['dir']}")
        except Exception as e:  # noqa: BLE001
            self.append_log(traceback.format_exc(limit=4))
            QMessageBox.warning(self, "导出失败", str(e)[:300])


    def make_anim_key(self, key):
        """7 个标准动作按钮：直接按动作 key 出帧（不用打字）。"""
        self.action_desc.setText(key)
        self.make_deform_anim()
        # 出完帧顺手记成状态（导出动作包时用）
        try:
            import actions as _A
            self._remember_state(key, key in _A.LOOPABLE)
        except Exception:  # noqa: BLE001
            pass

    # ---- 帧编辑（复制/删除单帧，改完重出 GIF）----
    def _frames_dir(self):
        """当前帧所在目录（复制/删除时把新帧写到同一个 px 目录）。"""
        if not self.frames:
            return None
        return os.path.dirname(self.frames[0])

    def _rebuild_gif(self, fps=10):
        """按当前 self.frames 重新生成 GIF 并刷新预览。"""
        import gifout
        from PIL import Image as _Im
        paths = [p for p in (self.frames or []) if os.path.exists(p)]
        if len(paths) < 2:
            return
        d = os.path.dirname(paths[0])
        if os.path.basename(d) == "px":          # 复杂动作：px/ 下面，GIF 在上一级
            gif = os.path.join(os.path.dirname(d), "anim.gif")
        else:                                      # 分件动画：帧和 GIF 同目录
            cand = [f for f in os.listdir(d) if f.lower().endswith(".gif")]
            gif = os.path.join(d, cand[0] if cand else "anim.gif")
        try:
            imgs = [_Im.open(p).convert("RGBA") for p in paths]
            gifout.save_gif(imgs, gif, fps=fps, scale=4)
            _keep = self.sel_frame_idx
            self._show_frames(paths)
            self._select_frame(_keep)     # 重出 GIF 后别把选中位置重置掉
            self._play_gif(gif)
            self.append_log(f"帧已更新：{len(paths)} 帧 → {os.path.basename(gif)}")
        except Exception as e:  # noqa: BLE001
            self.append_log(f"重出 GIF 失败：{e}")

    def _select_frame(self, i):
        self.sel_frame_idx = max(0, min(i, len(self.frames or []) - 1))
        if hasattr(self, "lbl_sel"):
            self.lbl_sel.setText(f"{self.sel_frame_idx + 1} / {len(self.frames or [])}")

    def _push_undo(self):
        """把当前帧列表拍个快照，供撤销用（最多 20 步）。"""
        if not hasattr(self, "_undo_stack"):
            self._undo_stack = []
        self._undo_stack.append(list(self.frames or []))
        self._undo_stack = self._undo_stack[-20:]

    def undo_frame_edit(self):
        st = getattr(self, "_undo_stack", None)
        if not st:
            self.append_log("没有可撤销的操作")
            return
        self.frames = st.pop()
        self._select_frame(min(self.sel_frame_idx, max(0, len(self.frames) - 1)))
        self._rebuild_gif()
        self.append_log(f"已撤销，回到 {len(self.frames)} 帧")

    def step_frame(self, delta):
        if not self.frames:
            return
        i = max(0, min(self.sel_frame_idx + delta, len(self.frames) - 1))
        self._select_frame(i)
        p = self.frames[i]
        if os.path.exists(p):
            self.canvas.set_image(p)

    def _remember_state(self, key, loop):
        """记住这个状态（导出动作包时用）。"""
        if not hasattr(self, "anim_states"):
            self.anim_states = {}
        if key and self.frames:
            self.anim_states[key] = {"frames": list(self.frames), "fps": 10, "loop": bool(loop)}
            self.append_log(f"已记录状态「{key}」（当前共 {len(self.anim_states)} 个状态）")

    def check_anim_pack(self):
        """对最近导出的动作包跑一遍验收。"""
        pack = getattr(self, "last_pack", None)
        if not pack or not os.path.exists(os.path.join(pack, "manifest.json")):
            QMessageBox.information(self, "还没有动作包",
                                    "先点「导出动作包」，再来验收。")
            return
        try:
            import anim_check
            rep = anim_check.check_pack(pack)
            probs = rep["checks"]["problems"]
            self.append_log(f"验收 {os.path.basename(pack)}：{len(rep['states'])} 状态，"
                            f"{len(probs)} 个问题")
            for p in probs:
                self.append_log("   ✗ " + p)
            if probs:
                QMessageBox.warning(self, "验收未通过",
                                    "\n".join(probs[:8]))
            else:
                QMessageBox.information(self, "验收通过",
                                        f"{len(rep['states'])} 个状态全部通过：\n"
                                        "帧数 / 尺寸 / 地线 / 高度 / 重心 / 闭环 / 色数")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "验收失败", str(e)[:400])

    def export_anim_pack(self):
        states = getattr(self, "anim_states", None)
        if not states:
            QMessageBox.information(
                self, "还没有动作",
                "先用上面的 7 个标准动作按钮各出一个动作（每个会自动记成一个状态），"
                "再来导出动作包。")
            return
        try:
            stamp = time.strftime("pack_%Y%m%d_%H%M%S")
            final_out = os.path.join(RUNS, stamp)
            tmp_out = os.path.join(RUNS, "_" + stamp)
            self._save_states_snapshot()
            import animpack
            name = (self.desc.toPlainText().strip()[:12] or "character")
            res = animpack.export_states(states, tmp_out, character=name, scale=4)

            gate = bool(getattr(self, "chk_gate", None) and self.chk_gate.isChecked())
            if gate:
                import anim_check
                rep = anim_check.check_pack(tmp_out)
                probs = rep["checks"]["problems"]
                if probs:
                    failed = os.path.join(RUNS, "_failed_" + stamp)
                    try:
                        os.replace(tmp_out, failed)
                    except Exception:  # noqa: BLE001
                        failed = tmp_out
                    self.append_log(f"验收未通过（{len(probs)} 项），未生成正式包：{failed}")
                    for p in probs:
                        self.append_log("   ✗ " + p)
                    QMessageBox.warning(
                        self, "验收未通过，已拦下",
                        "\n".join(probs[:8]) + f"\n\n产物保留在：\n{failed}")
                    return
                self.append_log(f"验收通过（{len(rep['states'])} 状态），生成正式包")

            try:
                os.replace(tmp_out, final_out)
            except Exception:  # noqa: BLE001
                final_out = tmp_out
            out = final_out
            self.last_out = out
            self.last_pack = out
            self.append_log(f"动作包已导出：{out}（状态 {len(res['states'])} 个）")
            QMessageBox.information(self, "导出完成",
                                    f"状态 {len(res['states'])} 个：{'、'.join(res['states'])}\n\n"
                                    f"目录：{out}\n"
                                    "引擎读 manifest.json，按 states[名] 取帧。")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "导出失败", str(e)[:400])

    def _save_states_snapshot(self):
        pass

    def dup_frame(self):
        if not self.frames:
            QMessageBox.information(self, "还没有帧", "先出一个动作。")
            return
        i = max(0, min(self.sel_frame_idx, len(self.frames) - 1))
        src = self.frames[i]
        d = self._frames_dir()
        if not d:
            return
        self._push_undo()
        import shutil as _sh
        newp = os.path.join(d, f"f{len(self.frames):02d}_dup.png")
        _sh.copy(src, newp)
        self.frames.insert(i + 1, newp)
        self._select_frame(i + 1)
        self._rebuild_gif()

    def del_frame(self):
        if not self.frames:
            return
        if len(self.frames) <= 2:
            QMessageBox.information(self, "太少了", "至少保留 2 帧。")
            return
        self._push_undo()
        i = max(0, min(self.sel_frame_idx, len(self.frames) - 1))
        p = self.frames.pop(i)
        self._select_frame(min(i, len(self.frames) - 1))
        self.append_log(f"已移除一帧（文件没删）：{os.path.basename(p)}")
        self._rebuild_gif()

    def make_deform_anim(self):
        """按用户写的动作文字出帧（不重新生成，秒出）。"""
        src = getattr(self, "sprite_px", None)
        if not src or not os.path.exists(src):
            QMessageBox.information(self, "没选 sprite",
                                    "先在左边候选卡片上点「设为角色锚」（要点在像素成品那张上）。")
            return
        text = self.action_desc.text().strip()
        n = int(self.action_frames.value())
        try:
            import rig
            from PIL import Image as _Img

            from pixelizer import idx_to_rgba, rgba_to_index
            idx, pal = rgba_to_index(_Img.open(src))

            plan_key = None
            try:
                plan_key = self.plan_combo.currentData()
            except Exception:  # noqa: BLE001
                plan_key = None
            if not plan_key or plan_key == "auto":
                # 按**图**推断体型：实测 7 个不同尺寸素材全都能拆出四肢，
                # 而按文字推断会把没写描述的角色判成 blob（只有挤压弹跳）
                try:
                    plan_key = rig.infer_plan(idx)
                    self.append_log(f"体型按图推断为：{plan_key}")
                except Exception:  # noqa: BLE001
                    plan_key = "humanoid"

            # 循环闭合只对 idle/walk/run 有意义（攻击/受击/战败闭合反而怪）
            _loop = bool(getattr(self, "chk_loop", None) and self.chk_loop.isChecked())
            try:
                import actions as _ACT2
                _name = _ACT2.parse(text, n, plan_key).get("name")
                _loop = _loop and (_name in _ACT2.LOOPABLE)
            except Exception:  # noqa: BLE001
                pass
            _facing = 0
            try:
                _facing = int(self.facing_combo.currentData() or 0)
            except Exception:  # noqa: BLE001
                _facing = 0
            _fx = bool(getattr(self, "chk_hitfx", None) and self.chk_hitfx.isChecked())
            frames, spec = rig.make_action_frames(idx, text, n, plan=plan_key,
                                                  loop=_loop, padding=True,
                                                  facing=_facing or None,
                                                  pal=pal, hit_fx=_fx)
            # 动作没认出来时如实说明，不假装成功
            self.append_log(spec["note"])
            if spec["name"] is None:
                QMessageBox.information(
                    self, "没认出这个动作",
                    "没认出「%s」，先按轻微摆动出了 %d 帧。\n\n可以写："
                    "走路 / 跑步 / 跳跃 / 蹲下 / 攻击 / 挥手 / 点头 / 摇头 / "
                    "扇翅 / 转身 / 受击 / 发光 / 呼吸"
                    % (text or "（空）", spec["n"]))
            jid = time.strftime("anim_%Y%m%d_%H%M%S")
            out = os.path.join(RUNS, jid)
            os.makedirs(out, exist_ok=True)
            self.last_out = out
            all_outs = []
            for i, f in enumerate(frames):
                pth = os.path.join(out, f"{spec['name'] or 'anim'}_{i:02d}.png")
                idx_to_rgba(f, pal).save(pth)
                all_outs.append(pth)
            import pipeline as PL
            PL._make_sheet(all_outs, out, "anim", scale=6, fps=8)
            self.frames = all_outs
            self._show_frames(all_outs[:12])
            self.canvas.set_image(all_outs[0])
            gif = os.path.join(out, "anim.gif")
            self._play_gif(gif if os.path.exists(gif) else None)
            self.append_log(f"{len(all_outs)} 帧 → {out}")
        except Exception as e:  # noqa: BLE001
            self.append_log(traceback.format_exc(limit=4))

        self.anchor_raw = None
        self._refresh_anchor_label()

    def clear_anchor(self):
        self.anchor_raw = None
        self.sprite_px = None
        self._refresh_anchor_label()
        self.append_log("已清除角色锚")

    def _refresh_anchor_label(self):
        if self.anchor_raw and os.path.exists(self.anchor_raw):
            self.lbl_anchor.setText("当前锚：" + os.path.basename(self.anchor_raw))
            self.lbl_anchor.setStyleSheet("color:#5ddc7a;font-size:12px;")
        else:
            self.lbl_anchor.setText("未选定（在左边候选卡片上点「设为角色锚」）")
            self.lbl_anchor.setStyleSheet("color:#8b95a3;font-size:12px;")

    def _log_error(self, text: str, kind: str = "error") -> str:
        """把报错写到 exe 旁边的 logs/ 里，方便事后排查（界面日志关了窗口就没了）。"""
        try:
            d = os.path.join(_base_log_dir(), "logs")
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}.log")
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            return p
        except Exception:  # noqa: BLE001
            return ""

    def on_fail(self, msg):
        self._end()
        path = self._log_error(str(msg), "fail")
        if path:
            self.append_log(f"错误详情已写入：{path}")
        self.append_log(msg)
        QMessageBox.warning(self, "出错了", msg.splitlines()[-1][:300])

    def _show_candidates(self, cands):
        while self.frames_bar.count() > 1:
            it = self.frames_bar.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        if not cands:
            return
        self._last_cands = cands          # 返回角色图时用它恢复缩略图条
        self.canvas.set_image(cands[0].get("raw") or cands[0].get("png"))
        for c in cands:
            self._add_thumb(c.get("png"), c.get("raw"), c.get("tag", ""))

    def _show_frames(self, paths, set_canvas=True):
        if paths and set_canvas:
            self.canvas.set_image(paths[0])
        if hasattr(self, "lbl_sel"):
            self._select_frame(0)
        while self.frames_bar.count() > 1:
            it = self.frames_bar.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        for p in paths:
            self._add_thumb(p, None, os.path.splitext(os.path.basename(p))[0], frames=True)

    def _add_thumb(self, png, raw, tag, frames=False):
        box = QFrame()
        box.setFrameShape(QFrame.StyledPanel)
        v = QVBoxLayout(box)
        v.setContentsMargins(4, 4, 4, 4)
        lab = QLabel()
        lab.setFixedSize(96, 96)
        lab.setAlignment(Qt.AlignCenter)
        lab.setStyleSheet("background:#24262b;")
        if png and os.path.exists(png):
            pix = QPixmap(png)
            if not pix.isNull():
                lab.setPixmap(pix.scaled(96, 96, Qt.KeepAspectRatio, Qt.FastTransformation))
        else:
            free = png
            if free and os.path.exists(free):
                lab.setPixmap(QPixmap(free).scaled(96, 96, Qt.KeepAspectRatio, Qt.FastTransformation))
        v.addWidget(lab)
        name = QLabel(tag)
        name.setAlignment(Qt.AlignCenter)
        name.setStyleSheet("font-size:11px;color:#aaa;")
        v.addWidget(name)
        btn = QPushButton("设为角色锚" if not frames else "选中")
        btn.setFixedHeight(24)
        if frames:
            def _pick_frame(_=False, p=png):
                self.canvas.set_image(p)
                if p in (self.frames or []):
                    self._select_frame(self.frames.index(p))
            btn.clicked.connect(_pick_frame)
        else:
            def _pick():
                self.anchor_raw = raw
                self.sprite_px = png
                self.canvas.set_image(raw or png)
                self._refresh_anchor_label()
                self.append_log(f"角色锚 = {os.path.basename(str(raw))}")
            btn.clicked.connect(_pick)
        v.addWidget(btn)
        self.frames_bar.insertWidget(self.frames_bar.count() - 1, box)

    def open_out(self):
        if self.last_out and os.path.isdir(self.last_out):
            os.startfile(self.last_out)  # noqa: S606
        else:
            os.startfile(RUNS)  # noqa: S606


DARK_QSS = """
QWidget { background: #1b1d22; color: #e6e8ec; }
QGroupBox { border: 1px solid #2e3239; border-radius: 6px; margin-top: 12px;
            padding: 8px 6px 6px 6px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #9fb3c8; }
QPlainTextEdit, QListWidget, QComboBox, QSpinBox {
    background: #14161a; border: 1px solid #2e3239; border-radius: 4px; padding: 4px;
}
QPushButton { background: #2a2f38; border: 1px solid #3a4150; border-radius: 4px;
              padding: 6px 10px; }
QPushButton:hover { background: #343b47; }
QPushButton:disabled { color: #666; background: #22252b; }
QListWidget::item:selected { background: #2f6f9f; }
QLabel { color: #cfd6df; }
"""


def _selftest(log_path: str) -> int:
    """打包环境自检：跑一次完整生成，把每步结果写进文件。

    用法：像素绘画图生成器.exe --selftest
    为什么要有：界面里报错只弹窗，打包后拿不到 traceback；
    这个模式能把"哪一步坏了"写进文件，远程也能排查。
    """
    lines = []

    def say(msg):
        lines.append(str(msg))
        print(msg, flush=True)

    say(f"frozen={getattr(sys, 'frozen', False)}")
    say(f"executable={sys.executable}")
    say(f"_MEIPASS={getattr(sys, '_MEIPASS', None)}")
    say(f"__file__={__file__}")
    say(f"ROOT={ROOT}")
    say(f"APP_DIR 存在={os.path.isdir(APP_DIR)}  PIX_DIR 存在={os.path.isdir(PIX_DIR)}")
    say(f"sys.path[:4]={sys.path[:4]}")
    ok = False
    try:
        import comfy
        cfg = comfy.load_settings()
        say(f"comfy 设置: port={cfg.get('port')} dir={cfg.get('comfy_dir')}")
        say(f"comfy.is_up={comfy.is_up(cfg.get('port', 8288))}")
        import forge
        say(f"forge.SERVER={forge.SERVER}")
        say(f"forge.DEFAULT.route={forge.DEFAULT.get('route')}")
        import pixelizer
        say(f"pixelizer={pixelizer.__file__}")
        import subject, translate, actions, rig  # noqa: F401
        say("依赖模块全部导入成功")
        out = os.path.join(ROOT, "runs", "_selftest")
        os.makedirs(out, exist_ok=True)
        res = forge.forge("一只灰色的小狼，白色胸口，尖耳朵，像素风", out,
                          n=1, seed=1234, progress=lambda m: say("  " + str(m)))
        cands = res.get("candidates") or []
        say(f"候选数={len(cands)} best={res.get('best')}")
        ok = bool(res.get("best"))
        # 界面层自检：_set_busy 这类"生成完但界面不刷新"的 bug，
        # 只有真的建一次窗口才能抓到
        try:
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PySide6.QtWidgets import QApplication
            _app = QApplication.instance() or QApplication([])
            win = MainWindow()
            win._set_busy(True)
            win._set_busy(False)
            say("界面自检：_set_busy 正常")
        except Exception:  # noqa: BLE001
            say("!! 界面自检失败：")
            say(traceback.format_exc())
    except Exception:  # noqa: BLE001
        say("!! 异常：")
        say(traceback.format_exc())
    try:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print("日志已写入", log_path)
    except Exception:  # noqa: BLE001
        print("写日志失败", log_path)
    return 0 if ok else 1


def main():
    if "--selftest" in sys.argv:
        log_path = os.path.join(_base_log_dir(), "selftest.log")
        return _selftest(log_path)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    # 中文字体：Windows 上优先雅黑，避免方块
    from PySide6.QtGui import QFont, QFontDatabase
    fams = set(QFontDatabase.families())
    for cand in ("Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if cand in fams:
            app.setFont(QFont(cand, 9))
            break
    app.setStyleSheet(DARK_QSS)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
