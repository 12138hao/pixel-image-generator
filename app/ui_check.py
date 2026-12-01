# -*- coding: utf-8 -*-
"""界面回归检查：无头 Qt 下真的点按钮，验证整条 UI → 线程 → 结果 链路。

历史：
    第 17 轮发现「复杂动作」「生成方向视图」两个按钮的 worker 方法从没定义过，
    一点就 AttributeError —— 因为之前的验证都在 app/ 层直接调函数，从没点过界面。
    2026-12-01：这两个功能实测不可用，按用户要求整块移除。
    本文件保留了"它们确实不在了"的检查，防止有人又把入口加回来。

用法：
    python app/ui_check.py            # 全部检查
    python app/ui_check.py --quick    # 跳过耗时的真实生成
退出码 0 = 全通过。
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "desktop"), os.path.join(ROOT, "app"),
          os.path.join(ROOT, "pixelizer")):
    if p not in sys.path:
        sys.path.insert(0, p)

FAILS = []
PASSES = []

REMOVED = ("btn_complex", "btn_views", "base_action", "views_n",
           "make_complex_anim", "make_directions", "btn_wan", "make_wan_anim")


def ok(name, extra=""):
    PASSES.append(name)
    print(f"  [OK] {name}{('　' + extra) if extra else ''}")


def bad(name, why):
    FAILS.append((name, why))
    print(f"  [!!] {name}：{why}")


def find_sprite():
    for rel in (r"runs\acceptance\cand_00_px.png", r"runs\knight2\px\f00.png"):
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            return p
    return None


def wait_idle(win, timeout=90):
    t0 = time.time()
    from PySide6.QtCore import QCoreApplication
    while time.time() - t0 < timeout:
        QCoreApplication.processEvents()
        if win.thread is None:
            QCoreApplication.processEvents()
            return time.time() - t0
        time.sleep(0.03)
    return None


def main():
    quick = "--quick" in sys.argv
    from PySide6.QtWidgets import QApplication, QPushButton

    app = QApplication([])
    import app as A

    print("=" * 68)
    print("界面回归检查（无头 Qt，真的走按钮路径）")
    print("=" * 68)

    # ---------- 1) 保留的功能：槽函数必须存在 ----------
    print("\n[1] 保留功能的槽函数")
    win = A.MainWindow()
    n_btn = len(win.findChildren(QPushButton))
    for m in ("make_deform_anim", "make_anim_key", "start_forge",
              "start_forge_random", "export_pack_ui", "export_anim_pack",
              "check_anim_pack", "dup_frame", "del_frame", "undo_frame_edit"):
        if callable(getattr(win, m, None)):
            ok(f"方法 {m}")
        else:
            bad(f"方法 {m}", "不存在或不可调用")
    ok(f"按钮总数 {n_btn}")

    # ---------- 2) 已移除的功能不能再出现 ----------
    print("\n[2] 已移除功能（方向视图 / 复杂动作）")
    labels = [b.text() for b in win.findChildren(QPushButton)]
    leftovers = [t for t in labels if "方向视图" in t or "复杂动作" in t or "WAN" in t]
    if leftovers:
        bad("残留按钮", str(leftovers))
    else:
        ok("界面无方向视图 / 复杂动作 / WAN 按钮")
    for attr in REMOVED:
        if hasattr(win, attr):
            bad(f"残留属性 {attr}", "还挂在窗口上")
        else:
            ok(f"无属性 {attr}")

    # ---------- 3) Worker 的 kind 分派 ----------
    print("\n[3] Worker 分派")
    w = A.Worker("x", {})
    for meth in ("_run_sketch", "_run_walk"):
        if hasattr(w, meth):
            ok(f"{meth} 存在")
        else:
            bad(meth, "不存在")
    # 2026-12-01 起：方向视图 / 复杂动作 / WAN 全部移除，这些方法不得再存在
    for meth in ("_run_complex", "_run_views", "_run_wan"):
        if hasattr(w, meth):
            bad(meth, "应已删除")
        else:
            ok(f"{meth} 已删除")

    # ---------- 4) 真点「分件动画」 ----------
    print("\n[4] 真点「分件动画」按钮")
    sprite = find_sprite()
    if quick:
        ok("分件动画（quick 跳过）")
    elif not sprite:
        bad("分件动画", "找不到测试用 sprite")
    else:
        win.sprite_px = sprite
        win.action_desc.setText("走路")
        before_out = getattr(win, "last_out", None)
        before_n = len(getattr(win, "frames", []) or [])
        win.make_deform_anim()
        dt = wait_idle(win, timeout=60)
        frames = getattr(win, "frames", []) or []
        after_out = getattr(win, "last_out", None)
        new_batch = (after_out != before_out) or (len(frames) != before_n)
        if dt is None:
            bad("分件动画", "超时（>60s）")
        elif frames and new_batch and all(os.path.exists(f) for f in frames):
            ok("分件动画完成", f"{dt:.2f}s，{len(frames)} 帧")
        else:
            bad("分件动画", f"没出新帧（new_batch={new_batch}, frames={len(frames)}）")

    # ---------- 5) 7 个标准动作按钮点得通 ----------
    print("\n[5] 标准动作按钮（待机/行走/攻击）")
    if quick or not sprite:
        ok("标准动作（quick 跳过）")
    else:
        win.sprite_px = sprite
        for key in ("idle", "walk", "attack"):
            try:
                win.make_anim_key(key)
                wait_idle(win, timeout=30)
                n = len(getattr(win, "frames", []) or [])
                if n:
                    ok(f"动作 {key} 出帧", f"{n} 帧")
                else:
                    bad(f"动作 {key}", "没出帧")
            except Exception as e:  # noqa: BLE001
                bad(f"动作 {key}", f"异常 {type(e).__name__}: {e}")

    # ---------- 6) 端到端真点「生成」（ComfyUI 在线才跑）----------
    print("\n[6] 端到端：真点「生成」并等结果")
    if quick:
        ok("端到端（quick 跳过）")
    else:
        engine_up = False
        try:
            import comfy
            engine_up = comfy.is_up(comfy.load_settings().get("port", 8288))
        except Exception:  # noqa: BLE001
            engine_up = False
        if not engine_up:
            ok("端到端（ComfyUI 未运行，跳过）")
        else:
            win.desc.setPlainText("一只灰色的小狼，白色胸口，尖耳朵，像素风")
            before = len(getattr(win, "log", None).toPlainText() if getattr(win, "log", None) else "")
            try:
                win.start_forge()
                dt = wait_idle(win, timeout=300)
                log_text = win.log.toPlainText() if getattr(win, "log", None) else ""
                new_text = log_text[before:] if len(log_text) >= before else log_text
                out = getattr(win, "last_out", None)
                pngs = []
                if out and os.path.isdir(out):
                    pngs = [f for f in os.listdir(out) if f.endswith("_px.png")]
                if dt is None:
                    bad("端到端生成", "超时（>300s）")
                elif "完成：" not in new_text:
                    bad("端到端生成", f"没走到完成（日志尾：{log_text[-160:]}）")
                elif not pngs:
                    bad("端到端生成", f"完成但没有像素产物（{out}）")
                else:
                    ok("端到端生成", f"{dt:.1f}s，{len(pngs)} 张像素图")
            except Exception as e:  # noqa: BLE001
                bad("端到端生成", f"异常 {type(e).__name__}: {e}")

    print("\n" + "=" * 68)
    print(f"通过 {len(PASSES)} 项，失败 {len(FAILS)} 项")
    for name, why in FAILS:
        print(f"  × {name}：{why}")
    print("=" * 68)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
