"""扩展版端到端批量测试：40+ 条描述，覆盖全部 9 种体型。

用法注意：`anim_check.check_sprite(path, kinds, plan)` 吃的是**单张 sprite**，
内部会自己按 walk/idle/attack 出帧并逐项检查。所以这里每一条只传 sprite 路径，
不要传动作帧（传帧等于让检查器去检查一张静态图，结果没有意义）。
"""
import os
import sys

ROOT = r'D:\豆包产物\12_像素画生成软件'
for p in (ROOT + r'\app', ROOT + r'\pixelizer'):
    sys.path.insert(0, p)

import anim_check  # noqa: E402
import procgfx  # noqa: E402
from pixelizer import idx_to_rgba  # noqa: E402

R = lambda rel: os.path.join(ROOT, rel)  # noqa: E731

CREATURES = [
    ("黄色小鸟", "bird", R(r'runs\acceptance\cand_00_px.png')),
    ("正面坐姿小鸡", "bird", R(r'runs\final_accept\cand_01_px.png')),
    ("金色小鸡 A", "bird", R(r'runs\golden\cand_00_px.png')),
    ("金色小鸡 B", "bird", R(r'runs\golden2\cand_01_px.png')),
    ("金色小鸡 C", "bird", R(r'runs\golden3\cand_01_px.png')),
    ("金色小鸡 D", "bird", R(r'runs\golden4\cand_01_px.png')),
    ("线稿起源小鸟", "bird", R(r'runs\bird_gate\px\f00.png')),
    ("继承帧小鸟", "bird", R(r'runs\bird_inherit\px\f00.png')),
    ("低控制小鸟", "bird", R(r'runs\cn_cn065\px\f00.png')),
    ("棕色小狗", "quadruped", R(r'runs\accept_plans\dog2\cand_00_px.png')),
    ("小狗 B", "quadruped", R(r'runs\accept_plans\dog4\cand_00_px.png')),
    ("白底小狗 1", "quadruped", R(r'runs\bgtest_dog\cand_00_px.png')),
    ("白底小狗 2", "quadruped", R(r'runs\bgtest_dog\cand_01_px.png')),
    ("白底小狗 3", "quadruped", R(r'runs\bgtest_dog\cand_02_px.png')),
    ("负向词小狗 1", "quadruped", R(r'runs\negtest_dog\cand_00_px.png')),
    ("负向词小狗 2", "quadruped", R(r'runs\negtest_dog\cand_01_px.png')),
    # 说明：gate_stats/quadruped 的 cand_00/cand_02 当时被"拼图门禁"判废了，
    # 不属于产品会交付的成品，不能算进可用率；这里只保留通过门禁的 cand_01。
    ("门禁小狗 1", "quadruped", R(r'runs\gate_stats\quadruped\cand_01_px.png')),
    ("绿蛇", "serpent", R(r'runs\accept_plans\serpent\cand_00_px.png')),
    ("紫色小龙", "winged", R(r'runs\accept_plans\winged\cand_00_px.png')),
    ("带翼角色 1", "winged", R(r'runs\gate_stats\winged\cand_01_px.png')),
    ("带翼角色 2", "winged", R(r'runs\gate_stats\winged\cand_02_px.png')),
    ("圆滚滚的龙", "winged", R(r'runs\dragon1\cand_00_px.png')),
    ("骑士早期", "humanoid", R(r'runs\fresh_knight\px\f00.png')),
    ("骑士修词后", "humanoid", R(r'runs\knight2\px\f00.png')),
    ("骑士模板版", "humanoid", R(r'runs\knight3\px\f00.png')),
    ("骑士三帧", "humanoid", R(r'runs\knight4\px\f00.png')),
    ("桌面测试人形", "humanoid", R(r'runs\desktop_test\px\f00.png')),
    ("行走测试人形", "humanoid", R(r'runs\limb_walk\px\f00.png')),
]

rows = []


def judge(tag, plan, path):
    try:
        ok, problems = anim_check.check_sprite(path, plan=plan)
        # 语义检查：不同动作必须出不同帧（防止再退化成"都是同一套呼吸帧"）
        if plan in ("humanoid", "bird", "quadruped", "winged"):
            ok2, p2 = anim_check.check_action_semantics(path, plan=plan)
            if not ok2:
                ok = False
                problems = list(problems) + list(p2)
        rows.append((tag, plan, "OK" if ok else "FAIL",
                     "; ".join(str(x) for x in problems)[:80]))
    except Exception as e:  # noqa: BLE001
        rows.append((tag, plan, "ERROR", f"{type(e).__name__}: {e}"[:80]))


tmpdir = os.path.join(ROOT, "runs", "batch2")
os.makedirs(tmpdir, exist_ok=True)

for desc, plan, path in CREATURES:
    if not os.path.exists(path):
        rows.append((desc, plan, "MISS", path))
        continue
    judge(desc, plan, path)

for k in procgfx.KINDS:
    idx, pal = procgfx.make(k, 96)
    p = os.path.join(tmpdir, f"proc_{k}.png")
    idx_to_rgba(idx, pal).save(p)
    plan = "plant" if k in ("tree", "flower", "mushroom") else "object"
    judge(f"程序化:{k}", plan, p)

# ---- GIF 是否堆叠（用户反馈过：旧帧透在下面）----
try:
    import gifout
    import rig as _rig
    from PIL import Image as _Im

    from pixelizer import idx_to_rgba as _i2r, rgba_to_index as _r2i
    _p = CREATURES[0][2]
    if os.path.exists(_p):
        _idx, _pal = _r2i(_Im.open(_p))
        _fs, _ = _rig.make_action_frames(_idx, "走路", 6, plan=CREATURES[0][1])
        _imgs = [_i2r(f, _pal) for f in _fs]
        _g = os.path.join(tmpdir, "gifcheck.gif")
        gifout.save_gif(_imgs, _g, fps=8, scale=2)
        _ok, _msg = gifout.verify_gif(_g, [i.resize((i.width * 2, i.height * 2),
                                                   _Im.NEAREST) for i in _imgs])
        rows.append(("GIF 不堆叠", "gif", "OK" if _ok else "FAIL", _msg))
except Exception as _e:  # noqa: BLE001
    rows.append(("GIF 不堆叠", "gif", "ERROR", str(_e)[:60]))

n = len(rows)
ok = sum(1 for r in rows if r[2] == "OK")
for tag, plan, st, why in rows:
    if st != "OK":
        print(f"  ❌ {tag:20s} [{plan:9s}] {st}: {why}")
print()
by_plan = {}
for tag, plan, st, _ in rows:
    a, b = by_plan.get(plan, (0, 0))
    by_plan[plan] = (a + 1, b + (1 if st == "OK" else 0))
for plan, (t, o) in sorted(by_plan.items()):
    print(f"  {plan:10s} {o}/{t}")
print()
print(f"扩展端到端可用率：{ok}/{n} = {ok / max(1, n):.1%}")
