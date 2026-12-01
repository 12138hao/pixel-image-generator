# Pixel Image Generator —— 本地像素画生成（0.1）

一句话描述 → 本地扩散模型出图 → Pixelizer 像素化 → 64×64 索引色 sprite + 色板。

## 一键启动

双击 `app\start_pixel_forge.bat`。
它会做三件事：检查 8288 端口的 ComfyUI 是否在跑（没跑就用 `--disable-cuda-malloc` 起一个）→ 起网页服务 → 打开浏览器。

也可以手动：

```bat
:: 1) 起专用 ComfyUI 实例（关键：关掉 cudaMallocAsync，否则 Flux Fill 会楔死）
cd /d D:\ai\ComfyUI
D:\ai\venv\Scripts\python.exe main.py --port 8288 --disable-cuda-malloc --disable-smart-memory

:: 2) 起网页
py -3 D:\豆包产物\12_像素画生成软件\app\server.py --port 17890
```

打开 <http://127.0.0.1:17890>。

## 预设怎么选

| 预设 | 说明 | 速度 |
|---|---|---|
| **SDXL + pixel-art-xl（推荐）** | 真·像素画底座：出图自带 8px 稳定网格，细节密度最高 | 1024px 约 110–160 秒/张 |
| **结构线 + ControlNet（新）** | 姿态/构图由线稿定，适合要指定动作或做动画 | 768px 约 8 分钟/帧 |
| 风格锚定（参考图 img2img） | 用参考 sprite 当底图，风格最贴但形体不可控 | 约 2.8 分钟/张 |
| Flux + 像素 LoRA | 没有参考图时的备选 | 约 2–3 分钟/张 |
| SD1.5 像素模型 | 只看大概 | 约 5 秒/张 |

**网格规则**：生成分辨率 : 目标网格 = 8:1。
SDXL 出 1024 → 128 网格；LoRA 画的是 8px 像素块，8 倍降采样正好 1:1 取到块（无损）。
降到 64 网格要 16 倍，会把两个块并成一个，细节糊掉。

## 网页怎么用「姿态」功能

1. 左边写描述点「生成」，拿到几张候选；
2. 在满意的那张卡片上点 **「选它为角色锚」**（卡片会高亮）；
3. 在「姿态」里勾要的动作（走A/走B/走C/走D/挥手/跳/蹲/攻击）；
4. 点 **「按姿态出图」**，约 3–4 分钟/帧，出来是一组同角色不同动作的帧 + sheet。

命令行等价：

`at
py -3 app\control_forge.py --sketches w2_00.png w2_01.png --out runs\walk \\
    --init-image anchor.png --init-denoise 0.72 --cn-strength 0.85 \\
    --size 768 --grid 96x96 --pixelize
`

## 结构线路线（ControlNet）：要指定动作时用

```
app/sketch.py         关节骨架 → 剪影 → 轮廓 + 结构线（128×128 线稿）
   → app/control_forge.py   SDXL + pixel-art-xl + ControlNet(scribble) → 768/1024 出图
   → Pixelizer               8 倍降采样 → 索引色
```

- 姿态参数在 `app/sketch.py` 的 `POSE_PRESETS`（walk_a/b/c/d、wave、jump、crouch、attack、hurt）；
- **多帧动画默认「首帧当形象锚」**：首帧 txt2img 出角色，后续帧用它 img2img(denoise 0.62) + 各自的姿态线稿，
  这样每帧是同一个角色、不同动作（不然每帧独立渲染会变成四个不同的角色）；
- 多帧还共用同一个种子 + 共用首帧色板。

> **ControlNet 会把线稿里的每个形状当真**：画空心圆圈当眼睛 → 出来是眼圈；画小椭圆当肚皮 → 出来是白斑；
> 轮廓上有个尖凸起 → 出来是第二个喙。**线稿就是设计稿**，必须按最终形态画。

两个 SDXL ControlNet 放在 `D:\ai\ComfyUI\models\controlnet\`：
`sdxl_scribble_xinsir.safetensors`、`sdxl_openpose_xinsir.safetensors`（各 2.38GB）。

## 动画（走路循环）

「做动画」按钮 / `POST /api/anim` 走的是 **代码底稿 → SDXL 精修**：

```
代码画 4 帧带明暗底稿（64×128，腿位/身体起伏参数化）
  → 放大 8 倍 → SDXL+pixel-art-xl img2img(denoise 0.62)
  → Pixelizer（共用首帧色板）
  → 统一五官（把首帧的脸贴到后面每一帧，强制一致）
  → 拼 sheet + GIF
```

4 帧约 7–8 分钟；2 帧实测 226 秒。

> 为什么"贴脸"而不是"每帧重绘脸"：模型每帧各画各的眼睛，四帧眼睛形状会不一样，
> 走路循环里最扎眼的就是这个。身体比例一致、只是上下浮动 1–2px，所以按
> 「精灵包围盒顶部对齐」把首帧的脸区贴过去，效果稳定且零成本。

**姿态参数化**在 `app/silhouette.py` 的 `make_shaded_frames()`：`bob`(上下起伏)、
`fwd_l/fwd_r`(两脚前后)、`lift_l/lift_r`(抬脚)、`sway`(左右摆)。

## 产物在哪

`runs\<任务id>\`：

```
cand_00f0_px.png     像素化成品（64×128，索引色，透明底）—— 第 1 张脸
cand_00f1_px.png     同一个身体的第 2 张脸（修脸对种子敏感，所以出两张让你挑）
cand_00f0_px_x8.png  放大 8 倍预览（棋盘底）
cand_00f0_px.gpl     GIMP 调色板
cand_00f0_px.json    索引矩阵 + 全过程日志（块探测、色板、描边色…）
raw/cand_00.png      模型出的原始图（1024×1024）
raw/cand_00f0_facefix.png  锁网格重绘过脸的图
result.json          所有候选 + 最终提示词
```

**流程**（风格锚定预设）：生成 1024 身体(≈165s) → 锁 8px 网格重绘脸 ×2(≈165s each) → 像素化(3s)。
一次约 **8.5 分钟，出 2 张可选**。脸这步对种子很敏感，务必两张都看一眼再选。

## 命令行也能用

```bat
:: 单帧（走预设：SDXL 真网格）
py -3 app\forge.py --desc "一只圆滚滚的黄色小鸟" --out runs\test --n 3 --seed 1234

:: 走路循环（代码底稿 → SDXL 精修 → 统一五官 → sheet + GIF）
py -3 app\sil_forge.py --out runs\walk1 --frames 4 --seed 4004

:: 只拼 sheet
py -3 app\sheet.py --pngs a.png b.png --out runs\sheet1 --name hero --gif --fps 8

:: 局部重绘（修脸）
py -3 -c "import sys; sys.path.insert(0,'app'); import inpaint as I; \
I.run('http://127.0.0.1:8288', {'ckpt':'flux1-fill-dev-Q4_K_S.gguf'}, r'D:\ai\ComfyUI\input', \
'某张图.png', '输出.png', region='face', seed=1, grid_lock=8)"
```

## 一次完整流程（从零到能塞进游戏）

1. 双击 `start_pixel_forge.bat`，浏览器打开 <http://127.0.0.1:17890>
2. 描述框写中文（如「一只圆滚滚的黄色小鸟，奶油色肚皮，橙色小嘴」）
3. 选 `SDXL + pixel-art-xl`，候选数量 2–4，点「生成」（每张约 2.5 分钟）
4. 看结果卡片，挑一张 64×128/128×128 的成品，点「下载 64×64」「8× 预览」「.gpl」
5. 要动画就点「做动画」（4 帧约 8 分钟），拿 `walk_sheet.png` + `walk.json` + `.gif`
6. 把 PNG 拖进 Godot / Unity，**记得关掉纹理过滤**（Filter = Nearest / Point），否则像素会糊

## 实现要点（踩过的坑）

1. **Flux Fill 的 inpaint 路径会楔死**：ComfyUI 默认用 `cudaMallocAsync`，在这张 8GB 卡上跑 Flux Fill 会
   GPU 0%、功耗 3W、显存占满、单核空转，`/interrupt` 要几分钟才生效。**必须 `--disable-cuda-malloc`**。
2. **SDXL + pixel-art-xl 才有真像素网格**：块探测返回 `block=8`，8 倍降采样 1:1 无损；
   SD1.5/Flux 的方案块大小不规则（`block=1`），降采样等于凭空合成像素。
3. **网格规则**：生成分辨率 : 目标网格 = 8:1（1024→128 / 512→64），否则细节被合并。
4. **中文提示词要翻译**：生图模型只认英文，`app/translate.py` 走 MyMemory（结果本地缓存）。
5. **描边色**：不要取色板最暗色（会把眼睛纯黑当描边），要用「主体主色压暗保色相」。
6. **模型爱画灰色底座**：`drop_grey_ground` + `clear_grey_runs` 按"低饱和 + 横向很宽"筛掉，
   紧贴脚掌的小块可能残留，prompt 里加 `no shadow, no ground` 更保险。
7. **多帧五官要"贴脸"统一**：每帧各画各的眼睛，尺寸对不齐就露馅，详见上面动画一节。

