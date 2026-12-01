"""GIF 输出：每帧独立、不叠加。

之前两个地方存 GIF 的写法有问题：
  - `pipeline._make_sheet` 直接拿 RGBA 存，**没给 disposal**；
  - `export_pack` 虽然给了 disposal=2，但每帧各自量化的调色板不一样。

后果就是用户看到的"一帧一帧往上堆，旧帧透在下面"。
这里统一处理：
  1. 所有帧用**同一张调色板**（先合并量化一次）；
  2. 透明像素统一填成一个"备用透明色"（默认洋红），并在 GIF 里声明该索引为透明；
  3. 每帧都是**完整画面**，`disposal=2`（显示完就清回背景），`optimize=False`。
"""
import os

from PIL import Image

MAGENTA = (255, 0, 255)


def _composite(im, size, bg):
    canvas = Image.new("RGBA", size, bg + (255,))
    canvas.paste(im, (0, 0), im)
    return canvas


def save_gif(images, path, fps: int = 8, scale: int = 1, bg=MAGENTA) -> str:
    """把一组 RGBA 图存成不叠加的循环 GIF。返回路徑（失败返回 ""）。"""
    ims = [im.convert("RGBA") for im in images if im is not None]
    if not ims:
        return ""
    if scale > 1:
        ims = [im.resize((im.width * scale, im.height * scale), Image.NEAREST) for im in ims]
    size = ims[0].size
    # 尺寸不一致时统一（动画帧应该一致，这里只是保险）
    ims = [im if im.size == size else im.resize(size, Image.NEAREST) for im in ims]

    # 1) 用所有帧拼一张大图做统一调色板（255 色，留一色给透明）
    flat = Image.new("RGB", (size[0], size[1] * len(ims)))
    for i, im in enumerate(ims):
        flat.paste(_composite(im, size, bg).convert("RGB"), (0, i * size[1]))
    try:
        pal_img = flat.quantize(colors=255, method=Image.MEDIANCUT)
    except Exception:  # noqa: BLE001
        pal_img = flat.quantize(colors=255)

    pal = pal_img.getpalette() or []
    # 2) 找最接近洋红的索引，声明成透明色
    tidx = 0
    best = None
    for k in range(len(pal) // 3):
        r, g, b = pal[k * 3:k * 3 + 3]
        d = (r - bg[0]) ** 2 + (g - bg[1]) ** 2 + (b - bg[2]) ** 2
        if best is None or d < best:
            best, tidx = d, k

    frames = []
    for im in ims:
        p = _composite(im, size, bg).convert("RGB").quantize(palette=pal_img, dither=Image.NONE)
        frames.append(p)

    kwargs = dict(save_all=True, append_images=frames[1:],
                  duration=max(20, int(1000 / max(1, fps))), loop=0,
                  disposal=2, optimize=False)
    try:
        frames[0].save(path, transparency=tidx, **kwargs)
    except Exception:  # noqa: BLE001
        # 有些 Pillow 版本对 transparency 挑剔，退一步：不透明背景也能看
        try:
            frames[0].save(path, **kwargs)
        except Exception:  # noqa: BLE001
            return ""
    return path


def verify_gif(path: str, source_images, tol: int = 20) -> tuple[bool, str]:
    """回读 GIF，确认"每帧独立、不叠加"。

    GIF 编码器会把**完全相同的连续帧合并**（我们走路动画里 0° 和 180° 相位就是同一张），
    所以不能按序号一一对应。判据改成：对 GIF 的每一帧，在**所有源帧**里找最像的那张，
    看它有没有出现"源帧全透明、GIF 却不透明"的像素——那就是上一帧残留。
    """
    try:
        g = Image.open(path)
    except Exception as e:  # noqa: BLE001
        return False, f"打不开：{e}"

    srcs = []
    for im in source_images:
        im = im.convert("RGBA")
        srcs.append(im.resize((g.size[0], g.size[1]), Image.NEAREST))
    if not srcs:
        return False, "没有源帧"

    bad = []
    n = 0
    while True:
        try:
            g.seek(n)
        except EOFError:
            break
        fr = g.convert("RGBA")
        a_gif = list(fr.getchannel("A").getdata())
        worst = None
        for k, src in enumerate(srcs):
            a_src = list(src.getchannel("A").getdata())
            over = sum(1 for x, y in zip(a_gif, a_src) if x > 128 and y < 40)
            if worst is None or over < worst[0]:
                worst = (over, k)
        if worst and worst[0] > tol:
            bad.append(f"第{n}帧残留 {worst[0]} 像素（最接近源帧 {worst[1]}）")
        n += 1
    if n == 0:
        return False, "GIF 没有帧"
    if bad:
        return False, "；".join(bad[:3])
    return True, f"{n} 帧，逐帧独立（源 {len(srcs)} 帧，相同帧会被 GIF 合并属正常）"


