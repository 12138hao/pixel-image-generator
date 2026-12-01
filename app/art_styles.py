"""美术方向预设：同一套管线，换 prompt 片段得到不同的"设计感"。

这些片段是针对 SDXL + pixel-art-xl 实测调过的措辞。
`sketch` 片段会拼在 ControlNet 路线后面，`free` 片段拼在纯文生图路线后面。
"""

STYLES = {
    "none": {
        "name": "原样（不加风格，最稳）",
        "free": ("pixel art sprite of {subject}, bright saturated colors, cream belly, "
                 "big dark eyes with white highlights, clean 1px dark outline, cel shading, "
                 "limited palette, full body, single character, 16-bit game sprite"),
        "sketch": ("pixel art sprite of {subject}, bright saturated colors, cream belly, "
                   "big dark eyes with white highlights, clean 1px dark outline, cel shading, "
                   "limited palette, full body, single character, 16-bit game sprite"),
        "neg": "blurry, photo, 3d render, text, watermark, clothing, realistic bird",
    },
    "jrpg": {
        "name": "厚涂 JRPG（结构线多、明暗层次强）",
        "free": ("pixel art sprite of {subject}, chibi proportions, big round head, "
                 "short stubby wings, soft feather shading with warm rim light, "
                 "bold dark outline, 3 tone cel shading, no clothing, "
                 "16-bit JRPG enemy sprite"),
        "sketch": ("pixel art sprite of {subject}, chibi proportions, big round head, "
                   "short stubby wings, soft feather shading with warm rim light, "
                   "bold dark outline, 3 tone cel shading, no clothing, "
                   "16-bit JRPG enemy sprite"),
        "neg": "blurry, photo, realistic bird, sparrow, 3d render, text, watermark, "
               "clothing, cape, armor, thin lines, sketch",
    },
    "mascot": {
        "name": "圆润吉祥物（对比柔、层次少）",
        "free": ("pixel art sprite of {subject}, cute round chibi body, soft cel shading, "
                 "big glossy eyes, cream belly, clean 1px outline, pastel palette, "
                 "16-bit game mascot"),
        "sketch": ("pixel art sprite of {subject}, cute round chibi body, soft cel shading, "
                   "big glossy eyes, cream belly, clean 1px outline, pastel palette, "
                   "16-bit game mascot"),
        "neg": "realistic bird, harsh shadow, blurry, photo, 3d render, text, watermark",
    },
    "arcade": {
        "name": "街机硬边（色块硬、对比强）",
        "free": ("pixel art sprite of {subject}, hard-edged 4 color palette, "
                 "high contrast, bold 2px outline, flat shading with dithered transitions, "
                 "8-bit arcade sprite"),
        "sketch": ("pixel art sprite of {subject}, hard-edged palette, high contrast, "
                   "bold dark outline, flat shading, 8-bit arcade sprite"),
        "neg": "realistic bird, gradient, soft shading, blurry, photo, 3d render, text, watermark",
    },
    "creature": {
        "name": "细节怪物（羽毛/鳞片质感）",
        "free": ("pixel art sprite of {subject}, chibi proportions, detailed feather texture, "
                 "layered wing feathers, chest fluff, glossy beak and eyes, "
                 "multi-tone shading, clean dark outline, 16-bit monster sprite"),
        "sketch": ("pixel art sprite of {subject}, chibi proportions, detailed feather texture, "
                   "layered wing feathers, chest fluff, glossy beak and eyes, "
                   "multi-tone shading, clean dark outline, 16-bit monster sprite"),
        "neg": "realistic bird, flat, plain, blurry, photo, 3d render, text, watermark",
    },
}

DEFAULT_STYLE = "none"


def build_prompt(style: str, subject: str, route: str = "sketch") -> str:
    st = STYLES.get(style) or STYLES[DEFAULT_STYLE]
    tpl = st.get(route) or st["sketch"]
    return tpl.format(subject=subject)


def style_negative(style: str) -> str:
    st = STYLES.get(style) or STYLES[DEFAULT_STYLE]
    return st["neg"]


if __name__ == "__main__":
    for k, v in STYLES.items():
        print(f"{k:10s} {v['name']}")
        print("   ", build_prompt(k, "yellow bird"))
