像素工坊导出包
================
动作       : walk
体型       : bird
单帧尺寸   : 96 x 96（网格单位，不是像素放大后的尺寸）
帧数       : 6
建议帧率   : 8 fps
排列方式   : 横排，从左到右 = 第 0 帧到第 5 帧

文件说明
--------
sprite.png     单帧精灵（已抠成透明底）
sheet.png      全部帧横排（引擎按 meta.json 的 frame_boxes 切）
sheet_x6.png  6 倍放大预览，只给人看
anim.gif       循环预览
palette.gpl    Aseprite / GIMP 可直接导入的调色板
meta.json      机器可读的元信息（网格、帧数、帧框、色板）

引擎里怎么用
------------
1) 把 sheet.png 导入；2) 按 meta.json 的 grid 设单帧宽高；
3) 横排从左往右切 6 帧；4) 播放速度设 8 fps。
注意：像素画**不要**开线性过滤/抗锯齿，用最近邻(Nearest)采样。
