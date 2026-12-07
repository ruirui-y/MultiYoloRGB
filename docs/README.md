# MultiYoloRGB 文档索引

## 这个 docs 分两轮

```
docs/
  README.md                       本文件（索引）
  00-约定与基准线.md               第二轮：为什么重开、基准是什么、纪律是什么  ← 先看这篇
  01-数据集篇-第4通道怎么造.md      第二轮：数据集方向（方向 1）的实验记录
  02-模型缝合篇.md            第二轮：模型结构方向（方向 2）的实录，S5/S6 已跑完
  归档-第一轮/                     第一轮全部文档，只读，不再改动
    02-Multi-YOLO-RGB.md
    03-YOLO26-自生成深度对比.md
    04-腹部实验-全部实验记录.md
    05-手心实验-全部实验记录.md
    06-阶段A-深度融合.md
    07-阶段B-C-计划.md
    深度通道图册.md
    figures/                      24 张图，跟着一起搬，链接不断
```

## 先看哪篇

| 你想知道 | 看这篇 |
|---|---|
| **现在在做什么、基准是什么、纪律是什么** | `00-约定与基准线.md` |
| 第二轮：第 4 通道怎么造、七套数据集、训练怎么跑、六个候选谁赢 | `01-数据集篇-第4通道怎么造.md` |
| 第二轮：模型结构方向改了什么、结果如何 | `02-模型缝合篇.md` |
| 第一轮到底试过哪些、结论是什么 | `归档-第一轮/` 整个目录 |
| 第一轮：深度被用成了什么 | `归档-第一轮/02-Multi-YOLO-RGB.md` |
| 第一轮：生成深度能不能替代深度相机 | `归档-第一轮/03-YOLO26-自生成深度对比.md` |
| 第一轮：换部位（腹部/手心）结论还成立吗 | `归档-第一轮/04-...md`、`归档-第一轮/05-...md` |
| 第一轮：真实 + 生成怎么融合、为什么精度没涨 | `归档-第一轮/06-阶段A-深度融合.md` |
| 「第 4 通道」长什么样 | `归档-第一轮/深度通道图册.md` |

## 两轮的关系

```
第一轮（2026-09 ~ 2026-12）  已经在手背 / 腹部 / 手心三个部位、8 个数据集变体上跑了几十组
    │  结论：改深度数据这条路，到 3 seed 之后没有可测提升
    │  问题：单 seed 结论太多、口径来回变、没有统一基准
    ▼
第二轮（2026-12 起）  推倒重来
    · 一个基准钉死：hand_r2（原生 npy，洞不补）+ 8/11/26 各 3 seed 先比一次
    · 先穷举「数据集」方向（C1/C3/C4/D1 + 生成深度的 C6/C5），全部验完才允许动「模型结构」
    · 每组实验 3 seed，绝对降幅 < 10% 一律当噪声
    · 已跑 27 次训练 + 147 次交叉评测；结论：六个候选没有一个赢过「什么都不修」
```

第一轮为什么封盘、哪些结论还能引用、哪些不能，全在 `00-约定与基准线.md` 和
`H:\YJJ\Yolo_RGBD\AGENTS.md`（项目约定）里。

## 图怎么找

第一轮的图全在 `归档-第一轮/figures/`，编号与所属文档的对应关系见
`归档-第一轮/README-figures.md`。

第二轮的图分两种：

```
docs/figures-r2/                  出给 drawio 内嵌的 png（8 张，render_r2_figures.py 出）
  ch4-seven.png                   七套第 4 通道并排
  ch4-hist.png                    七套取值分布
  fuse-how.png                    融合五步示意
  split-samples.png               三个 split 叠关键点
  base-three.png                  三代各 3 seed
  candidates.png                  六个候选 vs 基准
  cross-eval.png                  147 次交叉评测

docs/drawio/01-数据集.drawio       11 页，方向一（render_drawio_round2.py 出）
docs/drawio/02-模型缝合.drawio      4 页，方向二（同一脚本）
```

第一轮的 drawio 留在 `yolov8_rgbd_detection/YJJ_DrawIo/`，只读不再改。

## 相关仓库

- 项目约定：`H:\YJJ\Yolo_RGBD\AGENTS.md`
- 数据总账：`H:\YJJ\Yolo_RGBD\Resource\README.md`（数据不进 git）
- 数据变更记录：`H:\YJJ\Yolo_RGBD\Resource\CHANGELOG.md`
- 数据快照：`H:\YJJ\Yolo_RGBD\ResourceBack\`
- 生产工具仓：`H:\YJJ\Yolo_RGBD\yolov8_rgbd_detection`（GUI 标注 / 数据准备 / 训练脚本）
