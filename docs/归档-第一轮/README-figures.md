# 第一轮图片索引

本目录下 `figures/` 共 24 个文件（22 张 png + 1 组 csv/png 剂量曲线原始数据）。
下面按「属于哪篇文档」分组。所有 md 里的 `figures/xxx.png` 都是相对本目录的相对路径。

## 按文档分组

| 编号 | 属于 |
|---|---|
| fig-01 ~ fig-12 | `02-Multi-YOLO-RGB.md` |
| fig-13 | `03-YOLO26-自生成深度对比.md` |
| fig-14 ~ fig-17 | `04-腹部实验-全部实验记录.md` |
| fig-18 ~ fig-19 | `05-手心实验-全部实验记录.md` |
| fig-20 ~ fig-22 | `06-阶段A-深度融合.md` |
| fig-01 ~ fig-03（被图册复用） | `深度通道图册.md` |

`02-fig-L1-dose-response.png` / `.csv` 是第 1 层剂量曲线的原始数据，被 `02` 引用。

## 逐张说明

| 文件 | 内容 |
|---|---|
| `fig-01-depth-channel.png` | 第 4 通道长什么样 |
| `fig-02-depth-weights.png` | 各权重在深度上的反应 |
| `fig-03-depth-variants.png` | 四种深度变体对照 |
| `fig-04-centering.png` | 中心化编码 |
| `fig-05-network-map.png` | 23 层结构，标出我们动过的位置 |
| `fig-06-fold.png` | 「第 1 层输出 ×0.5」与「第 2 层输入权重 ×0.5」为什么等价 |
| `fig-07-channels.png` | 32 个输出通道，标出 ch09 / ch13 / ch15 |
| `fig-08-weight-ranking.png` | 各权重定位误差排序 |
| `fig-09-inv-cases.png` | 反转模型改善最多 / 变差最多的案例 |
| `fig-10-channel-overlay.png` | 通道叠加 |
| `fig-11-l1-dose.png` | 第 1 层剂量响应曲线 |
| `fig-12-generation-compare.png` | 三代生成深度热力图 |
| `fig-13-gen-vs-real.png` | 真实 vs 生成 |
| `fig-14-abdomen-depth.png` | 腹部三种输入对照 |
| `fig-15-abdomen-scores.png` | 腹部九组成绩 |
| `fig-16-abdomen-real-heat.png` | 腹部真实深度热力图 |
| `fig-17-abdomen-gen-heat.png` | 腹部生成深度热力图 |
| `fig-18-palm-scores.png` | 手心十三组模型成绩 |
| `fig-19-palm-vs-others.png` | 三部位深度敏感度对照 |
| `fig-20-depth-variants.png` | 五种第 4 通道并排（turbo 配色，洋红=无效像素） |
| `fig-21-depth-variants-zoom.png` | 上图的 140×140 放大 |
| `fig-22-depth-variants-scores.png` | 五种第 4 通道的成绩柱状图 |

## 重新生成

这些图由根目录下的 6 个脚本生成，输出路径已指向本目录：

```
.venv\Scripts\python.exe render_model_diagrams.py
.venv\Scripts\python.exe render_result_charts.py --out-dir docs/归档-第一轮/figures
.venv\Scripts\python.exe render_generation_compare.py
.venv\Scripts\python.exe render_abdomen_figures.py
.venv\Scripts\python.exe render_palm_figures.py
.venv\Scripts\python.exe render_depth_variants.py
```
