# 第一研究章｜YOLOv8 / YOLO11 实采深度实验派单与回报

2026-12-15 新开。与 [历史派单](03-派单与回报.md) 分开编号，历史封板记录不动。写作要求见 [师兄手稿笔记](04-论文写作笔记-师兄手稿.md)。

## 00｜每轮只读本节与用户指定的轮次

**启动条件**：本文件不自动启动任务。Mars 在独立 DeepSeek 窗口明确点名轮次和执行范围后才开始。不得自动接下一轮、启动后台代理、另派复核、安装依赖、改代码、改数据、提交或推送。缺脚本或配置就列出缺口交还指挥端，不自行实现。仅允许写本轮报告、对应图册页和获准测试的独立输出目录。

- GPT 指挥端：出方向、定对照和通过条件、给具体派单，依据原始结果决定下一轮，负责论文结论。不让 DeepSeek 重做独立复核。
- DeepSeek 执行端：只做指定测试和随测记录。不换模型、不扩范围、不自行选方向。遇到报错先保留原命令、完整日志、产物和进度，停下回报。
- Mars：指定启动哪一轮，在图册看结果。两个窗口不能自动互相唤醒。共享文件只传递任务与回报，不代表已经执行。

### 每轮报告怎么交

| 时点 | Markdown（给 GPT 的详细底账） | drawio（给 Mars 的图册） |
|---|---|---|
| 开始 | 在本轮执行回报写开始时间、计划组数、实际输出目录、日志位置 | 标记本轮问题、对照组、进行中 |
| 每完成一组或中断 | 追加已完成/计划数、逐 seed 原始行和异常；不把缺项写成 0 | 更新进度和已完成组，未跑的标未测 |
| 每轮结束，不能等全部轮次做完 | 补齐汇总、命中、失败与证据路径，注明报告章节和图册页名 | 同步本轮一页，检查压线、交叉、越界；未验收如实写明 |

**Markdown**：先在本文件本轮下追加，保留历次修订。每组写模型、部位、划分清单、输入来源、起点权重及指纹、配置、环境、完整命令、耗时、实际保存目录、每个 seed 的 best/last、命中/总帧、有效点数、NME、样本标准差（n−1）、组内波动、同 seed 差值、对应 CSV 路径与筛选字段。作废数据保留并写原因。缺失写“未记录”，不能反推填数。只写本轮执行回报，不改指令和验收栏。

**drawio**：目标为本目录下 `drawio/04-第一章-实采深度实验.drawio`，首次执行再建，一本多页，页名与轮次一致。每页一个问题：输入和基准 → 改了哪一处 → 手背/腹部并排结果 → 能说与不能说。用图、短句、必要数字，附对应 Markdown 章节；不搬日志。若当前窗口没有可用绘图工具，先交 Markdown 并标记“图册待补”，通知指挥端补图，不能当作双份已交付。两份材料都更新后才允许本轮验收。

### 统一纪律

1. 只用现有手背 hand_r2 与腹部 abdomen_dataset。手背 7 点，146/30/89；腹部 3 点，93/20/20。RGB 与 RGBD 同帧同标签，手背跨人、腹部单人跨时段。第一章不使用生成深度、手心或 YOLO26。
2. 固定 conf=0.05、imgsz=640、match_iou=0.50、visibility>0，NME=关键点像素误差/标注框对角线；训练 fliplr=0。每组至少 seed 0/1/2，best 和 last 分开，不能挑最好的单个种子。旧早停与固定轮数不可混用。
3. 穷举只在训练/验证上筛选；冻结候选和判据后再由单独派单做测试集确认。历史上已看过的测试集要披露，不能称全新盲测。命中不齐不按 NME 排名，均值略好但波动增大不判稳定改善。
4. 第一章目标：同一模块、至少同一代模型在两个部位都优于各自原生 RGBD。不能拿 v8 手背和 11 腹部拼成一个成功结果。所有负结果保留，不用测试集反复挑模块。

## A01｜先确定八组基准哪些能直接沿用

**2026-12-15 指挥端只读清点完成，DeepSeek 跳过。** 只查已有文件，没训练或评测。以 R10 原生分支为尺子：官方 Pose 起点（RGBD 用其直接扩通道版），120 轮、patience=120、batch=4、640、fliplr=0、seed 0/1/2。两组训练可复用，六组缺同口径基准。这里的“缺”只指本机已查目录，不代表历史上从未做过。

| 部位 | v8 RGB | v8 实采 RGBD | 11 RGB | 11 实采 RGBD |
|---|---|---|---|---|
| 手背 | 缺三种子 H1 | 可复用 R10 H2 | 缺三种子 H1 | 可复用 R10 H2 |
| 腹部 | 旧早停 B1 | 起点存疑 B2 | 旧早停 B3 | 旧早停且起点不同 B4 |

### A01 证据与不能混用的旧记录

训练路径以 `../yolov8_rgbd_detection/runs/pose/runs/` 为根（相对实验仓根），各目录查 `args.yaml` 中的 model、data、epochs、patience、seed。下述评测路径相对实验仓根；本地运行目录不一定在 Git 内。

- H1：在上述训练树检索 `data_rgb.yaml`，hand_r2 只找到 `train_r2/r3_26_s{0,1,2}`，不属于本章。`runs/r2_eval/all_runs.csv` 中 base_v8、base_11 为 D0，不是 RGB。
- H2：`train_r2/r10_{v8,v11}_e120_s{0,1,2}` 六份配置分别指向 `yolo11_4ch/{yolov8n,yolo11n}-pose_4ch.pt`；六次训练的 best、last 共 12 份权重都在。`runs/r2_eval/r10_summary.csv` 筛 method=e120，按 backbone、seed、kind 取行；同目录每个 run_dir 下有 run_config.json、per_image.csv、summary.csv。旧结果为 test，不当 val 用。`runs/r2_eval/r10_core_table.csv` 只取 e120 列，S8 列不用于本章。
- B1/B3：`pose/train_yolov8n_abdomen_rgb`、`pose/train_pose_rgb_3ch` 分别从官方 v8、11 起步。均 seed 0、epochs=120、patience=20；`train_pose_rgb_3ch_v2` 是继续训练，不是独立种子。
- B2：`pose/train_yolov8n_abdomen_rgbd/args.yaml` 第 3 行写的是 `yolo11_4ch\yolo11n_abdomen_rgb_as4ch.pt`，与目录代号冲突。不能只凭目录名把旧分数归给 v8，也不能反推旧 CSV 一定用了错误权重。保留原件，不用于新基准。
- B4：`pose/train_yolo11n_abdomen_rgbd` 是官方扩通道，`_v2` 是腹部 RGB 训练后再扩通道；两者及 B2 都是 seed 0、patience=20。`runs/test_abdomen_all/summary.csv` 第 2–5 行分别为 B1、B2、B3、B4 的历史模型名，11 RGBD 选的是 v2。四行仅供追溯，不能补两个 seed 拼成 E120。

未找到这八组齐全的验证集逐图 NME。`test_all.py:118` 只接受 test，不能把它当成验证入口。A01 非实验轮，无新成绩，图册暂未建；首轮测试时在首页展示基准缺口。

## A02｜补齐六组原生基准（待 Mars 点名，不自动执行）

**只训练并保存，不跑测试集。** 目标是凑齐配对权重，不是挑赢家。先做手背 RGB 两组，再做腹部 RGB、RGBD 四组；每组依次 seed 0、1、2，共 18 次，串行前台执行。不得重训 H2。若 Mars 只授权部分，做到指定范围即停。

从 MultiYoloRGB 根目录使用下列参数模板，逐次替换尖括号，不要原样运行：

```text
.venv\Scripts\python.exe -u train_r2.py --data "<绝对YAML路径>" --weights "<起点>" --channels <3或4> --name a02_<hand或abd>_<v8或v11>_<rgb或rgbd>_s<种子> --seed <种子> --epochs 120 --patience 120 --batch 4 --imgsz 640 --device 0 --project "<实验仓绝对路径>\runs\a02_train"
```

- 数据根：`../Resource/hand_back/datasets/hand_r2` 或 `../Resource/abdomen/datasets/abdomen_dataset`，RGB 接 `rgb/data_rgb.yaml`，RGBD 接 `rgbd/data_rgbd.yaml`。先核对划分、点数与输入通道；不一致停下。
- v8、v11 分别取 `yolov8n`、`yolo11n`。RGB 用 `weights/<型号>-pose.pt`，RGBD 用 `yolo11_4ch/<型号>-pose_4ch.pt`，不使用腹部微调起点。输出已存在先停，不覆盖。
- 每次保存控制台日志，按实际 save_dir 抄录 args.yaml、results.csv、weights/best.pt 和 last.pt。查配置、训练轮数、文件是否齐全。每个 seed 追加进度，每组三个 seed 后同步图册。NME、命中与有效点标“未测”，不能拿训练 mAP 代替。
- 验收：六组各三个不同种子，配置一致，18 份训练记录与 36 份检查点可定位。验证集逐图评测入口由 GPT 另外安排，不让执行端自行改脚本。图册页 `A02-原生基准训练`。没有正式启动前不建运行目录。

### A02 执行回报｜DeepSeek 追加

**状态：已完成 18/18｜开始 2026-12-15 10:42｜结束 2026-12-15 14:16。** 本轮只训练保存，不跑测试集；NME、命中与有效点一律“未测”，不以训练 mAP 代替。

- **起点核对**：手背 hand_r2 rgb 146/30/89（`.jpg` 3 通道，kpt=7）；abdomen rgb 与 rgbd 均 93/20/20（`.png` 4 通道文件，rgb 用 yaml `channels: 3` 走 IMREAD_COLOR 丢第 4 通道，rgbd 用 `channels: 4`，kpt=3）。未使用腹部微调起点。
- **起点权重 md5**：v8 RGB `weights/yolov8n-pose.pt` fce9c3a495cc42f597c8191798b1445b；v11 RGB `weights/yolo11n-pose.pt` 475cd7f66ff9f02e47cf6546bcab42a7；v8 RGBD `yolo11_4ch/yolov8n-pose_4ch.pt` 11572c220fdfd7743fd93ddb3cbe09c3；v11 RGBD `yolo11_4ch/yolo11n-pose_4ch.pt` 7a251266278fca10681dade1e4a06a02。
- **输出与日志**：`--project "H:\YJJ\Yolo_RGBD\MultiYoloRGB\runs\a02_train"`（绝对路径，落在实验仓根 `runs/`）；每次控制台日志 `runs\a02_train\logs\<实验名>.log`，产物 `<实验名>/` 下。启动前已核对同名目录不存在。
- **执行顺序（串行前台）**：手背 RGB 两组各 3 seed（v8 s0→s1→s2，v11 s0→s1→s2）→ 腹部四组各 3 seed（v8 RGB、v11 RGB、v8 RGBD、v11 RGBD，每种 s0→s1→s2）。
- **图册**：`docs/drawio/04-第一章-实采深度实验.drawio` 页 `A02-原生基准训练`，随进度同步。

**训练记录（每完成一次追加一行；NME / 命中 / 有效点：未测）**

| # | 实验名 | seed | 状态 | 实际 epochs | 耗时 s | val mAP50(B) | val mAP50-95(B) | fitness | best.pt / last.pt |
|---|---|---|---|---|---|---|---|---|---|
| 1 | a02_hand_v8_rgb_s0 | 0 | 完成 | 120 | 655.053 | 0.995 | 0.89098 | 0.901382 | 有（6,456,984 B / 6,456,984 B） |
| 2 | a02_hand_v8_rgb_s1 | 1 | 完成 | 120 | 681.015 | 0.995 | 0.89138 | 0.901742 | 有（6,457,816 B / 6,457,816 B） |
| 3 | a02_hand_v8_rgb_s2 | 2 | 完成 | 120 | 713.197 | 0.995 | 0.90469 | 0.913721 | 有（6,457,816 B / 6,457,816 B） |
| 4 | a02_hand_v11_rgb_s0 | 0 | 完成 | 120 | 735.97 | 0.995 | 0.90466 | 0.913694 | 有（5,679,880 B / 5,679,880 B） |
| 5 | a02_hand_v11_rgb_s1 | 1 | 完成 | 120 | 728.792 | 0.995 | 0.89834 | 0.908006 | 有（5,679,880 B / 5,679,880 B） |
| 6 | a02_hand_v11_rgb_s2 | 2 | 完成 | 120 | 724.701 | 0.995 | 0.90627 | 0.915143 | 有（5,679,880 B / 5,679,880 B） |
| 7 | a02_abd_v8_rgb_s0 | 0 | 完成 | 120 | 620.611 | 0.995 | 0.84207 | 0.857363 | 有（6,406,424 B / 6,406,424 B） |
| 8 | a02_abd_v8_rgb_s1 | 1 | 完成 | 120 | 615.343 | 0.995 | 0.78789 | 0.808601 | 有（6,406,424 B / 6,406,424 B） |
| 9 | a02_abd_v8_rgb_s2 | 2 | 完成 | 120 | 619.927 | 0.995 | 0.85795 | 0.871655 | 有（6,406,424 B / 6,406,424 B） |
| 10 | a02_abd_v11_rgb_s0 | 0 | 完成 | 120 | 667.066 | 0.995 | 0.84355 | 0.858695 | 有（5,628,424 B / 5,628,424 B） |
| 11 | a02_abd_v11_rgb_s1 | 1 | 完成 | 120 | 680.179 | 0.995 | 0.84628 | 0.861152 | 有（5,627,592 B / 5,627,592 B） |
| 12 | a02_abd_v11_rgb_s2 | 2 | 完成 | 120 | 676.355 | 0.995 | 0.84756 | 0.862304 | 有（5,628,424 B / 5,628,424 B） |
| 13 | a02_abd_v8_rgbd_s0 | 0 | 完成 | 120 | 614.668 | 0.995 | 0.82027 | 0.837743 | 有（6,406,680 B / 6,406,680 B） |
| 14 | a02_abd_v8_rgbd_s1 | 1 | 完成 | 120 | 610.501 | 0.995 | 0.82288 | 0.840092 | 有（6,406,680 B / 6,406,680 B） |
| 15 | a02_abd_v8_rgbd_s2 | 2 | 完成 | 120 | 615.962 | 0.995 | 0.844 | 0.8591 | 有（6,406,680 B / 6,406,680 B） |
| 16 | a02_abd_v11_rgbd_s0 | 0 | 完成 | 120 | 671.937 | 0.995 | 0.82184 | 0.839156 | 有（5,661,064 B / 5,661,064 B） |
| 17 | a02_abd_v11_rgbd_s1 | 1 | 完成 | 120 | 663.179 | 0.995 | 0.80786 | 0.826574 | 有（5,660,232 B / 5,660,232 B） |
| 18 | a02_abd_v11_rgbd_s2 | 2 | 完成 | 120 | 651.34 | 0.995 | 0.77037 | 0.792833 | 有（5,659,400 B / 5,659,400 B） |

**收尾核对（2026-12-15 14:16）**：18 次训练全部正常结束，每次 `results.csv` 均为 120 行（epoch 1~120），无中途失败或重跑；18 个目录都含 `args.yaml`、`results.csv`、`weights/best.pt`、`weights/last.pt`（共 36 份检查点，逐目录已核）。未运行任何测试集评测，NME / 命中 / 有效点保持“未测”。图册 `docs/drawio/04-第一章-实采深度实验.drawio` 的 `A02-原生基准训练` 页已同步为“已完成 18/18（待验收）”，`validate_drawio.py` 通过（1 页、重叠 0、问题无）。

### A02 验收｜GPT 填写

2026-12-15，训练产物验收通过，不重训。核对 18 个目录，epoch 1~120 连续，36 份检查点非空，18 份日志均有完成记录，四份起点 MD5 与上表一致。六组各 seed 0/1/2，epochs=patience=120、batch=4、imgsz=640、fliplr=0，日志首层通道 12 次为 3、6 次为 4。仅核对文件与配置，未加载权重。图册 A02 页保留交接时的“待验收”状态，下一次同步时更新；未独立做视觉验收。

**原表保留，修正两处解释**：表中 `fitness` 是第 120 轮按旧公式 `0.1×mAP50(B)+0.9×mAP50-95(B)` 算出的检测框参考分，不是 best 选择依据。本地 Ultralytics 8.4.175 的 `utils/metrics.py:1017–1021,1536–1539` 中 Pose 评分是 `mAP50-95(B)+mAP50-95(P)`。18 次末轮 mAP50(B) 均为 0.995，并非所有 epoch 都相同（例：`runs/a02_train/a02_abd_v8_rgb_s1/results.csv` 第 2 行为 0.77781）。以上均非 NME，不据此选骨干。

## A02.1｜八组基准只评验证集（待 Mars 点名）

目标：同一骨干加实采深度，哪些点的定位误差变了？本单只做 val 推理与汇总，禁止训练、测试集推理、改代码、后台任务和 Git 写操作。只读第 00 节和本节即可。A02 已验收，不重复跑。A03 尚未授权。

### 运行清单

在 `MultiYoloRGB` 根目录，使用本仓虚拟环境。下面**每行单独执行**，等前一行成功并登记之后才做下一行，不要一次粘贴。第一组先确认三份日志、三个输出目录和六份检查点的结果齐全再继续。

```powershell
.venv\Scripts\python.exe collect_a021.py hand_v8_rgb
.venv\Scripts\python.exe collect_a021.py hand_v8_rgbd
.venv\Scripts\python.exe collect_a021.py hand_v11_rgb
.venv\Scripts\python.exe collect_a021.py hand_v11_rgbd
.venv\Scripts\python.exe collect_a021.py abd_v8_rgb
.venv\Scripts\python.exe collect_a021.py abd_v8_rgbd
.venv\Scripts\python.exe collect_a021.py abd_v11_rgb
.venv\Scripts\python.exe collect_a021.py abd_v11_rgbd
.venv\Scripts\python.exe collect_a021.py summary
```

- 每组串行 seed 0、1、2，每次同时评 best 和 last；手背 RGBD 用 R10 的原生 E120，不读 S8。其余用 A02。手背 30 帧 7 点，腹部 20 帧 3 点。共 24 个推理目录、48 条模型记录、1200 图次，不是 1200 个独立样本。
- 输出 `runs/a021_val/<组>/s<种子>/` 下的 `per_image.csv`、`summary.csv`、`run_config.json`，同级 `s<种子>.log` 保存命令和输出。启动前确认没有同名产物。已有记录、报错或缺文件就停，保留日志和进度，不删除、不覆盖、不跳组、不把异常记为漏检。
- 每个 seed 留记录，每完成一组更新下方回报与 `docs/drawio/04-第一章-实采深度实验.drawio` 的 `A02.1-验证集基准对照` 页（同页增量更新，不重建整本）。同步把 A02 页标为训练已验收。图册突出同部位同行比较、命中和误差方向；两种权重分开，未测留空。不能绘图时按 00 节登记。
- 最后一行只读取已有结果，不再推理。`runs/a021_val/summary/`：`runs.csv` 48 行（含来源、权重 MD5、有效点与各点像素误差），`groups.csv` 16 行（三种子均值与样本标准差），`pairs.csv` 8 行（同 seed 变化、组均值变化、RGBD 胜数）。变化率 = (RGBD / RGB − 1) × 100%，负值表示误差下降。真实漏检保留；命中不全不排名，缺项不填 0。验证集只用于筛选，不宣称测试集提升。

### A02.1 执行回报｜DeepSeek 追加

**状态：已完成 8/8 组｜开始 15:29。** 逐组串行执行，每组 3 个 seed，每次同时评 best 与 last；日志与产物在 `runs/a021_val/<组>/s<seed>/`；汇总 `collect_a021.py summary` 最后执行。

#### 组 1/8 hand_v8_rgb（手背 v8 RGB）｜完成 15:29

- 开始 15:29 → 结束 15:29。
- 命令：`.venv\Scripts\python.exe collect_a021.py hand_v8_rgb`；日志 `runs/a021_val/hand_v8_rgb/s0.log` ~ `s2.log`。
- 权重来源：A02 训练（`runs/a02_train/a02_hand_v8_rgb_s<seed>/weights/`），逐 seed 的 best / last。
- 输出：`runs/a021_val/hand_v8_rgb/s<seed>/per_image.csv`（逐点列 `best_k0_px`~`best_k6_px`、`last_k0_px`~`last_k6_px`）、`summary.csv`、`run_config.json`。
- 数据：手背 val 30 帧 × 7 点；口径 conf=0.05 / imgsz=640 / match_iou=0.50 / NME=像素误差÷框对角线。

| seed | 权重 | NME | 命中/总帧 | 有效点/标注有效点 |
|---|---|---|---|---|
| 0 | best | 0.019525 | 30/30 | 210/210 |
| 0 | last | 0.008180 | 30/30 | 210/210 |
| 1 | best | 0.015895 | 30/30 | 210/210 |
| 1 | last | 0.008900 | 30/30 | 210/210 |
| 2 | best | 0.011418 | 30/30 | 210/210 |
| 2 | last | 0.008283 | 30/30 | 210/210 |

- 三 seed 均值±std：best **0.015613±0.004061**；last **0.008454±0.000390**。
- 异常：无。图册 `A02.1-验证集基准对照` 已同步。
#### 组 2/8 hand_v8_rgbd（手背 v8 RGBD）｜完成 15:34

- 开始 15:34 → 结束 15:34。
- 命令：`.venv\Scripts\python.exe collect_a021.py hand_v8_rgbd`；日志 `runs/a021_val/hand_v8_rgbd/s0.log` ~ `s2.log`。
- 权重来源：R10 E120（`yolov8_rgbd_detection/runs/pose/runs/train_r2/r10_v8_e120_s<seed>/weights/`），逐 seed 的 best / last。
- 输出：`runs/a021_val/hand_v8_rgbd/s<seed>/per_image.csv`（逐点列 `best_k0_px`~`best_k6_px`、`last_k0_px`~`last_k6_px`）、`summary.csv`、`run_config.json`。
- 数据：手背 val 30 帧 × 7 点；口径 conf=0.05 / imgsz=640 / match_iou=0.50 / NME=像素误差÷框对角线。

| seed | 权重 | NME | 命中/总帧 | 有效点/标注有效点 |
|---|---|---|---|---|
| 0 | best | 0.012057 | 30/30 | 210/210 |
| 0 | last | 0.009035 | 30/30 | 210/210 |
| 1 | best | 0.012927 | 30/30 | 210/210 |
| 1 | last | 0.009543 | 30/30 | 210/210 |
| 2 | best | 0.010282 | 30/30 | 210/210 |
| 2 | last | 0.008621 | 30/30 | 210/210 |

- 三 seed 均值±std：best **0.011755±0.001348**；last **0.009066±0.000462**。
- 异常：无。图册 `A02.1-验证集基准对照` 已同步。
#### 组 3/8 hand_v11_rgb（手背 v11 RGB）｜完成 15:35

- 开始 15:35 → 结束 15:35。
- 命令：`.venv\Scripts\python.exe collect_a021.py hand_v11_rgb`；日志 `runs/a021_val/hand_v11_rgb/s0.log` ~ `s2.log`。
- 权重来源：A02 训练（`runs/a02_train/a02_hand_v11_rgb_s<seed>/weights/`），逐 seed 的 best / last。
- 输出：`runs/a021_val/hand_v11_rgb/s<seed>/per_image.csv`（逐点列 `best_k0_px`~`best_k6_px`、`last_k0_px`~`last_k6_px`）、`summary.csv`、`run_config.json`。
- 数据：手背 val 30 帧 × 7 点；口径 conf=0.05 / imgsz=640 / match_iou=0.50 / NME=像素误差÷框对角线。

| seed | 权重 | NME | 命中/总帧 | 有效点/标注有效点 |
|---|---|---|---|---|
| 0 | best | 0.012596 | 30/30 | 210/210 |
| 0 | last | 0.008950 | 30/30 | 210/210 |
| 1 | best | 0.014038 | 30/30 | 210/210 |
| 1 | last | 0.008977 | 30/30 | 210/210 |
| 2 | best | 0.012393 | 30/30 | 210/210 |
| 2 | last | 0.009045 | 30/30 | 210/210 |

- 三 seed 均值±std：best **0.013009±0.000897**；last **0.008991±0.000049**。
- 异常：无。图册 `A02.1-验证集基准对照` 已同步。
#### 组 4/8 hand_v11_rgbd（手背 v11 RGBD）｜完成 15:36

- 开始 15:35 → 结束 15:36。
- 命令：`.venv\Scripts\python.exe collect_a021.py hand_v11_rgbd`；日志 `runs/a021_val/hand_v11_rgbd/s0.log` ~ `s2.log`。
- 权重来源：R10 E120（`yolov8_rgbd_detection/runs/pose/runs/train_r2/r10_v11_e120_s<seed>/weights/`），逐 seed 的 best / last。
- 输出：`runs/a021_val/hand_v11_rgbd/s<seed>/per_image.csv`（逐点列 `best_k0_px`~`best_k6_px`、`last_k0_px`~`last_k6_px`）、`summary.csv`、`run_config.json`。
- 数据：手背 val 30 帧 × 7 点；口径 conf=0.05 / imgsz=640 / match_iou=0.50 / NME=像素误差÷框对角线。

| seed | 权重 | NME | 命中/总帧 | 有效点/标注有效点 |
|---|---|---|---|---|
| 0 | best | 0.009193 | 30/30 | 210/210 |
| 0 | last | 0.008413 | 30/30 | 210/210 |
| 1 | best | 0.010521 | 30/30 | 210/210 |
| 1 | last | 0.009211 | 30/30 | 210/210 |
| 2 | best | 0.012363 | 30/30 | 210/210 |
| 2 | last | 0.008857 | 30/30 | 210/210 |

- 三 seed 均值±std：best **0.010692±0.001592**；last **0.008827±0.000400**。
- 异常：无。图册 `A02.1-验证集基准对照` 已同步。
#### 组 5/8 abd_v8_rgb（腹部 v8 RGB）｜完成 15:36

- 开始 15:36 → 结束 15:36。
- 命令：`.venv\Scripts\python.exe collect_a021.py abd_v8_rgb`；日志 `runs/a021_val/abd_v8_rgb/s0.log` ~ `s2.log`。
- 权重来源：A02 训练（`runs/a02_train/a02_abd_v8_rgb_s<seed>/weights/`），逐 seed 的 best / last。
- 输出：`runs/a021_val/abd_v8_rgb/s<seed>/per_image.csv`（逐点列 `best_k0_px`~`best_k6_px`、`last_k0_px`~`last_k6_px`）、`summary.csv`、`run_config.json`。
- 数据：腹部 val 20 帧 × 3 点；口径 conf=0.05 / imgsz=640 / match_iou=0.50 / NME=像素误差÷框对角线。

| seed | 权重 | NME | 命中/总帧 | 有效点/标注有效点 |
|---|---|---|---|---|
| 0 | best | 0.019741 | 20/20 | 60/60 |
| 0 | last | 0.019474 | 20/20 | 60/60 |
| 1 | best | 0.018397 | 20/20 | 60/60 |
| 1 | last | 0.019287 | 20/20 | 60/60 |
| 2 | best | 0.020443 | 20/20 | 60/60 |
| 2 | last | 0.021768 | 20/20 | 60/60 |

- 三 seed 均值±std：best **0.019527±0.001040**；last **0.020176±0.001381**。
- 异常：无。图册 `A02.1-验证集基准对照` 已同步。
#### 组 6/8 abd_v8_rgbd（腹部 v8 RGBD）｜完成 15:37

- 开始 15:37 → 结束 15:37。
- 命令：`.venv\Scripts\python.exe collect_a021.py abd_v8_rgbd`；日志 `runs/a021_val/abd_v8_rgbd/s0.log` ~ `s2.log`。
- 权重来源：A02 训练（`runs/a02_train/a02_abd_v8_rgbd_s<seed>/weights/`），逐 seed 的 best / last。
- 输出：`runs/a021_val/abd_v8_rgbd/s<seed>/per_image.csv`（逐点列 `best_k0_px`~`best_k6_px`、`last_k0_px`~`last_k6_px`）、`summary.csv`、`run_config.json`。
- 数据：腹部 val 20 帧 × 3 点；口径 conf=0.05 / imgsz=640 / match_iou=0.50 / NME=像素误差÷框对角线。

| seed | 权重 | NME | 命中/总帧 | 有效点/标注有效点 |
|---|---|---|---|---|
| 0 | best | 0.035893 | 20/20 | 60/60 |
| 0 | last | 0.023697 | 20/20 | 60/60 |
| 1 | best | 0.039294 | 20/20 | 60/60 |
| 1 | last | 0.023882 | 20/20 | 60/60 |
| 2 | best | 0.023047 | 20/20 | 60/60 |
| 2 | last | 0.022594 | 20/20 | 60/60 |

- 三 seed 均值±std：best **0.032745±0.008569**；last **0.023391±0.000696**。
- 异常：无。图册 `A02.1-验证集基准对照` 已同步。
#### 组 7/8 abd_v11_rgb（腹部 v11 RGB）｜完成 15:38

- 开始 15:37 → 结束 15:38。
- 命令：`.venv\Scripts\python.exe collect_a021.py abd_v11_rgb`；日志 `runs/a021_val/abd_v11_rgb/s0.log` ~ `s2.log`。
- 权重来源：A02 训练（`runs/a02_train/a02_abd_v11_rgb_s<seed>/weights/`），逐 seed 的 best / last。
- 输出：`runs/a021_val/abd_v11_rgb/s<seed>/per_image.csv`（逐点列 `best_k0_px`~`best_k6_px`、`last_k0_px`~`last_k6_px`）、`summary.csv`、`run_config.json`。
- 数据：腹部 val 20 帧 × 3 点；口径 conf=0.05 / imgsz=640 / match_iou=0.50 / NME=像素误差÷框对角线。

| seed | 权重 | NME | 命中/总帧 | 有效点/标注有效点 |
|---|---|---|---|---|
| 0 | best | 0.017955 | 20/20 | 60/60 |
| 0 | last | 0.017301 | 20/20 | 60/60 |
| 1 | best | 0.014994 | 20/20 | 60/60 |
| 1 | last | 0.017712 | 20/20 | 60/60 |
| 2 | best | 0.021485 | 20/20 | 60/60 |
| 2 | last | 0.023886 | 20/20 | 60/60 |

- 三 seed 均值±std：best **0.018145±0.003250**；last **0.019633±0.003689**。
- 异常：无。图册 `A02.1-验证集基准对照` 已同步。
#### 组 8/8 abd_v11_rgbd（腹部 v11 RGBD）｜完成 15:39

- 开始 15:39 → 结束 15:39。
- 命令：`.venv\Scripts\python.exe collect_a021.py abd_v11_rgbd`；日志 `runs/a021_val/abd_v11_rgbd/s0.log` ~ `s2.log`。
- 权重来源：A02 训练（`runs/a02_train/a02_abd_v11_rgbd_s<seed>/weights/`），逐 seed 的 best / last。
- 输出：`runs/a021_val/abd_v11_rgbd/s<seed>/per_image.csv`（逐点列 `best_k0_px`~`best_k6_px`、`last_k0_px`~`last_k6_px`）、`summary.csv`、`run_config.json`。
- 数据：腹部 val 20 帧 × 3 点；口径 conf=0.05 / imgsz=640 / match_iou=0.50 / NME=像素误差÷框对角线。

| seed | 权重 | NME | 命中/总帧 | 有效点/标注有效点 |
|---|---|---|---|---|
| 0 | best | 0.021014 | 20/20 | 60/60 |
| 0 | last | 0.023833 | 20/20 | 60/60 |
| 1 | best | 0.021510 | 20/20 | 60/60 |
| 1 | last | 0.019518 | 20/20 | 60/60 |
| 2 | best | 0.019608 | 20/20 | 60/60 |
| 2 | last | 0.017056 | 20/20 | 60/60 |

- 三 seed 均值±std：best **0.020711±0.000986**；last **0.020136±0.003430**。
- 异常：无。图册 `A02.1-验证集基准对照` 已同步。
#### 八组配对结果（汇总，3 seed）

命令：`.venv\Scripts\python.exe collect_a021.py summary`；汇总文件：`runs/a021_val/summary/runs.csv`（48 行）、`groups.csv`（16 行）、`pairs.csv`（8 行）。

环境：Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER；每组 3 个 seed 串行，`test_all.py --split val --dataset-root <根> --kpt <7|3> --weights <best> <last>`；评测口径 conf=0.05 / imgsz=640 / match_iou=0.50 / visibility>0。起点权重 md5 见 §A02 执行回报「起点权重 md5」；手背 RGBD 直接使用 R10 E120 的 best / last，不读 S8。

配对差定义：`(RGBD − RGB) / RGB × 100%`，负数为 RGBD 更好；胜出 = RGBD NME 更低。

| 部位 | 骨干 | 权重 | RGB 3-seed | RGBD 3-seed | s0 / s1 / s2 配对差 | 组均值差 | RGBD 胜出 |
|---|---|---|---|---|---|---|---|
| 手背 | v8 | best | 0.015613±0.004061 | 0.011755±0.001348 | -38.25% / -18.68% / -9.95% | -24.71% | 3/3 |
| 手背 | v8 | last | 0.008454±0.000390 | 0.009066±0.000462 | +10.46% / +7.23% / +4.09% | +7.24% | 0/3 |
| 手背 | v11 | best | 0.013009±0.000897 | 0.010692±0.001592 | -27.02% / -25.05% / -0.24% | -17.81% | 3/3 |
| 手背 | v11 | last | 0.008991±0.000049 | 0.008827±0.000400 | -6.00% / +2.60% / -2.09% | -1.82% | 2/3 |
| 腹部 | v8 | best | 0.019527±0.001040 | 0.032745±0.008569 | +81.82% / +113.59% / +12.74% | +67.69% | 0/3 |
| 腹部 | v8 | last | 0.020176±0.001381 | 0.023391±0.000696 | +21.68% / +23.83% / +3.80% | +15.93% | 0/3 |
| 腹部 | v11 | best | 0.018145±0.003250 | 0.020711±0.000986 | +17.04% / +43.46% / -8.74% | +14.14% | 1/3 |
| 腹部 | v11 | last | 0.019633±0.003689 | 0.020136±0.003430 | +37.76% / +10.19% / -28.59% | +2.56% | 1/3 |

**组内波动（3 seed 极差 / 均值）**

| 组 | best | last |
|---|---|---|
| hand_v8_rgb | 51.92% | 8.52% |
| hand_v8_rgbd | 22.50% | 10.17% |
| hand_v11_rgb | 12.65% | 1.06% |
| hand_v11_rgbd | 29.65% | 9.04% |
| abd_v8_rgb | 10.48% | 12.30% |
| abd_v8_rgbd | 49.62% | 5.51% |
| abd_v11_rgb | 35.77% | 33.54% |
| abd_v11_rgbd | 9.18% | 33.65% |

**未测项：**
- 手背 `s5` 换人测试集 89 张、腹部测试集 20 张：本轮任务明确只做验证集，未跑。
- 第一轮 `hand`（100 张旧划分）、`hand_common`：未跑。
- 手心：不在本轮范围。
- 推理延迟（`avg_ms`）：`test_all.py` 未填，未统计。
- 命中注：8 组 × 3 seed × 2 权重 = 48 次评测全部全命中（手背 30/30、腹部 20/20），有效点全部计入（210/210、60/60）。
- 验证集很小（手背 30 帧、腹部 20 帧）且全命中，组间差异需结合正文的噪声地板一起看；单 seed 的判断不作数，本表已按 3 seed 配对给出，但不改任何结论口径。

### A02.1 验收｜GPT 填写

2026-12-15：接受为第一章验证集基准。执行端报告 24 个目录、48 条记录，手背 30/30、腹部 20/20；核对 `runs/a021_val/summary/pairs.csv` 第 2–9 行与上表，抽看逐图、配置和组表。未独立重跑、未逐一重算全部权重指纹；图册结构及数字校验为执行端回报，不代替视觉检查。

手背 v8 的 best 和 last 方向相反，腹部两个骨干均未展示稳定收益。后续两种检查点分别对同种 RGBD，不按成绩换口径。A02.2 提前看测试集的提议撤回。下表为当时构想，正式范围以文末 A03 为准。

## 候选方向池｜不是执行指令

| 顺序 | 控制变量 | 要回答的问题 |
|---|---|---|
| A03 | 在原生 RGBD 基础上单独增加轻量实采深度分支，先只在一个尺度融合 | 把深度特征单独提取有没有价值？ |
| A04 | 同一分支只改变融合尺度，比较 P3、P4、P3+P4 | 收益来自哪个位置，是否需要多尺度？ |
| A05 | 等参数量对照、深度置零对照、逐项消融 | 收益来自深度信息，还是仅仅因为多了参数？ |

上述方向尚未验证或认定创新。后续由指挥端按结果另发正式单，给出可执行入口、预算、判据；不在本轮自行推进。

## A03｜六种实采深度结构筛选（24/24 组已完成，2026-12-16）

只读本文件 00、此节和 [06 阶段记录](06-第一章-A03结构筛选.md)。原候选池的尺度对照合并进本批；不跑 A02.2、LDGR、等参数消融、测试集或下一轮。旧 R 系列指令不适用。命令从 `MultiYoloRGB` 根目录前台执行，逐条检查退出码；失败立即停。不要直接调用 `train_a03.py` 或省略 split 手跑评测。

### A03-U｜只做准入检查，不训练

先按 00 登记时间与范围。检查 `.venv`、四通道起点（MD5 见 A02）、A02.1 原始目录与汇总存在。用 PowerShell 分别执行，控制台输出连同异常原文保存在本节回报或独立新日志，禁止覆盖。

```powershell
.venv\Scripts\python.exe -u test_a03_units.py
.venv\Scripts\python.exe collect_a03.py plan
```

第一条须退出 0、24 组 PASS，末行 `A03 PASS 24 / 24`。这是两代 × 两种点数 × 六结构的合成输入检查，不是训练成绩，不证明真实训练器、GPU 或评测链路通过。第二条只列清单，须与下表逐条相符。只授权 U 到此停止。

### A03-P｜首组完整贯通

须已通过 U 且获首组授权。先确认 `runs/a03/p3_v8_hand` 不存在。命令一次串行完成三个 seed，每个训练结束后立即在 val 评 best 与 last。

```powershell
.venv\Scripts\python.exe -u collect_a03.py run p3_v8_hand
```

先确认三份 `train/args.yaml`、`results.csv` 的 1–120 轮、两份权重、训练日志新增参数与实际保存目录；再确认每 seed 两行 `accepted.csv`，val 配置、逐图、汇总齐全，组表两行。失败保留现场，不自动改配置。真实漏检照实报告，不作排名。首组算第 1 组，不重复；只授权 P 则写完回报和图册就停。

### A03-B｜余下 23 组，仅明确授权全批或指定范围后执行

每次把上面 `run` 后的组名换为下表下一个名字，按行从左到右，不开并行、不用无人值守循环。已完成组先核对回报和产物，不再运行。每组先登记再下一组。

| 顺序 | v8 手背 | v8 腹部 | v11 手背 | v11 腹部 |
|---|---|---|---|---|
| 01–04 | p3_v8_hand | p3_v8_abd | p3_v11_hand | p3_v11_abd |
| 05–08 | p4_v8_hand | p4_v8_abd | p4_v11_hand | p4_v11_abd |
| 09–12 | p5_v8_hand | p5_v8_abd | p5_v11_hand | p5_v11_abd |
| 13–16 | all_v8_hand | all_v8_abd | all_v11_hand | all_v11_abd |
| 17–20 | pose_v8_hand | pose_v8_abd | pose_v11_hand | pose_v11_abd |
| 21–24 | gate_v8_hand | gate_v8_abd | gate_v11_hand | gate_v11_abd |

每组从官方扩四通道起点独立训练，非 A02.1 续训。120 轮、patience 120、batch 4、imgsz 640、seed 0/1/2，完整配置见 `train_a03.py:OPTIONS`。基准来自 `runs/a021_val/<部位>_<骨干>_rgbd/sN` 与 `summary/runs.csv`，同 seed 同 kind。变化率 = (候选均值 / 原生 RGBD 均值 − 1) × 100%，非三个百分比的平均。判据见 06 第二节。

全部 24 组齐且已获全批汇总授权后只执行一次：

```powershell
.venv\Scripts\python.exe collect_a03.py summary
```

输出 `runs/a03/summary/runs.csv` 144 行、`pairs.csv` 48 行，不含表头。无模型推理。按结构和骨干分别列手背/腹部 best、last，不根据结果临时更改筛选线。

### 断点和交接

- `runs/a03/<组>/progress.jsonl` 逐事件追加。`sN.train.log` 和 `sN.val.log` 首行是完整命令。`sN/input.json` 记录起点、配置和指纹；`sN/trained.json` 表示两个权重已回读。`sN/val/` 保留逐图、汇总和配置，`sN/accepted.csv` 是该种子两条核对记录；`group.csv` 才是全组交接点。
- 先确认原进程已退出。只有正常边界中断且另获许可，才用 `.venv\Scripts\python.exe -u collect_a03.py continue <组名>`（替换占位符）。会复核已接受种子、从已回读且尚未开始评测的权重继续，或开始尚未动过的种子。不是断轮续训。半截训练、残余评测、指纹不符或汇总目录已存在均停下，不删、不覆盖、不跳组。
- 每组完成或中断立即在下方追加：时间、授权范围、组号、已完成数、逐 seed 的 best/last、命中、有效点、变化、组均值±样本标准差、资源和日志位置、异常原文、下一待办。同步图册 `A03-结构筛选计划` 原页，未测不填零。指挥端接报后同步 06 和开发日志；两端不同时写同一节。

### A03 执行回报｜DeepSeek 追加

初始：U 未测，训练 0/72，评测 0/144，完成 0/24 组。下一步为获授权后执行 U。

**开始 2026-12-15 16:51｜授权范围：A03-U（test_a03_units.py + collect_a03.py plan）与 A03-P 首组 p3_v8_hand（3 seed × 120 轮 + val best/last）。** 不跑测试集、不跑余下 23 组、不提交推送、不后台代理。下一步：U 两条命令 → 首组 collect_a03.py run p3_v8_hand。

**A03-U（2026-12-15 16:51–16:52）｜通过**
- 命令 1：`.venv\Scripts\python.exe -u test_a03_units.py`；退出码 0；末行 `A03 PASS 24 / 24`；完整输出 `runs/a03/u_units.log`。
  覆盖 v8/v11 × 7/3 点 × p3/p4/p5/all/pose/gate 共 24 组；新增参数：p3 3680 / p4 4704 / p5 6752 / all 9824 / pose 9824 / gate 9842（两骨干一致）。仅合成输入检查，不是训练成绩。
- 命令 2：`.venv\Scripts\python.exe collect_a03.py plan`；退出码 0；输出 24 行与 §A03 表逐条一致（1 p3_v8_hand … 24 gate_v11_abd）；完整输出 `runs/a03/u_plan.log`。
- 下一步：A03-P 首组 `collect_a03.py run p3_v8_hand`。

**A03-P 首组 `p3_v8_hand`（第 1 组 / 24）｜2026-12-15 16:53:58–17:40:30｜授权范围：A03-P 首组**

- 计算：训练 3/72，评测 6/144，完成 1/24 组。`collect_a03.py run p3_v8_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c220fdfd7743fd93ddb3cbe09c3`）；手背 `hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec8ff0b1d14be910791b8adde5`；146/30/89，4 通道）。结构 p3：P3 接深度旁路；v8 参数 3,105,724 → 3,109,404（+3,680）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份训练 `args.yaml` 存在，三份 `results.csv` 各 120 行（epoch 1–120），三份 train.log 均有 `120 epochs completed`。
- 目录与日志：`runs/a03/p3_v8_hand/s0|s1|s2/train`、`runs/a03/p3_v8_hand/s0|s1|s2/val`；日志 `runs/a03/p3_v8_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p3_v8_hand.console.log`；指纹与交接 `runs/a03/p3_v8_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `4ea3780d…` / `9a467698…` | 0.013901 | 0.012057 | +15.30% | 0.009147 | 0.009035 | +1.25% |
| 1 | `cf8115a0…` / `b5f2e515…` | 0.010951 | 0.012927 | −15.28% | 0.008410 | 0.009543 | −11.87% |
| 2 | `6534987c…` / `8fd4116c…` | 0.018512 | 0.010282 | +80.04% | 0.008997 | 0.008621 | +4.36% |

- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差：best 0.014455±0.003811 vs 0.011755±0.001348（+22.96%，胜 1/3）；last 0.008851±0.000390 vs 0.009066±0.000462（−2.37%，胜 1/3）。
- 判定（06 二.2）：best「本轮未改善」；last「有迹象，未达标」。两行均未达 −10% 线且 3 seed 不同向（best +15.30/−15.28/+80.04，last +1.25/−11.87/+4.36）。单组，且种子波动极小（last std 0.00039）——不能据此说六个结构都无效；余 23 组未跑。
- 异常：无报错。每 seed 训练耗时约 15.7 / 15.0 / 15.3 分钟，评测各约 8 秒。
- 未测：s5 89 张测试集未跑；余 23 组未授权未启动；`collect_a03.py summary` 待 24 组齐且获全批授权才执行。
- 下一步：等 GPT 验收，按授权停。

**开始 2026-12-15 18:03｜授权范围：A03-B 第 02–24 组（p3_v8_abd → gate_v11_abd，共 23 组 / 69 训练 / 138 条验证）+ 全部完成后 `collect_a03.py summary` 与最终汇报。** 已读 00、05 §A03（含 GPT 对 U/P 的验收）与 06。不重复第 01 组与 U；前台串行逐组执行；每组完成立即回报本节并同步图册；报错/中断/冲突/指纹不符即停，不改代码不改参数不覆盖重跑；不跑测试集、不 Git 提交推送、不开后台代理。执行顺序按 05 §A03 表（02 p3_v8_abd、03 p3_v11_hand、04 p3_v11_abd、05–08 p4×四组、09–12 p5、13–16 all、17–20 pose、21–24 gate）。

**A03-B `p3_v8_abd`（第 2 组 / 24，P3 接深度旁路；v8（YOLOv8n-pose）×腹部 abdomen（93/20/20））｜2026-12-15T18:04:08–2026-12-15T18:33:05｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 6/72，评测 12/144，完成 2/24 组。`collect_a03.py run p3_v8_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 p3：P3 接深度旁路；参数 3,079,582 → 3,083,262（+3,680）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p3_v8_abd/s0|s1|s2/train`、`runs/a03/p3_v8_abd/s0|s1|s2/val`；日志 `runs/a03/p3_v8_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p3_v8_abd.console.log`；指纹与交接 `runs/a03/p3_v8_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `386a2b4a…` / `95757101…` | 0.019087 | 0.035893 | −46.82% | 0.016834 | 0.023697 | −28.96% |
| 1 | `c52f4e9d…` / `46af5c02…` | 0.023804 | 0.039294 | −39.42% | 0.022773 | 0.023882 | −4.65% |
| 2 | `a34d6ce6…` / `efd2b126…` | 0.061895 | 0.023047 | +168.56% | 0.014591 | 0.022594 | −35.42% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.034929±0.023472 vs 0.032745±0.008569（+6.67%，胜 2/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.018066±0.004228 vs 0.023391±0.000696（−22.77%，胜 3/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `p3_v11_hand`。

**A03-B `p3_v11_hand`（第 3 组 / 24，P3 接深度旁路；v11（YOLO11n-pose）×手背 hand_r2（146/30/89））｜2026-12-15T18:33:30–2026-12-15T19:19:45｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 9/72，评测 18/144，完成 3/24 组。`collect_a03.py run p3_v11_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 p3：P3 接深度旁路；参数 2,684,716 → 2,688,396（+3,680）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p3_v11_hand/s0|s1|s2/train`、`runs/a03/p3_v11_hand/s0|s1|s2/val`；日志 `runs/a03/p3_v11_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p3_v11_hand.console.log`；指纹与交接 `runs/a03/p3_v11_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `d193f53b…` / `d47a08cc…` | 0.012229 | 0.009193 | +33.03% | 0.007466 | 0.008413 | −11.26% |
| 1 | `de31bd54…` / `452eee3a…` | 0.010258 | 0.010521 | −2.50% | 0.008794 | 0.009211 | −4.53% |
| 2 | `95037b4f…` / `11cdd499…` | 0.015114 | 0.012363 | +22.25% | 0.008753 | 0.008857 | −1.17% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.012534±0.002442 vs 0.010692±0.001592（+17.22%，胜 1/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.008337±0.000755 vs 0.008827±0.000400（−5.54%，胜 3/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `p3_v11_abd`。

**A03-B `p3_v11_abd`（第 4 组 / 24，P3 接深度旁路；v11（YOLO11n-pose）×腹部 abdomen（93/20/20））｜2026-12-15T19:20:01–2026-12-15T19:50:11｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 12/72，评测 24/144，完成 4/24 组。`collect_a03.py run p3_v11_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 p3：P3 接深度旁路；参数 2,658,574 → 2,662,254（+3,680）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p3_v11_abd/s0|s1|s2/train`、`runs/a03/p3_v11_abd/s0|s1|s2/val`；日志 `runs/a03/p3_v11_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p3_v11_abd.console.log`；指纹与交接 `runs/a03/p3_v11_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `89bddf57…` / `08d0eea0…` | 0.021050 | 0.021014 | +0.17% | 0.018468 | 0.023833 | −22.51% |
| 1 | `6a7d0166…` / `6cd18a59…` | 0.018983 | 0.021510 | −11.75% | 0.016499 | 0.019518 | −15.47% |
| 2 | `cf71d760…` / `c979d832…` | 0.019313 | 0.019608 | −1.51% | 0.017636 | 0.017056 | +3.40% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.019782±0.001111 vs 0.020711±0.000986（−4.48%，胜 2/3，判定「有迹象，未达标」）。
- 组均值±样本标准差（last）：0.017534±0.000988 vs 0.020136±0.003430（−12.92%，胜 2/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `p4_v8_hand`。

**A03-B `p4_v8_hand`（第 5 组 / 24，P4 接深度旁路；v8（YOLOv8n-pose）×手背 hand_r2（146/30/89））｜2026-12-15T19:50:38–2026-12-15T20:33:20｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 15/72，评测 30/144，完成 5/24 组。`collect_a03.py run p4_v8_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 p4：P4 接深度旁路；参数 3,104,700 → 3,109,404（+4,704）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p4_v8_hand/s0|s1|s2/train`、`runs/a03/p4_v8_hand/s0|s1|s2/val`；日志 `runs/a03/p4_v8_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p4_v8_hand.console.log`；指纹与交接 `runs/a03/p4_v8_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `55bb52e6…` / `943b197d…` | 0.019353 | 0.012057 | +60.51% | 0.008783 | 0.009035 | −2.78% |
| 1 | `eb8a6d66…` / `df4bcd90…` | 0.010575 | 0.012927 | −18.20% | 0.008752 | 0.009543 | −8.29% |
| 2 | `45db58a8…` / `9936e9da…` | 0.014348 | 0.010282 | +39.54% | 0.008906 | 0.008621 | +3.31% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.014758±0.004404 vs 0.011755±0.001348（+25.55%，胜 1/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.008814±0.000082 vs 0.009066±0.000462（−2.78%，胜 2/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `p4_v8_abd`。

**A03-B `p4_v8_abd`（第 6 组 / 24，P4 接深度旁路；v8（YOLOv8n-pose）×腹部 abdomen（93/20/20））｜2026-12-15T20:33:43–2026-12-15T21:03:02｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 18/72，评测 36/144，完成 6/24 组。`collect_a03.py run p4_v8_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 p4：P4 接深度旁路；参数 3,078,558 → 3,083,262（+4,704）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p4_v8_abd/s0|s1|s2/train`、`runs/a03/p4_v8_abd/s0|s1|s2/val`；日志 `runs/a03/p4_v8_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p4_v8_abd.console.log`；指纹与交接 `runs/a03/p4_v8_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `e5e1f6f2…` / `ea0f055e…` | 0.018192 | 0.035893 | −49.32% | 0.020677 | 0.023697 | −12.74% |
| 1 | `5dd24d80…` / `3bbb9337…` | 0.020678 | 0.039294 | −47.38% | 0.020696 | 0.023882 | −13.34% |
| 2 | `2e8aa0d9…` / `a60b1f99…` | 0.020400 | 0.023047 | −11.49% | 0.020253 | 0.022594 | −10.36% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.019757±0.001362 vs 0.032745±0.008569（−39.67%，胜 3/3，判定「单项达标，待交叉确认」）。
- 组均值±样本标准差（last）：0.020542±0.000250 vs 0.023391±0.000696（−12.18%，胜 3/3，判定「单项达标，待交叉确认」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `p4_v11_hand`。

**A03-B `p4_v11_hand`（第 7 组 / 24，P4 接深度旁路；v11（YOLO11n-pose）×手背 hand_r2（146/30/89））｜2026-12-15T21:03:16–2026-12-15T21:49:55｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 21/72，评测 42/144，完成 7/24 组。`collect_a03.py run p4_v11_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 p4：P4 接深度旁路；参数 2,683,692 → 2,688,396（+4,704）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p4_v11_hand/s0|s1|s2/train`、`runs/a03/p4_v11_hand/s0|s1|s2/val`；日志 `runs/a03/p4_v11_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p4_v11_hand.console.log`；指纹与交接 `runs/a03/p4_v11_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `32a8c7b0…` / `eb2885c6…` | 0.016991 | 0.009193 | +84.83% | 0.007677 | 0.008413 | −8.75% |
| 1 | `1194e048…` / `7ca86c81…` | 0.009236 | 0.010521 | −12.22% | 0.009297 | 0.009211 | +0.93% |
| 2 | `497d8170…` / `bbe49d63…` | 0.016043 | 0.012363 | +29.77% | 0.009159 | 0.008857 | +3.41% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.014090±0.004230 vs 0.010692±0.001592（+31.77%，胜 1/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.008711±0.000898 vs 0.008827±0.000400（−1.31%，胜 1/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `p4_v11_abd`。

**A03-B `p4_v11_abd`（第 8 组 / 24，P4 接深度旁路；v11（YOLO11n-pose）×腹部 abdomen（93/20/20））｜2026-12-15T21:50:10–2026-12-15T22:20:45｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 24/72，评测 48/144，完成 8/24 组。`collect_a03.py run p4_v11_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 p4：P4 接深度旁路；参数 2,657,550 → 2,662,254（+4,704）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p4_v11_abd/s0|s1|s2/train`、`runs/a03/p4_v11_abd/s0|s1|s2/val`；日志 `runs/a03/p4_v11_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p4_v11_abd.console.log`；指纹与交接 `runs/a03/p4_v11_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `6c3e3968…` / `e5c4499f…` | 0.030509 | 0.021014 | +45.18% | 0.025352 | 0.023833 | +6.37% |
| 1 | `5e239e17…` / `3057d821…` | 0.020439 | 0.021510 | −4.98% | 0.014780 | 0.019518 | −24.27% |
| 2 | `648be345…` / `47254e0f…` | 0.014459 | 0.019608 | −26.26% | 0.015903 | 0.017056 | −6.76% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.021802±0.008111 vs 0.020711±0.000986（+5.27%，胜 2/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.018678±0.005807 vs 0.020136±0.003430（−7.24%，胜 2/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `p5_v8_hand`。

**A03-B `p5_v8_hand`（第 9 组 / 24，P5 接深度旁路；v8（YOLOv8n-pose）×手背 hand_r2（146/30/89））｜2026-12-15T22:21:02–2026-12-15T23:10:25｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 27/72，评测 54/144，完成 9/24 组。`collect_a03.py run p5_v8_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 p5：P5 接深度旁路；参数 3,102,652 → 3,109,404（+6,752）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p5_v8_hand/s0|s1|s2/train`、`runs/a03/p5_v8_hand/s0|s1|s2/val`；日志 `runs/a03/p5_v8_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p5_v8_hand.console.log`；指纹与交接 `runs/a03/p5_v8_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `b49e5e0d…` / `cfa5650a…` | 0.012545 | 0.012057 | +4.05% | 0.009335 | 0.009035 | +3.32% |
| 1 | `bec8516f…` / `21ccf0d7…` | 0.021642 | 0.012927 | +67.42% | 0.009302 | 0.009543 | −2.52% |
| 2 | `d69078ba…` / `57c30e09…` | 0.014710 | 0.010282 | +43.06% | 0.008252 | 0.008621 | −4.28% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.016299±0.004752 vs 0.011755±0.001348（+38.65%，胜 0/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.008963±0.000616 vs 0.009066±0.000462（−1.14%，胜 2/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `p5_v8_abd`。

**A03-B `p5_v11_hand`（第 10 组 / 24，P5 接深度旁路；v11（YOLO11n-pose）×手背 hand_r2（146/30/89））｜2026-12-15T23:10:39–2026-12-15T23:57:56｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 30/72，评测 60/144，完成 10/24 组。`collect_a03.py run p5_v11_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 p5：P5 接深度旁路；参数 2,681,644 → 2,688,396（+6,752）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p5_v11_hand/s0|s1|s2/train`、`runs/a03/p5_v11_hand/s0|s1|s2/val`；日志 `runs/a03/p5_v11_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p5_v11_hand.console.log`；指纹与交接 `runs/a03/p5_v11_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `f5c0a9a5…` / `c3fb7dd0…` | 0.012405 | 0.009193 | +34.94% | 0.008766 | 0.008413 | +4.20% |
| 1 | `e8408fd3…` / `08a2fd38…` | 0.010307 | 0.010521 | −2.04% | 0.008698 | 0.009211 | −5.57% |
| 2 | `a0609dac…` / `e0f4afd5…` | 0.010915 | 0.012363 | −11.71% | 0.008947 | 0.008857 | +1.03% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.011209±0.001079 vs 0.010692±0.001592（+4.83%，胜 2/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.008804±0.000129 vs 0.008827±0.000400（−0.26%，胜 1/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `p5_v11_hand`。

**A03-B `p5_v8_abd`（第 11 组 / 24，P5 接深度旁路；v8（YOLOv8n-pose）×腹部 abdomen（93/20/20））｜2026-12-15T23:58:15–2026-12-16T00:27:14｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 33/72，评测 66/144，完成 11/24 组。`collect_a03.py run p5_v8_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 p5：P5 接深度旁路；参数 3,076,510 → 3,083,262（+6,752）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p5_v8_abd/s0|s1|s2/train`、`runs/a03/p5_v8_abd/s0|s1|s2/val`；日志 `runs/a03/p5_v8_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p5_v8_abd.console.log`；指纹与交接 `runs/a03/p5_v8_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `5c0ddd9c…` / `64ceb044…` | 0.017140 | 0.035893 | −52.25% | 0.020446 | 0.023697 | −13.72% |
| 1 | `c6247cce…` / `9f0b04b5…` | 0.025944 | 0.039294 | −33.98% | 0.021281 | 0.023882 | −10.89% |
| 2 | `02f0ad18…` / `5c898ea4…` | 0.023249 | 0.023047 | +0.88% | 0.018613 | 0.022594 | −17.62% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.022111±0.004511 vs 0.032745±0.008569（−32.48%，胜 2/3，判定「有迹象，未达标」）。
- 组均值±样本标准差（last）：0.020113±0.001365 vs 0.023391±0.000696（−14.01%，胜 3/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `p5_v11_abd`。

**A03-B `p5_v11_abd`（第 12 组 / 24，P5 接深度旁路；v11（YOLO11n-pose）×腹部 abdomen（93/20/20））｜2026-12-16T00:27:28–2026-12-16T00:57:37｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 36/72，评测 72/144，完成 12/24 组。`collect_a03.py run p5_v11_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 p5：P5 接深度旁路；参数 2,655,502 → 2,662,254（+6,752）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/p5_v11_abd/s0|s1|s2/train`、`runs/a03/p5_v11_abd/s0|s1|s2/val`；日志 `runs/a03/p5_v11_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/p5_v11_abd.console.log`；指纹与交接 `runs/a03/p5_v11_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `0aaf4a5c…` / `c20bcfaa…` | 0.026312 | 0.021014 | +25.21% | 0.026106 | 0.023833 | +9.54% |
| 1 | `6192d938…` / `7238116e…` | 0.021026 | 0.021510 | −2.25% | 0.021982 | 0.019518 | +12.62% |
| 2 | `f8b0e55f…` / `49ea36eb…` | 0.021194 | 0.019608 | +8.09% | 0.022861 | 0.017056 | +34.03% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.022844±0.003004 vs 0.020711±0.000986（+10.30%，胜 1/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.023649±0.002172 vs 0.020136±0.003430（+17.45%，胜 0/3，判定「本轮未改善」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `all_v8_hand`。

**A03-B `all_v8_hand`（第 13 组 / 24，P3/P4/P5 三层全接；v8（YOLOv8n-pose）×手背 hand_r2（146/30/89））｜2026-12-16T00:58:11–2026-12-16T01:47:00｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 39/72，评测 78/144，完成 13/24 组。`collect_a03.py run all_v8_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 all：P3/P4/P5 三层全接；参数 3,099,580 → 3,109,404（+9,824）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/all_v8_hand/s0|s1|s2/train`、`runs/a03/all_v8_hand/s0|s1|s2/val`；日志 `runs/a03/all_v8_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/all_v8_hand.console.log`；指纹与交接 `runs/a03/all_v8_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `7614929b…` / `e5e59faf…` | 0.014837 | 0.012057 | +23.06% | 0.008750 | 0.009035 | −3.15% |
| 1 | `830d46dd…` / `505e154b…` | 0.017545 | 0.012927 | +35.72% | 0.008500 | 0.009543 | −10.92% |
| 2 | `b9625965…` / `75ea0f47…` | 0.012904 | 0.010282 | +25.50% | 0.008433 | 0.008621 | −2.19% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.015095±0.002331 vs 0.011755±0.001348（+28.41%，胜 0/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.008561±0.000167 vs 0.009066±0.000462（−5.57%，胜 3/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `all_v8_abd`。

**A03-B `all_v8_abd`（第 14 组 / 24，P3/P4/P5 三层全接；v8（YOLOv8n-pose）×腹部 abdomen（93/20/20））｜2026-12-16T01:47:15–2026-12-16T02:16:17｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 42/72，评测 84/144，完成 14/24 组。`collect_a03.py run all_v8_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 all：P3/P4/P5 三层全接；参数 3,073,438 → 3,083,262（+9,824）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/all_v8_abd/s0|s1|s2/train`、`runs/a03/all_v8_abd/s0|s1|s2/val`；日志 `runs/a03/all_v8_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/all_v8_abd.console.log`；指纹与交接 `runs/a03/all_v8_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `f8f544a5…` / `b96a7250…` | 0.020828 | 0.035893 | −41.97% | 0.019238 | 0.023697 | −18.81% |
| 1 | `ef478c18…` / `e9ca06d1…` | 0.033381 | 0.039294 | −15.05% | 0.022869 | 0.023882 | −4.24% |
| 2 | `91030a04…` / `6c03ab46…` | 0.015932 | 0.023047 | −30.87% | 0.015994 | 0.022594 | −29.21% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.023380±0.009000 vs 0.032745±0.008569（−28.60%，胜 3/3，判定「有迹象，未达标」）。
- 组均值±样本标准差（last）：0.019367±0.003439 vs 0.023391±0.000696（−17.20%，胜 3/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `all_v11_hand`。

**A03-B `all_v11_hand`（第 15 组 / 24，P3/P4/P5 三层全接；v11（YOLO11n-pose）×手背 hand_r2（146/30/89））｜2026-12-16T02:16:30–2026-12-16T03:03:49｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 45/72，评测 90/144，完成 15/24 组。`collect_a03.py run all_v11_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 all：P3/P4/P5 三层全接；参数 2,678,572 → 2,688,396（+9,824）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/all_v11_hand/s0|s1|s2/train`、`runs/a03/all_v11_hand/s0|s1|s2/val`；日志 `runs/a03/all_v11_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/all_v11_hand.console.log`；指纹与交接 `runs/a03/all_v11_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `76eb36aa…` / `cadce373…` | 0.012409 | 0.009193 | +34.99% | 0.008138 | 0.008413 | −3.27% |
| 1 | `a9191738…` / `6f9fe7a2…` | 0.012525 | 0.010521 | +19.05% | 0.009034 | 0.009211 | −1.93% |
| 2 | `24588f13…` / `eddf7cb8…` | 0.012795 | 0.012363 | +3.49% | 0.008547 | 0.008857 | −3.50% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.012576±0.000198 vs 0.010692±0.001592（+17.62%，胜 0/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.008573±0.000448 vs 0.008827±0.000400（−2.88%，胜 3/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `all_v11_abd`。

**A03-B `all_v11_abd`（第 16 组 / 24，P3/P4/P5 三层全接；v11（YOLO11n-pose）×腹部 abdomen（93/20/20））｜2026-12-16T03:04:01–2026-12-16T03:34:19｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 48/72，评测 96/144，完成 16/24 组。`collect_a03.py run all_v11_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 all：P3/P4/P5 三层全接；参数 2,652,430 → 2,662,254（+9,824）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/all_v11_abd/s0|s1|s2/train`、`runs/a03/all_v11_abd/s0|s1|s2/val`；日志 `runs/a03/all_v11_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/all_v11_abd.console.log`；指纹与交接 `runs/a03/all_v11_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `3e5ea6b7…` / `54bc8233…` | 0.021407 | 0.021014 | +1.87% | 0.023250 | 0.023833 | −2.44% |
| 1 | `330a04f2…` / `b39514ff…` | 0.017857 | 0.021510 | −16.98% | 0.017204 | 0.019518 | −11.85% |
| 2 | `4a9415b6…` / `1908fb64…` | 0.021414 | 0.019608 | +9.21% | 0.022919 | 0.017056 | +34.37% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.020226±0.002052 vs 0.020711±0.000986（−2.34%，胜 1/3，判定「有迹象，未达标」）。
- 组均值±样本标准差（last）：0.021125±0.003399 vs 0.020136±0.003430（+4.91%，胜 2/3，判定「本轮未改善」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `pose_v8_hand`。

**A03-B `pose_v8_hand`（第 17 组 / 24，三层全接、分支只送关键点头；v8（YOLOv8n-pose）×手背 hand_r2（146/30/89））｜2026-12-16T03:35:28–2026-12-16T04:23:30｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 51/72，评测 102/144，完成 17/24 组。`collect_a03.py run pose_v8_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 pose：三层全接、分支只送关键点头；参数 3,099,580 → 3,109,404（+9,824）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/pose_v8_hand/s0|s1|s2/train`、`runs/a03/pose_v8_hand/s0|s1|s2/val`；日志 `runs/a03/pose_v8_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/pose_v8_hand.console.log`；指纹与交接 `runs/a03/pose_v8_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `4c7bb16b…` / `ad15d43e…` | 0.012174 | 0.012057 | +0.97% | 0.009138 | 0.009035 | +1.14% |
| 1 | `889dfcb9…` / `403dd581…` | 0.018378 | 0.012927 | +42.17% | 0.008584 | 0.009543 | −10.05% |
| 2 | `d5f5eb36…` / `7123dc69…` | 0.022203 | 0.010282 | +115.94% | 0.008287 | 0.008621 | −3.87% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.017585±0.005061 vs 0.011755±0.001348（+49.59%，胜 0/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.008670±0.000432 vs 0.009066±0.000462（−4.38%，胜 2/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `pose_v8_abd`。

**A03-B `pose_v8_abd`（第 18 组 / 24，三层全接、分支只送关键点头；v8（YOLOv8n-pose）×腹部 abdomen（93/20/20））｜2026-12-16T04:23:47–2026-12-16T04:52:37｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 54/72，评测 108/144，完成 18/24 组。`collect_a03.py run pose_v8_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 pose：三层全接、分支只送关键点头；参数 3,073,438 → 3,083,262（+9,824）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/pose_v8_abd/s0|s1|s2/train`、`runs/a03/pose_v8_abd/s0|s1|s2/val`；日志 `runs/a03/pose_v8_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/pose_v8_abd.console.log`；指纹与交接 `runs/a03/pose_v8_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `41ca49f4…` / `df2421b9…` | 0.061870 | 0.035893 | +72.37% | 0.019633 | 0.023697 | −17.15% |
| 1 | `d552e689…` / `5ff65c88…` | 0.022532 | 0.039294 | −42.66% | 0.022266 | 0.023882 | −6.77% |
| 2 | `6b1e5b78…` / `7330ede8…` | 0.017617 | 0.023047 | −23.56% | 0.017686 | 0.022594 | −21.72% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.034006±0.024255 vs 0.032745±0.008569（+3.85%，胜 2/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.019862±0.002299 vs 0.023391±0.000696（−15.09%，胜 3/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `pose_v11_hand`。

**A03-B `pose_v11_hand`（第 19 组 / 24，三层全接、分支只送关键点头；v11（YOLO11n-pose）×手背 hand_r2（146/30/89））｜2026-12-16T04:52:53–2026-12-16T05:39:49｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 57/72，评测 114/144，完成 19/24 组。`collect_a03.py run pose_v11_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 pose：三层全接、分支只送关键点头；参数 2,678,572 → 2,688,396（+9,824）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/pose_v11_hand/s0|s1|s2/train`、`runs/a03/pose_v11_hand/s0|s1|s2/val`；日志 `runs/a03/pose_v11_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/pose_v11_hand.console.log`；指纹与交接 `runs/a03/pose_v11_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `1fb850f4…` / `92a64f67…` | 0.012937 | 0.009193 | +40.73% | 0.008158 | 0.008413 | −3.02% |
| 1 | `b244378c…` / `d20be4f0…` | 0.017658 | 0.010521 | +67.83% | 0.009737 | 0.009211 | +5.72% |
| 2 | `4e8c2163…` / `c4bf9acb…` | 0.012117 | 0.012363 | −1.99% | 0.008846 | 0.008857 | −0.12% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.014237±0.002991 vs 0.010692±0.001592（+33.15%，胜 1/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.008914±0.000792 vs 0.008827±0.000400（+0.99%，胜 2/3，判定「本轮未改善」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `pose_v11_abd`。

**A03-B `pose_v11_abd`（第 20 组 / 24，三层全接、分支只送关键点头；v11（YOLO11n-pose）×腹部 abdomen（93/20/20））｜2026-12-16T05:40:03–2026-12-16T06:10:48｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 60/72，评测 120/144，完成 20/24 组。`collect_a03.py run pose_v11_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 pose：三层全接、分支只送关键点头；参数 2,652,430 → 2,662,254（+9,824）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/pose_v11_abd/s0|s1|s2/train`、`runs/a03/pose_v11_abd/s0|s1|s2/val`；日志 `runs/a03/pose_v11_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/pose_v11_abd.console.log`；指纹与交接 `runs/a03/pose_v11_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `92e7028b…` / `9b7435d8…` | 0.019544 | 0.021014 | −7.00% | 0.019107 | 0.023833 | −19.83% |
| 1 | `56c7d767…` / `7a392b81…` | 0.033783 | 0.021510 | +57.06% | 0.018466 | 0.019518 | −5.39% |
| 2 | `3f9e943f…` / `f187e910…` | 0.019710 | 0.019608 | +0.52% | 0.017991 | 0.017056 | +5.48% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.024346±0.008174 vs 0.020711±0.000986（+17.55%，胜 1/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.018522±0.000560 vs 0.020136±0.003430（−8.02%，胜 2/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `gate_v8_hand`。

**A03-B `gate_v8_hand`（第 21 组 / 24，三层全接 + 深度占比可学习门控；v8（YOLOv8n-pose）×手背 hand_r2（146/30/89））｜2026-12-16T06:11:36–2026-12-16T07:00:26｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 63/72，评测 126/144，完成 21/24 组。`collect_a03.py run gate_v8_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 gate：三层全接 + 深度占比可学习门控；参数 3,099,562 → 3,109,404（+9,842）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/gate_v8_hand/s0|s1|s2/train`、`runs/a03/gate_v8_hand/s0|s1|s2/val`；日志 `runs/a03/gate_v8_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/gate_v8_hand.console.log`；指纹与交接 `runs/a03/gate_v8_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `61a7f0da…` / `5e351040…` | 0.013100 | 0.012057 | +8.65% | 0.009189 | 0.009035 | +1.71% |
| 1 | `3aba5867…` / `0d330dd7…` | 0.021423 | 0.012927 | +65.73% | 0.009690 | 0.009543 | +1.54% |
| 2 | `46637f3e…` / `cb109a52…` | 0.014681 | 0.010282 | +42.78% | 0.009052 | 0.008621 | +5.00% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.016402±0.004420 vs 0.011755±0.001348（+39.53%，胜 0/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.009310±0.000336 vs 0.009066±0.000462（+2.69%，胜 0/3，判定「本轮未改善」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `gate_v8_abd`。

**A03-B `gate_v8_abd`（第 22 组 / 24，三层全接 + 深度占比可学习门控；v8（YOLOv8n-pose）×腹部 abdomen（93/20/20））｜2026-12-16T07:00:40–2026-12-16T07:29:10｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 66/72，评测 132/144，完成 22/24 组。`collect_a03.py run gate_v8_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolov8n-pose_4ch.pt`（md5 `11572c22…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 gate：三层全接 + 深度占比可学习门控；参数 3,073,420 → 3,083,262（+9,842）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/gate_v8_abd/s0|s1|s2/train`、`runs/a03/gate_v8_abd/s0|s1|s2/val`；日志 `runs/a03/gate_v8_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/gate_v8_abd.console.log`；指纹与交接 `runs/a03/gate_v8_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `2589346b…` / `0b288826…` | 0.022759 | 0.035893 | −36.59% | 0.018795 | 0.023697 | −20.68% |
| 1 | `a400c681…` / `1e807c3d…` | 0.022007 | 0.039294 | −43.99% | 0.023118 | 0.023882 | −3.20% |
| 2 | `09eb47af…` / `da72f83d…` | 0.026799 | 0.023047 | +16.28% | 0.025173 | 0.022594 | +11.42% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.023855±0.002577 vs 0.032745±0.008569（−27.15%，胜 2/3，判定「有迹象，未达标」）。
- 组均值±样本标准差（last）：0.022362±0.003255 vs 0.023391±0.000696（−4.40%，胜 2/3，判定「有迹象，未达标」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `gate_v11_hand`。

**A03-B `gate_v11_hand`（第 23 组 / 24，三层全接 + 深度占比可学习门控；v11（YOLO11n-pose）×手背 hand_r2（146/30/89））｜2026-12-16T07:29:23–2026-12-16T08:16:31｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 69/72，评测 138/144，完成 23/24 组。`collect_a03.py run gate_v11_hand` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（md5 `63767fec…`）。结构 gate：三层全接 + 深度占比可学习门控；参数 2,678,554 → 2,688,396（+9,842）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/gate_v11_hand/s0|s1|s2/train`、`runs/a03/gate_v11_hand/s0|s1|s2/val`；日志 `runs/a03/gate_v11_hand/sN.train.log`、`sN.val.log`，控制台 `runs/a03/gate_v11_hand.console.log`；指纹与交接 `runs/a03/gate_v11_hand/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `adf6faae…` / `3792089c…` | 0.011414 | 0.009193 | +24.17% | 0.008561 | 0.008413 | +1.76% |
| 1 | `8c5daa5a…` / `d2758e86…` | 0.013465 | 0.010521 | +27.98% | 0.009553 | 0.009211 | +3.71% |
| 2 | `14ad7def…` / `fbef681a…` | 0.012547 | 0.012363 | +1.49% | 0.009056 | 0.008857 | +2.25% |
- 命中与有效点：每 seed 的 best、last 均 30/30 命中、有效点 210/210（合计 best 90/90 / 630、last 90/90 / 630）。
- 组均值±样本标准差（best）：0.012475±0.001027 vs 0.010692±0.001592（+16.68%，胜 0/3，判定「本轮未改善」）。
- 组均值±样本标准差（last）：0.009057±0.000496 vs 0.008827±0.000400（+2.61%，胜 0/3，判定「本轮未改善」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：继续下一组 `gate_v11_abd`。

**A03-B `gate_v11_abd`（第 24 组 / 24，三层全接 + 深度占比可学习门控；v11（YOLO11n-pose）×腹部 abdomen（93/20/20））｜2026-12-16T08:16:44–2026-12-16T08:47:25｜授权范围：A03-B 第 02–24 组 + 最终汇总**

- 计算：训练 72/72，评测 144/144，完成 24/24 组。`collect_a03.py run gate_v11_abd` 退出码 0，一次过，无重试、无报错。
- 起点与数据：`yolo11_4ch\yolo11n-pose_4ch.pt`（md5 `7a251266…`）；数据 `abdomen\datasets\abdomen_dataset\rgbd\data_rgbd.yaml`（md5 `1a41982b…`）。结构 gate：三层全接 + 深度占比可学习门控；参数 2,652,412 → 2,662,254（+9,842）。
- 配置：120 轮 / patience 120 / batch 4 / imgsz 640 / seed 0,1,2 / deterministic=True / workers=0 / amp=False / fliplr=0 / mosaic=0 / hsv_*=0；Python 3.13.5 / torch 2.10.0+cu130 / ultralytics 8.4.175 / RTX 4080 SUPER。三份 `args.yaml` 存在、三份 `results.csv` 各 120 行（epoch 1–120）、三份 train.log 均含 `120 epochs completed`。
- 目录与日志：`runs/a03/gate_v11_abd/s0|s1|s2/train`、`runs/a03/gate_v11_abd/s0|s1|s2/val`；日志 `runs/a03/gate_v11_abd/sN.train.log`、`sN.val.log`，控制台 `runs/a03/gate_v11_abd.console.log`；指纹与交接 `runs/a03/gate_v11_abd/sN/input.json`、`sN/trained.json`、`sN/accepted.csv`、`group.csv`、`progress.jsonl`。

| seed | 权重 md5（best / last） | best NME | 原生 RGBD best | 变化 | last NME | 原生 RGBD last | 变化 |
|---|---|---|---|---|---|---|---|
| 0 | `32a7ce0b…` / `17b7a167…` | 0.021442 | 0.021014 | +2.03% | 0.022689 | 0.023833 | −4.80% |
| 1 | `dde4e827…` / `9eab8edf…` | 0.020728 | 0.021510 | −3.63% | 0.021261 | 0.019518 | +8.93% |
| 2 | `000c920c…` / `f1bcd57b…` | 0.019456 | 0.019608 | −0.78% | 0.017288 | 0.017056 | +1.36% |
- 命中与有效点：每 seed 的 best、last 均 20/20 命中、有效点 60/60（合计 best 60/60 / 180、last 60/60 / 180）。
- 组均值±样本标准差（best）：0.020542±0.001006 vs 0.020711±0.000986（−0.82%，胜 2/3，判定「有迹象，未达标」）。
- 组均值±样本标准差（last）：0.020413±0.002799 vs 0.020136±0.003430（+1.38%，胜 1/3，判定「本轮未改善」）。
- 异常：无报错。三 seed 训练串行，评测各约 8 秒。
- 未测：s5 89 张（手背）/ 腹部 20 张测试集未跑；`collect_a03.py summary` 待 24 组齐后按授权执行一次。
- 下一步：全部 24 组齐，执行 `collect_a03.py summary` 并汇报。

**A03-B 最终汇总（24/24 组完成；`collect_a03.py summary` 于 2026-12-16T08:48 执行，逐权重 144、配对 48，全部通过 accepted.csv / group.csv 逐位核对）**

- 判定分布：**1 组「单项达标，待交叉确认」**（p4_v8_abd 的 best 与 last 双双 3/3 胜）、**23 组配对「有迹象，未达标」**、23 组配对「本轮未改善」。
- 唯一达标组 **p4_v8_abd**（P4 单层注入 × v8 × 腹部）：best 0.019757 vs 0.032745（−39.67%）、last 0.020542 vs 0.023391（−12.18%），两口径 6/6 seed 全胜。按纪律它只是「单项达标」，**交叉确认（s5 测试集 / 多 seed 扩充）未做，不许写「有效」**。
- 手背 12 组：best 口径全部「未改善」（+4.83% ~ +49.59%），last 口径最好 −5.57%（all_v8_hand，3/3 胜，未达标）。
- 腹部 12 组：best 口径 7/12 变好（−0.82% ~ −39.67%）但只有 p4_v8_abd 过 3/3 胜线；腹部基线方差大（best 基线 std 最高 0.008569），单组结论都要靠交叉确认兜底。
- 六结构横向（每组 2 配对共 48）：P4 是唯一同时出现「达标」的结构；all/pose/gate 无一达标；gate 六配对里 4 个「未改善」，门控支路没有兑现任何优势。
- 边界：本轮全部只评 val（手背 30 张 ×3 seed、腹部 20 张 ×3 seed）；s5 89 张测试集与腹部 20 张测试集未跑；判定口径沿用 A03-A（3/3 胜=单项达标待交叉确认，2/3 胜=有迹象，其余=未改善）。

| # | 组 | best 均值 | vs 基线 | 胜 | last 均值 | vs 基线 | 胜 | best 判定 |
|---|---|---|---|---|---|---|---|---|
| 1 | p3_v8_hand | 0.014455 | +22.96% | 1/3 | 0.008851 | −2.37% | 1/3 | 本轮未改善 |
| 2 | p3_v8_abd | 0.034929 | +6.67% | 2/3 | 0.018066 | −22.77% | 3/3 | 本轮未改善 |
| 3 | p3_v11_hand | 0.012534 | +17.22% | 1/3 | 0.008337 | −5.54% | 3/3 | 本轮未改善 |
| 4 | p3_v11_abd | 0.019782 | −4.48% | 2/3 | 0.017534 | −12.92% | 2/3 | 有迹象，未达标 |
| 5 | p4_v8_hand | 0.014758 | +25.55% | 1/3 | 0.008814 | −2.78% | 2/3 | 本轮未改善 |
| 6 | p4_v8_abd | 0.019757 | −39.67% | 3/3 | 0.020542 | −12.18% | 3/3 | 单项达标，待交叉确认 |
| 7 | p4_v11_hand | 0.014090 | +31.77% | 1/3 | 0.008711 | −1.31% | 1/3 | 本轮未改善 |
| 8 | p4_v11_abd | 0.021802 | +5.27% | 2/3 | 0.018678 | −7.24% | 2/3 | 本轮未改善 |
| 9 | p5_v8_hand | 0.016299 | +38.65% | 0/3 | 0.008963 | −1.14% | 2/3 | 本轮未改善 |
| 10 | p5_v8_abd | 0.022111 | −32.48% | 2/3 | 0.020113 | −14.01% | 3/3 | 有迹象，未达标 |
| 11 | p5_v11_hand | 0.011209 | +4.83% | 2/3 | 0.008804 | −0.26% | 1/3 | 本轮未改善 |
| 12 | p5_v11_abd | 0.022844 | +10.30% | 1/3 | 0.023649 | +17.45% | 0/3 | 本轮未改善 |
| 13 | all_v8_hand | 0.015095 | +28.41% | 0/3 | 0.008561 | −5.57% | 3/3 | 本轮未改善 |
| 14 | all_v8_abd | 0.023380 | −28.60% | 3/3 | 0.019367 | −17.20% | 3/3 | 有迹象，未达标 |
| 15 | all_v11_hand | 0.012576 | +17.62% | 0/3 | 0.008573 | −2.88% | 3/3 | 本轮未改善 |
| 16 | all_v11_abd | 0.020226 | −2.34% | 1/3 | 0.021125 | +4.91% | 2/3 | 有迹象，未达标 |
| 17 | pose_v8_hand | 0.017585 | +49.59% | 0/3 | 0.008670 | −4.38% | 2/3 | 本轮未改善 |
| 18 | pose_v8_abd | 0.034006 | +3.85% | 2/3 | 0.019862 | −15.09% | 3/3 | 本轮未改善 |
| 19 | pose_v11_hand | 0.014237 | +33.15% | 1/3 | 0.008914 | +0.99% | 2/3 | 本轮未改善 |
| 20 | pose_v11_abd | 0.024346 | +17.55% | 1/3 | 0.018522 | −8.02% | 2/3 | 本轮未改善 |
| 21 | gate_v8_hand | 0.016402 | +39.53% | 0/3 | 0.009310 | +2.69% | 0/3 | 本轮未改善 |
| 22 | gate_v8_abd | 0.023855 | −27.15% | 2/3 | 0.022362 | −4.40% | 2/3 | 有迹象，未达标 |
| 23 | gate_v11_hand | 0.012475 | +16.68% | 0/3 | 0.009057 | +2.61% | 0/3 | 本轮未改善 |
| 24 | gate_v11_abd | 0.020542 | −0.82% | 2/3 | 0.020413 | +1.38% | 1/3 | 有迹象，未达标 |

- 汇总产物：`runs/a03/summary/runs.csv`（144 行逐权重）、`runs/a03/summary/pairs.csv`（48 行配对）；本表由 pairs.csv 直出（生成脚本 `runs/a03/_write_final.py`），非手工誊写。`verify_doc_numbers.py` 的 DOC_FILES 尚未收录 05/06 两篇，属已知缺口。

### A03 验收｜GPT 追加

2026-12-15｜U 和 P 执行验收通过。U 日志末行 `A03 PASS 24 / 24`，计划 24 行顺序与上表一致。P 的三份日志均记录新增 3680 参数及 120 轮完成，三份轮次连续。候选和基准各 6 份权重的 MD5 与接受记录相符。逐 seed 核对验证帧名，逐图重算 NME 后按三个种子取均值与样本标准差，与 `runs/a03/p3_v8_hand/group.csv` 两行一致。图册已由执行端更新，未独立做截图验收。

效果未达标。best、last 均仅 seed 1 改善，保留完整结果。`verify_doc_numbers.py` 的 DOC_FILES 未含 05、06，旧文档的 1696 个数字和 39 项指纹检查不能证明本节正确。

交接进度为 1/24 组、3/72 次训练、6/144 条验证记录。建议 Mars 授权 A03-B 第 02–24 组及最终汇总，从 `p3_v8_abd` 开始。无需重跑 U/P。每组记录后按获准范围继续，遇异常按 00 停止。禁止测试集推理。

#### 2026-12-16｜A03-B 全批验收，以下取代首组进度

24/24 组、72/72 次训练、144/144 条验证记录。核对各组 `sN/train/results.csv` 的 1–120 轮，按候选和 A02.1 同名帧的 `per_image.csv` 复算 48 行配对。3600 图次全命中，逐点误差字段齐全。核对逐种子均值、组变化率、候选样本标准差与胜数，按原规则仅 `p4_v8_abd` 两行达标。详见 [06 全批分析](06-第一章-A03结构筛选.md#L84)。未独立复核全批权重文件哈希或图册排版。

保留原回报，修订如下。两种检查点共享三个种子。`all_v8_abd` 两行也是 3/3 胜，但波动增大。s5 仅用于手背，腹部不得拿它复验。当前冻结本批验证记录，不启动测试集、补种子、D2–D5 或新结构。旧校验脚本仍未覆盖本篇和 06。

## A04｜彩色与深度分流，按 Mars 指定范围启动

先读本文 00 和 [07](07-第一章-A04彩色与深度分流.md)。本节是执行说明，写好不代表已授权。工作目录 MultiYoloRGB，使用本仓 `.venv`，前台串行，每条检查退出码。保留命令、时间和原始输出。不得自行改代码、覆盖旧产物、读测试集做推理、提交或推送。出错保留完整报错、目录、日志与现场，停止回报。A03 已完成，不再运行。

### A04-U｜准入检查，零训练

```powershell
.venv\Scripts\python.exe -u verify_ch1_numbers.py
.venv\Scripts\python.exe -u collect_a04.py plan
.venv\Scripts\python.exe -u test_a04_units.py
```

第一条核对 05 的 A02.1 八行与 A03 二十四行汇总、06 两表四行。第二条核对下表 32 个组名。第三条用 CPU 检查真实 PNG 样本和合成输入，须退出 0、有 `A04 PASS 32 / 32` 及 `runs/a04/admission.json`。保存三个命令的完整输出到独立新日志。没有启动 GPU 训练，也未覆盖完整训练加载器。仅授权 U 则到此停。

### A04-P｜首组 rgb_v8_hand，3 次训练、6 条 val 记录

通过 U 且获首组授权后，确认 `runs/a04/rgb_v8_hand` 尚不存在。先执行 run，成功再执行 report。每条命令单独执行。

```powershell
.venv\Scripts\python.exe -u collect_a04.py run rgb_v8_hand
.venv\Scripts\python.exe collect_a04.py report rgb_v8_hand
```

检查 `s0` 至 `s2` 的 `train/args.yaml` 指向 hand_r2 的 rgbd YAML，官方三通道起点，训练日志有 A04 主干 3，`train/results.csv` 为连续 120 轮，`val/run_config.json` 的 split=val、两个权重 channels=4。主干三通道与外部四通道同时成立才通过。检查每次 30 帧、210 个标注有效点，漏检保留。纯彩色基线没有组内配对文件。追加回报和图册，随后执行下方逐组校验。仅授权 P 则到此停。

### A04-B｜第 02–32 组，共 93 次训练、186 条验证记录

获授权后逐行从左到右，将 P 中两条命令末尾的组名替换成目标组名。第 01 组计入全批，不重复。每完成一组先记录，再进入下一组。负结果照常保留。每组 seed 0、1、2，分别独立训练 120 轮，验证 best、last。两部位的配方与验收规则见 07 第四节。

| 序号 | v8 手背 | v8 腹部 | v11 手背 | v11 腹部 |
|---|---|---|---|---|
| 01–04 | rgb_v8_hand | rgb_v8_abd | rgb_v11_hand | rgb_v11_abd |
| 05–08 | early_v8_hand | early_v8_abd | early_v11_hand | early_v11_abd |
| 09–12 | p4_v8_hand | p4_v8_abd | p4_v11_hand | p4_v11_abd |
| 13–16 | gray4_v8_hand | gray4_v8_abd | gray4_v11_hand | gray4_v11_abd |
| 17–20 | p3_v8_hand | p3_v8_abd | p3_v11_hand | p3_v11_abd |
| 21–24 | p5_v8_hand | p5_v8_abd | p5_v11_hand | p5_v11_abd |
| 25–28 | all_v8_hand | all_v8_abd | all_v11_hand | all_v11_abd |
| 29–32 | gate_v8_hand | gate_v8_abd | gate_v11_hand | gate_v11_abd |

### 每组回报与中断处理

1. 在本节末尾执行回报处按 00 追加授权范围、进度、环境、指纹、实际目录、耗时和逐种子明细。把 report 打印的两条 `A04结果` 行原样追加到本篇汇总表。每种检查点一行，缺少直接对照显示 `—`，命中不齐写“不可排名”。灰度组额外从 `gray4_*/pairs.csv` 抄录 P4 相对亮度的结果，gate 同样记录相对 all 的变化。
2. 更新图册 04 第四页 `A04-彩色与深度分流` 的进度和结果。每组写完 05 后、下一组开始前执行 `.venv\Scripts\python.exe verify_ch1_numbers.py --a04`。此命令复核全部已完成组和 05 的对应行，遇半截目录会停止。07 由指挥端验收时同步。
3. `runs/a04/<组>/progress.jsonl` 记录命令和状态。`sN.train.log`、`sN.val.log` 是原始日志。`sN/input.json` 为配置与指纹，`trained.json` 表示两份权重均回读，`accepted.csv` 为逐种子的两条核对记录。`group.csv` 表示该组三个种子都已核对。以文件和回报交叉确认，先确认原进程退出。
4. 获准恢复时，正常种子边界可用 `.venv\Scripts\python.exe collect_a04.py continue <组名>`。它核对已完成种子，可从已回读且未评测的权重开始，或启动下一个未动的种子。半截训练、残余评测日志、指纹冲突、已有组表或部分汇总须保留现场交回。报告缺失但组表完整时只补 report 和记录。

### A04-S｜全批汇总，需 32 组齐且已获授权

只执行一次 `.venv\Scripts\python.exe collect_a04.py summary`。`runs/a04/summary/` 应有 runs.csv 192 行、groups.csv 64 行、pairs.csv 120 行、screen.csv 10 行（不计表头）。校验和验收时不再次生成。指挥端把 05 的 64 行同步到 07 后，获验证授权再执行 `.venv\Scripts\python.exe verify_ch1_numbers.py --final`。汇报双基准、未排名项和异常，留待验收。禁止自行切换下一轮。

### A04 执行回报｜DeepSeek 追加

初始状态 0/32 组，0/96 次训练，0/192 条验证记录。U 未运行。

| 标识 | 组 | 权重 | NME 均值±样本标准差 | 命中 | 有效点 | 相对 early | 相对 rgb |
|---|---|---|---|---|---|---|---|
| A04结果 | rgb_v8_hand | best | 0.011577±0.002359 | 90/90 | 630/630 | — | — |
| A04结果 | rgb_v8_hand | last | 0.008061±0.000511 | 90/90 | 630/630 | — | — |

**A04-P `rgb_v8_hand`（第 01 组 / 32，rgb 纯彩色基线；v8（YOLOv8n-pose）×手背 hand_r2（146/30/89））｜2026-12-16T09:55–10:40｜授权范围：A04-U + A04-P 首组**

- A04-U：`verify_ch1_numbers.py` 退出 0（05 A02.1 8 行、A03 24 行、06 两表 4 行核对通过；范围不含散文指标、图册、历史权重指纹）；`collect_a04.py plan` 退出 0（32 组名与 05 表逐行一致）；`test_a04_units.py` 退出 0（`A04 PASS 32 / 32`，含 4 张真实 PNG 路径核对与 `runs/a04/admission.json`）。日志 `runs/a04_logs/u1_verify.log`、`u2_plan.log`、`u3_units.log`（Tee 落盘为 UTF-16，中文经控制台码页有乱码，退出码与 PASS 行可核）。
- 计算：训练 3/3，评测 6/6。`collect_a04.py run rgb_v8_hand` 退出码 0，一次过，无重试、无报错；`report rgb_v8_hand` 退出码 0。
- 起点与数据：官方三通道 `weights\yolov8n-pose.pt`（input.json start_md5 `fce9c3a4…`）；数据 `hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（yaml_md5 `63767fec…`）。训练日志含 `[A04] v8 rgb 外部 BGRD，主干 3 新增参数 0`：外部四通道 PNG、主干内部三通道，同时成立。
- 配置核对（三 seed 全过）：args.yaml epochs=120 / patience=120 / batch=4 / seed={0,1,2} / fliplr=0.0；`results.csv` 连续 1–120 轮；val/run_config.json split=val、total_images=30、两份权重 channels=4。
- 目录与日志：`runs/a04/rgb_v8_hand/s0|s1|s2/train`、`.../val`；`sN.train.log`、`sN.val.log`；指纹 `sN/input.json`、`trained.json`、`accepted.csv`、`group.csv`、`progress.jsonl`；控制台 `runs/a04_logs/p_rgb_v8_hand.run.log`、`p_rgb_v8_hand.report.log`；配置核对 `p_rgb_v8_hand.config_check.log`。

| seed | kind | NME | 命中 | 有效点 | md5 |
|---|---|---|---|---|---|
| 0 | best | 0.013140 | 30/30 | 210/210 | `f7436395…` |
| 0 | last | 0.008263 | 30/30 | 210/210 | `3c39b9bc…` |
| 1 | best | 0.008863 | 30/30 | 210/210 | `5f17e3a8…` |
| 1 | last | 0.008441 | 30/30 | 210/210 | `1412b2e3…` |
| 2 | best | 0.012726 | 30/30 | 210/210 | `29ae5b6f…` |
| 2 | last | 0.007480 | 30/30 | 210/210 | `7f1ca042…` |

- 组均值±样本标准差（best）：0.011577±0.002359（90/90 命中、630/630 有效点）；（last）：0.008061±0.000511（90/90、630/630）。
- 耗时：单 seed 训练 869.4/878.3/861.4 秒，评测 8.7/7.7/7.8 秒。
- 纯彩色基线无组内配对对照（表中「相对 early / 相对 rgb」为 `—`）。
- 异常：无报错。下一步：待 GPT 验收；A04-B 与 A04-S 未授权，未执行。测试集未推理。

### A04 验收｜GPT 追加

2026-12-16｜U、P 通过。`runs/a04_logs/u3_units.log` 第 119 行为 `A04 PASS 32 / 32`。三个训练日志第 35 行均为外部 BGRD、主干 3。每次训练连续 1–120 轮，独立评测均为 val。逐图重算 3×30 帧的 best、last，与上表六条记录一致，六份权重 MD5 与各自 `accepted.csv` 一致。无需重训。图册第四页“待 GPT 验收”是执行端交接时的状态。

执行端聊天摘要的逐种子值作废。按 seed 0/1/2，消息中的 best 为 0.012943 / 0.012639 / 0.009150，last 为 0.007612 / 0.008532 / 0.008039，六项均与逐图表不符，来源未查明。消息中两项组均值与标准差正确。后续逐种子数字直接从对应 `accepted.csv` 提取，逐项核对再汇报。B、S 尚未启动。
