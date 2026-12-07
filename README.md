# MultiYoloRGB

多 YOLO 版本（**YOLOv8 / YOLO11 / YOLO26**）在手部关键点检测上的对比实验：
同一份数据、同一套超参，比较 **RGB（3 通道）** 与 **RGBD（4 通道，含深度）** 两种输入。

> 本仓为独立实验仓。评估口径与 4 通道权重改造脚本复用主仓
> `yolov8_rgbd_detection/YJJ_Pose_Scripts/`，**不在此复制**，避免同一算法出现两份实现。

---

## 一、实验设计

| 项 | 设定 |
|---|---|
| 权重 | 官方 pose 预训练：`yolov8n-pose` / `yolo11n-pose` / `yolo26n-pose` |
| 数据 | 同一手部数据集；train/val = 受试者 A，test = 受试者 B（cross-subject） |
| 控制变量 | 同数据、同超参、同 seed，**仅替换起始权重** |
| 关键点 | K0~K6 共 7 点（COCO 17 点权重在训练时按 data yaml 自动重建） |
| 训练 | 120 epochs / batch 4 / imgsz 640 / patience 20 / seed 0，增强全关 |

**为什么只选这三代**：官方 assets（v8.4.0）中**仅这三代发布了 pose 预训练权重**。
YOLOv12 无 pose 权重；v5 / v9 / v10 / v13 / RT-DETR 无 pose 变体。

---

## 二、环境

```
Python      3.13.5
ultralytics 8.4.175      （必须 >= 8.4，否则无法加载 YOLO26）
torch       2.10.0+cu130
```

搭建（**必须带 `--system-site-packages`**，直接复用已有 CUDA torch，省 2.5 GB 下载）：

```cmd
H:\YJJ\Conda\python.exe -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install -U ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> ⚠️ 本机 `pypi.org` / `github.com` 直连不通，`pip` 必须带清华镜像；
> 权重下载需走镜像（如 `https://gh-proxy.com/https://github.com/...`）。
>
> ⚠️ **不要**在主仓根目录下跑本仓脚本，也**不要**继承 GUI 启动的子进程环境 ——
> 主仓内有 vendored `ultralytics 8.3.176`，会通过 `PYTHONPATH` 劫持 import，
> 导致 YOLO26 权重加载失败。本仓脚本已在 import 前主动剥离该路径。

---

## 三、目录

```
MultiYoloRGB/
├── docs/               五篇实验记录 + 知识篇 + 图（从这里开始看）
├── weights/            官方原始权重（3 通道）
├── yolo11_4ch/         4 通道改造版权重（v8 / 11 两代）
├── yolo26_4ch/         4 通道改造版权重（26 代）
├── train_weight/       全部训练产物（统一入口，供测试/消融/探针共用）
├── runs/               运行产物（已被 .gitignore 忽略）
├── scripts/历史实验/    文档不引用的 14 个历史脚本（仍可运行，但不在复现路径上）
└── *.py                复现路径上的实验脚本（31 个）
```

**训练产物命名规则**：`模型_模态_通道.pt`，例：

```
train_weight/
  yolov8n_rgb_3ch.pt     yolo11n_rgbd_4ch.pt
  yolo11n_rgb_3ch.pt     yolov8n_rgbd_4ch.pt
  yolo26n_rgb_3ch.pt
```

---

## 四、脚本

所有命令均在本仓根目录执行，前缀统一为 `.venv\Scripts\python.exe`。
**具体参数不在这里写，看 `docs/` 里对应那篇的「附录 C：复现」——那里是能直接照抄的命令。**

### 最常用的五个

| 脚本 | 作用 |
|---|---|
| `test_all.py` | 全部权重统一测试，按第一层通道数自动选 `rgb` / `rgbd` 目录 |
| `depth_battery.py` | 深度敏感性矩阵：对第 4 层做 30 多种改动，看定位误差怎么变 |
| `make_generated_depth_dataset.py` | 手背生成深度数据集（26 自己算深度，替代传感器） |
| `make_generated_depth_for_abdomen.py` | 腹部 / 手心的生成深度数据集 |
| `prepare_palm_dataset.py` | 手心数据集（g01 训练+验证，g02 只做测试） |

### 数据集生成

| 脚本 | 产出 |
|---|---|
| `make_inverted_depth_dataset.py` | `*_inv`：深度反转（换方向） |
| `make_centered_depth_dataset.py` | `*_center`：深度中心化（电平拉平，只留起伏） |
| `make_zero_depth_dataset.py` | `*_zero`：第 4 层全 0（「多一个通道」的对照） |

### 权重改造

| 脚本 | 作用 |
|---|---|
| `fold_l1_gain.py` | 把「第 1 层输出 ×0.5」折进第 2 层权重，部署时不用改代码 |
| `zero_depth_input_weight.py` | 把第 0 层第 4 个输入通道的权重置零，换一个初始点 |

### 探针

| 脚本 | 回答什么 |
|---|---|
| `ablate_layers.py` | 逐层把输出乘系数，看哪一层最敏感 |
| `ablate_c2psa.py` | 跳过 v11 独有的 C2PSA 层会怎样 |
| `ablate_combo.py` | 多层同时衰减 |
| `l1_channel_attribution.py` | 第 1 层的 32 个通道各自在干什么（ch09 / ch13 / ch15） |
| `l1_energy_profile.py` | 第 1 层输出幅度剖面（3 通道 vs 4 通道） |
| `depth_weight_probe.py` | 第 1 层第 4 个输入通道的权重缩放 |
| `depth_separation_probe.py` | 把手 / 背景压成两个常数，彻底去掉深度值 |
| `keypoint_depth_spread.py` | 标注点之间的深度差到底有多大 |

### 出图

| 脚本 | 产出 |
|---|---|
| `show_depth_channel.py`、`show_centering.py` | 第 4 通道长什么样 |
| `render_depth_gallery.py` | 图册（供 `docs/归档-第一轮/深度通道图册.md`） |
| `render_model_diagrams.py` | 网络结构说明图 |
| `render_result_charts.py` | 成绩对比、反转案例 |
| `render_generation_compare.py` | 三代深度敏感度热力图 |
| `render_abdomen_figures.py`、`render_palm_figures.py` | 腹部 / 手心那两张汇总图 |
| `visualize_inverted_cases.py` | 反转模型的案例对比 |

### 校验工具

| 脚本 | 作用 |
|---|---|
| `verify_doc_numbers.py` | 核对文档里的 NME 数字能不能在 `runs/` 的 CSV 里查到（顺便核 39 个权重 md5） |
| `recompute_common_subsets.py` | 重算「共同命中交集」那两张表，把数字落成 CSV |
| `check_palm_labels.py` | 把标注画回图上，检查关键点编号有没有串 |
| `paths.py` | **所有数据路径的唯一来源**，别的脚本 `import paths` |

前两个是保证「文档里每个数字都能指向 CSV」的守门工具，改完文档或数据后跑一遍就知道有没有编错。

### 已搬到 `scripts/历史实验/` 的 14 个

这些产出过 `docs/归档-第一轮/02` 里的分析，但不在复现路径上：

```
ablate_depth_nme.py        ablate_l1_channel_groups.py   ablate_l1_g2_detail.py
ablate_l1_g2_factorial.py  box_kpt_relation.py           check_models.py
compare_all_l1_half.py     conf_sweep.py                 depth_usage_probe.py
eval_4ch.py                eval_versions.py              layer_probe.py
smoke_train.py             train_all.py
```

它们仍然能跑（内部加了 `sys.path` 引导，能找到根目录的 `paths.py` / `ablate_layers.py`）：

```cmd
.venv\Scripts\python.exe scripts\历史实验\check_models.py
```

**以后新增脚本**：一次性分析放 `scripts/历史实验/`；复现路径上的留在根目录。

**深度消融的 5 个变体**（`ablate_depth_nme.py --variants`，默认全跑）：

```
true_depth             原始 4 通道
zero_depth             第 4 通道置 0
spatial_shuffle_depth  打乱深度像素位置（保留统计量）
flat_valid_depth       有效区填均值（抹掉内部几何）
blurred_depth          高斯模糊 31
```

**4 通道权重改造**（复用主仓脚本，不重写）：

```cmd
.venv\Scripts\python.exe H:\YJJ\Yolo_RGBD\yolov8_rgbd_detection\YJJ_Pose_Scripts\02_model\build_rgbd_pose_weights.py ^
    --input weights\yolo11n-pose.pt --output yolo11_4ch\yolo11n-pose_4ch.pt
```

规则：第 4 通道 = 前 3 通道均值初始化，其余权重原样保留。

---

## 五、评估口径

**NME**（Normalized Mean Error）

```
单点误差  d_k = sqrt((px-gx)^2 + (py-gy)^2)
归一化    nme_k = d_k / GT框对角线        ← 分母用真实框，不用预测框
参与范围  仅 GT visibility > 0 的关键点
单图 NME  = mean(有效点的 nme_k)
最终 NME  = 对测试集全部图片取 mean       ← 分母 = 公共集张数
```

**推理与命中**

```
conf = 0.05       ← 不要用 0.001（会放出大量低分噪音框，干扰选框规则）
imgsz = 640
命中判定：预测框与 GT 框 IoU >= 0.50
选框规则：取 IoU 最大的预测实例
```

> ⚠️ `conf=0.001` 是历史值。实测 `yolo11n_rgbd_4ch` 在该阈值下每图输出 176 个框
> （0.05 下只剩 1 个），"取 IoU 最大"会被噪音框带偏，使 NME 读数偏高约 16%。
> 详见 `conf_sweep.py` 的扫描结果。

**数据路径**（在仓库外，脚本内为绝对路径）：

```
H:\YJJ\Yolo_RGBD\Resource\
  hand_back\datasets\
    hand\                手背训练用：train 52 / val 11 / test 12
    hand_common\        手背公共测试集：100 张（全部权重都命中的子集）
    hand_gen\           手背生成深度版（同 splits）
    hand_common_gen\    手背生成深度测试集：100 张
  abdomen\datasets\
    abdomen_dataset\    腹部：train 93 / val 20 / test 20
    abdomen_dataset_gen\ 腹部生成深度版
  hand_palm\datasets\
    palm_dataset\       手心：g01 → train 81 / val 20，g02 → test 100
    palm_dataset_gen\   手心生成深度版
    palm_dataset_zero\  手心第 4 层全 0（对照）
```

路径全部由 `paths.py` 定义，不要在脚本里写死。

---

## 六、实验进展

- [x] 权重下载 + 独立环境搭建
- [x] 推理输出结构一致性校验（三代 `keypoints` / `boxes` 结构一致）
- [x] 冒烟训练 + 三版本正式训练（RGB 3ch）
- [x] 公共测试集筛选（多权重命中交集 → `hand_common`，100 张）
- [x] cross-subject 评估 + 选框规则校正（conf=0.05）
- [x] 深度消融（第一轮：用没用；第二轮：怎么用）
- [x] 逐框关系分析 + conf 阈值扫描
- [x] 层特征探针（定位到 v11 独有的 C2PSA 层）
- [x] 4 通道改造扩展到 v8 / v26
- [x] 代际横向：三代对同一深度改动的反应各不相同（`docs/归档-第一轮/02`）
- [x] 反转 / 中心化 / 置零三条改法，以及「折入权重」的验证（`docs/归档-第一轮/02`）
- [x] YOLO26 自生成深度替代传感器，26 + 生成深度是手背最好成绩（`docs/归档-第一轮/03`）
- [x] 第二部位腹部：验证哪些结论能跨部位讲（`docs/归档-第一轮/04`）
- [x] 第三部位手心：**证实 4 通道的收益与深度内容无关**（`docs/归档-第一轮/05`）
- [x] 深度使用诊断框架：30 多项干预矩阵，判模型到底用没用深度
- [x] 文档数字可溯源：237+ 个 NME 与 39 个权重 md5 全部能在 CSV 里查到
- [ ] C2PSA 内部拆解（注意力权重对比）
- [ ] 新路线（见 `docs/归档-第一轮/06`）：真实 + 生成 深度融合、多层深度注入

---

## 七、已知坑（都踩过）

1. **4 通道图必须用 `cv2.IMREAD_UNCHANGED` 读** —— 默认读法会静默丢弃第 4 通道，
   程序不报错，但结果全错。
2. **RGB 存 `.jpg`，RGBD 存 `.png`** —— 同一帧扩展名不同，跨表对比必须按
   去掉扩展名的 stem 配对，否则一张都对不上。
3. **主仓的 vendored ultralytics 会劫持 import** —— 新脚本必须在 import 前剥离项目根路径。
4. **`optimizer=auto` 会忽略 `lr0`** —— ultralytics 会自动选 AdamW(lr=0.002)，
   日志里会打印 `ignoring 'lr0=...'`。
5. **训练目录已存在时 ultralytics 会加 `-2`** —— 不管是 `train_rgb_pose.py` 写死的
   `runs/pose/train_pose_rgb_3ch`，还是 `train_rgbd_pose.py --name` 指定的目录，只要已存在就建
   `xxx-2`、`xxx-3`。**每训完一次都要看日志最后一行 `Results saved to ...`，按那行给的路径复制产物**，
   照抄固定路径会把上一次训练的模型当成这次的，而且不报错。
6. **`train_rgb_pose.py` 没有 `--name`** —— 连训多个 3 通道模型会互相覆盖，必须每训完一个先改名。
7. **JPEG 不支持 4 通道** —— 生成深度数据集若沿用原扩展名 `cv2.imwrite("x.jpg", 4ch)`，
   第 4 层会被静默丢掉，训练时报
   `expected input[4, 3, 640, 640] to have 4 channels, but got 3`。输出一律写 `.png`。
