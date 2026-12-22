# 第二章 B01｜DeepSeek 执行派单与回报

## 00｜执行权限

本页是派单模板，不代表已经授权执行。Mars 在独立 DeepSeek 窗口明确给出“B01 准入审计”或具体组别后才开始；未收到指令时不运行脚本、不训练、不评测、不安装依赖、不改数据、不自动续组、不提交推送。

- 指挥端负责方案、核对 CSV 与日志、写阶段结论；执行端只按指定范围执行并交原始证据。
- 任何错误都先保留完整命令、日志、产物和完成进度，停止当前组，回报，不擅自修脚本或换口径。
- 每组必须逐 seed 回报 best/last、NME、命中数、有效点数、实际目录和 SHA-256；缺项写“未记录”，不能填零。

## 01｜准入审计（单独授权）

在 `MultiYoloRGB` 根目录依次执行：

```text
.venv\Scripts\python.exe collect_b01.py plan
.venv\Scripts\python.exe collect_b01.py audit
```

回报：命令原文、退出码、完整输出；数据清单、配置、代码与权重指纹；A/D 历史模型是否通过训练配置和 S8 模式核验。审计失败即停，不能开始训练。

## 02｜四组执行（仅 Mars 指定后）

```text
.venv\Scripts\python.exe collect_b01.py run A --reuse
.venv\Scripts\python.exe collect_b01.py run D --reuse
.venv\Scripts\python.exe collect_b01.py run B --train
.venv\Scripts\python.exe collect_b01.py run C --train
.venv\Scripts\python.exe collect_b01.py summary
```

如只授权其中一组，只做指定组。各组 3 seed；每组结束后等指挥端核对再继续。A/D 只能复用 S8-nogen / S8-full 的 seed 0/1/2；B/C 才新训。

## 03｜2026-12-17 B01-00 首次准入回报

- DeepSeek 回报第 01 节两条命令退出码均为 0。plan 仅有终端输出，audit 见 [22 行原始日志](../runs/b01_audit_raw.log)。开始时间未记录。
- 日志记录 ultralytics 8.4.175、train 146 帧和 val 30 帧对应的两份数据指纹、起点与脚本指纹、六次历史训练记录。旧版 `collect_b01.py` SHA-256 为 `1285d5d47d963ec131464f161fae3ae224edc02936921c1d0df3fd8964fd3a71`。
- 执行端另报 Python 3.13.5、torch 2.10.0+cu130、CUDA 13.0、RTX 4080 SUPER，12 个权重分别符合 A 的 nogen 和 D 的 full 模式。这些附加核查没有写入上述日志。audit 本身只校验历史训练记录并计算指纹，模式仍需在评测加载时核验。
- 逐组逐 seed 原始结果、完整日志、CSV 路径：未测
- `runs/b01/summary/`：未生成
- 停止点为 B/C 训练后的 project 校验冲突，静态发现，未实际触发。A/D 材料通过初审，四组均等待修后复审。

## 04｜指挥端验收

已复核旧版日志、六份历史配置的 project 与 save_dir 及新训路径。修复经过见 [08 阶段记录](08-第二章-B01第五路深度来源.md)。四组成绩仍待逐图 CSV、`run_config.json`、权重指纹、训练配置与完整日志验收。

## 05｜B01-01 修后复审通过

只在本仓根目录运行以下两条命令。任一失败即停，保留完整输出和退出码，不覆盖首轮日志。

```text
.venv\Scripts\python.exe -m unittest -v test_b01_units
.venv\Scripts\python.exe collect_b01.py audit
```

结果：7/7 单测通过，退出码 0，日志为 `runs/b01_units_r2.log`；审计退出码 0，日志为 `runs/b01_audit_r2.log`。新旧指纹对比只有 `collect_b01.py` 从 `1285d5d4...` 变为 `04b82ab4...`，其他数据、配置、脚本、历史记录和权重全部一致。判定 PASS。按禁令未进入任何组、未评测、未碰测试集。

## 06｜B01-02 A 组复用评测通过

2026-12-17，执行 `.venv\Scripts\python.exe collect_b01.py run A --reuse`，执行端回报退出码 0，日志为 `runs/b01_A_run.log`。A 组 3 个 seed 的 best/last 共 6 项均 30/30 命中、210 个有效点。逐图 CSV、汇总 CSV 和 `run_config.json` 均已落盘。验证集和配置统一，模式均为 `nogen`，未训练、未碰 B/C/D、未运行 summary、未碰测试集。

| 权重 | seed 0 | seed 1 | seed 2 | 均值 | 标准差 |
|---|---:|---:|---:|---:|---:|
| best | 0.008917 | 0.007520 | 0.011010 | 0.009149 | 0.001756 |
| last | 0.007317 | 0.006936 | 0.007137 | 0.007130 | 0.000191 |

指挥端重新读取 6 份 `per_image.csv`，均值与 `summary.csv` 一致；A 组权重 SHA-256 与审计日志一致。last 三 seed 都低于 best，但该现象只作为 A 组 checkpoint 记录，不替其他组预判。

## 07｜B01-03 D 组复用评测完成

2026-12-17，执行 `.venv\Scripts\python.exe collect_b01.py run D --reuse`，退出码 0，完整日志 `runs/b01_D_run.log`。A 之后先跑完了 D；D 组 3 seed 的 best/last 共 6 项均 30/30 命中、210 有效点，逐图 CSV、`run_config.json`、权重 SHA-256 已落盘。结果目录 `runs/b01/D/s{0,1,2}/val/{best,last}/`，模式 `full`。

| 权重 | seed 0 | seed 1 | seed 2 | 均值 | 样本标准差 |
|---|---:|---:|---:|---:|---:|
| best | 0.007511 | 0.013801 | 0.009553 | 0.010288 | 0.003209 |
| last | 0.007567 | 0.007013 | 0.008065 | 0.007548 | 0.000527 |

## 08｜B01-04 B 组新训完成（含收尾退出码 1 记录）

B 组新训 `full`，第五路实采深度。训练日志 `runs/b01/B/s{0,1,2}/train.log`，结果在 `runs/b01/B/s{0,1,2}/val/{best,last}/`，6 项均 30/30 命中、210 有效点。三 seed 均到 120 轮并保存了 best/last 权重；B-s1、B-s2 的训练命令在收尾 `final_eval` 阶段以退出码 1 结束，`runs/b01/B/s1/train_exit.json`（2026-12-18T10:53:10）、`s2/train_exit.json`（2026-12-18T11:36:38）记录了实际退出码 1，日志原文 `RuntimeError: Given groups=1, weight of size [16, 5, 1, 1], expected input[1, 4, 160, 1] to have 5 channels, but got 4 channels instead`。B-s0 没有 `train_exit.json`，退出码未单独记录。独立 `eval_s8.py` 已完成 best/last 评测。

| 权重 | seed 0 | seed 1 | seed 2 | 均值 | 样本标准差 |
|---|---:|---:|---:|---:|---:|
| best | 0.012590 | 0.007527 | 0.007324 | 0.009147 | 0.002983 |
| last | 0.011424 | 0.007402 | 0.007829 | 0.008885 | 0.002209 |

## 09｜B01-05 C 组新训完成（含收尾退出码 1 记录）

C 组新训 `full`，第五路纯生成深度。训练日志 `runs/b01/C/s{0,1,2}/train.log`，结果在 `runs/b01/C/s{0,1,2}/val/{best,last}/`，6 项均 30/30 命中、210 有效点。三 seed 均到 120 轮并保存了 best/last 权重；C-s1、C-s2 的训练命令在收尾 `final_eval` 阶段以退出码 1 结束，`runs/b01/C/s1/train_exit.json`（2026-12-21T18:48:19）、`s2/train_exit.json`（2026-12-21T19:22:54）记录了实际退出码 1，日志原文同为 `RuntimeError: Given groups=1, weight of size [16, 5, 1, 1], expected input[1, 4, 160, 1] to have 5 channels, but got 4 channels instead`。C-s0 没有 `train_exit.json`，退出码未单独记录。独立 `eval_s8.py` 已完成 best/last 评测。

| 权重 | seed 0 | seed 1 | seed 2 | 均值 | 样本标准差 |
|---|---:|---:|---:|---:|---:|
| best | 0.013231 | 0.007607 | 0.008762 | 0.009866 | 0.002970 |
| last | 0.008277 | 0.007525 | 0.007141 | 0.007648 | 0.000578 |

## 10｜B01-06 summary 汇总完成

2026-12-22（CSV 时间 09:46:46），执行 `.venv\Scripts\python.exe collect_b01.py summary`，退出码 0，生成 `runs/b01/summary/runs.csv`（24 行）、`groups.csv`（8 行）、`pairs.csv`（8 行）。汇总 CSV 不含训练退出码字段。

四组 best 均值±样本标准差：A `0.009149±0.001756`、B `0.009147±0.002983`、C `0.009866±0.002970`、D `0.010288±0.003209`；last：A `0.007130±0.000191`、B `0.008885±0.002209`、C `0.007648±0.000578`、D `0.007548±0.000527`。每组均 90/90 命中、630 个有效点。8 项预设配对全部未通过（`passed` 全为 `False`）：

- D 对 B：best 差 12.48%（1/3 胜），last 好 15.04%（2/3 胜）
- C 对 B：best 差 7.87%（0/3 胜），last 好 13.92%（2/3 胜）
- B 对 A：best 好 0.02%（1/3 胜），last 差 24.61%（0/3 胜）
- D 对 A：best 差 12.45%（2/3 胜），last 差 5.86%（0/3 胜）

“好/差”按 NME 越低越好。通过条件为三 seed 全胜、均值至少低 10%、样本标准差不增加，三项须同时满足。结论限于 hand_r2 的 30 张验证集、每组 3 seed，不是独立测试集确认；未宣称任何第五路来源有效。
