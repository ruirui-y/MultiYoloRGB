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
.venv\Scripts\python.exe collect_b01.py run B --train
.venv\Scripts\python.exe collect_b01.py run C --train
.venv\Scripts\python.exe collect_b01.py run D --reuse
.venv\Scripts\python.exe collect_b01.py summary
```

如只授权其中一组，只做指定组。各组 3 seed；每组结束后等指挥端核对再继续。A/D 只能复用 S8-nogen / S8-full 的 seed 0/1/2；B/C 才新训。

## 03｜结果回报占位

- 开始时间 / 指令原文：未执行
- 主机、Python、torch、CUDA、GPU 指纹：未记录
- 数据 / 起点 / 脚本指纹：待准入审计
- 逐组逐 seed 原始结果、完整日志、CSV 路径：未测
- `runs/b01/summary/`：未生成
- 异常和停止点：未执行

## 04｜指挥端验收

尚未验收。不得将执行端聊天摘要中的均值当作证据；以逐图 CSV、`run_config.json`、权重指纹、训练配置与完整日志复核后再写入 [08 阶段记录](08-第二章-B01第五路深度来源.md)。
