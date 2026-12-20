# 静态科技路径：首动作排序训练

`training/tech_paths/` 用静态依赖图回答一个窄问题：在给定开局、库存和文明规则下，为直接训练某个兵种，第一步该建什么或研究什么。它不跑对局，不做微操，不计收入和人口，不打开游戏，不联网，只用 Python 标准库和 CPU。模拟器 `sim/` 不引用本目录，训练代码只读取 `sim.rules` 的公开接口。

## 组成

| 文件 | 作用 |
| --- | --- |
| `solver.py` | 教师。对单一目标在单调片段内枚举所有最小前置集合，给出最优总消耗和每个合法首动作的精确值。无后续可完成时值为 `None`。超出片段（改价科技、建筑转换、环依赖）抛 `Unsupported`，不当作不可达。 |
| `ranker.py` | 由依赖图可观察特征生成候选，按全批量成对逻辑回归训练，无随机数。`cheap`、`near` 两个基线和学到的排序逐步贪心走完全程，每条路径都由 `Board.replay` 独立复核。 |
| `study.py` | 固定实验：兵线划分、文明、开局、库存档位和指标。划分按升级/替代连通的兵线，不按行或随机种子。 |
| `runner.py`、`__main__.py` | 离线 CLI：训练、断点、续跑、封存和独立复核。 |
| `tech_paths.ipynb` | 用同一 CLI 跑完「中间断点 → 续跑 → 复核 → 查看指标」，不含独立实现。 |

## 命令

在仓库根目录运行。Windows 下把 `python3` 换成 `py -3`，路径可用 `\` 或 `/`；存档内部路径一律保存为 `/`。

初次试跑（只用公开基线 `sim/standard.json`，只取每个划分的第一条兵线和第一个文明）：

```bash
python3 -E -S -B -m training.tech_paths train --smoke
python3 -E -S -B -m training.tech_paths verify --smoke
```

默认分别写入 `build/study-inputs/tech-paths-smoke/`。目录已存在时 `train` 拒绝覆盖，退出码 2。重跑请换 `--output`：

```bash
python3 -E -S -B -m training.tech_paths train --smoke --output build/study-inputs/tech-paths-smoke-02
python3 -E -S -B -m training.tech_paths verify --smoke --output build/study-inputs/tech-paths-smoke-02
```

断点：`--stop-epoch` 停在中间轮次，`--resume` 校验已有断点链后续跑。每写一个断点（默认每 8 轮）都会同时更新 `manifest.json`，所以进程被中断后也能从最后一个已记录断点续跑：

```bash
python3 -E -S -B -m training.tech_paths train --smoke --output build/study-inputs/tech-paths-smoke-03 --stop-epoch 16
python3 -E -S -B -m training.tech_paths train --smoke --output build/study-inputs/tech-paths-smoke-03 --resume
```

正式训练只在本机进行，可选 `--catalog` 指向本机私有 `sim.rules.v1` 文件（例如 [规则目录工具](sim-catalog.md) 生成的 `build/sim-data/catalog-v1/match.rules.json`）。不带 `--catalog` 时只跑公开基线：

```bash
python3 -E -S -B -m training.tech_paths train --output build/study-inputs/tech-paths-study-01 --catalog build/sim-data/catalog-v1/match.rules.json
python3 -E -S -B -m training.tech_paths verify --output build/study-inputs/tech-paths-study-01 --catalog build/sim-data/catalog-v1/match.rules.json
```

`verify` 必须使用与训练时相同的规则文件；缺少、多给或换用其他目录都会因指纹不符而拒收。

## 保存内容

每次运行的目录内容如下。`manifest.json` 列出其余全部文件的 SHA-256，多出、缺少或被改动的文件都会拒收。

- `environment.json`：Python 版本、仅标准库、CPU、离线、未连接游戏。
- `rules.json`：各规则的标签、指纹、计数和 `sim/` 相关文件摘要。本地目录只记指纹和计数，不记路径，不复制内容。
- `plan.json`：冻结的划分、文明、开局、库存档位、方法、特征、超参数、教师说明和免责声明。
- `source/`：本次运行所用 `training/tech_paths` 源码和笔记本的快照，只作比对数据，从不执行。
- `train/queries.json`：训练兵线的全部查询，含候选特征和教师标签。
- `train/examples.json`：成对训练样本。
- `checkpoints/epoch-NNN.json`：断点链。每个断点绑定计划、规则、样本和源码摘要，并记录前一断点的摘要。
- 完成后才生成：`model.json`、`held/queries.json`（留出兵线，在模型冻结后才首次生成）、`evaluations.json`、`metrics.json`、`failures.json`（未完成、非最优和不可行起步案例）。

`verify` 和 `--resume` 都不信任存档内的权重：先用当前代码重算训练查询和成对样本，再逐个重放断点并逐字节比对。`verify` 另外比对无中断训练的权重，并重算模型、留出查询、评估、指标和失败案例。

## 指标的含义

`metrics.json` 对 `cheap`、`near`、`learned`、`teacher` 分别报告完整路径完成率、首动作最优率、走入死路率、路径最优率，以及相对教师的超额消耗（四种资源和串行毫秒）。`learned_vs` 给出学到的排序相对 `cheap`、`near`、`teacher` 的差值。不可行查询单独计数，不计入完成率分母。

这些数字只说明静态单目标路径的合法性和消耗，与对局胜率无关。超参数固定在 `ranker.PARAMS`，不按留出结果调整；兵线划分在 `study.LINES` 中固定，运行前由 `validate_split` 核对升级和文明替代都不跨越训练与留出。

## 隐私

`build/` 已被 `.gitignore` 排除。训练输出、本地规则目录和任何游戏数据都不提交。本地目录的原始内容不进入存档，只保存指纹。

## 测试

```bash
python3 -E -S -B -m unittest discover -s tests -p 'test_tech_paths*.py' -v
```

本分支在双核机器上实测 21 个测试约 13 秒（墙钟时间）。单测只跑公开 `standard` 和测试内构造的小规则，不跑正式模式。

- `test_tech_paths_solver.py`：小图上与独立的 Pareto Dijkstra 枚举逐值对比；覆盖禁用、升级与替代生产者、可选前置与免除条件、替换目标的科技、非目标单位候选、不支持的非单调和环依赖，以及划分隔离。
- `test_tech_paths_pipeline.py`：CLI 冒烟复跑与拒绝覆盖、对齐与非对齐断点、中断后续跑、伪造断点与各类坏档拒收、可选目录的指纹绑定、笔记本端到端执行、文档命令可解析，以及模拟器解耦。

在标准规则上枚举时，独立枚举只在目标的原始前置闭包内搜索。不加限制时，一个永远无法完成的分支没有上界，状态数随建筑和科技数量指数增长，旧版测试因此停滞。小图测试逐例核对闭包内与全动作集的结果完全一致；枚举器另设状态上限，超限即报错，不会静默挂起。

## 已封存的首轮结果

[四次运行的摘要与逐组指标](../experiments/tech-paths/verified-v1.json)对应两个冒烟目录和两个 32 轮正式目录。每个清单登记 21 份产物，包含模型、评估和断点。四次都在独立源码副本中复算并核对。此处只记录暂停前的实验，未重新拟合。教师是本项目的静态求解器，不能据此推断学会了社区 AI 的微操。

下表是联合模型在未见兵线上的结果。分母只计教师确认可行的目标，从全部 1,644 条中排除 490 条预算不足、444 条不可达。每格先列走完全程数，再列其中总耗费最优的路径数。

| 规则 | 可行目标 | 近目标规则 `near` | 学习排序 | 精确求解 |
|---|---:|---:|---:|---:|
| 公开规则 | 232 | 220 / 212 | 212 / 160 | 232 / 232 |
| 本机目录规则 | 478 | 471 / 408 | 474 / 352 | 478 / 478 |
| 联合 | 710 | 691 / 620 | 686 / 512 | 710 / 710 |

只用公开规则训练的另一份模型在其公开规则留出组也完成 212 条，最优 160 条。该组与联合实验共用公开问题，不能重复计作独立样本。学习排序在本机组多完成 3 条，却少找到 56 条最优路径，联合完成数也少 5 条。保留确定性基线。

独立复核请使用 `bc09386198e9e5473b51c8766f19718a654ff653` 的源码和归档中同名目录。规则实现随后改过，复算会检查源码和输入摘要。目录名含 `catalog` 的两次还要提供当时的 `catalog-v1/match.rules.json`。将归档内容还原到该源码副本的 `build` 后运行下列命令。

```bash
python3 -E -S -B -m training.tech_paths verify --output build/study-inputs/tech-paths-smoke-01 --smoke
python3 -E -S -B -m training.tech_paths verify --output build/study-inputs/tech-paths-catalog-pilot-01 --catalog build/sim-data/catalog-v1/match.rules.json --smoke
python3 -E -S -B -m training.tech_paths verify --output build/study-inputs/tech-paths-public-01
python3 -E -S -B -m training.tech_paths verify --output build/study-inputs/tech-paths-catalog-01 --catalog build/sim-data/catalog-v1/match.rules.json
```

## 未验证的局限

- 只覆盖单个直接训练目标：无收入、无人口上限、串行执行，假定建筑位置合法。
- 教师只在单调片段内精确。改价或改时的必要科技、建筑转换会被明确拒绝，不会给出错误标签。
- 归档保留任务规模与精度。没有同条件的独立计时，不能推断运行速度。
- 没有对局试验和实机校准，`eligible_for_release` 固定为 `false`。
- 非对齐暂停（例如停在第 10 轮）得到的权重、评估和指标与无中断运行逐位一致，但断点链不同，因此 `model.json` 中的断点摘要和各文件引用的 `model_sha256` 也不同。
- 若在写最终文件途中被中断，已写出但未登记的文件会让续跑拒收。此时请换一个新的 `--output` 重跑。
