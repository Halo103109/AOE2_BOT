# 正式开放训练数据：诊断矩阵与正式研究

新采集使用 [4f4f1133 迁移与同负载验收](rl-open-migration.md) 和独立的 v2 表。下文保留 v1 研究的版本、目录和恢复步骤。

2026-12-24 · [冻结表](../experiments/learning/open-study-v1.json) · [工具](../tools/loop_open_study.py) · [规则代码](../training/open_data/) · [参考试点](rl-reference-pilot.md) · [G 导出](referee-export-v1.md) · [G 模型](referee-value-v1.md) · [Colab 交接](rl-open-colab.md)

先用小规模诊断找出能产生自然终局和可比 Q 分叉的设置，再用全新开局采集可训练的正式数据。**诊断数据永不训练。正式数据也要逐头通过门槛，才能开始拟合。**

**当前状态：** 第一个单元由 `52e5426e` 的代码打了前 4 局并全部重放通过，见[首 4 局实证](https://github.com/Halo103109/AOE2_BOT/pull/83#issuecomment-8049285843)。这 4 局只有 1 个独立开局族，单元仍未判定。正式研究没有冻结，没有训练，也没有模型指标。[续跑方法](#继续已冻结的第一个单元)见下文。

## 从诊断到封存的唯一路径

每一步只在上一步成立时开始，没有旁路。**一个头通过不代表其他头通过，也不说明实战收益。**

| 步骤 | 入口 | 放行条件 | 代码 |
|---|---|---|---|
| 1 诊断 | `loop_open_study collect`、`replay` | 按表中顺序，永不训练 | 已冻结的首个单元用 `52e5426e` |
| 2 选格、注册 | `freeze --part formal` | 父局质量通过，全部有证明。同时冻结 G 的封存日程 | 本版，下同 |
| 3 正式采集 | `collect`、`replay --part formal` | 选格和注册仍成立 | |
| 4 G 导出 | `referee_export collect` | 整套赛程完整，用已注册的日程 | |
| 5 质量报告 | `quality` | 逐头判定，只读 | |
| 6 π、V、Q 拟合 | `loop_open_study fit`，换机器时先做[完整交接](rl-open-colab.md) | 所列的头各自获准，另需人批准 | |
| 7 G 拟合 | `referee_value fit` | 开放包与当前代码配套，G 自己获准，另需人批准 | |
| 8 录制许可 | `referee_sealed_host approve` | 同第 7 步，加已发布且通过开发集门槛的选择，另需人批准 | |
| 9 封存录制 | `referee_sealed_host record` | 每批重新核对第 8 步的全部条件 | |
| 10 最终授权 | `referee_value authorize` | G 仍获准，持有同一份许可，宿主已录完，另需人批准 | |
| 11 导出、`final` | `referee_export export`、`referee_value final` | 授权仍有效 | |

- 第 7 至 10 步都问 `Study.admitted`，它调用[同一个准入检查](#执行入口的准入)。许可发出后注册或证明失效，下一局和最终授权都会停下。
- 从第 4 步到 `final` 固定同一个 checkout，原因见[版本配套](referee-sealed-host.md#开放包须与当前代码配套)。
- 旧包和旧研究始终可以读取、`verify`、`confirm` 和 `inspect`，只是不能开始新的步骤。

### 四种组合

| 开放包 | 注册、选格、证明 | G 拟合和录制许可 | 只读核对 |
|---|---|---|---|
| 当前代码导出 | 完整 | 可以开始 | 可以 |
| 当前代码导出 | 缺失或错误 | 拒绝，`never selected`、`not registered` 等 | 可以 |
| 旧代码导出 | 完整 | 拒绝，`outdated-package/producer` | 可以 |
| 旧代码导出 | 缺失或错误 | 拒绝 | 可以 |

拒绝时研究、登记处、宿主根和结果目录都逐字节不变。[`test_referee_joint_gate.py`](../tests/test_referee_joint_gate.py) 用真实命令逐格核对，旧包由 `66c0c2be` 的原代码导出。需要引擎 `a4d23fc2` 在 `PYTHONPATH` 上，不推进真实对局，也不训练：

```sh
python -B -m unittest -v tests.test_referee_joint_gate      # 三个类互不依赖，可分别并行运行
```

## 为什么需要诊断

依据是 [PR79 的实证](https://github.com/Halo103109/AOE2_BOT/pull/79#issuecomment-8047772277)，只有 1 个开局族（2241001）、4 局：

| 现象 | 数值 | 对正式数据的影响 |
|---|---|---|
| 3000 秒内未决 | 4 局中 2 局，都是 `range-pressure` | V、G 要求未决不超过 10% |
| Q 探测 | 12 组：2 可比，4 拒绝，6 未决 | Q 要求未决组不超过 10% |
| 可比但终局相同 | 2 组全部 | Q 要求有终局差异的独立开局族 |

一个开局族不能说明比例，只说明不能直接放大规模。

## 冻结表

`open-study-v1.json` 一次写定所有研究。任何结果只能在写好的方案之间选择，不能产生新方案。它不是学习计划，`training.loop` 会拒绝直接读取。

### 诊断矩阵

| 顺序 | 单元 | 时限 | Q 探测时刻 | 首个编号 |
|---|---|---|---|---|
| 1 | `open-matrix-v1-3000-early` | 3000 秒 | 300、900 秒 | 2251000 |
| 2 | `open-matrix-v1-3000-late` | 3000 秒 | 600、1500 秒 | 2254000 |
| 3 | `open-matrix-v1-5400-early` | 5400 秒 | 300、900 秒 | 2257000 |
| 4 | `open-matrix-v1-5400-late` | 5400 秒 | 600、1500 秒 | 2260000 |

- 每个单元有 16 个独立开局族（train 8、dev 4、calibration 4），× 2 对手 × 2 镜像，共 64 局。单元之间、与其他计划之间都不共用开局。
- 对手是 `pressure` 和 `range-pressure`。未见对手 `screen-pressure`、`stable-pressure` 只属于最终测试，这里不使用。
- 测量席固定为 1 号，镜像交换出生位置。两个席位都能分叉由 [G 短局 QA 的正控](referee-export-v1.md#v2-联合试点)检查。
- 每次探测最多 3 个动作：示范选择、底座选择，其余按种子从合法菜单里取。
- 除时限、探测时刻、备选数、名称、盐和编号外，与 `reference-pilot-v2` 相同。`purpose` 仍是 `reference-pilot`，所以不能训练。
- 控制器看不到时限，两种时限的差别只在何时截断。

### 判定规则

每个单元分别判定父局和 Q，分母始终是全部计划局。

| 判定 | 不通过的条件 |
|---|---|
| 父局 | 未决超过 10%（64 局中 7 局），或有过程完全相同的对局，或胜、平、负中不足两种结果各出现在 2 个以上开局族 |
| Q | 未决组超过“未决加可比”的 10%，或有终局差异的开局族少于 2 个，或有无法核实的组 |

- **提前停止不改变结论。** 只有剩余对局无论什么结果都救不回来时才停。例如第 7 局未决出现时，父局已经不可能通过。
- **通过需要证明。** 全部 64 局及其分叉都由官方重放核对后才算通过，证明的条件见[下文](#什么算一份证明)。
- 失败的对局保留位置，不算通过也不算未决，用 `--retry-failed` 重打。
- 无备选、付款相同、重复、未决、未到时点、可比但终局相同，分别计数，不合并也不剔除。
- 规则只检查有没有两种结果，不比较哪个 Bot 更强。

### 选择顺序

1. 严格按表中顺序采集，前一单元判定后才能开始下一个。
2. 某时限的父局不通过，同一时限的后续单元直接跳过。
3. 第一个父局和 Q 都通过的单元被选中，正式研究采用它的时限和探测时刻（`full`）。
4. 没有单元通过 Q，但有父局通过的，采用其中第一个的时限，只采父局（`parents`）。此时 Q 保持 hold。
5. 没有父局通过，**停止**。不放宽规则，不补样本，另写新表。

### 正式研究

名称 `open-reference-v1`，盐 `ab-loop-open-reference-001`，编号从 2266000 起。它没有 `purpose` 字段，因此可以训练。

| 项目 | 诊断 `reference-pilot-v2` | 正式 |
|---|---|---|
| 开局族（train / dev / calibration） | 8 / 4 / 4 | 112 / 48 / 48 |
| 父局 | 64 | 832 |
| Q 分叉上限 | 576 | `full` 3840，`parents` 0 |
| G 的封存开局族 | 无 | 40，只登记 |
| 能否训练 | 永不 | 逐头通过后 |

112、48、48 比 G 要求的 100、40、40 各多一些，用来容纳没有自然终局的族。镜像、对手和分叉都不增加独立样本。

`parents` 把唯一的探测时刻设在时限处，没有决策会晚到那里，所以每局如实记录为 `not-reached`，不打分叉。

### 预算

| 阶段 | 父局上限 | 分叉上限 |
|---|---|---|
| 一个诊断单元 | 64 | 288 |
| 整个矩阵 | 256 | 1152 |
| 正式 `full` | 832 | 3840 |
| 正式 `parents` | 832 | 0 |

PR79 在 Dot 上用 1082 秒打完 4 个父局和 48 个分叉，平均约 21 秒一局。按这个数粗算，单进程采集一个 3000 秒单元最多约 2 小时，正式 `full` 约 27 小时，`parents` 约 5 小时。5400 秒的最多再乘 1.8。官方重放另算，诊断单元的重放与采集耗时相近。**这个速度只来自一个开局族，以首个单元的实测为准。**

## 执行入口的准入

正式研究的检查在执行层，不只在本工具里。[`Experiment`](../training/loop/experiment.py) 在冻结、开局和拟合之前都会问 [`gate.py`](../training/open_data/gate.py)，G 的正式拟合在第一次更新前也问同一处。所以 `training.loop`、`loop_reference`、`loop_reference_pilot`、`loop_cached_fit` 和直接调用函数，结果都一样。

| 动作 | 必须具备 |
|---|---|
| 冻结 | 本工具写下的选格记录 `open/selection.json.gz`，且磁盘上的诊断现在仍得出同一结论 |
| 采集、重放、资格赛、测试、联赛 | 以上，加正式注册 `open/registration.json.gz`，由当前代码冻结 |
| 拟合 π、V、Q | 以上，加本工具 `fit` 写下的准入记录。每次都**重新判定**所列的头，手写或过期的记录无效 |
| 拟合 PPO | 同 π，它自己的门槛另算 |
| 拟合 G | 注册和选格，加 G 自己的判定通过。席位的头通过不算数 |
| G 的录制许可、每批封存录制、最终授权 | 同拟合 G |

- 只认[冻结表](#冻结表)里逐字相同的计划。改名、换盐、改时限或改用途，但仍使用表中开局的计划一律拒绝。
- 表外的计划不受影响，也不多读任何文件。诊断单元仍按试点规则，永不拟合。
- 检查只回答可以或报错，不向模型或席位传递任何数值。
- 直接调用 `archive.collect`、`learner.fit` 这类底层函数时没有计划可查，不在检查范围内。

## 什么算一份证明

读取端用归档里的摘要和证据**重建完整的预期证明**，再与文件逐项比较，见 [`proofs.py`](../training/open_data/proofs.py)。多一项、少一项或任何值不同都不算。

| 内容 | 字段 |
|---|---|
| 哪一局 | `summary`、`match`、`snapshot`、`ending` |
| 重放了多少 | `frames`、`decisions`、`probes`、`forks` |
| 哪种证明 | `branches`，父局为 `false`，全分叉为 `true` |
| 新代码另加 | `schema`、`role`、`study`、`job`、`code`，以及每组分叉的起点、时刻、分支数和结果摘要 `groups` |

- 父局证明放进 `replayed-forks` 不算分叉证明，反过来也一样。别局的证明、截断文件和旧的三字段证明都不算。
- 没有分叉的对局也要全分叉重放，证明写明 0 个探测、0 个分叉，这是合法结果。
- 不合格的文件列在 `status` 的 `rejected_proofs` 和 `quality` 的同名项里，写明哪些字段不同。`replay` 遇到它会停下，请先查看并移走，再重放。
- 要求的范围没有变：诊断单元全部 64 局，正式 train 前 12 族 48 局、dev 前 6 族 24 局。

## 每个头的门槛

现有门槛一个都没有改，正式计划的 `learner`、`gate`、`max_ece` 与 `siege-hold-v2` 逐项相同。

| 头 | 数据门槛 | 拟合后的门槛 |
|---|---|---|
| π（`clone`） | 至少 8 个训练族，有实际改动底座的示范 | 原模仿门 |
| V（`value`） | 至少 8 个训练族，每个分区未决不超过 10%，训练分区有至少两种终局 | ECE 不超过 0.05，并优于两个基线 |
| Q | 未决组不超过 10%，至少 8 个训练族有终局差异，dev 也有差异 | 原 Q 评估 |
| G（`referee`） | 有效族 100 / 40 / 40，封存 40，作答不少于 90%，未决不超过 10% | ECE 不超过 0.1，优于先验 |

`quality` 另外要求以下几项，它们只会更严：

- 登记的诊断结论仍能从磁盘上的数据重新推出。
- 三个分区的每个父局都有重放证明，来自 G 的严格重放或 `replay` 均可。
- Q 还要求 train 前 12 族、dev 前 6 族的分叉逐个重放过。其余分叉只有归档核对。
- `loop_support` 的“不建议”项在这里也阻止拟合。
- 缺局、失败、身份不符、重复或冲突的对局会阻止所有头。

各头独立判定，一个头通过不会放行另一个。PPO、资格赛和联赛沿用各自阶段的门槛，不在本工具范围内。

## 继续已冻结的第一个单元

已有的 4 局和 4 份证明属于 `52e5426e` 的 `training/loop`（摘要 `fc0b8b75…`）。本版改了 `training/loop`，不能以旧身份继续录制，也不需要重打：

| 事项 | 用哪份代码 |
|---|---|
| 四个诊断单元的 `collect` 和 `replay` | **原 checkout `52e5426e`**，直到矩阵得出结论 |
| `status`、核对证明、`freeze --part formal` 及之后的全部步骤 | 本版 |

```sh
git -C "$OLD" rev-parse HEAD                                         # 必须是 52e5426e4158b34be2e2a225127cae9f64ab4703
cd "$OLD"                                                            # 参数与首次采集相同，数据根也相同
python -B -m tools.loop_open_study collect --part $CELL $RUN --max-games 4
python -B -m tools.loop_open_study replay  --part $CELL $RUN --branches
cd "$BOT"                                                            # 本版，只读
python -B -m tools.loop_open_study status --data-root "$DATA"        # 旧证明按上表重新核对
```

- 对现有数据，`status` 应给出 `played` 4、`unproved` 0、`rejected_proofs` 为空。
- 本版对这些单元执行 `freeze`、`collect` 或 `replay` 会报出应使用的版本，不写任何文件。
- 一张表的全部单元必须来自同一个 producer。**不要用本版另冻结一套单元到同一数据根。**
- 想同时跑多局时，不要并排启动两个 `collect`，改用[并行采集](rl-open-parallel.md)。它同样用原 checkout 录制，须先通过基准。
- 诊断只用来选格。正式数据全部由本版重新采集，不与诊断或旧 producer 的数据合并。注册里的 `selection` 记下诊断的代码摘要。

## 在 Dot 上执行

`$NEW` 是 `a4d23fc2` 的独立干净普通 clone，`$DATA` 是数据根。所有阶段用同一个数据根。除[上一节](#继续已冻结的第一个单元)的诊断单元外，全部用本版代码。

```sh
unset GIT_EDITOR
O="python -B -m tools.loop_open_study"
G="python tools/referee_export.py"
RUN="--engine $NEW --profile build/siege-profile --data-root $DATA"
```

### 1. QA 与预览

```sh
$G pilot --engine "$NEW" --version v3 --output runs/joint-pilot      # 52 项，含真实 Q 分叉正控
$O preview --output runs/open-schedule.json                          # 不需要引擎，写出每个计划局
python -B -m tools.loop_siege_course profile --course experiments/learning/siege-course-v4.json --engine "$NEW" --out build/siege-profile
$O freeze $RUN                                                       # 冻结四个单元，不开局。已由旧代码冻结时跳过
```

### 2. 诊断矩阵

以下用于全新的数据根。已有首 4 局的数据根按[上一节](#继续已冻结的第一个单元)执行。

```sh
$O status --data-root "$DATA"                                        # next 给出当前单元
CELL=open-matrix-v1-3000-early
$O collect --part $CELL $RUN --max-games 4                           # 先打第一个开局族
$O collect --part $CELL $RUN --max-minutes 120                       # 重复执行即续跑
$O replay  --part $CELL $RUN --branches
$O status --data-root "$DATA"
```

`stopped` 说明为什么停：`max-games`、`max-minutes` 或 `cell-decided`。按 `next` 重复，直到 `status` 为 `selected` 或 `stopped`。

### 3. 正式采集

```sh
$O freeze  --part formal $RUN                                        # 输出 home，即 $STUDY，同时登记封存日程
$O collect --part formal --split train $RUN --max-minutes 240        # 三个分区可各开一个进程
$O replay  --part formal --split train --upto 48 --branches $RUN     # 前 12 族
$O replay  --part formal --split dev   --upto 24 --branches $RUN     # 前 6 族
$G collect "$STUDY" --engine "$NEW" --cache runs/open-cache --sealed-schedule "$STUDY/open/sealed-schedule.json" --output runs/open-g
$G confirm runs/open-g --study "$STUDY"
```

`parents` 模式没有分叉，两条 `replay` 可以省略。

### 4. 质量报告与拟合

```sh
$O quality --data-root "$DATA" --collection runs/open-g --output runs/open-quality.json
$O fit --heads clone value $RUN --collection runs/open-g             # 需要另行批准，只列已通过的头
```

- `quality` 只读，全部通过时退出码为 0，否则为 3。`admission.heads` 列出每个头的全部原因。
- `fit` 会重新判定。所列的头只要有一个未通过，就一个都不开始。通过后把判定存入 `$STUDY/open/`，中断后也可以用 `training.loop fit` 继续同样的头。
- G 的拟合用[原命令](referee-value-v1.md#在-dot-上执行)，另有自己的正式检查。`--sources` 必须是 `$DATA` 里的原研究目录，因为要核对旁边的诊断单元。`inspect` 只报告 G 自己的检查，是否放行以 `quality` 为准。

| 步骤 | 输入 | 输出 |
|---|---|---|
| `preview` | 冻结表 | 上限、计划摘要，可选逐局清单 |
| `freeze` | 冻结表、引擎、预设 | `protocol.json.gz`、`pilot/order.json.gz`、开局登记。正式研究另有 `open/selection.json.gz`、`open/registration.json.gz` 和 `open/sealed-schedule.json` |
| `collect` | 已冻结的研究 | `reference/<分区>/`，格式与 `training.loop reference` 相同 |
| `replay` | 已录对局 | `pilot/replayed/` 或 `pilot/replayed-forks/` 下的证明 |
| `referee_export collect` | 正式研究、封存日程 | G 包、账本和证明 |
| `quality` | 正式研究、G 采集 | 每个头的结论和原因 |

## 数据合同

- 一场自然父局同时供 π、V、Q 和 G 使用。`recording.json.gz` 是席位数据，`evidence.json.gz` 是快照、收据、付款和分叉证据，两者逐局核对属于同一父局。
- π、V、Q 只读席位可见的数据。**G 的全局特征不进入席位模型。**
- 标签只认自然终局。到时、计分和未知原因一律未决。
- 真实 `test`、资格赛和联赛的编号只登记，不开局。
- 封存日程在第一局正式对局之前写定，只含公开的计划信息。录制封存局属于[独立的宿主](referee-sealed-host.md)，本工具没有这个入口。

## 限制

- 诊断通过不保证正式通过。16 族的样本小，未决率接近 10% 时，正式采集仍可能不达标。
- 诊断只选时限和探测时刻，不说明强弱。场景只有 `castle-push`，结论不能外推到其他开局或地图。
- 正式数据没有达到门槛时，保留全部记录并停止，不在同一研究里补开局。
- 旧 checkout 里的旧命令仍没有准入检查。用它们冻结或录制的正式研究，本版一律不接受。
- 整套来源被一起伪造时查不出来，包括同时改写归档和证明。
- 本页的命令不代表批准拟合、封存评估或合并主线。

## 版本

- `training/loop` 只改了 `experiment.py` 的准入检查，摘要变为 `5db68221…`，登记为 G 的 [`v3`](referee-export-v1.md#三个版本)。对局、奖励和门槛没有变。
- `v1`、`v2` 的登记保持原样。旧研究和旧包仍可读取，重放旧录制要用它自己的代码。
- `training/referee_data` 和 `training/referee_value` 也有改动，G 的缓存和模型编号都会变。旧缓存不会被误用。
