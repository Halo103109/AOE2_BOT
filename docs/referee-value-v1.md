# G 全局裁判 v1：离线训练、校准与只读推断

2026-12-24 · [局面价值研究](ab-value.md) · [离线流程](rl-loop-runtime.md) · [验证方案](net-validation.md)

**目前只有软件，没有训练过的裁判。** 下面的检查都用公开的合成数据，不能说明真实预测能力，也不能说明增长趋势有用。真实对局数据由[数据端](referee-export-v1.md)提供。

G 同时看到双方状态，只用于离线评估。它不接奖励、Q、在线控制或实机，也不供任何玩家控制器引用。`tests/test_referee_value.py` 会检查仓库内没有其他代码引用它。

## 要回答的问题

同样的数据划分、训练次数和随机种子下，加入 60、300、600 游戏秒的真实历史变化，是否比只看当前快照更准？

| 模型 | 用途 |
| --- | --- |
| 先验 | 只用训练集的平局比例，胜负对半 |
| 线性 | 双方标量差的加权和，系数可直接阅读，不读格子 |
| 共享席位网络 | 双方共用一个编码器，另有一个小卷积读取 12×12 格子 |

线性和共享网络各有 `snapshot`、`history` 两个版本，共四种。两个版本的输入形状、初始权重、批次顺序和更新次数相同，快照版只是把趋势列全部标为缺失。没有提前停止。

**对称性由结构保证。** 双方换序后胜负概率互换，平局概率不变。格子做翻转或旋转后预测不变。数据端的 6 个绝对坐标标量（`position.*.x`、`position.*.y`）会破坏镜像一致，默认计划对两个版本都排除它们，位置信息由格子提供。

## 输入与隔离

- 模型只接收数值、掩码、格子、格子掩码和计划中列出的 context 类别。`tick`、`hz`、采样原因、对局编号、开局族、分区、种子、哈希和标签都不进入张量。
- 清单、标签和帧由[数据端的同一套代码](referee-export-v1.md#清单只接受已登记的内容)核对。特征名、通道、引擎、规则必须与登记值完全相同，终局按引擎证据重算。任何一项不符，整个包被拒绝，不产生拟合数据。
- `relative.X` 必须等于双方 X 之差，否则拒绝，以此核验换序方向。缺失值只看掩码。
- 达到终局时刻的帧会剔除，因为它已显示结果。
- 某个 context 取值至少由两个**实际参与拟合**的训练开局族共有才进入词表，避免它变成开局编号。见[先定词表，再算数值](#先定词表再算数值)。
- 未决和无效对局没有训练标签。未决比例按开局族统计，并随每条预测给出。

**两个入口互不相通。** 默认入口只收 `purpose=data`。公开测试包须加 `--synthetic`，它只收 `purpose=fixture`，且永远不能通过门槛。

## 支持范围

训练、校准、比较、最终评估和 `Predictor` 共用 `inputs.support`，因此**评分的帧就是 `Predictor` 会作答的帧**：

| 状态 | 含义 | 计分 |
| --- | --- | --- |
| `ok` | 都在训练范围内 | 是 |
| `out-of-range` | 有数值超出训练范围，仍作答并列出字段 | 是 |
| `unsupported` | 策略、地图、规则等 context 未学过，拒答 | 否，计入覆盖缺口 |

- 报告的 `support` 给出各状态帧数、拒答原因和按开局族加权的作答比例，并按阶段、地图、对手、换边、增长、急跌、采样方式分层，各层附未决率。`scope` 列出模型认得的全部策略和地图。
- 作答比例低于计划的 `min_support`（默认 0.9），或有效开局族少于 `min_families`，门槛不通过。**一帧都答不了时不给分数，也不产生选择。**
- **有效开局族**只数自然终局对局中、获得作答的固定分钟帧所属的开局族。同一开局的换边局、被拒答的帧、事件帧和未决对局都不增加族数。四个分区用同一条规则，原因写作 `too-few-supported-openings/分区`。
- 训练分区不足时不开始拟合。校准分区不足时，在读取任何模型权重前停止。
- `inspect` 的 `support` 分别给出总族数 `families`、有作答的族数 `supported_families` 和作答比例 `share`，判定族数用其中 `scorable` 一栏，判定作答比例取整体与 `scorable` 中较低的一个。`dev` 和 `calibration` 的缺口列在 `warnings`，不列入 `holds`，**拟合前须一并查看**。
- 作答比例只统计能否作答，不说明答得准不准。

### 先定词表，再算数值

1. 只看训练分区自然终局帧的 context 取值，得到词表。剔除含未收录取值的帧后重新统计，直到不再变化。否则，某个取值可能只靠因其他原因被拒的开局族进入词表，模型却没有用它训练过。
2. 词表冻结后，只用留下的训练帧计算均值、标准差、上下限和“是否出现过”。拟合、先验和分组界线用的也是这些帧。

因此，**拒答帧的数值无论多大，都不影响其他帧的输入、支持判断和超范围判断**，相同预算下训练结果也相同。拒答帧仍计入覆盖缺口，不会重新开放。

**固定分钟与事件帧分开。** 事件前后的帧是知道后来发生了什么才选出的，会带来偏差。校准、选择和门槛只用开局帧与整分钟帧，事件帧的分数单列在 `events`。拟合目前仍使用全部帧，是否剔除事件帧须用真实数据判断。

## 封存评估

封存局在单独的包里，从训练到比较都不打开。流程见[封存包](referee-export-v1.md#封存包)：

1. `compare` 冻结选择，记下全部校准后模型的摘要。此后模型文件有变动即拒绝。
2. `authorize` 把指定的封存局永久绑定到这个选择。正式数据须先通过开发集门槛，请求中的日程须与拟合前冻结的那份逐局相同，这个选择还须持有录制许可，录制须由获准的宿主[真实完成](referee-sealed-host.md#正式授权前的核对)。宿主会重读自己的录制来核对摘要，不输出任何结果。
3. `final` 核对授权后才打开封存包，并把结果写入登记处。

**研究编号、模型、选择、授权和最终报告都含同一个 `proof`**，即[开放采集的证明](referee-export-v1.md#证明能说明什么)加上[封存日程](referee-export-v1.md#g-自己的封存日程)的摘要。同一个开放包换一份日程，编号就会改变，已有模型和选择不能沿用。因此正式数据的每个阶段都要给出 `--collection`。没有记录 `proof` 的旧模型、旧选择和旧授权会报 `older …`，须重新拟合，不会自动补上。

重复执行 `final` 会直接返回登记处里的结果，不再读封存数据，换结果目录也一样。别的选择在任何目录下都会被拒绝。登记处不能放在结果目录内。

## 在 Dot 上执行

环境需要 Python 3.11 以上、NumPy 和 PyTorch。训练命令须带 `--confirm-training`，**不要在 VPS 上执行**。

先做最小验收，它只用合成数据：

```bash
python -m unittest tests.test_referee_value
AOE2_REFEREE_TRAINING_TESTS=1 python -m unittest tests.test_referee_value_model
```

第二条包含真实优化器运行，核对重复训练一致、中断恢复一致、损失下降、校准不变差、最终评估不改选择、复制结果目录不能换选择重评，未见策略全部拒答时不给分数，以及拒答开局族的极端数值不改变任何权重。也可单独运行 `python -m tools.referee_value acceptance 新目录 --confirm-training`，`"ok": true` 为通过，它不含最后一项。

再核对真实导出能否交接。此步只读文件，不训练，也不需要 PyTorch。`handoff` 也接受[试点](referee-export-v1.md#整套采集的试点)的输出目录，用来核对日程绑定：

```bash
python tools/referee_export.py accept --engine ../AOE2_sim-evidence --output runs/referee-accept --long
python -m tools.referee_value handoff runs/referee-accept --output runs/referee-handoff
```

`handoff` 读取真实包，确认样本不足时拒绝拟合，再把超时改标为胜、会话摘要清零、结束 tick 移动、列名换成未登记字段、特征 schema 或引擎提交改错，确认导出端、读取端和训练入口都拒绝。全程监视封存包，数据文件打开次数必须为 0。

拿到足量真实数据包后：

1. 运行 `python -m tools.referee_value inspect PACKAGE --collection COLLECTION --sources STUDY`。此步不训练，列出覆盖、趋势字段、`holds` 和[正式准备报告](#正式拟合前的准备报告)。`COLLECTION` 是[整套采集](referee-export-v1.md#整套赛程采集)的目录，`PACKAGE` 是其中的 `package/`，`STUDY` 是原研究目录或其完整副本。`inspect`、`fit`、`authorize` 会重读全部录制文件，不给 `--sources` 就不具备正式资格。
2. 核对 [plan-v2.json](../training/referee_value/plan-v2.json)。`analysis` 指定分组用的增长和军势字段，默认为 300 秒资产变化和 60 秒军队存活价值变化。需要改动时另存一份，并在查看任何模型结果前冻结。
3. 再次运行 `inspect --plan PLAN`，直到 `formal.ready` 为真。
4. 依次执行：

```bash
python -m tools.referee_value fit PACKAGE --collection COLLECTION --sources STUDY --plan PLAN --confirm-training
python -m tools.referee_value calibrate PACKAGE --collection COLLECTION --plan PLAN
python -m tools.referee_value compare PACKAGE --collection COLLECTION --plan PLAN
python -m tools.referee_value registry REGISTRY    # 只建一次，长期保留
python -m tools.referee_value authorize PACKAGE --collection COLLECTION --sources STUDY --plan PLAN --registry REGISTRY --holdout REQUEST.json
python tools/referee_export.py export --engine ENGINE --request REQUEST.json --output SEALED_PACKAGE --registry REGISTRY
python -m tools.referee_value final PACKAGE --collection COLLECTION --plan PLAN --registry REGISTRY --holdout SEALED_PACKAGE
python -m tools.referee_value predict PACKAGE --collection COLLECTION --plan PLAN --input OTHER --split dev --output 预测.json.gz
```

默认结果目录为数据根目录下的 `training/referee-value`，可用 `--out` 指定。登记处默认为同级的 `training/referee-registry`。中断后重跑 `fit` 会从最近检查点继续。计划、数据包、模块源码或 PyTorch 版本变化后，旧检查点不能续用。

### 正式拟合前的准备报告

`holds` 只说明拟合能否运行。正式拟合还要求 `inspect` 的 `formal.reasons` 为空，否则 `fit` 拒绝开始：

| 原因 | 含义 |
| --- | --- |
| `no-collection-proof`、`collection/…` | 没有给出采集目录，或冻结赛程不完整。`collection/sources-not-read` 表示没有重读录制文件 |
| `too-few-supported-openings/dev` 等 | 任一开放分区的有效开局族、作答比例或未决率不达标。dev 和 calibration 的缺口在这里不再只是警告 |
| `outdated-package/producer`、`outdated-package/engine` 等 | 当前代码以后导出的封存包不可能与这个开放包配套。`fit` 的提示会说明该[重新导出](referee-export-v1.md#代码更新后重新导出)还是换用原代码，各字段见[宿主文档](referee-sealed-host.md#开放包须与当前代码配套) |
| `no-frozen-sealed-schedule`、`too-few-planned-openings/test` | 没有预先冻结 G 的封存日程，或族数不够 |
| `pilot-plan-never-fits` | 采集自诊断计划（`purpose: reference-pilot`）。无论规模多大都不能拟合 |

**[正式开放研究](rl-open-study.md)还多一层检查。** `fit` 在第一次更新前核对注册、诊断选格和 G 自己的准入判定，不通过就报 `never selected`、`not registered` 或 `fit held: referee`。`STUDY` 须是原数据根里的研究目录，旁边要有诊断单元，单独的副本不够。其他研究不受影响。`authorize` 和[录制许可](referee-sealed-host.md#正式开放研究还须获准)也做同样的核对，完整顺序见[唯一路径](rl-open-study.md#从诊断到封存的唯一路径)。

`formal.versions` 列出包与当前代码的 producer 摘要、改动过的文件、两边的 build，以及模型代码摘要。旧包仍可 `inspect`，只是不能开始新的正式拟合。

报告还列出每个分区的门槛与实际值、已知和未知控制器各涉及多少开局族、各历史窗口被多少开局族观察到、赛程各状态的局数，以及 π/V/Q 各头按自己的门槛是否够数。**G 与 π/V/Q 的资格互不替代。** 报告不含评分或胜率。门槛数值没有改动，合成数据不受此限制，也永远不会是正式数据。

## 怎样判定

- **统计单位是开局族。** 每个开局族权重相同，族内各局相同，局内各帧相同。区间由整族重抽样得到。
- 每个模型只用 `calibration` 拟合一个温度。`compare` 只看 `dev`，报告 Brier、对数损失、分档可靠性，以及地图、阶段、对手、换边、双方增长差距和军势急跌的分组结果。
- 增长差距以训练集中位数划分，军势急跌以训练集最低一成且确有下降划分，两者都在看到开发集前冻结。
- 只有对数损失和 Brier 的配对区间都低于 0，才判定一方更好。历史版未胜出就选快照版，共享网络未胜出就选线性模型。
- 默认门槛是训练 100 个、其余分区各 40 个开局族，未决不超过 10%，校准误差不超过 0.1，并且优于先验。作答比例不低于 0.9。这些是起始值，尚无真实数据支持，应在 `fit` 前按样本方差调整。
- 合成数据永远不能通过门槛。

## 预测输出

状态见[支持范围](#支持范围)。`unsupported` 不给概率。

引擎、规则、数据端版本或特征清单与训练时不同，整个包会被拒绝。未见过的控制器版本按 `unsupported` 处理。每条预测另附归一化熵、不同种子间的胜率差、是否校准、该阶段训练对局的未决比例，以及 `draw_supported`：

- `true`：实际参与拟合的帧里有自然平局。
- `false`：没有，平局概率不可作为依据。只出现在被拒答开局族里的平局不算。
- `null`：旧模型没有记录这一项，按未知处理。

`proof_bound` 说明模型是否绑定了冻结的采集证明：`true` 为已绑定，`false` 为公开测试数据等没有证明的模型，`null` 为没有记录这一项的旧模型。

## 已知限制

- 模型端无法从单帧核实趋势数值是否算对，只检查窗口是否可能存在。数值重算由数据端负责。
- 数据整体读入内存。按 985 个特征、16 个通道计算，每帧常驻约 33 KB，一万帧约 330 MB，加载和计算缩放时的峰值会高出数倍。
- 985 个特征下，共享网络约有 7.8 万个参数，而独立样本只有开局族数量那么多，过拟合风险高，须以开发集为准。
- 首版只支持公开陆图 1v1。
- 帧按分钟采样，相邻帧高度相关。以后若要接入每 15 秒一次的决策，需要另外的因果样本接口，本版没有提供。
