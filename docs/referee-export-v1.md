# G 全局裁判数据导出

把公开陆图 1v1 的真实录制逐帧重放，导出双方的全局状态、过去 1/5/10 分钟的变化，以及单独存放的真实终局。只供离线训练、校准和只读推断。本模块不训练，不接奖励、Q 或实机。

实现在 [`training/referee_data/`](../training/referee_data/)，入口是 [`tools/referee_export.py`](../tools/referee_export.py)。### 三个版本

| | `v1` | `v2` | `v3` |
|---|---|---|---|
| AOE2_sim | `85603a49` | `a4d23fc2` / tree `6feb0a1a` | 同 `v2` |
| 包 schema | `aoe2.referee.v1` | `aoe2.referee.v2` | `aoe2.referee.v3` |
| 对局的 producer | 录制时的任意 build，重放时须与当前相同 | 只接受登记的 `sim`、`training/loop`、`siege` 摘要。`training/loop` 为 `fc0b8b75…`（PR79、PR83） | 同左，`training/loop` 为当前代码 `5db68221…` |
| 选用方式 | 默认。计划没有 `engine` 字段，或写明 `85603a49` | 计划写明 `a4d23fc2`，且由上述代码录制。单独的请求写 `"version": "v2"` | 计划写明 `a4d23fc2`，由当前代码录制。单独的请求写 `"version": "v3"` |

- 985 项特征、输入 schema、趋势窗口、掩码、规则和默认开局表三版相同。**引擎内核或 producer 不同，所以包、缓存、模型和授权互不通用。**
- `v3` 与 `v2` 的对局规则相同，只多了[正式研究的准入检查](rl-open-study.md#执行入口的准入)。`v2` 的包仍可读取和核对，但重放 `v2` 录制要用 `52e5426e` 的代码，本版会报 `producer_not_registered`。
- 登记值在 [`schema.py`](../training/referee_data/schema.py) 的 `V2`、`V3`。改动 `training/loop` 后必须有意新增一版，否则测试失败，研究报 `study_of_an_unregistered_producer`。
- `accept`、`pilot` 用 `--version v3` 选择当前版。Dot 已在真实对局上运行 `v2`：`accept` 37/37，`pilot` 52/52，见 [PR83 验收](https://github.com/Halo103109/AOE2_BOT/pull/83#issuecomment-8048949937)。`v3` 的 `pilot` 已在 `66c0c2be` 上通过 52/52，见 [PR88 验收](https://github.com/Halo103109/AOE2_BOT/pull/88#issuecomment-8050503669)。**与封存宿主组合后的版本还没有在真实对局上运行。**

**当前状态：** 逐局身份、重复诊断、可复核证明和封存绑定已由 Dot 在 PR79 的提交上用真实对局核对，两版 `accept` 各 37/37，见 [PR79 实证](https://github.com/Halo103109/AOE2_BOT/pull/79#issuecomment-8047772277)。之后新增的 [Q 正控](#v2-联合试点)也已在 `v2` 上通过。组合版的导出代码又有变化，需要重跑 `pilot --version v3`。

清单比初版多了 `input_schema`、`seal` 和每局的 `end_tick`，**初版导出的包要重新导出**。录制本身和 985 项特征没有变，已有录制可以直接再用。

## 使用

`export` 和 `accept` 会真实运行模拟器，只在 Dot 上执行。`verify` 只读文件。

```sh
unset GIT_EDITOR   # 引擎核验拒绝继承的 GIT_* 变量
python tools/referee_export.py accept --engine ../AOE2_sim-evidence --output runs/referee-accept --long
python tools/referee_export.py export --engine ../AOE2_sim-evidence --request request.json --output runs/referee-v1
python tools/referee_export.py verify runs/referee-v1
```

`--engine` 是 [sim-evidence](sim-evidence.md) 规定的独立干净普通 clone，提交须是[该版本](#三个版本)登记的那一个。输出目录必须不存在，且在引擎检出之外。退出码：0 成功，1 不一致或验收失败，2 输入无效，3 前置条件不足。

正式数据用下面的[整套赛程采集](#整套赛程采集)生成请求和包。单独的请求由可信宿主填写，路径相对于请求文件：

```json
{"schema": "aoe2.referee.export-request.v1", "salt": "<实验盐>", "fixture": false,
 "items": [{"recording": "game.json", "sha256": "<快照摘要>", "family": "opening-9100"}]}
```

`recording` 是 `Runner.snapshot()` 的封存 JSON，或归档里的 `evidence.json.gz`。`sha256` 始终是快照自身的摘要。

对局较多时加 `--cache 目录`，改为[分批重放](#分批与恢复)，产出的包逐字节相同。

一次导出要么整包成功，要么不留文件。`verify` 传入多个包时，还会检查它们能否一起使用。

## 整套赛程采集

`collect` 把一个冻结研究的 train、dev、calibration 参考局整套交给 G。它只读研究目录，不改录制、动作、账本或终局。**一场自然父局同时供 π/V 和 G 使用，G 只在离线裁判侧读取。**

```sh
STUDY=.../rl-loop/<研究名>-<编号>          # 含 protocol.json.gz 的目录
python tools/referee_export.py sealed-schedule $STUDY --families 40 --output runs/g-sealed.json
python tools/referee_export.py audit $STUDY --cache runs/g-cache
python tools/referee_export.py collect $STUDY --engine ../AOE2_sim-evidence --cache runs/g-cache \
    --sealed-schedule runs/g-sealed.json --output runs/g-collection
python tools/referee_export.py confirm runs/g-collection --study $STUDY
```

`audit`、`confirm`、`sealed-schedule` 只读文件，不运行模拟器。`collect` 真实重放，只在 Dot 上执行。`audit --output 文件` 写出完整诊断，每个计划局一行，含重复、失败和未决。

### 分母来自冻结协议

计划局由冻结协议用研究自己的赛程函数重新推导，与实际录了什么无关。每个计划局占一行：

| 状态 | 含义 | 是否阻止正式资格 |
|---|---|---|
| `verified` | 录制与计划一致，且已在固定引擎上严格重放 | 否 |
| `recorded` | 录制与计划一致，尚未严格重放 | 是 |
| `refused` | 严格重放拒绝，附原因 | 是 |
| `missing`、`failed` | 没有录制，或只有失败记录 | 是 |
| `invalid` | 任一归档文件缺失或损坏，或[逐局身份](#逐局身份)与计划不符，或[席位数据](#席位数据属于同一父局)不属于这一局，或不是自然父局，或记录的终局与重放不同 | 是 |
| `repeated` | 与另一计划局每一步的命令、收据和状态都相同，或是同一份录制 | 是 |
| `conflict` | 过程不同却到达同一最终世界，或同一开局出现在两个族 | 是 |
| `outside` | 冻结的场景本身不是公开陆图双人局，例如 2v2 | 否，单独计数 |

- 赛程或结果文件与协议不符、分区未录完、出现计划外的对局目录，也阻止正式资格。
- 未决局照常收录并计数，不因结果被剔除。镜像局不增加开局族，分叉局不收。
- **重复和冲突的对局全部留在分母里，双方都不进包**，不保留其中一局，也不增加族或权重。每行的 `twins` 指出与哪一局重复，`counts` 的 `recorded` 和 `histories` 分别是录制数和真正不同的历史数。
- 出现重复时应另立计划，事先选定确实不同的控制器或时间窗口，也可以只固定一个已知对手。不要看过结果再挑种子或删对手。
- `--partial` 可用现有对局导出子集供诊断。没有任何可用对局时拒绝（`no_usable_game`）。账本会写明缺口，**永远不具备正式资格**。
- `--fixture` 只收合成研究，同样没有正式资格。

### 逐局身份

计划局与录制比较的是**引擎实际采用的完整配置**，不只是场景里写明的字段：默认资源、时代、人口上限、文明、出生距离、旋转、时限、决策间隔、规则、开局表、种子、镜像、双方控制器、周期、来源和 build。

- 省略默认值与明写同一默认值等价，例如 `stock` 不写和写成 `[200, 200, 100, 150]`。其他取值一律是另一个任务，原因会列出不同的字段，如 `config.stock`。
- 默认值登记在 [`tasks.py`](../training/referee_data/tasks.py)。`collect` 在重放前让固定引擎自己展开全部计划配置，不一致就拒绝（`engine_defaults_differ`）。

### 席位数据属于同一父局

`recording.json.gz` 是给 π、V、Q 的数据行。摘要一致只说明文件没换，不说明里面是谁的数据。`audit`、`collect`（包括复用缓存时）和 `confirm --study` 都由 [`seats.py`](../training/referee_data/seats.py) 逐局核对：

- 父局的决策逐步对上快照指令带里的摘要，再由这些决策重建 `value` 和 `clone` 的每一行。
- 审计里的对局、席位、族、种子、分区、来源、终局、停止时刻、快照收据、续打摘要和控制器都必须是这一局的。
- Q 分叉须与证据、探测记录、父局当时的观测、菜单和决策编号一致。每个计划探测点恰好交代一次。没有分叉可以接受，但不能把已到达的探测写成未到达。
- 计划没有 Q 的分区不能出现 Q。缺少的数据不补。
- 两席标签必须由录制的终局原因推出，并与 G 重放得到的引擎原因相同。计分、到时和未知原因一律未决。

换成另一局、另一镜像或另一分区的录制，该局标为 `invalid`，原因列出不同的字段。没有 `ending` 的旧录制同样是 `invalid`，不从显示的胜负猜测原因，只能由原引擎和原代码重新核验。

### 证明能说明什么

产出目录含 `protocol.json.gz`、`ledger.json`、`request.json`、`package/`，以及可选的 `sealed-schedule.json`。账本只是陈述，不是证据，`confirm` 每次重新核对：

| 核对内容 | 只有采集目录 | 加上 `--study` |
|---|---|---|
| 从协议重新推导赛程，逐行比对账本 | 是 | 是 |
| 请求与 `verified` 各行一致 | 是 | 是 |
| 包内四个文件的摘要和每一行，终局按标签证据重算 | 是 | 是 |
| 每局的 `summary`、`recording`、`evidence` 完整可读，配置、轨迹、终局、席位数据与账本一致 | **否** | 是 |
| 分区赛程、结果文件和各头计数与账本一致 | **否** | 是 |

- 不给 `--study` 时结论带有 `sources-not-read`，不具备正式资格。
- `--study` 可以是原目录，也可以是同名的完整副本，须含 `protocol.json.gz` 和 `reference/` 下的 `train`、`dev`、`calibration`。不需要也不应复制 `test`。
- `confirm` 不重放，只核对录制与重放结果是否一致。重放由 `collect` 完成。
- **协议、录制、账本和包被一起伪造时查不出来。**
- 报告里的 `proof` 由协议、账本和封存日程的内容摘要组成，与路径无关。模型、选择、授权和最终报告都绑定它。
- 采集账本现为 `collection.v3`。`collection.v2` 只能当诊断读，带有 `older-ledger-without-seat-check`，且不能加 `--study`。更早的拒绝。两者都要重新采集才有资格。

### 分批与恢复

- 每个工作进程重放 `--batch` 局，默认 8。每局完成后立即原子写入 `--cache`，之后不再改动。
- 进程被杀、超时或某局被拒，已完成的局都保留。重跑同一命令只重放剩下的局。被拒的局会记下原因，并在下次重试。
- 缓存名由录制摘要、族、盐、版本、固定引擎、规则、特征 schema、导出代码和 `training/loop` 源码共同决定。**`training/referee_data/` 或 `training/loop/` 任何源码改动都会使缓存失效，需要重新重放。**
- 损坏的缓存文件会报 `cache_damaged/文件名`，不自动覆盖。查明原因后手动移走再重跑。
- 合并时每次只读入一局的帧。标签、事件和清单全部留在内存，数量很小。
- 报告中的 `budget` 给出重放与复用局数、缓存和包的大小、最大单局、剩余磁盘和工作进程的内存峰值。`--max-cache-mb` 在下一批开始前检查，超过即停，可继续。

### 代码更新后重新导出

包的 `producer` 是 `training/referee_data/*.py` 的内容摘要。这些文件改动后，旧包仍可读取、`verify` 和 `confirm`，编号和证明不变，但**不能再用于新的正式拟合或录制许可**，因为以后导出的封存包会带新的 `producer`，两者配不上。用当前代码从同一批原始录制再采集一次：

```sh
python tools/referee_export.py collect $STUDY --engine ../AOE2_sim-evidence --cache runs/g-cache \
    --sealed-schedule runs/g-sealed.json --output runs/g-collection-new
python tools/referee_export.py confirm runs/g-collection-new --study $STUDY
python -m tools.referee_value inspect runs/g-collection-new/package --collection runs/g-collection-new --sources $STUDY
```

- **录制不用重打，日程文件不变。** 输出必须是新目录，旧采集原样保留。
- 可以沿用同一个缓存目录。缓存名含导出代码的摘要，旧条目不会复用也不会改动，首次会全部重放一遍。
- 数据行没有变化时，新旧包的三个数据文件相同，只有 `producer` 和包编号不同，`proof` 中的 `collection` 随之改变。
- 模型须用新包重新拟合。不要手工改写旧包的 `producer`。
- `training/loop` 改动后此法无效，严格重放会报 `original_engine_required`。
- 日程若已被旧包的许可占用，工具不会收回，须由人决定后续处理。

### G 自己的封存日程

原 π/V/Q 的 `test` 用的是未见对手，G 对没学过的控制器一律拒答，所以两者不能共用。

`sealed-schedule` 在拟合前选定 G 的域内测试：**已见控制器，全新开局族**，与该数据根下所有已登记的开局不重叠。`jobs` 为每局保存任务摘要、完整任务（镜像、席位、双方）和应有的[逐局身份](#逐局身份)。换日程就是另一个研究，旧模型、选择和授权都不能沿用。旧版（v1）日程没有逐局身份，会被拒绝，须重新生成。文件另列原 `test` 的控制器和开局族，只用于检查 G 是否拒答，不计入 G 的成绩。这一步不录制，也不打开任何对局。

以后真正做封存评估时：

1. 模型端 `compare` 冻结选择后，由可信宿主[按录制许可录制](referee-sealed-host.md)日程中的对局。
2. `sealed-request STUDY --sealed-schedule FILE --recordings MAP.json --registry ROOT --output REQUEST.json` 生成封存请求。缺局、多局、重复，或声明的身份不属于该任务，都拒绝。此步不接触录制文件，也不检查它是否存在。
3. 之后按[封存包](#封存包)授权和导出。授权后，导出进程才打开录制，逐局核对真实配置是否就是所声明的任务，不符即拒绝（`sealed_identity_mismatch`）。

**宿主交接：** 入口是 `tools/referee_sealed_host.py`，每份日程都须由用户先批准。至今没有录制过真实封存局，手写测试不是真实封存结果。宿主在该版本的固定引擎和同一 build 上，用冻结研究的对手池、`period`、`book` 和 `rules`，对每个 `jobs[i].job` 执行 `training.loop.games.play(pool, job, period=…, book=…, rules=…)`，保存 `evidence.snapshot`，再写出：

```json
{"<任务摘要>": {"recording": "<绝对路径>", "sha256": "<快照摘要>", "identity": "<身份摘要>"}}
```

`sha256` 和 `identity` 由 `tasks.declaration(snapshot)` 给出，须取自该局实际的快照，不能从日程抄写。宿主不得透露终局。

封存局不进缓存，也不在 `audit`、`collect` 的读取范围内。

## 收哪些录制

| 要求 | 不满足时的原因 |
|---|---|
| 录制时的引擎和 `training/loop` 源码与当前完全相同 | `original_engine_required` |
| 每一帧、双方控制器记忆、收据和会话校验都能重放一致 | `replay_diverged` |
| `source=sim`，没有诊断控制器 | `wrong_source`、`diagnostic_controller` |
| 公开开阔陆图、两名对立玩家、公开参考规则 | `land_map_required`、`two_players_required`、`public_reference_rules_required` 等 |
| 没有外交、援助、目标点或奇观胜利 | `unsupported_match_system` |
| 普通请求里没有 `test` 分区的族 | `sealed_test_partition` |

- 用旧 `sim` 子模块（`472b7a85`）录的对局会被拒绝，要在固定引擎上重新录制。旧录制缺少的全局历史不会从终局反推。
- `test` 分区只凭请求里的族名和盐就能判定，拒绝发生在打开、读取录制之前。封存数据要另走[封存包](#封存包)。
- 命令行只支持 `base`、`fixed`、`hold` 控制器。网络和外部脚本要由已加载可信策略的宿主调用 `replay.extract(..., bindings=...)`，否则返回 `controller_binding_required`。
- `fixture: true` 用于验收小场景，只收 `source=synthetic`。这种包标为 `purpose=fixture`，不能与真实数据混用，也不应拿去拟合。

## 包内文件

| 文件 | 内容 |
|---|---|
| `manifest.json` | 特征名和单位、网格通道、引擎/规则/控制器/生产代码摘要、族与分区、每局录制摘要、文件摘要 |
| `frames.jsonl.gz` | 每帧双方特征、网格和开局前已知的 `context` |
| `labels.jsonl.gz` | 每局每个视角的终局、原因、结束 tick 和证据 |
| `events.jsonl.gz` | 事件的真实 tick、前后帧和覆盖窗口，仅供审计 |

模型输入只有 `values`、`mask`、`grid`、`grid_mask` 和 `context`。`match_id`、`family`、`split`、`tick`、`sample_reason`、`side` 是身份或审计信息。尤其是 `event_before:*` 说明随后会发生什么，不能作为特征。

### 清单只接受已登记的内容

写包、`verify` 和模型读取用同一套检查（`package.manifest`、`labels`、`frames`）。以下各项必须与登记值完全相同，不靠敏感词名单：

- 特征名及顺序、单位、网格通道与布局、窗口、`feature_schema`、`input_schema`（输入字段、context 字段和掩码含义）
- 引擎提交、tree、内核，规则指纹，生产模块。各局的引擎 build 必须与清单一致
- 清单、对局、帧、标签、context 的字段集合。多一个或少一个都拒绝

每帧还要核对：规则与控制器在清单中有登记，context 在同一局内不变，趋势的掩码不超过已进行的时长。

## 特征

`feature_names` 共 985 项，顺序以清单为准：

- **当前值**：库存、携带资源、人口、时代、科技、单位数量与存活价值、建筑数量与耐久、生产队列、位置和地图控制。
- **累计流量** `ledger.*`、`paid_for.*`、`finished.*`、`lost.*`、`damage_taken.*`：采集、交付、付款、退款、中断、交易、完工和损失各自单列。
- **相对值** `relative.*`：本方减对方。
- **趋势** `per_s_60/300/600.*`：与窗口之前最近一个真实状态的差，除以真实经过的秒数。相对值也有趋势。

数值都是原始单位，不做缩放，单位见 `feature_units`。价格取公开规则的标价总和，存活价值再乘剩余生命比例。

每一帧都核对两条账：开局库存加减各项来源必须等于当前库存；按用途归类的付款必须等于引擎的总付款。对不上就拒绝整份录制。

`mask=0` 表示不可知，对应的 0.0 只是占位。历史不足一个窗口，或最近的旧状态比窗口早 30 秒以上，趋势都标为不可知。

网格为 `[通道][行 y][列 x]`，共 16 个通道，`grid_mask` 形状相同。双方使用同一套绝对地形坐标，不做翻转。交换 `players` 和 `context.players` 的顺序就是交换双方。

## 采样

- 开局一帧，之后每游戏分钟取第一个到达该时刻的真实步边界，记录实际 tick。一步跨过的整分钟不补，列入 `missed_minutes`。
- 升时代、城镇中心或生产建筑被毁、大规模交战，另取事件前后最近的边界。交战指相邻不超过 30 秒的战斗阵亡，双方损失标价合计至少 500。
- 对局结束时的状态不作为帧。事件恰好结束对局时，`after_tick` 为空。
- 强制分叉的录制只保留干预之后的帧，之前的状态属于父局。
- `frame_weight` 让每个开局族的总权重为 1，先均分给各局，再均分给各帧。多采的事件帧不会增加开局的权重。

## 终局

| outcome | 含义 |
|---|---|
| `win` / `loss` / `draw` | 征服、全灭或认输的自然结果 |
| `unresolved` | `time_limit`、`time_limit_score`、`time_limit_draw` 或 `recording_truncated` |
| `invalid` | 引擎没有给出可核实的原因 |

标签不直接采信。每次写入和读取都用证据里的引擎状态、胜方、原因重算两席结果，并核对：

- 证据的 `session`、`world` 和 `end_tick` 与清单中该局的记录相同
- 到时类结局的结束 tick 正好等于时限，且与规则的到时处理一致；自然结局的原因符合胜利模式
- 两席证据相同，胜方确实是这两席之一

**这能查出互相矛盾的改动，例如把超时改标为征服。若标签、证据、清单和各项摘要被一起编造，则查不出来。** 恰好发生在时限 tick 的结局也无法仅凭 tick 区分。

到时计分的胜方和到时判和都不算胜负，原始状态留在 `evidence`。训练终局时只用前三种。

## 分区

沿用 `training/loop/splits.py`：族和种子一一对应，同族只在一个分区。另外用开局位置生成 `opening` 摘要，镜像和换边得到同一个值。同一开局出现在两个族、同一录制或同一终局重复出现，整包拒绝。

## 封存包

`test` 分区只能单独成包。同一个包里混有封存局和开放局时，只读清单就会拒绝，不打开数据文件。

- 请求加上 `"seal": "<登记处 id>"` 即为封存请求，其中只能有 `test` 族。
- `fixture: true` 的公开小场景可直接导出封存包，用于检验流程。
- **真实封存局须先有授权。** 请求须带冻结日程 `schedule`，每项注明 `task`。用 `--registry` 指定登记处，它必须已把这批录制授权给一个冻结的选择，且录制、任务和日程完全一致。这个选择须持有同一日程的录制许可，录制须由许可写明的宿主[真实完成](referee-sealed-host.md#正式授权前的核对)。没有日程或没有许可的旧授权不能使用（`older_receipt_without_frozen_schedule`、`older_receipt_without_recording_permit`）。否则在打开录制之前返回 `sealed_test_partition`。
- 封存包的导出报告不含终局和事件。发布后 `verify` 拒绝读取其内容。

登记处（[`registry.py`](../training/referee_data/registry.py)）是独立于结果目录的持久文件夹，保存授权、占用和最终结果，只增不改：

| 情况 | 结果 |
|---|---|
| 同一选择再次授权或恢复 | 允许，内容必须相同 |
| 另一个选择使用同一录制、族、会话、世界或开局 | 拒绝，与结果目录无关 |
| 同一批局重新打包、拆分或改名 | 拒绝 |
| 登记处被移动或复制到别处，或另建一个新的 | 拒绝，封存包只认原登记处 |

**它防误用，不防作弊。** 复制整台机器、改写登记处文件或重造封存包都能绕过，本地文件做不到更多。正式评估应只保留一个登记处，由可信宿主保管。

## Dot 验收

```sh
unset GIT_EDITOR
python tools/referee_export.py accept --engine ../AOE2_sim-evidence --output runs/referee-accept --long
AOE2_SIM_EVIDENCE_ROOT=/path/to/pinned/AOE2_sim python -B -m unittest -v tests.test_referee_export_engine
```

两条命令做同样的检查，任选其一。状态为 `PASSED` 才算通过：

1. 录制公开短局及镜像、一局最长 30 分钟的公开长局、五个小场景，和一个充当封存局的公开小场景。
2. 短局和小场景分别在有、无测量时各跑一遍，快照必须相同。这证明测量没有影响双方的输入、菜单、决策或世界。
3. 录制时直接测得的帧、标签和事件，与导出时重放得到的逐项相同。两次导出的文件逐字节相同。
4. 检查真实征服胜负、到时、到时计分、到时判和，以及毁城、交战、升时代事件和 10 分钟增长。
5. 摘要错误、换族、来源错误、篡改后重新封存、封存分区、没有授权的真实封存请求都必须被拒绝。
6. 封存小场景单独成包，两次导出相同，报告不含终局，发布后不能再读。

带 `--long` 共 39 项。输出目录随后交给模型端的 `handoff` 检查，见 [G 裁判模型](referee-value-v1.md#在-dot-上执行)。

公开长局可能打到时限，因此不预设它的胜负。同归于尽的自然平局只有纯逻辑测试。

### 整套采集的试点

```sh
python tools/referee_export.py pilot --engine ../AOE2_sim-evidence --output runs/referee-pilot
AOE2_SIM_EVIDENCE_ROOT=/path/to/pinned/AOE2_sim python -B -m unittest -v tests.test_referee_collection_engine
```

任选其一，共 39 项。以下是 `v1`，`v2` 和 `v3` 见[后文](#v2-联合试点)。它真实录制两个公开研究的四分钟对局，两者的计划都在录制前写定：

| 研究 | 计划 | 应有结果 |
|---|---|---|
| `single` | 只固定一个已知对手 `pressure`，12 局 | 完整成包 |
| `repeated` | 原试点原样保留，`pressure` 和 `economy` 各 12 局 | 24 局录制只有 12 种历史，全部标为重复，整套和 `--partial` 都拒绝。诊断写入 `repeated-diagnosis.json` |

`single` 会中途停一次再续录，然后分批采集，在第一批后停下、续跑。检查内容：

- 分批与一次性导出的四个文件逐字节相同，重复采集不再重放且证明相同，研究目录逐文件不变。
- 同种子、同控制器但开局资源为 `[740, 320, 200, 100]` 的真实录制被拒绝，明写默认资源的真实录制被接受。
- 改终局、改请求摘要、截断帧文件、删除任一归档文件，都不能通过 `confirm`。
- 封存日程的重复、错任务、互换和缺局都被拒绝。只用公开元数据，不录制封存局。

再用模型端核对绑定，共 14 项，不训练，也不需要 PyTorch：

```sh
python -m tools.referee_value handoff runs/referee-pilot --output runs/referee-pilot-handoff
```

它确认换一份合法日程就是另一个研究、授权前不能导出、没有许可的虚构录制不能授权、拒绝不占用封存局。其中的选择是替身，登记处是临时的。

对局都会到时结束，**只证明流程，不提供训练标签**。

### v2 联合试点

```sh
python tools/referee_export.py pilot --engine "$NEW" --version v3 --output runs/joint-pilot
python -m tools.referee_value handoff runs/joint-pilot --output runs/joint-pilot-handoff
```

共 52 项，两个研究都按引擎的原始顺序写明 `rules` 和 `book`：

| 研究 | 计划 | 用途 |
|---|---|---|
| `joint` | 12 局四分钟，60 秒探测 | 完整流程。此时测量席通常只有一个合法动作，**零分叉是合法结果**，须写明 `no-alternative` |
| `forks` | 24 局六秒，双方自带射箭场、房屋和资源，开局即探测 | Q 正控。两个测量席各半，train 和 dev 共 16 个父局，计划 48 个分叉 |

`joint` 除 `single` 的检查外还确认：

- 首个训练局由官方重放证明父局和它的全部分叉，G 读取的是同一份录制，分叉数相同。
- 没有分叉的探测都写明原因。
- 两个镜像互换席位数据，且所有摘要都改成一致时，仍被拒绝。
- 同一批录制不能按 `v1` 导出。

`forks` 确认：

- 每个计划探测都是真实分叉，每个父局和分叉都由官方重放证明，G 读取的正是这些父局。
- 每个分支都有被接受的命令和真实付款，两个席位都有付款不同的分支。
- 六秒到时，**全部未决，不产生可比组和标签**。
- 互换镜像，或改写一个分支的付款并补齐所有摘要，都被拒绝。

加入 `forks` 的原因：Dot 首跑 `pilot --version v2` 得到 39/40，旧检查要求四分钟研究必有分叉，而真实菜单当时没有备选。正控的开局、编号和探测时刻在录制前写定，48 个备选只在引擎第 0 拍核对过，**付款和重放仍待 Dot 实跑**。

到时结束的局两边都是未决。长局见[参考试点](rl-reference-pilot.md#与-g-共用同一父局)。

轻量检查不需要引擎：

```sh
python -B -m unittest -v tests.test_referee_export tests.test_referee_collection tests.test_referee_seats
```
