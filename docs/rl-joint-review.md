# 四网络独立只读验收与同底座消融

[登记](../joint_review/plan.py) · [模型交接](../joint_review/sources.py) · [席位评分](../joint_review/visible.py) · [事后裁判](../joint_review/referee.py) · [公开测试](../tests/test_joint_review.py)

**当前能回答的问题**是同一份已验收的开发轨迹上，冻结的策略选了什么，V 对该席结局估得多准，Q 能否排对实际试过的分支，以及 G 在相同时刻多看全局后误差如何变化。程序不接管游戏，不产生训练样本、奖励、执行许可或晋级决定。开发区已经被看过，所有结果仅供探索。

## 先核对已有入口

在 main `f162701` 上复查了下列接口。π 探索使用独立协议。本入口不导入探索代码，也不改动任何冻结源码树。

| 入口 | 可复用的材料 | 边界 |
| --- | --- | --- |
| [#28/#32 单头交接](../tools/loop_handoff.py)、[训练闭环](../training/loop/experiment.py) | 沿用最终轮、模型、评估、数据索引和各头角色分别绑定的原则，使用原生 `predict.Frozen`。完整 heads-out 还按原工具核对 clone 的菜单对照和 gate、V 的校准集、Q 的分区与分叉支持 | `learner.combine` 组装同研究的模块，`_assess` 会写入报告，均不用于此处。旧的汇总向量网络、PPO critic、裸权重、支撑不足的 support 文件不能替换独立模型 |
| [#78 的数据合同](../training/referee_data/seats.py)、[continuity](../continuity/source.py) | `Prefix(..., 'evaluate', 8).review` 核验正式登记、顺序、任务、两个席位的结局来源、回放凭证、快照和分叉。按同一父局重新读取并比对整条记录 | 保留历史 v2 的来源，只在目标 v4 开放 dev 推理。不得混入历史轨迹、试点、其他前缀、测试或封存局 |
| [π](../pi_match/contract.py) | `contract.accepted` 核对 57,987,452 字节原始 CPU 适配 JSON、文件 SHA、内部报告 `aeaba69b…`、预训练和三份前缀、两臂模型。只使用 `adapted.model` 的 warm clone `454984aa…` | 公开代码已固定身份。冷臂仅随原件验明。没有用 PPO 更新替代 clone |
| [V](../value_adapt/archive.py) | `archive.verify(emit_report=True)` 从 `ab.value-adapt.archive.v1` 验证检查点、索引和配对评分，在内存恢复原生 `ab.continuity.adapt.v2`。固定暖臂、校准温度、四角色审批和实际 dev 分片摘要 | 仅接收已验收的可移植归档。单有适配摘要、未校准检查点或孤立的预测表时阻断。原生报告可另走 [compare](rl-value-adapt.md) 做独验 |
| [Q](../qprefix/research.py) | `evidence.inspect` 重建已验收 train/dev 快照与支持审计，`research.result` 复算 `ab.qprefix.result.v2`。再核对本地最终检查点、各轮回执、模型、协议、曲线和开发集菜单分数 | 分数报告本身没有权重。只接受完整 `RESEARCH_READY` 路径。读取已有 Store，不调用可补写收据的恢复接口。Q 的训练族数可与 π 不同，单独由快照和审计锁定，dev 必须逐父一致 |
| [G](../referee_trends/checkpoints.py) | 完成的 `aoe2.referee.open-experiment.v1` 报告、全部检查点、已校准模型集中的 `history`、同一批已验收的 V4 缓存。重新检查 `audit.review`、`trial.prepare`、来源、张量内容、支持掩码与逐族误差 | 其他三个视图、正式包、匿名预测、缺帧、换分区或缺检查点均不能代替。不会重新测量或拟合尺度。G 只在席位结果确定后运行 |
| [新版 PPO](../pi_ppo_4628/registration.py) | 复用公开接口描述，列出排除的目标域 | `4628b3e` 引擎 `ca3083c5…`、研究 `c7724436…`、参考 `bd36e187…` 均已改变。桥接只迁移 actor 和词表，V/Q 重新初始化，零拍相同不能证明整局等价 |

### 固定的样本与版本

使用 [open-study-v2](../experiments/learning/open-study-v2.json) 完整方案 `open-matrix-v2-5400-early` 和 [π 合同](../pi_match/contract.py) 登记的显式配置。地图为 `castle-push`，开放地形，双方城堡时代，初始资源各为 `[400,400,300,0]`，间距 30，人口 60，2 Hz，每 3 秒一步，时限 5400 秒。

| 登记项 | 精确值 |
| --- | --- |
| 采集 BOT | `7c6ff35decae0de56fe21eacd898b8f19a411af7` |
| SIM | `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc` |
| 引擎 | `885b21a33c642a0f56a40e42211f2c7cb7372b9e6b7ff5ddec6ee10c1703408b` |
| 研究 | `4365ab46b59d107baa9e51619fe311dd6b4f03f97f39e511c55e4177ddc0f48c` |
| 参考 | `65b7bcdbda270daf1f829684d5b50583b70f1e42c29213762a73ce4fa440124e` |
| 开发前缀 `evaluate` | `0cb633a7b3ec4af25151206407a0654cf7d0718afcfe631971b707b7649e6451` |
| `rules` 内容 | `f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4` |
| `book` 内容 | `8459d351dc99b35660a8fa9c3145a04551f3415a8a8b2fd47928433cd3fdd8a3` |
| `ORDERED_PROFILE` | `bc715da2dfd5578fa493ec5c8bc1a0446761d6e5a22903aec9e549e3bb239095` |

* 仅取前 8 个完整 dev 开局族，依次为 `2366016, 2366017, 2366029, 2366044, 2366051, 2366070, 2366089, 2366091`，每族对 `pressure` 和 `range-pressure` 两个模拟代理各换边一次，共 32 个父局。被测席固定为 1。双方执行时间表由 [paired.parent](../referee_trends/paired.py) 核对。样本按父局、族、席位、tick、计数器和决策 ID 识别，Q 追加分叉起点和续战策略。镜像、席位、帧、兄弟臂均不增加独立族数。
* 席位合同为 `ab.loop.runner.v4`、`ab.loop.view.v1` 的 152 维历史、`ab.loop.seat.v3` 结构布局 `51cde92a…`、40 位布尔掩码 `79e1ffe4…`。沿用 15 秒生产权限、攻城预留和 `terminal-signed-v1`。仅编号 0–9 可开放，0 必须可用。检查每个合法选项的顺序、标签、被屏蔽原因、历史和时钟。宽度 64 的 `ab.loop.structured.v2` 三份模型分别要求唯一阶段 `clone`、`value`、`q`，各用自身词表。独立转发只收到本席 `state` 与 `mask`。
* G 另用 `aoe2.referee.v4`、特征 `449d5ca8…`，每席 985 列与 16 个 12×12 网格通道及掩码。只处理开局和定时帧。严禁把全局输入、输出、残差、对手真值、未来执行或结局回送给 π、V、Q、生产底座或奖励。

**原序核验**　`plan.profile_order` 来自 `contract.ORDERED_PROFILE`。普通内容摘要会排序，因而相同的摘要可能对应不同的科技或资源仓库遍历顺序。通过原前缀审核后，`check` 在加载模型前逐父读取 `snapshot.body.specification` 原文，拒绝重复键，分别比对两份非空文档的内容摘要，再按 `contract.ordered_profile(rules, book)` 比对联合原序摘要。该函数保留每层对象的插入顺序，忽略排版空白。即使 32 局都用了同一份错序文本也会阻断。评分时逐局重读并复核记录与配置，结束时复查文件状态。不得用排序后的协议副本、SIM 默认书或自行补齐的字段替代原文。旧封印和原件保持不变，修复后的代码会产生新的计划摘要。

**不兼容时的最小处理**　先从原签发方找回对应角色的完整原件、原读者版本与独立验收摘要。缺逐局或分叉证明时仅在原环境补核对应记录。若换引擎，保留两域原始身份，先按[已有桥接](rl-continuity.md)核对规则原序、观察、菜单、付款、终局、重放与冻结留出。新旧接口一致也要在独立目标族逐头复验，V 单独查温度和校准分区，Q 查实际分叉支持，G 查全局字段、时钟和座次对称。缺新域验收或语义已变时继续阻断，另登记迁移协议。禁止改写引用、拼接权重或追改本轮门槛。

## 可复核命令

仓库根目录使用已有 Python 3.11+。公开计划只读源码和登记表，默认仅有 π 的独立身份，列明其余阻断项。`plan` 只给出 `PLAN_ONLY`，不能证明有任何归档通过验收。

```bash
PYTHONHASHSEED=0 python3 -B -m joint_review plan
PYTHONHASHSEED=232 python3 -B -m joint_review plan
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python3 -B -m unittest -v tests.test_joint_review
```

两次 `plan` 的封印应一致。测试中的[公开配置](../tests/joint_review_profile.json)来自本库历史提交 `e2d3d4ea807cd073627bfe9fb43cdfca8f5f28cb` 的 `sim/reference.json` 经 `Rules.export()` 展开，以及同提交的 `sim/openings.json` 按 [siege-course-v4](../experiments/learning/siege-course-v4.json) 的 `opening` 预设生成的显式书。测试直接对照上述三项登记摘要。父局、轨迹、回执和模型均为合成夹具，不能交给 `check` 代替已验收原件。已有 Torch 时使用未训练的 CPU 网络检查三个独立席位头的调用次数、数值复现和权重不变。有 NumPy 和 Torch 时还用合成帧复核 G 的原生前向。依赖缺失时单列跳过数。

### 在已获准的 Linux 环境只读复核四份归档

使用直接目录和普通单链接文件。保留原代码、原锁及各自的完整版本号，使用与归档匹配的 [CPU Torch](../training/loop/requirements.txt) 和 NumPy。V 还精确核对 `torch.__version__`，含构建后缀。推理仅用 CPU 单线程，无需加载模拟器。按归档解压、模型还原和缓存张量的峰值留出内存。Q 的 [Store](../rolling/store.py) 另需独占目录锁、至少一个 CPU 配额，打开时可用内存至少 3 GiB，后续保留 1 GiB，磁盘可用空间至少 5 GiB 加 4 个文件系统块，有 inode 计数时至少剩余 1026 个，默认时限 180 分钟。G 完整实验目录取共享读锁。资源门槛不保证整批材料能装入内存。

输出为标准输出上的 `{body, sha256}`，`sha256 = protocol.digest(body)`。先独立留存计划和摘要，之后按原参数复算。外部摘要应来自已验收账本。哈希只能检查一致性，无法证明签发人、审批时刻或共同伪造。

最小检查用 `STUDY` 指定原 open-reference-v2 研究根，`PI` 指定原始完整适配 JSON，`PLAN` 是上述无参数计划的摘要。不会重放游戏。

```bash
python3 -B -m joint_review check --plan "$PLAN" --study "$STUDY" --pi "$PI"
```

四头检查中先固定以下身份。每个可选头成组提供，登记后缺一项即拒绝。只验部分头时，同步去掉对应摘要组和文件参数。V 或 G 在场时需要同一份 `CAL`，取原 `calibrate` 前缀验收摘要。

| 输入 | 取值 |
| --- | --- |
| `STUDY PI` | 已验收的 `open-reference-v2-4365ab46b59d107b` 根及完整 clone 适配 JSON。原始字节、报告和 warm 模型依次对照 `plan.pins.pi.file/report/model`，同时核验 cold 臂 |
| `V_FILE`、`VA VR VM` | 归档文件、内层归档摘要、原生报告摘要、校准后 `adapted.evaluation.model` |
| `Q_STORE Q_FILE`、`QS QA QR QM` | 原 rolling 目录、完整结果 JSON、快照摘要、审计摘要、结果封印、`fit.model`。保留 store 原锁和资源门槛 |
| `G_RUN G_CACHE`、`GR GM` | 原实验目录、已验收缓存、原 `report.json.gz` 的封印、经独验的 `digest(models['history'])`。最后一项和整套 `models_sha256` 分开核对 |

```bash
pins=(--v "$VA" "$VR" "$VM" --q "$QS" "$QA" "$QR" "$QM" --g "$GR" "$GM" --calibration "$CAL")
python3 -B -m joint_review plan "${pins[@]}"
# FULL_PLAN 取这次登记的外部留存摘要
python3 -B -m joint_review check "${pins[@]}" --plan "$FULL_PLAN" --study "$STUDY" --pi "$PI" \
  --v-archive "$V_FILE" --q-store "$Q_STORE" --q-report "$Q_FILE" --g-run "$G_RUN" --g-cache "$G_CACHE"
```

完整检查先验前缀和原序，再验 π、V、Q，逐席复算 V 的 Brier 和对数损失、Q 的每个已交接合法分数。席位计算及 V 对照完成后才读 G 的实验目录和缓存，复算逐族两项误差。数值容差为 `rel_tol=1e-4, abs_tol=1e-5`。身份、角色、样本、掩码、标签及封印均精确核对。每次复验保留提交、计划、环境、退出码与结果摘要，派生报告仅在获准环境内保留。

| 退出码 | 判读 |
| --- | --- |
| 0 | 完成登记范围。归档检查须见 `visible.parent_source=verified-archive`、`dev=visible.prefix` 与登记的开发前缀相同，并核对 `visible.profile_order`、32 个父局和 8 个族。合成测试为 `synthetic-fixture`，前缀为空。四头齐备时 G 仅为 `POST_HOC_ONLY`，未登记头仍为 `BLOCKED` |
| 2 | 参数名、个数或必填项有误 |
| 3 | 标准错误输出 `BLOCKED`，无结果封印。原序门禁区分无法解析或重复键、缺失或空文档、内容不符、顺序不符。上游还可能先报前缀、快照、文件或字段错误。其他原因包括角色或版本冲突、回执缺失、分数复算不符、依赖缺失、目录锁冲突或资源不足。按原件和原环境排查，不补写回执、不重签、不降级换头 |

## 如何读分层结果

| 臂 | 同一席位、同一合法菜单 | 可检验的范围 |
| --- | --- | --- |
| base | 动作 0，交还原 balanced Governor | 看底座与实际记录的可见规则有多常一致。参考父局由规则控制，不能把它的终局记给底座 |
| π | 单行 CPU 前向，非法概率必须为零，平分取最小合法编号 | 多选点上的教师一致率减 base 一致率、改选次数。另按对手分层。教师一致不保证实战更强 |
| π+V | 保持同一 π 选择，旁路预测该席胜、自然平、负、未决 | 与原参考续战的席位标签比四分类 Brier、对数损失和可靠性分箱。V 没有给每个备选的后继状态，改选臂阻断 |
| π+Q | 同一菜单上另报合法动作的自然终局条件分数 | 只有全分叉证明、首个不同订单处实际付款可区分、自然结局可比的兄弟臂才有标签。不同得分对的排序准确率按起点、开局族等权，差距 ≤ 1e-6 计半对。缺预登记的重排规则，改选臂阻断 |
| π+V+Q | 只并列以上两个诊断 | 缺任一头则该组合阻断。没有验证过的联合决策规则，不混合分值，也不重复计算为新的策略 |
| G | 仅在事后核对支持范围内的自然终局三分类误差 | G 与 V 按父局、族、席位方向、tick、Hz 和标签匹配。将 V 前三类按自然结局重新归一，报告 G 减条件 V 的误差，负值表示此样本误差更小。缺同拍、无自然概率质量或缺 V 均不填补 |

`planned_probes` 保留未到达和无备选等状态。每个分叉菜单分别输出 `estimate`、`support`、`outcome_score`。未测、拒单、退款、同付款、未决或无全分叉证明时没有可用的结果分，空值不能补为零。按已测动作的一次干预比较 π 与 0，缺测各取 [0,1]，同一选择差为 0，输出悲观与乐观边界。该差值仅针对给定起点和原续战。没有不同结果的对时 `q_pair_accuracy` 为空。可复算指标可以被原始标签、真实执行凭证或重复前向所推翻，模型之间的分差不提供胜率证据。

## 既有证据和后续停止条件

[已发布 12 局的记录](rl-pi-audit.md#下一步的最小验证)中 warm、cold、base 各 2 胜 2 负，warm 相对 base 的观测胜场差为 0。仅一个开局族，对 pressure 更早失败、对 range-pressure 更早获胜，不能据此判定增益。已有原件可用 `python3 -B -m pi_audit --out "$OUT" --result "$PI"` 另核实际命令与付款。该批没有 Q 分叉，不能拼入本 dev。按[已交接的 Q 例子](rl-q-prefix.md#预登记一次重评)，训练前 8 族中仅 4 族有有效差异，低于 8 族门槛。[G 的小样本](referee-trends.md#公开设计和证据缺口)也不满足正式族数要求。这里引用公开记录，未在 VPS 核查任何私有资料。V、Q、G 后续是否具备完整验收件、实际误差与分叉覆盖仍需原件。

**后续独立验证提案，未执行。** 如需验证整局，只先登记可执行的 base 与 π。保持 V4、原序 profile `bc715da2…`、castle-push、5400 秒、人口 60、相同权限、攻城预留和节奏。按 `followup` 中的新盐与 8 个独立族，分别对 pressure、range-pressure 两个模拟代理，固定席位、正反换出生点，两臂共 64 局。开局前核对最新实际预留、作业顺序、生产者和执行权限。不得重用 dev、训练、校准、旧对照或封存族。未来要让 V/Q 改动作，须先另登记仅依赖可见输入的规则、支持域、拒绝条件与配对日程，再用独立开局做单因素对照。

* 每臂记录自然胜、自然平、负、未决及终因，时限或积分截断仍未决。保留未触发、失败和不完整配对。胜平负记 1、0.5、0，未决取 [0,1]，用 `metrics.tournament` 报两端。分别记录改选、获准、实际接单、拒绝、等待、实扣、退款、产兵、战损及双方均存活时第 600 秒同钟经济，缺测单列。
* 每族内两对手、两方向等权配对，再按族等权。种子 17 整族重采样 2,000 次报 95% 区间，另列逐族值。预算用完即停。身份漂移、缺执行或回放凭证、配对不完整时停止判定并保留现场。任臂未决超过 10%、区间跨零或未触发有效执行差异时不作正向结论。禁止看结果换族、延长或改阈值。即使方向一致也只支持这一设置的后续复验，不自动晋级。
