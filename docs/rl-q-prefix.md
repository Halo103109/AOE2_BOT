# Q 行动价值的已验收前缀研究

[入口](../qprefix/__main__.py) · [公开夹具](../tests/test_qprefix.py) · [快照格式](rl-rolling.md) · [正式准入](rl-open-study.md)

`python3 -B -m qprefix` 只处理 open-study-v2 的 `full` 方案。它复用已验收的 train 与 dev 快照，不采集、不重放、不读取校准区或任何封存对局。结果供离线探索，所有报告均标记 `formal_admission=false`、`deployment=false`、`exploratory=true`。不发布权重、优化器、模型包或晋级记录。正式研究照旧在原入口核对完整分区、选格、所有逐头门槛和授权。

## 预登记一次重评

只读公开计划，无需私有目录或 Torch。记录当前提交及输出的 `sha256`。Windows 可用 `py -3.11 -B -m qprefix plan`。四个子命令都接受 `--device cpu` 或 `--device cuda`，省略时沿用 CPU。以下 Bash 示例由 Dot 在获准的 A100 会话执行，CPU 流程只需从头选用 `DEVICE=cpu`。

```bash
DEVICE=cuda
Q=(python3 -B -m qprefix)
"${Q[@]}" plan --device "$DEVICE"
```

以下进度来自主控交接，本次未核验私有对局。每个独立开局族固定两个对手、两种出生位置，共四个父局。重复探测、兄弟分叉和镜像都不能增加独立族数。

| 分区 | 已交接 | 本轮边界 |
|---|---|---|
| train | 32 父、8 族，178 臂，46 可比组，14 差异组来自 4 族 | 只考虑位置 33–48，依次为 2366009、2366010、2366011、2366013，每族四父 |
| dev | 32 父、8 族，40 可比组，8 差异组来自 4 族，未决 2/42 | 固定既有 32 父，只作开发比较 |

训练需要至少 8 个**确有不同自然终局得分的独立族**。仅余 4 族缺口，理论最少还要 16 个新父局。即使全部补齐，也必须这四族每族都贡献至少一次有效差异才够。若仍不足，在 48 父停止并重新评议。没有按结果继续采、换种子、跳过早期不利记录或借 dev 的路径。

本入口不含采集命令。只有主控在另获授权后才可使用[原协调器](rl-open-parallel.md)，先核对原登记、任务租约及已有证明。沿用原生产者和同一权威根，限 train 累计 `--upto 48`、本批 `--max-games 16`，复验证明使用 `replay --branches`。已通过位置不重跑。不要从头重建整份研究。

## 冻结和核验

读档需 Linux、Python 3.11 以上和可用的目录锁。使用与验收时一致的代码。若已有只含 train、dev 的快照，直接用外部留存的 `body.snapshot` 进入 `audit`。不要让只读核对与同目录中的滚动训练争用锁。

下面的 `NEW` 是带 `protocol.json.gz` 的已登记 v2 正式目录，`QSTORE` 是另备的私有 rolling 目录，位于仓库和所有研究根之外，首次使用前应为空。输出文件放在独立的私有工作目录。示例使用 Bash 防止覆盖。

```bash
set -C
python3 -B -m continuity review "$NEW" target 8 > train8.json
python3 -B -m continuity review "$NEW" evaluate 8 > dev8.json
```

主控逐局与独立验收账核对，固定两份前缀报告的 `sha256` 为 `T8`、`D8`。新生成的摘要本身不授予使用权。

```bash
R=(python3 -B -m rolling --store "$QSTORE")
"${R[@]}" snapshot "$NEW" --train 8 "$T8" --dev 8 "$D8" > snapshot8.json
```

核对 `snapshot8.json` 中的研究身份和两份验收摘要，把 `body.snapshot` 单独留存为 `S8`。这里的键与整个外层报告的 `sha256` 不同。

```bash
"${Q[@]}" audit --device "$DEVICE" --store "$QSTORE" --snapshot "$S8" > audit8.json
```

按交接情况预期退出 3，标准输出中仍有封印的 `BLOCKED` 报告。查看 `body.reasons`、`body.missing_train_contrast_families`、`body.minimum_new_train_parents`。最后一项只给规模下界，不涵盖补证或未决比例。已采父局尚缺的证明在 `body.partitions.<split>.missing_proof_positions` 逐项列出，后面的完整证明不能顶替。

新版审计 `ab.qprefix.audit.v2` 在 `body.train_window` 固定列出这四族。`positions` 从 1 起算，`missing_parent_positions` 是不在验收前缀中的位置，`missing_proof_positions` 包含未验收和已验收但只具父局证明的位置。`support` 和 `contrast_observed` 在该族未验收时均为 `null`。已验收时分别给出原生可比、拒绝、未决和差异计数，以及是否观察到有效差异。差异和证明分别列出，四族的结果不会改变登记顺序。只有全体条件满足时退出 0，并报告 `RESEARCH_READY`。

若主控已按原登记验收至第 48 个训练父局，重新核对新前缀并独立固定 `T12`，开发区继续使用先前批准的 `D8`。本次不执行这一步。

```bash
python3 -B -m continuity review "$NEW" target 12 > train12.json
"${R[@]}" snapshot "$NEW" --train 12 "$T12" --dev 8 "$D8" > snapshot12.json
# S12 是核对后在目录外留存的 body.snapshot
"${Q[@]}" audit --device "$DEVICE" --store "$QSTORE" --snapshot "$S12" > audit12.json
```

- 每次都经 `rolling.snapshot.verify` 重建前缀、逐文件内容、完整分区顺序、生产者与既有验收摘要。只接受 train、dev 两个角色。若现有 V 快照含 calibration，先由原快照入口按既有批准摘要另存两区快照。只看公开预留清单，不读取预留局。
- 每个父局需要原生父局或全分叉证明。train 前 48 父与 dev 前 24 父必须逐个有全分叉证明，含零分叉父局。其余位置保留原门槛和归档核验，`full_proof_positions` 与 `parent_only_proofs` 分列。摘要能检验内容一致性，证明的签发与验收时间仍须由主控另核。
- 先核父局日志、座位、决策时刻、观测、完整合法菜单、预定备选、续战策略和每个分叉的身份。再从原始记录用 `data.dataset` 重建同父标签，用 `integrity.admit`、`integrity.separate` 和 `data.compatible` 核对所有探测及跨区记录。缺少尝试、冲突终局、错分区、诊断或非 v2 输入直接报错。
- 原生 `comparison.compare` 在首个订单不同的回合比较实际扣款。拒单、无法定价、已退款、重复终盘或同一扣款的臂不能冒充不同执行。至少保留两臂才可比。付款不同但结局相同的组可监督得分，不能计作差异组。含未决的同父组整组没有标签。
- 原生 `comparison.holds` 对两个分区分别核对，未决组除以可比组加未决组不得超过 10%，拒绝组不稀释分母。dev 也要有真实差异。核对 `support`、`contrast_groups_by_family`、`coverage`、`refusals`、`contrasts.strata` 和 `untriggered_parents`。多次出现的同一族只计一次。dev 差异族不足 8 个会附小样本提示，不追改原门。

## 获准后的训练与恢复

使用新版本重新运行 `audit`。检查 `body.budget.learner.device`、研究身份、代码摘要、两区证据和全部阻断原因。仅在审阅 `RESEARCH_READY` 并独立保存 `audit12.json` 顶层 `sha256` 为 `A12` 后进入拟合。设备参与审计摘要，CPU 的摘要不能用于 CUDA。旧版 44cec91 没有落盘断点。其他版本留下的检查点若与本次审计不匹配，保留现场，由主控按原代码和设备核对进度，禁止清空目录后重跑。

只有 `fit` 需要[兼容的 PyTorch](../training/loop/requirements.txt)。`plan`、`audit` 和 `verify` 中的设备用于核对预算，均不探测显卡。Dot 在真实 CUDA 拟合前先完成下文公开夹具独验，核对显卡型号、Torch 和 CUDA 版本。命令保留会话给定的 CUDA 可见范围，使用当前逻辑设备。CUDA 不可用时 `fit` 退出 3 并报告 `BLOCKED`，不会改用 CPU。保留原目录，在恢复同一运行环境后继续。

```bash
B=(--device "$DEVICE" --store "$QSTORE" --snapshot "$S12" --audit "$A12")
```

首次拟合从冷启动开始。只给原生 `learner.fit` 传 train 数据和对应父局汇总，训练词表只来自 train。结构化 Q 头固定种子 2311、宽 64、批量 256、8 轮、学习率 0.0004，CPU 线程限制为 1。每轮从 `Random(digest([2311, 'q', epoch]))` 重建原生 `batches` 顺序，按两个批量的缓冲区洗牌。每轮更新数为 `ceil(train 标签数 / 256)`，包含最后一个小批。沿用 AdamW（`foreach=False`）及梯度范数上限 1。完成后才在所选设备上计算 dev 预测。

下例在一个新进度上先执行两轮。每次 `--max-epochs` 只限制本次新增完整轮数，取 1 至 8，不会增加总预算。省略时跑完剩余轮次。

```bash
rc=0
"${Q[@]}" fit "${B[@]}" --max-epochs 2 > q12-e2.json || rc=$?
printf 'exit=%s\n' "$rc"
```

主动暂停会退出 75，标准输出中有封印的 `INCOMPLETE` 报告。先核对 `body.epoch`、`body.updates`、`body.fit.plan.settings.device`、`body.fit.plan.torch` 以及每轮有限且为正的 `body.fit.curve[].grad_norm_max`，把 `body.checkpoint` 单独留存为 `C2`。若标准错误是 `PAUSED`，先处理资源或锁冲突。不要把空输出当成进度报告。

```bash
"${Q[@]}" fit "${B[@]}" --checkpoint "$C2" > q12.json
# F12 是独立留存的完整 q12.json 顶层 sha256
"${Q[@]}" verify "${B[@]}" --report "$F12" < q12.json > checked12.json
```

- 同一 `QSTORE` 只维护一次 Q 拟合。每轮在独占目录锁下检查输入，通过 rolling 原子替换 `qprefix/checkpoint.json.gz`，再写不可变的 `qprefix/epoch-N.json.gz`。最新状态含模型、AdamW、完整曲线及此前每轮收据的摘要。断点只在本地私有目录留存，不进入正式模型目录或交接补丁。
- 重启时用相同的 `B` 再调用 `fit`，另选一个未使用过的输出文件名。每次复核快照、证明、代码、词表、训练集、设备类型、Torch 版本、协议、更新数和收据。即使重新审计，原目录中未完成和已完成的检查点也都不能跨设备类型或 Torch 版本复用。若仅最新轮的状态已经落盘而收据尚未发布，可核验后补齐该收据。早期收据缺失、摘要冲突、回退、参数变更或优化器损坏均会阻断。最新已原子保存的完整轮不会重做，轮中中断时该轮尚未提交的计算可能重做。
- `--checkpoint` 要求所给的外部摘要出现在已核对的历史中，可以是最近留存的任一轮。这样即使整个目录被回退到较早的自洽副本，也能发现缺失的已知进度。若异常退出前没拿到摘要，仍可用原命令自动发现断点。未留外部摘要时，无法单靠本地状态发现整份历史被同时删除或回退。
- `previous_updates`、`new_updates`、`resumed`、`reused` 报告本次行为。已完成时 `fit` 验证最终断点并重算开发预测，`reused=true`、`new_updates=0`，不再调用 `learner.fit`。调用记录会影响外层报告摘要。相同确定性环境中可核对 `fit`、`scores`、`dev`、`checkpoint` 是否一致。

## 复算与解释

- `fit.plan`、`fit.curve`、`fit.model`、`fit.checkpoints` 分别给出原生协议、各轮曲线、模型摘要和按顺序排列的收据摘要。输出仅含每个可比开发起点的合法菜单与 Q 分数，不带权重。验证命令不需要 Torch，会对照外部摘要重新核档，核对完整参数、预算、更新数和曲线，并基于合法菜单分数复算所有开发指标。成功时 `SCORES_VERIFIED` 附带 `dev` 摘要和 `new_updates=0`。它不加载模型或优化器，不能独立证明某个模型确实产生了这些分数。
- `dev.pair_accuracy` 只看终局得分不同的同父动作对，分数差不超过 1e-6 按半对计。先在起点内平均，再在开局族内平均，最后每族一票。区间按整族配对重采样 2,000 次，种子 17，取 2.5% 和 97.5% 分位。另看 `pair_accuracy_sensitivity` 的逐族值和每次去掉一族的结果。一族时留一结果为空。
- `sampled_regret` 衡量在有标签的动作里相对该组最佳动作损失多少，`informative_regret` 只看差异组。`uniform_gain` 沿用原生诊断，未测首选按悲观情形处理，全菜单并列记零。以上只描述已采的动作，不能把没试的动作补成输局。
- `top_actions` 分列并列第一中的有标签、未尝试和已尝试但被拒绝的动作。`top_label_coverage` 按起点分列全覆盖、部分覆盖、全无标签和整组无分数。`menu_gain` 对底座、可见规则和原建议分列保守与乐观差值。缺测结果保留 [0, 1]，同一动作相减为零，整组未决或被拒绝时差值保留 [-1, 1]。不拿未经训练的 π 当对手。
- 涉及档案的命令沿用 rolling 的单路资源检查和目录锁。低资源或锁忙退出 75，输入或证据错误退出 3 并在标准错误中报告 `BLOCKED`。结果只度量离线排序、得分与不确定性。重复查看的少量 dev 族不支持正式增益或实战胜率推断。

## 公开验收

真实入口默认需要在 `QSTORE` 所在文件系统保留 **5 GiB** 可用空间，另留本次写入和文件系统开销。夹具用 `TMPDIR` 里的临时目录作为 `QSTORE`，同样需要这个余量。默认 `/tmp` 不够时，将 `TMPDIR` 指向已有的、仓库外的私有可写目录并用 `df -h "$TMPDIR"` 核对。不要降低阈值。启动前还需空余内存至少 3 GiB。下例的 `Q_TMP` 指向这样的目录。

```bash
export TMPDIR="$Q_TMP"
df -h "$TMPDIR"
PYTHONPATH=tests:. python3 -B -m unittest tests.test_qprefix tests.test_qprefix_recovery \
  test_loop_q_coverage.EvidenceTests test_loop_q_coverage.CoverageTests \
  test_loop_q_coverage.SupportCoverageTests test_loop_q_comparison.RuleTests \
  test_loop_q_integrity.IndexTests test_loop_contrast.ContrastTests
```

以上使用公开夹具、原生快照和拟合器替身，不启动引擎或真实拟合。替身检查设备传递、拒绝换设备、恢复和复算，不能证明 GPU 已执行。

以下两项仅供 Dot 获准后在已有 Torch 环境独验。[CPU 测试](../tests/qprefix_cpu.py)还会模拟 CUDA 不可用，确认在首次更新前阻断且不写断点。[A100 测试](../tests/qprefix_cuda.py)缺少 GPU 会失败。两条命令都只读公开夹具，使用临时目录，不接受真实研究目录或外部权重。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -m unittest tests.qprefix_cpu.CPU
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -m unittest tests.qprefix_cuda.CUDA
```

A100 测试用同一份公开夹具在两个隔离目录分别跑 CPU、CUDA，各有 24 条训练行，每轮一步。检查训练词表排除 dev 专属词，前向输出、参数、梯度与 AdamW 一二阶矩位于指定设备，梯度有限且非零。第 2 轮暂停，恢复后步数恰为 1 至 8。完成后重复调用和复算均须零新增更新。

对照八轮采样顺序，在首步比较初始参数、Q 分数、胜平负 logits 和裁剪后的梯度（`rtol=1e-3`、`atol=2e-5`）。两端参数均须有更新，更新向量之差的 L2 范数不得超过 CPU 更新范数的 1%。保留测试退出码及输出中的 GPU 型号、版本、最大绝对误差和更新相对误差。跨设备不要求模型、曲线或收据逐字节一致。公开夹具只检验实现，不能计入分叉证据或正式准入。
