# 冻结对局并行采集与重放

2026-12-26 · [工具](../tools/loop_open_parallel.py) · [代码](../training/open_parallel/) · [测试](../tests/test_open_parallel.py) · [离线分片测试](../tests/test_open_shard.py) · [导入资源保护测试](../tests/test_open_shard_guard.py) · [导入磁盘测试](../tests/test_open_shard_space.py) · [正式开放研究](rl-open-study.md)

一个协调器同时推进同一项研究里的多局，默认 2 个 worker。**研究目录的最终内容与原单进程命令逐字节相同。** 训练、门槛、选格和封存规则都没有改动。

**当前状态：** 只在“只走时钟”的假世界里验收过调度、断点和字节一致性。**真实对局的一致性、速度和内存还没有测**，须先在 Dot 上[跑基准](#先在-dot-上验收)，通过前不要用于正在进行的诊断。

## 怎么保证结论不变

原命令按冻结顺序逐局进行，每局开始前问一次停止规则。并行时分开处理“打完”和“发布”：

| 步骤 | 规则 |
|---|---|
| 派发 | 按冻结顺序。最多有 `--ahead` 局排在第一个未结算的对局之后，默认等于 worker 数 |
| 校验 | 协调器先核对[录制里的真实身份和精确文件集合](#发布前核对什么)，通过后这一局的结果才参与任何判断 |
| 发布 | 前面的对局都已结算，且**只看已发布对局**时停止规则仍要求这一局，才放进研究目录 |
| 停止派发 | 已发布加暂存的对局合起来满足停止规则时，立即不再开新局 |
| 边界之外 | 已打完但规则不再需要的对局留在暂存区，标为 `outside`，不参与任何判定 |

- **发布条件就是原命令开始这一局的条件**，所以研究目录在任何时刻都是原命令可能留下的状态。
- 提前停止派发是安全的：停止规则只会从“继续”变成“停止”，多打一局不会让它变回去。`StopRuleTests` 用随机顺序检查这一点。
- 边界之外的对局数不超过 `--ahead`。它们的文件、摘要和终局用 `status` 随时可查。
- 一次调用只处理一个单元，开始前仍由原规则确认轮到它。后续单元不会提前开始。
- `--workers 1` 时前一局结算后才开下一局，与原顺序相同。

可以这样证伪：同一冻结研究分别用原命令和本工具各跑一遍，`compare` 只要报出一个不同的文件，本工具就不成立。

## 发布前核对什么

摘要、任务文件和 `result.json` 只是自述，不作为依据。以下检查全部调用冻结该研究的 producer 自己的函数，任何一项不符就记为 `refused`，不发布，也不计入停止规则：

- **真实身份：** `proof.reopen` 按冻结任务重建开局，与录制中密封的设置逐项比较：双方控制器、席位、规则、开局、种子、镜像、引擎和来源。
- **同一局的数据：** `seats.check` 用录制里的决策重建价值和模仿样本，并逐个核对 Q 分叉、探针和终局标签。
- **精确文件集合：** 一局只能是日程加 `evidence`、`recording`、`summary` 三个文件，失败只能是日程加一份失败记录。暂存目录、`result.json` 和应有名单三者必须完全一致，多一个、少一个或符号链接都拒绝。

发布时先比较所有目标位置，再逐个硬链接，`summary` 最后落位，落位前重新核对其余文件。因此中途崩溃只会留下“还没打完”的一局，重跑同一命令即可接上。

**本次处理的研究目录里已有的对局也要核对**，包括原命令录的。每局完整核对一次，结果连同文件哈希记入 `events.jsonl`，后续调用只按实际文件内容 SHA-256 核对是否未变。

- **缓存与原子读。** `ReadCache` 从同一不可变缓冲计算 SHA-256 和解封内容，解析后复查磁盘字节。`SessionCache` 仅在当前进程中保存逐局行、轨迹和证明检查。`index.json` 和可自行重算的摘要始终不可信。仅正式研究支持[本机认证的跨进程历史审计](rl-open-history.md)，每次复用都要重算实际内容哈希，核对完整清单、冻结身份和账本前缀。
- **正式研究单次诊断核验复用与领取原子绑定**：正式研究准入（`training/open_data/gate.py` 与 `tools/loop_open_study.py`）通过同进程单次原始证据核验 `diagnosis()` 同时推导诊断决策与诊断生产者身份，并由真实字节 SHA-256 保护的 `gate.once` 复用，不 patch `gate._tool().Watch`；`Part.__init__` 与 `Part.claim` 对新旧生产者（含 `52e5426e`）均消除同一 worker 启动时的重复诊断/门禁计算，且 `Part.claim` 的已领取订单指纹严格原子绑定于 `pilot._claim` 实际核验的那份不可变字节缓冲并在缓存前二次核对磁盘字节，任何缓存前原子替换、同长替换、并发变更或证据不匹配均拒绝缓存并立即重新完整核验或安全拒绝。
- **独立并行核查与闭合**：多局冷核查（`_survey`）与分区闭合（`results` + `value/clone/q` 分片）在满足资源与体积门槛时自动拆批交给隔离 helper 进程并行计算。冷核查 helper 只报告身份核验与文件摘要，从不向协调器注入派生行或证明信任结论；分区闭合时 helper 在临时目录并行组装并压缩分片，**在任何文件写入或硬链接进研究目录之前**，协调器必须亲自读取原始 `summary.json.gz` 与 `recording.json.gz`，逐片解封比对真实预期分片摘要与全部跨分片不变量，任何 helper 崩溃、结果缺漏、篡改或替换分片都会整批拒绝且不发布任何产物。
- **线性规模读盘**：832 父局正式研究的 `schedule.json.gz` 按真实 SHA-256 每分区仅验证一次，消除原 `pilot._state` 的 $O(N^2)$ 重复全表解析；批量文件哈希采用有界线程池并行计算。
- **父局内分支级真实并行（`--branch-parallel`）**：在 `collect`、`replay --branches` 与 `bench` 上传入 `--branch-parallel`（`--workers >= 2` 时启用，`--workers 1` 保持单进程顺序兼容路径，不传该参数时保持原有 1/2/4 父局并行语义不变）。协调器在外部通过 [`branching.py`](../training/open_parallel/branching.py) 调度，**不修改 `training/loop/` 也不改变任何冻结研究身份**，同时兼容当前生产者与冻结旧生产者 `52e5426e`：
  - **不可变探针检查点与真隔离**：`collect` 的父局进程每到达一个合法 Q 探针即按原契约执行 `Runner.restore` 校验，将不可变密封探针快照写入自身暂存目录的 `probes/probe-XXX.json.gz` + `probe-XXX.ready.json` 后立即继续推进父局；协调器实时发现就绪探针，并在全局预算允许时立即派发隔离分支进程与尚未结束的父局及其他分支真正并行推演。每个分支进程独立持有自己的 OS 进程空间、`TMPDIR`、受限单线程计算、`PR_SET_PDEATHSIG` 与目录围栏写入，通过 `proof.reopen` 从不可变检查点恢复，绝不共享可变 World/VM/RNG/日志/状态。
  - **官方全分叉重放分支并行**：`replay --branches --branch-parallel` 复用既有不可变 `evidence.json.gz` / `summary.json.gz` / `schedule.json.gz`，在全局预算下同时运行原 `proof.prove(..., branches=False)` 父局核验进程与各 `(probe_idx, choice_idx)` 分支重放进程；父局中间回执 `parent.json.gz` 须按当前/旧版真实 producer 契约包含完整且精确的 `proof.prove` 字段集合（含 `summary`、`match`、`snapshot`、`ending`、`frames`、`decisions`、`probes`、`forks`、`branches`），逐项与已核原始归档事实及精确类型对应，禁止缺字段、值/类型不符、额外歧义字段或用归档补造缺失的实际父重放证据（现代 v2 外层字段仅在核验通过后由已核原始来源与已重放分支派生）；全部通过后由协调器按原顺序聚合重放分支、复核全部 `proof._fork` 不变量（含 `attempts`、`comparison`、`execution_group`）及目标 `proof` 字段，再经原有单写者流程发布逐字节一致的 `pilot/replayed-forks/<job>.json.gz`。任何不完整或篡改重封的父/分支中间回执在回收、恢复与聚合阶段均立即 `refused` 且不发布。
  - **统一全局预算、零递归超配与确定性降级**：父局进程与分支进程共享同一个全局 `--workers` / `--worker-gib` / `--reserve-gib` / `--disk-gib` / `--job-minutes` 预算（始终满足 `running + branch_running <= workers`，任何 worker 不得再派生子进程）；按最早未结算父局的就绪分支优先排程以缩短发布尾延迟并尽早触发早停；内存不足时确定性降级并记录 `degraded` / `degradation_reasons`，极低内存时优先回收最晚需要的分支进程并保留最后一路；磁盘或单路内存不安全时以 `low-disk` / `low-memory` 清晰停止。
  - **按序聚合、防篡改与断点无重复恢复**：失败/超时/中断的父局或分支运行记录保留在 `parent/run-N` 与 `branches/pXXX-cYYY/run-N`（永不覆盖旧 `run`），恢复时协调器逐项按真实 SHA-256、绑定身份、`start_sha256`、`tick`、`action`、合法菜单与执行收据复核已有检查点，仅重跑缺失分支（上报 `parent_jobs_reused` / `branch_jobs_reused`），绝不重复跑已完成的父局或兄弟分支；任何损坏文件、截断字节或替换自另一父状态/探针的合法密封分支都会立即 `refused` 且不向研究目录发布任何文件。聚合完成后仍执行完整原 `part.check_game`（`proof.reopen` + `seats.check`）或 `part.proved`，保持原单写者、冻结顺序与早停边界。

这些检查不推进对局，所以不能证明录制的每一步都可重现。那仍由 `replay` 证明。

## 哪些对局能决定下一个单元

原规则读取整张 sheet 的全部单元来判断是否早停、跳过哪个单元、轮到谁，但只看摘要里的名字。一局录错就可能让前面的单元误判为 `fail`，再跳到后面的单元。所以本工具在采用原规则的答案之前，先要求**每个已有对局的单元都通过上面的核对，且文件哈希与核对时相同**：

| 位置 | 规则 |
|---|---|
| `collect` 开始前 | 核对本单元，再核对 sheet 里其他单元的全部已有对局，正式研究也一样。都通过后才询问轮到谁 |
| 每次判断早停、开新局和发布前 | 再比一次所用文件，变了就报错，不开新局，也不发布 |
| `status` | 不加载引擎，只认已有的核对记录。有缺文件或未核对的对局时，`decided` 和 `verdict` 为 `null`，并列在 `incomplete` 和 `unverified`。`replay` 输出的 `verdict` 同理 |
| `status` 的 `route` | 整张 sheet 的下一步。任何单元有未知对局时，`status` 为 `blocked`、`next` 为 `null`，`blocked` 指出单元和局号 |

- **未知不等于失败。** 录错、缺文件、没核对过或哈希变了，都不会算作 `fail`、`pass` 或跳过的理由。
- **原命令录完的单元，第一次 `status` 会显示 `unverified`。** 这是正常的。对下一个单元运行 `collect` 时会自动核对并记录，之后 `status` 即恢复。
- 前面的单元缺文件时，先对那个单元运行 `collect` 补齐，再继续。补齐后按完整录制重新判断。
- `52e5426e` 的规则会把父局证明当成分叉证明。用它接续时，其他单元的分叉证明也逐项核对。
- 原命令 `tools.loop_open_study` 的 `status` 仍独立读取研究目录，不依赖 `rl-loop-parallel` 的核对记录。

## 谁能写什么

```
<数据根>/training/rl-loop/<研究>/             研究目录，只有协调器写
<数据根>/training/rl-loop-parallel/<研究>/    暂存和记录，不在原工具的读取范围内
    coordinator.lock    同一研究只有一个协调器
    claims/             每个任务一把锁，由活着的 worker 持有
    attempts/           每次尝试的任务、日志、暂存文件和结果
    helpers/            并行核查或分区闭合时的临时工作目录（完成后清理）
    events.jsonl        启动、完成、发布、丢失和每次调用的资源峰值，只追加
```

- worker 每次只做一件事：打一局及其全部 Q 分叉，或重放一局已有录制。它只能写自己的尝试目录。
- 对局由原 `archive.collect` 录制，证明由原 `proof.prove` 生成，分区索引由原 `collect` 在全部对局到齐后生成一次。
- 发布用硬链接：文件要么完整出现，要么不出现，已有文件从不覆盖。暂存区须与研究目录在同一文件系统。
- **原命令不认识这把锁。** 本工具每次派发前检查本机进程，发现原命令可能在写同一数据根就拒绝。它看不到其他机器或容器，因此运行期间不要另开原命令。

## 中断与失败

| 情况 | 处理 |
|---|---|
| 核对或闭合用的 helper 超过 `--job-minutes`（按批内局数计） | 结束它并报错，重跑同一命令 |
| 协调器被 SIGKILL | 内核随即结束它的 worker。重跑同一命令，已打完的直接使用，只补缺的 |
| worker 崩溃、超时（`--job-minutes`，默认 180） | 记为 `lost`，不发布，不再开新局，退出码 1。下次调用重打这一局 |
| 对局本身报错 | 与原命令相同：写失败记录，保留位置，用 `--retry-failed` 重打 |
| 重放与归档不一致 | 不写证明，本次调用停止 |
| 暂存文件被改动、缺少、多出，或录的是另一局 | 记为 `refused`，不发布，立即报错。下次调用重打这一局 |
| 研究目录里某局缺文件 | `status` 列在 `incomplete`。`collect` 这一次只重打这些局并补上缺的文件，`stopped` 为 `repaired`，再运行一次即继续采集。重打结果与已有文件不同就报错 |
| 研究目录里某局录的是另一局，或文件损坏 | 报错并指出目录，不改动也不开新局。查看后手动移走再重跑 |
| 其他单元里有这样的一局，或有一局缺文件 | 同样报错并指出单元和局号，本单元不开新局。[先处理那个单元](#哪些对局能决定下一个单元) |
| 调用期间已核对的文件变了 | 报错并指出单元和局号，不再开新局或发布，在打的对局随即结束，下次重打 |
| Ctrl-C 或 SIGTERM | 第一次等在打的对局打完，第二次立即结束 worker |

丢失的尝试保留目录，供查看原因。工具不会删除它们。

## 资源

| 选项 | 默认 | 含义 |
|---|---|---|
| `--workers` | 2 | 上限为可用核数减 1，不会自动增加 |
| `--worker-gib` | 2 | 开新局前为每个 worker 预留的内存。**这是假设值，按基准的 `peak.one` 调整** |
| `--reserve-gib` | 1 | 始终留给系统的内存。剩余低于一半时结束最靠后的 worker |
| `--disk-gib` | 5 | 低于此值不开新局 |
| `--max-games`、`--max-minutes` | 无 | 与原命令相同：到限后不开新局，已开的打完 |

每个 worker 的计算线程固定为 1。每次调用的输出和 `events.jsonl` 都写明请求并发数 `requested_workers`、实际观测到的最大同时活跃总数 `observed_workers`、父局/分支并发峰值 `observed_parent_workers`/`observed_branch_workers`（及 `peak.parent_workers`/`peak.branch_workers`）、是否因资源降级 `degraded`/`degraded_events`/`degradation_reasons`、线程数、单 worker / 合并 / 协调器 / 总 RSS 峰值、剩余内存最低值、剩余磁盘最低值 `disk_left`、父局与分支实际派发/完成/复用/丢失计数（`branch_jobs_started`/`branch_jobs_completed`/`branch_jobs_reused`/`branch_jobs_lost`）、处理器时间、每阶段真实 CPU 统计 `phase_cpu`（`parent`/`branch`/`helper`/`coordinator`/`total`）、总耗时、有效模拟窗口 `simulation_seconds` 及各阶段 wall 耗时 `phases`（含 `parent_active`/`branch_active`/`branch_overlap`/`parent_branch_overlap`/`assemble`）。配置 `--workers 4` 时，若可用内存只够 2 路则自动降级并在结果中如实上报 `observed_workers: 2` 与 `degraded: true`；连 1 路安全余量都不满足时直接清晰停止（`low-memory` / `low-disk`），不削弱保护。

## 先在 Dot 上验收

用公开的 [`reference-pilot-v2`](rl-reference-pilot.md) 首个开局族，在两个全新数据根里各实打 4 局并全分叉重放。它不是诊断单元，也永不训练。

```sh
unset GIT_EDITOR
# 原父局级并行基准：
python -B tools/loop_open_parallel.py bench --plan experiments/learning/reference-pilot-v2.json \
    --engine "$NEW" --profile build/siege-profile --games 4 --workers 2 --output runs/parallel-bench-2

# 分支级并行基准（支持 1 局起测，验证单父局多探针内真实分支并发与逐字节一致）：
python -B tools/loop_open_parallel.py bench --plan experiments/learning/reference-pilot-v2.json \
    --engine "$NEW" --profile build/siege-profile --games 2 --workers 4 --branch-parallel --output runs/branch-parallel-bench-4
```

- 先跑原命令，再跑并行侧，两份原始录制都保留。`bench.json` 给出比较结果、两边耗时、`speedup`、内存峰值及 `observed_workers`/`observed_branch_workers`。
- `status` 为 `PASS` 的条件是：两个研究目录逐字节相同，对局和证明齐全，且确实有至少两个 worker 同时在跑；启用 `--branch-parallel` 且存在 ≥2 个实际分叉时，另要求 `observed_branch_workers >= 2`。速度只报告，不作为条件。
- 正式主研究切换至 `--branch-parallel` 前，须在 Dot/Colab 现有授权环境上用同一批真实长场景基准验证逐字节一致、内存峰值与真实加速收益；当前运行中的四路正式实验继续使用已验收旧调度器且数据不修改。
- 按 PR79 的实测，原命令一侧的采集约 18 分钟，重放另计。
- 只想快速检查时用 `--games 2`，至少 2 局。
- 可以在诊断运行时做，数据根互相独立，不必暂停诊断。但两者会争用 CPU 和内存，此时的 `speedup` 偏低，只用来判断一致性。

**提高并发的标准。** 每次只加 1 个 worker，用新的 `--output` 重跑基准，同时满足以下几条才采用：

1. `status` 为 `PASS`，没有 `lost`。
2. `peak.memory_left` 不低于 2 GiB，且 `(peak.one × worker 数) + 协调器 + 1 GiB` 不超过容器内存。5400 秒的单元要用它自己的峰值重新核对。
3. `speedup` 比少一个 worker 时至少高 15%，否则停在较小的数。

不承诺线性加速。Dot 约 9 核 9.7 GiB，预计先受内存限制。

## 接续正在进行的诊断

现有诊断属于 `52e5426e`，继续用它的代码录制。本工具在外层调度，用 `--producer` 指向那份 checkout，不修改其中任何文件，也不改变身份。

1. 基准通过后，等原 `collect` 正常结束，例如用 `--max-games` 到达批次边界。不要中途终止它。
2. 确认没有原命令在运行，再执行：

```sh
git -C "$OLD" rev-parse HEAD            # 必须是 52e5426e4158b34be2e2a225127cae9f64ab4703，且没有改动
P="python -B tools/loop_open_parallel.py"
RUN="--producer $OLD --engine $NEW --profile $PROFILE --data-root $DATA"       # 引擎、预设和数据根与首次采集相同
$P collect --part $CELL $RUN --max-games 4
$P replay  --part $CELL $RUN --branches
$P status  --part $CELL --producer "$OLD" --data-root "$DATA"
```

- 已录的对局不重打，已有文件不重写。随时可以在调用结束后换回原命令。
- `--data-root` 用绝对路径。相对路径按 producer 的 checkout 解释。
- 正式研究不带 `--producer`，用 `--part formal`。每次派发和发布前都会问[原准入检查](rl-open-study.md#执行入口的准入)，未注册就拒绝。若同数据根里的前置诊断单元由已登记旧 producer（`52e5426e`）录制，正式研究的只读冷核查会按 `52e5426e` 冻结身份重建并逐项核对全部非 `loop` 冻结字段与开局登记，同时继续拒绝用当前代码续跑旧诊断单元。
- 正式采集原有的“三个分区各开一个进程”与本工具不能同时使用，二选一。

## 跨机器离线任务分片（正式三分区）

让已冻结且已注册的正式开放研究（`--part formal`，仅限 `train` / `dev` / `calibration` 三个开放分区）在另一台已授权 Linux 计算环境（例如 Colab CPU）独立采集不重叠任务，再回到唯一权威协调器**强制独立重放核验**并按原顺序合并。同时支持**当前正式 producer** 与**已登记旧正式 producer `52e5426e`**（使用干净的 `52e5426e` checkout 传 `--producer $OLD`，不修改 `training/loop`、不伪造 `gate`/`selection.json.gz`、不迁移或改写既有父局/分叉/历史日志字节）。

**安全与不变量边界：**
- **无网络与无权限扩张：** 所有命令由用户在已授权环境中显式执行；不启动网络服务、不读取账户/密钥、不发起外网回调、不改权限，也不共享跨机锁。
- **新旧正式 producer 精确绑定与旧契约边界明示：**
  - **当前 producer（`role: "current"`, `gate: "v2"`, `proof_contract: "ab.loop.replay-proof.v2"`）：** 绑定 `open/registration.json.gz`（v2）、`open/selection.json.gz` 与 `open/sealed-schedule.json` 摘要及实时诊断决策。
  - **旧冻结正式 producer `52e5426e`（`role: "earlier"`, `gate: "none-legacy-v1"`, `proof_contract: "legacy-native.v1"`）：** 精确绑定 `52e5426e4158b34be2e2a225127cae9f64ab4703` 干净 checkout + `a4d23fc2` 引擎 + 既有 `study`/`order`/`profile`/`engine`/`producer`、原生 v1 正式注册（`ab.loop.open-registration.v1` + `open/sealed-schedule.json` + 实时诊断决策与前置诊断单元代码一致，**无 `gate.py` 与 `open/selection.json.gz`**）与原生 9 字段 `proof` 契约。任何不完整来源（缺 v1 注册、缺封存日程、缺前置诊断单元）、父局证明冒充分叉证明，或试图用新 producer 冒名旧身份（以及旧 producer 冒名新身份）均直接拒绝。
- **最小任务包（绝不含封存/测试/资格赛/私密数据）：** `shard-export` 仅打包 `shard.json`（带 SHA-256 密封 `task_seal`）和 `task.tar`（仅含 `protocol.json.gz` 与 `pilot/order.json.gz` 两份冻结元数据）。`shard.json` 精确绑定现有正式注册摘要（**不导出** `open/sealed-schedule.json` 本身、诊断单元或 `openings/`）、`study`/`order`/`engine`/`profile`/`producer` 身份、每项任务的 `split`/`ordinal`/`split_ordinal`/`job`/`artifact`/`attempt_number`、是否 `--retry-failed` 以及是否要求全分叉重放（`require_fork_replay`，默认 `--fork-replay auto` 严格按冻结表 `formal.fork_proof_families` 与 `mode == 'full'` 绑定；**禁止**用 `--fork-replay none` 放宽任何原冻结强制分叉证明局）。支持显式 `--positions P ...`（单局/多局/乱序自动归并排序，拒绝重复、已租用、已暂存活跃尝试、越界或与 `--count`/`--skip` 混用）。
- **唯一权威协调器与非重叠租约：** 权威端在 `rl-loop-parallel/<研究>/shards/<shard_id>.json` 维护密封的权威分片账本。已被 `open`/`staging` 分片租用的局号同时阻止重叠的 `shard-export` 与重叠的本机 `collect`（互不重叠的分区或区间仍可并发推进）；远端绝不直接写入权威数据根。
- **远端复用既有 worker 与断点恢复：** `shard-run` 仅在远端自己的隔离 `--work-dir` 中运行既有 `worker.py`（`shard-game`，受 `fenced` 写围栏、`Limits` 资源保护与单线程限制）。支持 `--workers`、`--max-games`、`--max-minutes`、`--job-minutes`；断线、超时或 worker 崩溃后重跑同一命令即从 `--work-dir` 接续未完成局，全部完成后原子写出密封结果包（`result.json` + `result.tar` 与 `result_seal`）。
- **权威端默认强制独立重放（零信任远端自封）：** 远端 `result_seal` 仅保证传输完整性，**绝不作为可信来源**。`shard-import` 不信任远端自述终局、`summary`、π/V/Q 标签、Q 分叉结果/付款、远端 proof、文件哈希或远端审计日志，也不允许结果包夹带 `events.jsonl`、`index.json`、`datasets/`、`open/`、符号链接、越界路径或未要求的证明。导入前先核对权威端实时注册/诊断/既有历史字节与既有证明（`_survey` / `_unmoved`），对照权威本地账本校验任务清单与归档白名单，逐局在临时目录执行 `Part.check_game`（`proof.reopen` + `proof.evidence` + `seats.check` + 精确文件集合），并对**每一局已打对局默认强制执行权威独立 `proof.prove(...)`**（不可关闭）：
  - 逐帧校验父局模拟、真实终局（`status`/`winners`/`ending`/`seconds`）、双边统计与追踪、`recording.json.gz` 全部 π/V/Q 样本头、精确 `summary`/`evidence` 字段集合以及 `economy`/`diagnostics` 快照，拦截“保持 `evidence` 与世界 checksum 不变、仅改 `summary` 终局与 π/V 标签并重封”等伪造。
  - 凡 `require_fork_replay=true` **或录制携带任何 Q 分叉、付款、干预结果或 Q 证据的对局**，强制重放全部对应分叉（默认 `proof.prove(..., branches=True)`，启用分叉调度时见下节），逐字段核对 `attempts`/`comparison`/`execution` 付款回执；`require_fork_replay=true` 时同步全字段比对远端证明（含 `52e5426e` 原生 9 字段，拒绝父局证明冒充）。
  - 权威端在重放通过后由协调器亲自写出对应官方证明（`pilot/replayed-forks/` 或 `pilot/replayed/`），后续 `quality` 准入与 `replay` 无需重复重放同一局。
  - 每局重放都在自己的只读 `shard-verify` helper 进程里运行，`--workers 1` 也一样，协调器自己从不重放。保留 `fenced(archive, None)` 零写围栏、单线程与前后文件 SHA-256 二次核对。资源规则见[导入时的资源保护](#导入时的资源保护)。
- **强制权威复验算力与吞吐代价（如实说明）：** 因为外来原始录制不可信，权威端在 `shard-import` 必须亲自运行真实模拟重放（父局 1×；凡带 Q 分叉的对局还包含对应分叉重放 1×），并在导入输出 `verified_replay` 中如实上报 `parent_only`/`with_forks`、`observed_workers`、`seconds` 与 `processor_seconds`。跨机器分片**不是零算力导入**；由于导入阶段直接生成并发布了权威官方证明，相对单机“先采集再官方重放”两遍流程，权威端真实节省的主要是原本第一遍采集与单独父局重放之间的重复父局算力，且受权威机核数与内存上限约束，不要将远端采集速度直接当作权威吞吐或已验收收益。
- **隔离、按序发布、幂等与恢复：** 全部未验或核验失败的结果包严格保持隔离，零写入研究目录、`attempts/` 或分片状态，不计入训练/质量/早停。乱序到达且通过全量权威重放的合法包先暂存在 `attempts/`（输出明确区分已发布 `published`、已发布证明 `published_proofs`/`published_parent_proofs` 与仍待前序空缺的 `waiting`，绝不把仅接收/暂存当作可训练数据）；一旦前置空缺补齐（前序分片导入或本机 `collect`），即按冻结分区顺序依次硬链接发布（`summary` 最后落位，已有文件只比对不覆盖）并同步落位对应权威证明，整分区齐备时自动闭合分区（`results`/`datasets`/`counts`）。重复导入完全相同的合法结果包返回 `status: "duplicate", changed: false`（零改动）；同 `shard_id` 内容不同则拒绝。导入中途若遇 `SIGKILL`（`state: "staging"`），重跑同一 `shard-import` 自动恢复；远端彻底断线或超时后，用 `shard-release` 显式回收并永久吊销旧 `shard_id`（拒绝迟到的僵尸结果包），再重新派发（递增 `attempt_number`）或由本机接管。对局自身失败记录沿用原 `failed-<digest>.json.gz` 规则与 `--retry-failed`。

### 分片父局和分叉共用进程限额

`shard-run`、`shard-import` 和 `shard-import-batch` 各自接受 `--branch-parallel`。两端可以独立启用，任务包、回传包与租约格式不变。省略开关或使用 `--workers 1` 时，仍由一个进程负责一整局。以下示例沿用已有的导出和传输步骤，在相应机器上分别运行。

```bash
python3 -B tools/loop_open_parallel.py shard-run --shard "$TASK" --seal "$TASK_SEAL" \
    --engine "$ENGINE" --profile "$PROFILE" --work-dir "$WORK" --output "$RESULT" \
    --workers 4 --branch-parallel
python3 -B tools/loop_open_parallel.py shard-import --part formal --sheet "$SHEET" \
    --engine "$ENGINE" --profile "$PROFILE" --data-root "$AUTH_ROOT" \
    --result "$RESULT" --seal "$RESULT_SEAL" --workers 4 --branch-parallel
```

- **远端**先启动自然父局。每读到一个完整的探针检查点，就核对父状态、预览和候选，为每个选择排入一个隔离任务。释放的槽位优先处理已就绪分叉。父局和分叉都完成后才按原顺序组装录制。需要随包提交证明的局再用同一队列重放父局及分叉。仅在整局成功后写最终回执，未触发、失败和超时未决沿用原有归档语义。
- **权威端**先依照本地冻结注册和实际录制判定复验范围。有分叉时由独立进程执行 `proof.prove(..., branches=False)`，保留自然逐帧、经济、诊断和无付款差异核验。另为每个候选从自然历史恢复对应状态，重新执行至终局，比较整行摘要。协调器核对所有局号、来源、探针、候选和完整父局事实，再逐组复核支付、比较结论及官方证明。即使远端无需提交证明，带 Q 分叉的录制也必经这一步。没有实际分叉的局走原整局复验。全部通过后仍按冻结顺序由唯一协调器发布。
- **限额与恢复**以每次命令为单位，所有子任务共用 `--workers`，每个进程受 `--job-minutes` 限制。远端的局数和时间预算只限制新父局。使用原工作目录重试时，远端逐项复查已验收的子任务，重建中断的暂存目录。权威端只复用完整整局回执，还会比对本地日志中该组 `verify_piece_done` 的摘要。部分复验中断时整局重验。导入在解包前按冻结候选上限预算锁、日志、临时文件与 inode，取得实际分叉清单后重新计费。
- **批量复验**沿用单包的共享队列。单个协调器依次接收各包，每包复验完成才能进入暂存提交。旧验证器的回执在代码变化后失效。参见 [#190 联合验收清单](rl-open-shard-joint.md)。

#### 复现跨机调度验收

轻量回归不需要模拟器，使用手写回执、文件操作和独立 Python 进程，覆盖断点、错位、篡改、限额和资源退让。

```bash
python3 -B -m unittest -v tests.test_shard_branch tests.test_open_parallel.GuardTests \
    tests.test_open_parallel.StopRuleTests tests.test_open_shard_guard.GuardedReplayTests \
    tests.test_open_shard_space.BillTests
```

真实验收仅在获准运行短局的环境执行。使用已有 `AOE2_sim a4d23fc2` 的父目录作为 `PYTHONPATH`，并将本仓库的 `tests` 目录加入搜索路径。测试只在临时目录生成公开测试表和数据。测试表在冻结前固定诊断条件，允许短局全部超时仍选中带 Q 的变体。正式表与训练准入保持原样。

```bash
PYTHONPATH="$ENGINE:$PWD/tests" python3 -B -m unittest -v \
    tests.test_open_shard.ShardBranchParallelTests \
    tests.test_open_shard.ShardMandatoryReplayAndPositionsTests.test_non_mandatory_q_fork_outcome_and_payment_forgeries_and_economy_forgery_rejected_by_default
```

第一项基准使用原模拟器的 60 秒自然时限和 30 秒探针。四个不同父局各要求三个合法候选，前两局随包提交证明，权威端复验四局全部十二个分叉。对同一份导出租约分别使用旧入口和 1、2、4 路，资源允许时再试 8 路。逐字节比较 `result.tar`、`result.json` 和完整发布目录，包含支付证据、未决原因、官方证明和分区闭合产物。同一租约无需排除时间或运行标识。另测重复导入、缺口补齐、进程死亡恢复和降级。

基准在标准错误输出每组 JSON，包括命令墙钟时间、峰值 RSS、线程数、每个 PID 的工作起止时刻与 CPU 增量。远端读 `activity`，权威端读 `verified_replay.activity`。其中 `tasks` 按局号与任务名去重，`peak` 和 `peak_branches` 按加载生产者后的工作区间统计。`parent_branch_seconds` 和 `branch_overlap_seconds` 是相应区间的重叠秒数。`cpu_peak`、`cpu_mixed` 和 `cpu_forks` 保留相邻两轮轮询中用户态加内核态时钟计数同时增长的 PID 和增量，分别对应全部进程、父局与分叉、多个分叉。短于采样间隔的任务可能没有样本。每种任务的 `processor_seconds` 来自 `wait4`，包含进程初始化。独立恢复前缀也会消耗 CPU，提速须以实测为准。

本次开发环境只执行轻量回归。真实对局、逐字节对照、实际并行峰值和速度尚未验收。

### 导入时的资源保护

`shard-import` 的重放与采集的对局遵守同一套限制，单路和多路没有区别：

| 情况 | 处理 |
|---|---|
| 内存、磁盘、inode 或整核配额不够 | 不解包，不启动任何重放。输出 `status: "paused"`，`stopped` 为 `low-memory`、`low-disk`、`low-inodes` 或 `low-cpu` |
| 解包、暂存、写证明或提交途中空间变少 | 下一次写入前暂停，见[磁盘预算](#磁盘预算) |
| 写入时磁盘或配额已满（ENOSPC、EDQUOT） | 同样暂停，`stopped` 为 `no-space` |
| 只够 1 路或少于 `--workers` | 按实际容量开，`degraded: true` |
| 运行中资源变少 | 不再开新重放。剩余内存低于 `--reserve-gib` 的一半时结束局号最大的重放，只剩一个也会结束 |
| 单局超过 `--job-minutes`，进程崩溃，或没有完整报告 | 记为 `verify_lost`，不算有效结果，也**不算对局失败**，本次暂停 |
| Ctrl-C 或 SIGTERM | 第一次等在跑的重放结束后暂停，第二次立即结束它们 |
| 协调器被 SIGKILL | 内核随即结束它的重放，重跑同一命令即可 |
| 任何一局核验不符 | 整包拒绝，结束其余重放，前面合格的局也不留痕迹 |

**暂停不是结论：** 退出码 75，不算结果包不合格。除了[已开始发布](#磁盘预算)的情况，研究目录和 `attempts/` 不变。分片保持租用，本机 `collect` 和其他分片都不能取走这些局，`shard-release --expired` 也会跳过它（列在 `kept_paused`），只有指明 `--shard` 才会释放。资源恢复后重跑同一条 `shard-import`，不需要重新远端采集。

- **沿用本机已认证的重放。** 每局通过后，协调器在 `replayed/<分片>-<seal>/` 记一份本机认证回执，绑定结果包、文件哈希、权威日程、研究与代码身份、核验代码、证明摘要及本机账本前缀。必须与 `events.jsonl` 的成功重放记录一致。密钥不可用、旧版未认证回执、外部拷贝、内容改写或损坏都要重新重放。导入完成、整包被拒或分片释放后删除。
- **暂停名单只列核实过的局。** `paused.replayed` 里每一局的回执都已按上面的条件逐项核对，核对时直接读结果包，不解包。回执存在但不成立的局列在 `doubtful`，也算在 `remaining` 里，恢复后重新重放。
- **归属可查。** `events.jsonl` 的 `verify_started`/`verify_done`/`verify_lost` 与 `shard_paused` 写明局号、分片、PID、退出码、原因、内存峰值和耗时。`verified_replay.replays` 列出每局采用的那次重放，`reused` 是沿用回执的局。
- **槽位上限按协调器计。** 对局、分叉、核对批次和导入重放共用 `--workers`，同一研究又只有一个协调器，所以不会多开一路。同一台机器上另一项研究或 `shard-run` 有自己的上限，彼此只通过实时剩余内存和磁盘约束。

#### 磁盘预算

解包前先算出本次导入还要写的全部内容，按研究所在文件系统的块大小取整，并计入 inode：

- **计入：** 解包的文件和目录，每局的 `protocol`/`order`/`schedule` 副本，重放进程的任务和日志，回执，证明，attempt 的目录和记录，分片记录，账本。本次能补齐整个分区时还包括数据集。
- **不计入：** 结果包本身，它已在磁盘上。硬链接不重复计文件内容，但计目录。
- **条件：** 剩余空间减去预算仍不低于 `--disk-gib`（默认 5 GiB），剩余 inode 减去预算仍不低于 1024。不满足就暂停，不会降低这两条线。`paused.disk` 写明需要多少、现有多少。

预算是偏多的上限。两局真实 60 秒对局的包为 240 KiB，预算约 1.6 MiB、169 个 inode，其中一半以上是闭合分区的余量。

之后每写一个文件、每解包 1 MiB 都用剩余预算重新核对一次，同时查看停止信号。中断后的状态取决于进度：

| 中断时机 | 留下什么 | 分片状态 |
|---|---|---|
| 全部 attempt 就绪之前 | 只有已完成重放的回执。本次的临时文件和 attempt 都撤回 | `open` |
| 开始发布之后 | 已发布的局和它们的证明有效，其余在 `attempts/` 等待。`paused.placed` 列出已发布的局 | `staging` |

两种情况都重跑同一条 `shard-import`。发布只在两局之间停，不会主动停在一局的几个文件中间。如果恰好在一局中间写满磁盘，这一局因为还没有 `summary` 而不算存在，恢复后补齐。导入只清理自己的临时文件，以及同一分片上次被强制结束时留下的临时文件。

正在运行的重放不因磁盘变少而结束，它们几乎不写盘。暂停本身要写一条记录和一行账本，会用到保留空间。连这也写不下时输出 `noted: false`，租约不变。

### 证明何时落位

乱序到达的局先暂存，它的证明也暂存，两者都不算已发布。前面的空缺由后续分片或本机 `collect` 补上时，每局发布后紧接着落位自己的证明，之后的 `replay` 不再重跑这些局。

- `collect` 与 `replay` 输出 `parallel.proofs`：`landed` 是本次落位的证明，`pending` 是仍在等对局发布的证明。`shard-status` 的 `pending_proofs` 随时可查。
- 对局还没发布时运行 `replay`，等待中的证明原样保留，不报错也不作废。
- `parallel.reused` 是沿用已完成尝试、没有重打的局。

### 显式命令

```sh
P="python -B tools/loop_open_parallel.py"
# 当前正式 producer：省略 --producer；若续跑已冻结旧正式 producer 52e5426e，须显式加 --producer "$OLD"
AUTH="--part formal --engine $NEW --profile $PROFILE --data-root $DATA"

# 1. 权威端：查看分片与导出不重叠任务包（打印 shard_id 与 task_seal，另行保存）
$P shard-status --part formal --data-root "$DATA"
$P shard-export $AUTH --split train --count 8 --output runs/shards/t1      # 默认 --fork-replay auto
$P shard-export $AUTH --split dev   --count 8 --output runs/shards/d1      # 不与 t1 重叠，可多包并行
$P shard-export $AUTH --positions 1 --output runs/shards/p1                # 显式指定单个或多个冻结局号

# 2. 已授权远端 Linux 环境（独立目录，无权也不需要访问权威 $DATA）：
#    把 runs/shards/t1 与 task_seal 带到远端（相同 producer checkout、a4d23fc2 引擎与规则预设）
$P shard-run --shard /work/t1 --seal "$TASK_SEAL" \
    --engine "$REMOTE_NEW" --profile "$REMOTE_PROFILE" \
    --work-dir /work/w-t1 --output /work/r-t1 --workers 2                  # 断线/暂停后重跑同一命令续跑
#    若为旧 52e5426e 正式研究，远端同样必须传 --producer "$REMOTE_OLD"（拒绝新 producer 冒名）

# 3. 权威端：默认强制独立重放（父局 + 全部已录 Q 分叉/付款）并按冻结顺序发布，可加 --workers N 安全并行复验
$P shard-import $AUTH --result runs/results/r-t1 --seal "$RESULT_SEAL" --workers 2

# 4. 远端永久断线/超时时：权威端吊销旧租约并释放局号（之后拒绝迟到的旧结果包）
$P shard-release $AUTH --shard "$SHARD_ID" --reason "remote-disconnected"
$P shard-release $AUTH --expired --reason "lease-timeout"
```

### 批量发包和批量权威导入

同一正式研究可以用两个 JSON 数组各启动一次权威命令。沿用上文的 `P`、`AUTH` 和冻结时的 `--producer`。相对路径从命令的工作目录解析。发包清单只在权威机使用，各远端仍各自接收一个 v1 任务包及其 seal，使用原 `shard-run`。

`exports.json` 示例假定第 1、2 局属于 train 且尚未派发。

```json
[
  {"positions": [1, 2], "split": "train", "output": "runs/shards/a", "ttl_hours": 12},
  {"split": "dev", "count": 2, "output": "runs/shards/b", "fork_replay": "all"}
]
```

按数组顺序选取剩余可用局号。单项接受 `output` 及单包选项 `split`、`upto`、`count`、`skip`、`positions`、`retry_failed`、`fork_replay`、`ttl_hours`。默认过期阈值为 24 小时。显式局号不能与数量或跳过偏移混用。整份清单先查越界、封存分区、强制分叉要求、租约冲突和重复或嵌套输出目录。自动分配也扣除前项已选的局号。

`results.json` 的每项填写独立远端返回的目录和实际 64 位小写十六进制 `result_seal`。下面的占位符需替换。可乱序返回，也可以只接收一部分。

```json
[
  {"result": "runs/results/b", "seal": "<RESULT_SEAL_B>"},
  {"result": "runs/results/a", "seal": "<RESULT_SEAL_A>"}
]
```

```sh
$P shard-export-batch $AUTH --manifest exports.json
$P shard-import-batch $AUTH --manifest results.json --workers 2 --branch-parallel
```

Python 入口为 `shard.export_shards(part, select, engine=..., profile=..., packs=...)` 和 `shard.import_shards(...)`。两者接受相同结构的非空列表和可选 `limits`、`launch`、`say`。导入可传 `branch_parallel=True`。原单包接口和远端格式继续可用。

每条批量命令只创建一个权威 `Part`，持同一把 `coordinator.lock`，执行一次 `_survey` 和一次既有证明检查。每包仍核对本地登记、版本、租约、seal、归档和文件。每个新父局和所有适用的 Q 分叉均独立重放并核查付款。每包重算空间预算，仍在启动和发布等关键点用 `_unmoved` 重读 SHA-256。没有跨命令的历史免检、额外的并行写者或嵌套 worker。导入按清单逐包处理，各分区按冻结顺序发布。

**判读和恢复**

| 情况 | 输出和处理 |
|---|---|
| 发包部分成功或断电 | `export-batches/<batch_id>.json` 密封计划局号和尝试编号。计划本身不占租约。每个包先保存独立 `open` 记录，再把已自验目录改名到目标。重跑相同清单，已发包核对后报 `duplicate`，租约已写但输出未确认的报 `recovered` 并沿用原 seal 和到期时间。已导入或释放的包不重派。已确认输出丢失或未派局号被占用时停止，防止自动改派。 |
| 过期和迟到 | 沿用显式回收规则。到期仍占用，`shard-release --expired` 跳过暂停及提交中的包。吊销后旧结果永久拒绝。重新发包使用新输出目录和新清单。 |
| 导入有坏包 | 单包证据不合格会报 `refused`，独立的后续包仍可接收。退出 1。公共历史异常或提交异常会中止整次命令。先查 `shard-status` 及 `events.jsonl`，修复后重跑。 |
| 资源不足或部分发布 | 退出 75。发包看 `resume_index`，导入看 `packs` 和 `unprocessed`，下标从 0 开始。恢复资源后重跑原清单。只复用本机日志与密封回执均吻合的重放。提交中断的包保持 `staging`，必须用原结果继续。批量导入日志的 `run` 带批内下标，末段为协调器 PID。 |
| 已接收但未发布 | 成功退出 0。导入的 `packs[i].published` 等字段描述该步实际落位，可能包含前面等待的包。批末仅汇总本次成功接收或验证重复的包。只有游戏文件和对应权威证明都落位的局才进 `ready`。另列 `waiting`、`pending_proofs` 和 `failed`。分区闭合另看 `closed_splits`。 |

标准错误流中每个批次各有一行 `shard-init` 和 `shard-history`。后者列出历史局数、证明数、命中和重新检查数。标准输出含初始化、历史检查、发包规划、逐包和总耗时（秒）。新导入还列出 `prepare_seconds`、`verified_replay.seconds` 和 `publish_seconds`。重放计时已包含在逐包总计内。资源峰值覆盖协调器本次运行至该包的区间。

### 批量验收记录（#184）

```sh
python3 -B -m tests.test_open_shard_batch BatchTests.test_single_and_batch_bytes_and_counts -v
PYTHONPATH="tests:${PYTHONPATH:-}" python3 -B -m unittest -v tests.test_open_shard_batch tests.test_open_parallel.GuardTests tests.test_open_shard_guard.GuardedReplayTests
```

VPS 上 25 项轻量测试通过。计时样本使用 1 局既有记录、1 份既有父局证明、2 个各含 1 局的包、1 个重放槽，按第 2 局再第 1 局返回。使用合成生产者、录制与子进程判定，真实执行封包、SHA、锁、资源调度、回执、暂存和硬链接发布。

| 操作 | 权威初始化 / 历史检查次数 | 初始化秒 | 历史检查秒 | 已有证明秒 | 逐包秒 | 总秒 |
|---|---|---:|---:|---:|---|---:|
| 批量发包 | 1 / 1 | 0.000176 | 0.018478 | 0.000843 | 0.039354、0.031162 | 0.100191 |
| 批量导入 | 1 / 1 | 0.000184 | 0.015214 | 0.000666 | 0.201151、0.269452 | 0.491244 |

逐次单包对照发包、导入各出现 2 次历史检查。批量导入的两个合成核验子进程各用时 0.108 秒。固定时钟、相同起始账本和顺序时，任务身份、编号、覆盖、任务包及最终研究文件逐字节一致。独立运行时创建及到期时间会改变任务 seal 和绑定它的结果 seal，账本的运行号、PID、时间和批次字段也会不同。这些数字只用于复核协调流程，不能外推正式吞吐。

Dot 单独运行下列真实短局对照。测试用既有公开 60 秒原生模拟夹具，先导入 2 局及证明，再在两个隔离根上分别执行两次单包和一次双包。逐包独立采集，比对含录制、证据、付款及分叉证明的原始结果归档，逆序导入，核对权威重放、发布顺序、分区闭合及最终研究全目录。VPS 未运行真实对局、旧生产者实机回归、正式研究或长局。

```sh
PYTHONPATH="tests:$NEW" python3 -B -m unittest -v tests.test_open_shard_space.BatchParityTests
```

### 两个本地独立根 / 进程演练（公共短录制、20 局后续跑、旧 52e5426e 正式研究与强制复验回归）

以下演练全部使用公开短录制（含未改写 `Session.step` 的 100% 原生 60 秒 `AOE2_sim a4d23fc2` 真实超时父局）与两个完全独立的本地目录（权威根 `auth` 与隔离远端根 `remote`）和独立子进程（不连接真实 Colab、GPU、用户研究或真实封存）：

```sh
# 需将 AOE2_sim a4d23fc2 放到 PYTHONPATH（例如 $NEW）
PYTHONPATH="tests:$NEW" python -B -m unittest -v tests.test_open_shard.ShardContinuationAfter20Tests
PYTHONPATH="tests:$NEW" python -B -m unittest -v tests.test_open_shard.ShardEarlierProducerTests
PYTHONPATH="tests:$NEW" python -B -m unittest -v tests.test_open_shard.ShardRecoveryFailureAndOverlapTests
PYTHONPATH="tests:$NEW" python -B -m unittest -v tests.test_open_shard.ShardSecurityAndForgeryTests
PYTHONPATH="tests:$NEW" python -B -m unittest -v tests.test_open_shard.ShardMandatoryReplayAndPositionsTests
PYTHONPATH="tests:$NEW" python -B -m unittest -v tests.test_open_shard_guard
PYTHONPATH="tests:$NEW" python -B -m unittest -v tests.test_open_shard_space
```

`test_open_shard_space` 用真实 60 秒公开对局的结果包，只有剩余空间、写入错误和信号由测试指定。虚拟磁盘按导入真实占用的块和 inode 扣减，不会填满真实磁盘。

其中 `ShardContinuationAfter20Tests` 演示了前 20 局后跨三分区多包分片与 `quality` 准入等价；`ShardEarlierProducerTests` 覆盖了真正由 `52e5426e` 冻结注册的正式研究在已有父局后导出/远端采集/并行权威重放接续/质量核对及新旧冒名拒绝；`ShardMandatoryReplayAndPositionsTests` 覆盖了未改写 60 秒真实超时父局伪报 `conquest/win` 拦截、非强制 proof 局篡改 Q 分叉结果/付款与 `economy` 拦截、不可放宽强制分叉证明及显式 `--positions` 正反例。**本演练只验证软件调度、强制重验、旧 producer 兼容与合并等价，不替代 Dot 上的真实长局多机实测与生产切换验收。**

## 限制

- 只支持 Linux 和本地文件系统。
- 每局启动一个新进程，要多花几秒加载和核对引擎，短局的收益会更小。
- 锁和进程检查只在一台机器内有效。
- 本工具不能拟合，不能打开测试、资格赛或封存对局。
- 基准通过只说明调度正确，不说明 Bot 强弱，也不代表批准正式采集。

## 测试

需要引擎 `a4d23fc2` 在 `PYTHONPATH` 上，不推进真实对局。各类互不依赖，可以分别并行运行：

```sh
python -B -m unittest tests.test_open_parallel.EqualTests         # 其余类同理
```

| 类 | 内容 |
|---|---|
| `EqualTests` | 原命令、1 个和 2 个 worker 的整个研究目录逐字节相同，含分叉、证明和数据集 |
| `BoundaryTests` | 早停位置与原命令相同，边界外的对局留存并标明 |
| `CrashTests` | 协调器真实 SIGKILL、worker 死亡、超时、停止信号、失败记录 |
| `IdentityTests` | 另一控制器、镜像、开局或席位数据冒名，文件缺少、多出或是链接，都拒绝。拒绝后重打，结果与原命令相同 |
| `RecoveryTests` | 补齐研究目录里残缺的一局，指出冒名的一局，发布到一半被 SIGKILL 后接上 |
| `RouteTests` | 前面单元的错录、残缺、哈希变化都不会启动后面的单元，修好后重新判断。真实判定的单元正常转到下一个，结果与原命令相同 |
| `RefusalTests` | 第二个协调器、重复认领、原命令同时运行、篡改的暂存文件 |
| `ProofTests` | 重放不一致时不写证明，局数预算 |
| `EarlierProducerTests` | 用 `52e5426e` 的干净 checkout 接续已有的 1 局，并拒绝同样的反例和冒充的分叉证明，checkout 保持不变 |
| `FormalTests` | 正式研究缺注册时拒绝 |
| `BenchTests` | 基准流程本身 |
| `CacheSecurityTests` | 持久缓存缺失/损坏/重封（含缺失 proof 伪造、轨迹伪造跳格、篡改 proof 更新缓存 SHA）、丢 `events.jsonl`、同大小同 `mtime` 篡改、合法 proof 变更、正式研究注册准入不受持久缓存干扰、以及 helper closure/inspect 异常与结果替换均正确拒绝并保持逐字节等价 |
| `ConcurrencyAndResourceTests` | 2 路与 4 路同输入逐字节一致、真实 4 路并发与阶段/RSS/磁盘统计、内存不足自动降级与安全停止 |
| `ScaleTests` | 832 父局正式研究计划的线性状态/进度扫描回归 |
| `AtomicReadAndGateDedupTests` | 大小文件同进程原子读竞态（旧 SHA 替换新值再恢复原字节）、同大小同 `mtime`/重压缩/正常更新、`Watch` 同进程合法移走/增改/篡改 proof 立即重验、`Part.claim` 新旧生产者（含无 gate `52e5426e` 与有 gate 现生产者）缓存前原子替换/同长替换/ABA/跨线程竞态/恢复原内容/连续领取及新旧读取次数对比，以及新旧生产者正式 worker 与 `gate.permit` 一次核验同时推导决策与身份的调用计数、计时和拒绝回归 |
| `BranchParallelTests` | 单父局多探针分支级并行采集与全分叉重放（1/2/4 worker 与原命令逐字节一致、真实 ≥2 分支并发与 `branch_overlap`/`phase_cpu` 统计、同种子重跑、重复调用零启动）、分支 SIGKILL/错误/超时/重复锁 75/协调器 SIGKILL 断点无重复恢复、父局失败记录与 `--retry-failed`、损坏/替换自另一父状态或另一探针的分支在采集与重放双侧拒绝、新旧生产者（含 `52e5426e`）恢复阶段缺失/篡改/歧义重封父局重放中间回执拒绝、四父占满 4 槽同时到达探针的零超配优先分支排程与 1 槽回退有界进展、早停边界一致、内存/磁盘确定性降级与低内存回收、以及 `52e5426e` 旧生产者分支并行兼容与洁净 checkout 校验 |
| `RealSimBranchParallelTests` | 使用真实 `AOE2_sim a4d23fc2`（非走时钟替身）的公开短录制验收：单父局 2 个真实到达探针（6 个真实合法分支，含真实支付差异与无差异对比）+ 1 个 `not-reached` 探针，通过 `bench --branch-parallel --games 1 --workers 2` 在采集与官方全分叉重放双阶段实现 ≥2 个真实分支 worker 同时活跃并与原单进程逐字节一致；45 秒真实超时未决短局在新旧生产者（`52e5426e` 与当前版）下的三臂逆序采集与重放逐字节一致、父局探针快照不变及全部必需/变更/额外/部分父局重放中间回执重封拒绝矩阵；真实延迟退款（首窗口第 2 拍结束、第 4 拍取消退款组拒比较与无退款正控）及真实 `screen-switch` 的 `no-payment-difference` 与 `branched` 与 `games.play` 逐字段一致 |
| `GuardTests`、`StopRuleTests` | 锁、资源限制、停止规则的单调性 |
| `test_open_shard.ShardContinuationAfter20Tests` | 真实短录制 `mode='full'` 正式研究在前 20 局后续跑：跨 `train`/`dev`/`calibration` 5 个不重叠分片在独立远端根采集、乱序导入按原序发布与分区闭合、前 20 局历史文件零改动、全目录逐字节 `compare` 与正式 `quality`/准入结论与单机一致 |
| `test_open_shard.ShardEarlierProducerTests` | `52e5426e` 诊断单元接续当前 producer 正式研究，以及真正由 `52e5426e` 冻结并 v1 注册（无 `gate`/`selection.json.gz`）的正式研究在已有父局后的导出/远端采集/并行权威重放接续、字节与 `quality` 准入等价、不完整来源与新旧 producer 冒名/父局冒充证明/终局伪造拒绝，`52e5426e` checkout 零改动 |
| `test_open_shard.ShardRecoveryFailureAndOverlapTests` | 远端 `--max-games` 暂停/worker SIGKILL/超时断点恢复、权威端 `--expired` 租约释放与僵尸包永久拒绝、对局失败记录与 `--retry-failed`、导入中途真实 SIGKILL 恢复、合法重复包幂等无变更、分片与本机 `collect` 重叠拒绝 |
| `test_open_shard.ShardSecurityAndForgeryTests` | 篡改 Q 分叉并重算内部摘要与远端 proof 被权威真实 `proof.prove(..., branches=True)` 拦截；以及错 seal、夹带 `events.jsonl`/额外文件/符号链接、缺局/缺文件/缺分叉证明、父局证明冒充分叉证明、未要求证明偷渡、换局冒名、伪造未知 `shard_id`、同 `shard_id` 冲突重导、删 `events.jsonl` 强制重查、历史文件同大小同 `mtime` 篡改、缺注册、错误预设与非正式单元拒绝，全部零污染 |
| `test_open_shard.ShardMandatoryReplayAndPositionsTests` | 未改写 60 秒真实 `AOE2_sim a4d23fc2` 超时父局仅改 `summary` 为 `conquest/win` 与 π/V 标签并重封（原始 evidence 与 checksum 不变）被默认 `shard-import` 拦截且发布根/状态/统计零变化；非强制 proof 局篡改 Q 分叉结果或付款回执并重封及篡改 `summary['economy']` 在串行与 `--workers 2` 并行下均被默认拦截；禁止 `--fork-replay none` 放宽强制分叉证明；显式 `--positions` 单局/多局/乱序/已租用/已暂存活跃尝试/重复/混用选项与默认 count 全回归 |
| `test_open_shard_guard.GuardedReplayTests` | **受控模拟，不含对局：** 真实子进程假装重放，内存、磁盘、核数由测试指定。覆盖不足 1 路、1/2/4 路、与对局共用槽位、运行中变少、超时、崩溃、无报告、两次信号、伪造时结束其余进程，以及核对批次的同一套限制 |
| `test_open_shard_guard.PausedImportTests`、`ResumedImportTests` | 真实短局重放，仅资源读数由测试指定：不足 1 路时零启动、租约保留；SIGTERM、协调器 SIGKILL、超时、重放进程死亡后只补跑剩下的局 |
| `test_open_shard_guard.LateForgeryTests` | 真实短局：最后一局伪造时整包零污染，且不影响另一个合法包已完成的重放；损坏的回执不被采用 |
| `test_open_shard_guard.ProofOrderTests` | 真实短局：远端乱序到达、本机补前序后证明依次落位，普通 `replay` 只重放本机的局，最终与原命令逐字节一致 |
