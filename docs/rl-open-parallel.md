# 冻结对局并行采集与重放

2026-12-25 · [工具](../tools/loop_open_parallel.py) · [代码](../training/open_parallel/) · [测试](../tests/test_open_parallel.py) · [正式开放研究](rl-open-study.md)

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

- **安全缓存边界与同进程原子读（仅限单进程内存复用，不信任跨运行持久索引）**：同一存储或进程可自行重算的 SHA-256 只能作内容标识，不能为跨运行持久缓存里的派生行、轨迹/结果、身份、证明有效性或分区闭合结论授予真实性。因此，本工具**不加载也不信任**任何跨运行持久索引（如旧版残留或外部改写重封的 `index.json`）；每次运行的停止规则、单元路由、正式研究注册与数据准入、`proof` 存在性与逐字段核验一律从原始研究文件直接核定。仅在**同一可信进程内**，`ReadCache` 对原始文件的字节 SHA-256 与规范 `unseal` 解析来自同一份不可变字节缓冲并在读后二次核对磁盘字节，读取期间发生替换或变更时自动重读并核验，绝不将新内容缓存于旧 SHA；`Watch` 与 `gate.once` 按真实字节 SHA-256 核对全部输入（含 `replayed`/`replayed-forks` 证明增删与同大小同 `mtime` 篡改），任何一字节变动、文件增删、重压缩或丢失 `events.jsonl` 都会立即失效并触发完整原始核验，绝不凭 `mtime` 或文件大小跳过证据。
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
- 正式研究不带 `--producer`，用 `--part formal`。每次派发和发布前都会问[原准入检查](rl-open-study.md#执行入口的准入)，未注册就拒绝。
- 正式采集原有的“三个分区各开一个进程”与本工具不能同时使用，二选一。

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
