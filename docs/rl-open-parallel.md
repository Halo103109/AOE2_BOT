# 冻结对局并行采集与重放

2026-12-25 · [工具](../tools/loop_open_parallel.py) · [代码](../training/open_parallel/) · [测试](../tests/test_open_parallel.py) · [正式开放研究](rl-open-study.md)

一个协调器同时推进同一项研究里的多局，默认 2 个 worker。**研究目录的最终内容与原单进程命令逐字节相同。** 训练、门槛、选格和封存规则都没有改动。

**当前状态：** 只在“只走时钟”的假世界里验收过调度、断点和字节一致性。**真实对局的一致性、速度和内存还没有测**，须先在 Dot 上[跑基准](#先在-dot-上验收)，通过前不要用于正在进行的诊断。

## 怎么保证结论不变

原命令按冻结顺序逐局进行，每局开始前问一次停止规则。并行时分开处理“打完”和“发布”：

| 步骤 | 规则 |
|---|---|
| 派发 | 按冻结顺序。最多有 `--ahead` 局排在第一个未结算的对局之后，默认等于 worker 数 |
| 校验 | 协调器用原 producer 的读取函数核对日程、任务、三个原始文件、每个 Q 分叉和终局标签 |
| 发布 | 前面的对局都已结算，且**只看已发布对局**时停止规则仍要求这一局，才放进研究目录 |
| 停止派发 | 已发布加暂存的对局合起来满足停止规则时，立即不再开新局 |
| 边界之外 | 已打完但规则不再需要的对局留在暂存区，标为 `outside`，不参与任何判定 |

- **发布条件就是原命令开始这一局的条件**，所以研究目录在任何时刻都是原命令可能留下的状态。
- 提前停止派发是安全的：停止规则只会从“继续”变成“停止”，多打一局不会让它变回去。`StopRuleTests` 用随机顺序检查这一点。
- 边界之外的对局数不超过 `--ahead`。它们的文件、摘要和终局用 `status` 随时可查。
- 一次调用只处理一个单元，开始前仍由原规则确认轮到它。后续单元不会提前开始。
- `--workers 1` 时前一局结算后才开下一局，与原顺序相同。

可以这样证伪：同一冻结研究分别用原命令和本工具各跑一遍，`compare` 只要报出一个不同的文件，本工具就不成立。

## 谁能写什么

```
<数据根>/training/rl-loop/<研究>/             研究目录，只有协调器写
<数据根>/training/rl-loop-parallel/<研究>/    暂存和记录，不在原工具的读取范围内
    coordinator.lock    同一研究只有一个协调器
    claims/             每个任务一把锁，由活着的 worker 持有
    attempts/           每次尝试的任务、日志、暂存文件和结果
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
| 暂存文件被改动 | 记为 `refused`，不发布，立即报错 |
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

每个 worker 的计算线程固定为 1。每次调用的输出和 `events.jsonl` 都写明 worker 数、线程、内存峰值、剩余内存最低值、处理器时间和耗时。

## 先在 Dot 上验收

用公开的 [`reference-pilot-v2`](rl-reference-pilot.md) 首个开局族，在两个全新数据根里各实打 4 局并全分叉重放。它不是诊断单元，也永不训练。

```sh
unset GIT_EDITOR
python -B tools/loop_open_parallel.py bench --plan experiments/learning/reference-pilot-v2.json \
    --engine "$NEW" --profile build/siege-profile --games 4 --workers 2 --output runs/parallel-bench-2
```

- 先跑原命令，再跑 2 个 worker，两份原始录制都保留。`bench.json` 给出比较结果、两边耗时、`speedup` 和内存峰值。
- `status` 为 `PASS` 的条件是：两个研究目录逐字节相同，对局和证明齐全，且确实有两个 worker 同时在跑。速度只报告，不作为条件。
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
| `RefusalTests` | 第二个协调器、重复认领、原命令同时运行、篡改的暂存文件 |
| `ProofTests` | 重放不一致时不写证明，局数预算 |
| `EarlierProducerTests` | 用 `52e5426e` 的干净 checkout 接续已有的 1 局，checkout 保持不变 |
| `FormalTests` | 正式研究缺注册时拒绝 |
| `BenchTests` | 基准流程本身 |
| `GuardTests`、`StopRuleTests` | 锁、资源限制、停止规则的单调性 |
