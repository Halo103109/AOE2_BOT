# 用 4f4f1133 新开公开参考研究

[预检报告](rl-open-migration-preflight.json) · [新表](../experiments/learning/open-study-v2.json) · [原表](../experiments/learning/open-study-v1.json) · [选格和训练门槛](rl-open-study.md) · [并行协调器](rl-open-parallel.md)

## 证据边界

| 用途 | BOT | SIM | 裁判包 |
|---|---|---|---|
| 旧研究原生产者 | `52e5426e4158b34be2e2a225127cae9f64ab4703` | `a4d23fc2b0dedc8554fe3be6dbf282ea75a53897` | v2 |
| 旧 SIM 上的现行采集代码 | `training/loop` 摘要 `5db68221…` | 同上 | v3 |
| 独立重标定 | 注册时记录 BOT 提交及源码摘要，同一份 `training/loop` | `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc` | v4 |

协调器基点是 `f51992775d0042ebd5c5d0f71275d8ca5f641bc3`。保留旧表为 CLI 默认值，后续新采集显式选 v2 表。表的版本和裁判包的版本分开。旧档只读，无复制样本、换标签、重签证明、接管租约或沿用选格。旧研究按原来的生产者、引擎、profile、数据根和原参数恢复。迁移无需启动旧任务。

`loop_reference.build` 构造 Study 时，`engines.admit` 先比对实际加载的 kernel、build、公开 rules 和默认 openings，再核对 Git 提交、树、索引及工作目录。引擎须是完整干净的独立 Git 目录，普通源码导出、链接工作树和有额外文件的目录均不获准。两个版本在不同 Python 进程中加载，使用 `-B`。不改 sim 子模块、未声明版本名单或验证器。原有裁判注册表只接受旧引擎。新增的 v4 独立核对引擎和生产者，使用单独的裁判包与缓存。新表恢复时还比对注册时 `training`、`tools` 和 `experiments/learning` 的源码摘要。

**可以原样使用同一套公开 siege-course-v4 profile。** 两份公开源码的默认 rules 相同，默认 openings 不同。新版在 economy 中增加 `gather_access`，显式旧书缺此键时保留原分配路径。新默认书套用旧预设得到 `ed40e802…`，与研究锁定的 `8459d351…` 不符。两侧使用同一目录中的原序 `match.rules.json` 和 `combined.json`，勿重排键。没有合法原件时，可在旧版干净 checkout 上通过已有公开课程导出到新空目录。

```bash
python3 -B -m tools.loop_siege_course profile --course experiments/learning/siege-course-v4.json \
  --engine "$OLD_SIM" --out "$PROFILE"
```

若规则、开局书、加载版本或构造核验不符即停。此路径不接受转换档、游戏 DAT、第三方脚本或私人资料。两份引擎源码间存在行为改动。PR146 的 `8baec3501660b5ee6157966f8abc03de583d76ad` 未纳入，双 Immortal PER 的耗时不能推算本研究的内置控制器耗时。

## 已复核的公开结果

静态报告通过 `python3 -B -m tools.loop_open_migrate preflight` 复算。它记录两份表的身份、四个诊断单元与正式研究的编号分配摘要和任务顺序。每版 924 个独立开局族，包含更新、审计、资格、测试、联赛和 40 个裁判封存族。两版无重合。四格最多 256 个父局，正式 832 个，分叉上限分别为 1152 和 3840。六种正式候选共用一份编号分配，只能冻结诊断选中的一种。静态报告中的封存组按独立根目录推算，注册时还检查旧目录实际预留和已登记日程。

VPS 使用本地 Git 对象中的两份公开 sim 源码，分别核对 tree 和运行内容四项摘要。两侧均在第 0 拍成功初始化。同一份显式 profile、种子 2391000、`rule` 对 `pressure`、6 秒上限、2 Hz、3 秒间隔，初始 session 校验值均为 `f0fc184cfb98ffa9428c5c9c29475efa4b0f3ca1c1be5382781786b13938d13e`。

```bash
python3 -B -m tests.open_migration_clock "$OLD_SOURCE" "$NEW_SOURCE"
```

这里的两个目录各包含对应公开版本的 `sim/`，无需安装。此测试在临时目录直接调用合成归档和 `proof.prove(branches=True)`。项目的 `tests.still_engine` 代替实际推进，只走时钟，拒绝全部命令。旧目录回归使用临时手写的登记元数据，包括后移的裁判日程。原目录文件内容、时间戳及 inode 在预检前后一致，重复采集命中本版缓存。该测试不产生可注册的研究。

| 观测 | 两侧结果 |
|---|---|
| 合法菜单与选择 | 席 1 可选 0、1、2、3、6、7、8、9，选 6。席 2 可选 0、2、3，选 0 |
| 命令与回执 | 4 行按拍、席位核对，命令与拒绝回执各自相同 |
| 合成分叉和重放 | 第 0 拍分叉 6、0、1，父局 2 拍和 3 个分叉在各自版本重放通过 |
| 支付与结局 | 无生产扣款，12 tick 超时未决。没有真实支付或自然终局证据 |
| 首差 | 合成父局两拍、分叉窗口和终态摘要未发现差异。旧、新 match 分别为 `51423ebe…` 和 `12144396…` |

**Dot 对 #195 的独立验收**　仅适用于 `e3c61685c774022219e6e044bc543faa3b8a5817`。Dot 报告 53/53 通过。新旧 SIM 各跑 6 秒一父局、三分叉，4 行命令及回执、7 条训练单位或研究科技的扣款记录、8 个比较通道均相同，各自重放通过且无资源降级。这一结果没有覆盖 #196 联合候选、正式研究恢复、训练或长局速度。

## #196 联合验收

在上述协调器基点上保留 #193 的 `345b93ef34cf512008544f94b4529bfa331ed34d` 和 #195 的完整历史。注册前先锁定联合 PR 记录的 BOT 提交和 Git tree。预检报告中的 `coordinator_base` 仍指协议基点。正式注册时写入的 `producer.revision` 及三组源码摘要来自最终选定的干净版本。后续并行恢复使用同一提交。不要在两份原 PR 或中间合成树上预先注册。

只有 v2 表摘要匹配时，并行诊断和正式研究才会固定本根的 `training/rl-loop/open-migration.json.gz`。校验归档封印、注册合同、版本、生产者、研究 ID 和正式登记内的来源副本。初始化至 claim、历史调查和每个分片边界都保护文件身份，正式控制清单还复核字节摘要。标记缺失时权威端拒绝使用交接副本替代它。单独的正式交接沿用原流程，远端任务包仍仅携带协议和顺序文件，登记通过摘要绑定。旧表和独立 QA 计划不要求标记。

### #198 串行和并行共用的注册检查

在 #197 的 `5a26353eb2b5b5ffd3036bc24b53053149eba974` 上，删除临时夹具的根标记后，并行 `Part.claim()` 拒绝，串行 `_writer` 仍可进入。修复后，v2 冻结、播放许可、采集和重放都要求根标记。正式登记存在时，还必须逐项对应同一份迁移记录。串行命令和并行协调器持有同一研究锁，在取得锁和发布前复核文件身份。运行中即使原样替换文件也须停止。恢复时重新验证，不能用登记副本补建根标记。

只有正式训练交接的 `loop_open_transfer check` 与 `loop_open_study fit` 可以在没有根标记的恢复目录验证登记副本。二者都要复核交接索引、研究、登记摘要和证据判定。拟合内部对既有协议的复核仍可执行，播放许可始终要求根标记。

快速复验可在修复提交的仓库根目录运行下列命令。夹具使用临时目录、公开表和手写记录，替代引擎、训练判定和模型更新。测试实际执行文件校验、锁、登记和交接门禁，不启动对局或训练。

```bash
HOME="$(mktemp -d)" PYTHONPATH=tests python3 -B -m unittest -v \
  tests.test_open_migration_parallel.MigratedTests -k serial -k transferred -k cell_writers
```

### 轻量复核

在联合提交的仓库根目录使用已有 Python。临时 HOME 隔离本机签名。下列命令不启动对局或训练。

```bash
set -euo pipefail
export HOME="$(mktemp -d)" PYTHONPATH=tests
python3 -B -m tools.loop_open_migrate preflight | cmp - docs/rl-open-migration-preflight.json
python3 -B -m unittest \
  tests.test_open_history tests.test_open_proofs tests.test_open_shard_batch \
  tests.test_open_shard_joint tests.test_shard_branch tests.test_open_shard_guard.GuardedReplayTests \
  tests.test_open_shard_space.BillTests tests.test_open_parallel.GuardTests \
  tests.test_open_parallel.StopRuleTests tests.test_open_initialization tests.test_open_joint_audit \
  tests.test_referee_export.SeparationTests tests.test_referee_export.ManifestTests \
  tests.test_referee_seats.VersionTests tests.test_referee_value.Reader.test_rejects_unknown_schema_and_subjects \
  tests.test_open_migration tests.test_open_migration_parallel
```

新增夹具使用完整 v2 表、公开预检合同、手写来源元数据和模拟选格，替代引擎构造。走原生预约、登记、首次与缓存 claim、worker 初始化和恢复。分片用两包手写失败记录检查批量派发、权威导入、首包保留、第二包拒绝及原租约续办。未生成成功对局或重放证明。另测错版、来源不符、重封、损坏、丢失、重定向及同内容替换。旧生产者初始化、历史签名和合成重放由原套件覆盖。

### Dot 真实验收顺序

以下命令分阶段在 Dot 执行。使用已有干净 checkout 和公开 profile，路径均为绝对路径。`BOT_COMMIT`、`BOT_TREE` 取自联合 PR 的候选记录，`QA` 是仓库和所有研究根之外的新空目录。`OLD_SIM`、`NEW_SIM` 对应上表两版 SIM，`EARLIER` 是旧 BOT `52e5426e…`。先核对身份，再做独立短局和[完整跨机分片验收](rl-open-shard-joint.md#dot-公开短局)。后者需要至少 5 核、9 GiB 可用内存和超过 6 GiB 可用磁盘。

```bash
set -euo pipefail
test "$(git rev-parse HEAD)" = "$BOT_COMMIT"
test "$(git rev-parse 'HEAD^{tree}')" = "$BOT_TREE"
test -z "$(git status --porcelain)"
git merge-base --is-ancestor 345b93ef34cf512008544f94b4529bfa331ed34d HEAD
git merge-base --is-ancestor e3c61685c774022219e6e044bc543faa3b8a5817 HEAD
python3 -B -m tools.loop_open_compare --old-engine "$OLD_SIM" --new-engine "$NEW_SIM" \
  --profile "$PROFILE" --workload smoke --workers 1 --games 1 --output "$QA/joint-smoke"
PYTHONPATH=tests python3 -B -m tests.bench_open_shard_joint \
  --engine "$OLD_SIM" --earlier "$EARLIER" --output "$QA/joint-shards"
```

保留 `joint-smoke/comparison.json` 并核对 `MATCHED`、通道计数、各侧重放和零任务历史复查。第二项使用旧 SIM 上的两个 BOT 生产者和公开短表，要求完整 `PASS`，保留 `inputs.json`、`timings.json` 和各组报告。两项都没有运行真实 v2 正式研究。

在候选固定并获准做隔离注册检查后，以下命令只用新建的公开 QA 目录。先在旧 SIM 上冻结一个 v1 单元充当来源，再在新 SIM 上注册并冻结 v2 的第一个诊断单元。两个独立解释器分别核对首次 claim 和恢复，全程不采集。QA 根永不转作正式研究。

```bash
set -euo pipefail
test "$(git rev-parse HEAD)" = "$BOT_COMMIT"
test "$(git rev-parse 'HEAD^{tree}')" = "$BOT_TREE"
test -z "$(git status --porcelain)"
test ! -e "$QA/v1" && test ! -L "$QA/v1" || exit 1
test ! -e "$QA/v2" && test ! -L "$QA/v2" || exit 1
python3 -B -m tools.loop_open_study freeze --part open-matrix-v1-3000-early \
  --data-root "$QA/v1" --engine "$OLD_SIM" --profile "$PROFILE"
inputs=(--old-root "$QA/v1" --engine "$NEW_SIM" --profile "$PROFILE")
python3 -B -m tools.loop_open_migrate preflight "${inputs[@]}" > "$QA/checked.json"
python3 -B -m tools.loop_open_migrate register "${inputs[@]}" --data-root "$QA/v2" > "$QA/registered.json"
python3 -B -m tools.loop_open_study freeze --sheet experiments/learning/open-study-v2.json \
  --part open-matrix-v2-3000-early --data-root "$QA/v2" --engine "$NEW_SIM" --profile "$PROFILE"
for pass in 1 2; do
  python3 -B - "$QA/v2" "$NEW_SIM" "$PROFILE" <<'PY'
import sys
from tools.loop_open_parallel import package
source = package().source
producer = source.Source()
part = source.Part(producer, producer.base(sys.argv[1]), sheet=producer.tool.migration.TARGET,
                   part='open-matrix-v2-3000-early', engine=sys.argv[2], profile=sys.argv[3])
part.claim()
part.claim()
print(part.binding())
PY
done
```

核对两次输出的研究 ID 和代码相同。真实 v2 正式 claim 和权威导入还需独立研究按原规则选格、冻结、获得采集许可后另行验证。不要为验收改写诊断结果或提前冻结正式变体。

## Dot 同负载对照

使用同一干净 BOT 提交、同一 Linux 主机、相同 CPU 亲和性和 cgroup 配额、同一文件系统及 Python。以下变量均用绝对路径。两个 SIM 必须是上表中的精确版本，`QA` 是独立的已有空父目录，不能在任何正式数据根内。命令实际推进引擎，仅在允许对局时运行。

```bash
compare=(python3 -B -m tools.loop_open_compare --old-engine "$OLD_SIM" --new-engine "$NEW_SIM" --profile "$PROFILE")
"${compare[@]}" --workload smoke --workers 1 --games 1 --output "$QA/smoke"
"${compare[@]}" --workload 3000-early --workers 2 --games 4 --output "$QA/ab"
"${compare[@]}" --workload 3000-early --workers 2 --games 4 --new-first --output "$QA/ba"
```

- 先核对 smoke 的真实分叉。长局按待测单元选 `3000-early`、`3000-late`、`5400-early` 或 `5400-late`。只采父局的模式用 `3000-parents` 或 `5400-parents`。保留全部未触发、失败和未决记录，禁止按结果换种子。
- 每侧都是独立的 reference-pilot，沿用正式配置和内置控制器。仅两侧 QA 互用同一个独立编号族，4 个任务覆盖两个已知对手和镜像。正式采集及封存不使用该族。禁止从 QA 导入任何样本。默认关闭分叉并行，先隔离 SIM 版本变量。
- 两侧串行。按 CPU affinity 和容器整核配额额外留 1 核，数值库线程各 1。每 worker 预留 2 GiB，另留 1 GiB，磁盘保留 5 GiB，每任务 180 分钟。预留值不等于硬上限。记录机器实际配额，检查 `peak`、`observed_workers`、`degraded`、磁盘与交换情况。资源不足、降级、超时、并发度不同或重用已有任务的轮次不能作为速度证据。
- `initial.json` 比较初始状态、原序配置、任务、种子和镜像。每侧的 `collect.json` 包含父局及 Q 续局，`replay.json` 对本侧完整重放，`history.json` 再执行相同重放请求且须启动零个任务。观察各文件 `body.seconds` 的端到端墙钟时间、CPU 秒与 `parallel.phases.survey`。历史耗时含启动和历史证明检查，survey 已包含在各次时间内，勿重复相加。
- `comparison.json` 的 `observations` 说明取样边界。`frames` 比较父局每次会话记录的起点 tick、步长及日志帧摘要。一个记录步可跨多个物理拍，帧一致不能证明每个物理拍都相同。`production_paid` 只比较训练单位和研究科技的实扣记录，无法推断建造、续种、退款、采集等全部经济事件一致。
- 其余通道比较命令、回执、合法菜单和选择、探测、终局原因与分叉。分叉核对首个决策窗口的命令与支付证据、停拍、标签和终态。分叉差异定位到探测拍，原始归档没有分叉全程逐拍轨迹。缺证、不同初始条件、重放失败、缺任务或无应有分叉都不通过。不同则查 `first_difference` 的序号和两侧值，首次可见差异未必是根因。
- 只在同工作量且所有配对均为 MATCHED 时比较时间。轨迹差异标为 DIFFERENT，缺少预期分叉标为 NO_FORK，降级或采集、重放未达到请求并发度标为 RESOURCE_MISMATCH。分别列出 AB、BA 的旧值、新值和旧耗时除以新耗时。两个顺序方向相反时结论为未确定，不能只报最快一次。若发生语义变化，单列差异和实耗，重新诊断，不能声称等价加速。即便全相同，两版的证明仍不得互用。

## Dot 注册与恢复

使用获准的只读旧数据根 `OLD_ROOT`，`NEW_ROOT` 必须尚不存在，父目录已存在。保持旧目录不变。命令只检查已有的协议、顺序、预留和登记元数据，不打开旧对局、证明或任务账本。先将实地预检 JSON 留在独立审核目录。只有审核完成后才执行后续写入命令。

```bash
migrate=(python3 -B -m tools.loop_open_migrate)
inputs=(--old-root "$OLD_ROOT" --engine "$NEW_SIM" --profile "$PROFILE")
"${migrate[@]}" preflight "${inputs[@]}"
"${migrate[@]}" register "${inputs[@]}" --data-root "$NEW_ROOT"
sheet=experiments/learning/open-study-v2.json
study=(--sheet "$sheet" --data-root "$NEW_ROOT")
live=("${study[@]}" --engine "$NEW_SIM" --profile "$PROFILE")
python3 -B -m tools.loop_open_study freeze "${live[@]}"
python3 -B -m tools.loop_open_study status "${study[@]}"
```

注册重建 4 个诊断和 6 个正式候选，记录各自的计划摘要与研究 ID。新根仅创建一次。来源记录在 `training/rl-loop/open-migration.json.gz`，正式登记保留同一份来源，交接后仍可查。目录按研究名与 ID 隔离，协调器另在本根的 `training/rl-loop-parallel` 按研究绑定代码、租约、恢复证据和锁。所有机器共用一个权威协调器，跨机只能经原有分片流程，禁止复制根目录另起协调器。原有分片的返回仍须在权威端重放。

获得采集许可后，仅按 status 的 next 选择单元。以下示例限制首批 4 个任务。继续时扩大 `--upto`，仍使用同一根、提交、引擎和 profile。重放须带 `--branches`。中断后重复原命令，勿重做 register 或人工移动证明。

```bash
part=open-matrix-v2-3000-early
parallel=(python3 -B tools/loop_open_parallel.py)
"${parallel[@]}" collect "${live[@]}" --part "$part" --workers 2 --upto 4
"${parallel[@]}" replay "${live[@]}" --part "$part" --workers 2 --upto 4 --branches
python3 -B -m tools.loop_open_study status "${study[@]}"
```

只有新表独立判为 selected 后才能 `python3 -B -m tools.loop_open_study freeze "${live[@]}" --part formal`。后续用同一并行入口和 `--part formal`，分区只选 train、dev、calibration。单进程入口与并行入口不可混跑。诊断永不拟合，正式研究仍须通过原有逐头 quality、证明、裁判包和单独授权。不可从静态报告、定时结果或迁移记录推导任何训练许可。
