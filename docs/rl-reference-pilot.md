# π、V、Q 共享参考采集试点

2026-12-24 · [当前计划 v2](../experiments/learning/reference-pilot-v2.json) · [旧计划 v1](../experiments/learning/reference-pilot-v1.json) · [工具](../tools/loop_reference_pilot.py) · [旧来源核验](../tools/loop_source_replay.py) · [终局原因](rl-loop-runtime.md#终局原因与训练标签) · [攻城课程](rl-siege-course.md) · [G 导出](referee-export-v1.md)

试点只回答一个问题：在新引擎上录制的真实参考对局，能不能同时给 π、V、Q 和 G 提供可信数据。它不训练，也不说明强弱。

**当前状态：** v1 只录过第 1 局（原 producer `5800d233`），用[旧来源核验](#旧试点-v1-的首局)复核。v2 已录首个开局族 4 局，官方重放和 G 同源核对都通过，2 局自然胜、2 局在 3000 秒未决，见 [PR79 实证](https://github.com/Halo103109/AOE2_BOT/pull/79#issuecomment-8047772277)。可训练的数据另见[正式开放研究](rl-open-study.md)。

## 冻结内容

| 项目 | 取值 |
|---|---|
| 引擎 | AOE2_sim `a4d23fc2` / tree `6feb0a1a`，内核、代码、规则和默认开局指纹写在计划里 |
| 开局 | `castle-push`，预设与课程 v4 相同，`book` 为 `8459d351` |
| 示范与对手 | `rule`（`hold`，无护卫）对 `pressure`、`range-pressure` |
| 规模 | train 8、dev 4、calibration 4 个开局族，各 × 2 对手 × 2 镜像，共 64 局 |
| Q 分叉 | train 和 dev 每局在 60、300、900 秒各探测一次，每次最多 4 个合法动作，最多续打 576 次 |
| 编号 | v2 从 2241000 起，盐为 `ab-loop-reference-pilot-002`，与仓库里其他学习计划和攻城课程不重合 |

除名称、盐、编号、`purpose`、开局族数量和 PPO 预算外，计划与 `siege-hold-v2` 逐项相同，门槛没有改。v2 与 v1 只差名称、盐和编号。

- **不能开始训练。** `purpose: reference-pilot` 让 `fit`、`qualify`、`assess`、PPO 和 `cycle` 直接报错。8 个训练族刚好等于 `min_families`，因此需要这道限制。正式规模另写新计划。
- **封存分区不打开。** 计划为 `qualification`、`test`、`league` 等预留了编号，只登记，不开局。报告发现这些阶段的目录就拒绝。
- **不挑局。** 64 局的顺序在第一局之前冻结。`--upto N` 表示顺序中的前 N 局，重复执行只会续跑。

## 运行

`$NEW` 是 `a4d23fc2` 的独立普通 clone。先取消 `GIT_EDITOR` 之类的 `GIT_*` 变量。单进程运行，同一试点不要同时开两个 `collect`。

```sh
PLAN="--plan experiments/learning/reference-pilot-v2.json --engine $NEW --profile build/siege-profile"
TOOL="python -B -m tools.loop_reference_pilot"
python -B -m tools.loop_siege_course profile --course experiments/learning/siege-course-v4.json --engine "$NEW" --out build/siege-profile
$TOOL preview $PLAN                              # 不写文件，不开局
$TOOL freeze  $PLAN --data-root "$DATA"          # 输出 home，即下面的 $STUDY
$TOOL collect $PLAN --data-root "$DATA" --upto 4 # 第一个开局族
$TOOL replay  $PLAN --data-root "$DATA" --upto 4 --branches
$TOOL report  "$STUDY"                           # 只读，不需要引擎
```

先只打首 4 局，不自动扩到 64 局。`replay` 逐步核对命令、决策、快照、终局、双方账目和席位数据行，加 `--branches` 时整局核对每个 Q 分叉。证明文件必须与归档逐项一致，父局证明不能当分叉证明用，见[证明的条件](rl-open-study.md#什么算一份证明)。

`study` 编号包含 `training/loop` 的代码摘要。冻结后改动这些代码会被拒绝，需要用原代码续跑，或者冻结新研究。

- **中断。** 每局写完才出现 `summary`。中途终止只损失当前一局，已完成的文件不改写。
- **失败。** 失败记录保留，该局仍在分母里，后面的局继续。加 `--retry-failed` 才会重打。
- **分区完成。** 一个分区的对局全部录完，才生成 `results` 和数据集，格式与 `training.loop reference` 相同，后者可以直接接着用。缺局时没有数据集。

## 报告怎么读

| 字段 | 含义 |
|---|---|
| `total`、`splits` | 计划、已打、失败、待打，自然终局和未决，独立开局族数，按引擎状态和原因分列的 `endings` |
| `total.q` | 探测次数、可比组、有不同终局的组、所属开局族，其余探测逐条归因（未到时点、没有备选、未决、付款相同等） |
| `games[].probes` | 每个分叉的动作、自然或未决结果、终局原因、实际付款数和拒单数 |
| `repeats` | 完全相同的录制，示范席订单或付款相同的对局，两个对手实际付款没有差别的配对。只作提示，不从分母里删除 |
| `unresolved` | 每个未决局的时长、原因、双方的兵力、损失、收入和生产 |
| `heads` | 用原门槛预报 π、V、Q。分区不全时为 `incomplete` |
| `games[].source` | 供其他模型（如 G）以后定位并重放同一局的身份：对局、终局、证据、录制和摘要的指纹。配合顶层的 `study`、`code`、`simulator`、`profile` 使用 |
| `replayed`、`forks_replayed` | 已从自身指令带重放并核对的对局和分叉。不合格的证明列在该局的 `rejected_proofs` |

镜像和两个对手共用一个开局，独立样本数看 `families`，不看局数。首 4 局只属于一个开局族，只能检查流程和耗时。

## 对局身份

引擎把配置里开局建筑和科技的**书写顺序**当作有意义的内容，而归档用键名排序的 JSON 保存 `rules` 和 `book`。旧版按原文给对局命名，从归档重建时顺序变了，名字就对不上，官方 `replay` 报 `evidence mismatch`。

- 从 `ab.loop.runner.v4` 起，对局按**解析后的参数值**命名，见 [`identity.py`](../training/loop/identity.py)。同值换序是同一局，规则、开局表、种子、席位、镜像、周期任一取值不同就是另一局。
- 录制里仍保存原文。重放先逐项比对冻结任务与录制的参数，不同就报出字段名，相同才从录制原文开局。之后的对局、分叉、快照、逐步证据断言一项未减。
- 旧版本的名字按旧规则计算，永远不变。两版名字不会相同。
- 研究编号不反映键的书写顺序，顺序只在每局录制里。

## 旧试点 v1 的首局

v1 的研究 `5449d729…` 属于原 producer `5800d233`。新代码不能重放它，也不冒充它。`loop_source_replay` 在独立进程里加载**原 checkout 的代码**逐步重放，本仓库只提供比较：

```sh
git worktree add ../aoe2-pr77 5800d233a69bc56a836d410d27ae924cd2925da1
python -B -m tools.loop_source_replay "$OLD_STUDY" --producer ../aoe2-pr77 --engine "$NEW" --output runs/pr77-proof --upto 1
```

- `$OLD_STUDY` 是原研究目录，或文件夹名相同的完整副本。只读，前后逐文件核对摘要，输出必须在它之外。
- 核对冻结计划、顺序、代码、对手池、规则和开局表，再证明父局和全部分叉。首局应为 3 次探测、12 个分叉。
- 每份证明分别写明原 producer、引擎和当前核验器的摘要。它只证明旧来源，新研究、数据集和 G 都不接受。
- 只登记了 `5800d233`。其他来源会被拒绝。

**剩下 3 局只有两条路，不能混用：**

1. 在原 `5800d233` checkout 里用同一 v1 计划执行 `collect --upto 4`，再用上面的命令加 `--upto 4` 核验。
2. 不续录。v1 永久保留为 1/64 的真实诊断，新数据全部来自 v2。

## 与 G 共用同一父局

`$STUDY` 是 `freeze` 输出的 `home`。以下命令只在 Dot 上单进程执行，`quality` 和 `confirm` 只读文件：

```sh
unset GIT_EDITOR
G="python tools/referee_export.py"
$G pilot   --engine "$NEW" --version v3 --output runs/joint-pilot        # 公开短局 QA，52 项
$G collect "$STUDY" --engine "$NEW" --cache runs/g2-cache --output runs/g2-first --partial
$G confirm runs/g2-first --study "$STUDY"
$G quality "$STUDY" --collection runs/g2-first --output runs/g2-quality.json
```

`collect` 前先完成上面的 `collect --upto 4` 和 `replay --branches`。数据没录全时 `confirm` 和 `quality` 的退出码是 3，表示未完成，不是出错。

`quality` 对每个分区列出：计划局和状态、席位数据已核对的父局、自然终局和独立开局族、Q 探测与可比组、G 已验证的局，以及两边共享的自然开局族。`fits` 分别列出 π（`clone`）、V、Q 和 G 不能开始拟合的全部原因。试点计划始终含 `pilot-plan-never-fits`。

G 的全局特征不进入席位。两边只共用录制，互不授予资格。

## 之后的条件

1. 首 4 局重放和 G 采集都通过，再决定是否打完 64 局。
2. 数据规模和是否训练，由完整的质量报告决定，并另立计划。该计划见[正式开放研究](rl-open-study.md)，它使用全新的开局，不沿用本试点的数据。
