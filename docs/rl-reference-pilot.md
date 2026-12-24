# π、V、Q 共享参考采集试点

2026-12-24 · [计划](../experiments/learning/reference-pilot-v1.json) · [工具](../tools/loop_reference_pilot.py) · [终局原因](rl-loop-runtime.md#终局原因与训练标签) · [攻城课程](rl-siege-course.md)

试点只回答一个问题：在新引擎上录制的真实参考对局，能不能同时给 π、V、Q 提供可信数据。它不训练，也不说明强弱。**尚未运行任何试点对局**，本文只冻结计划和入口。

## 冻结内容

| 项目 | 取值 |
|---|---|
| 引擎 | AOE2_sim `a4d23fc2` / tree `6feb0a1a`，内核、代码、规则和默认开局指纹写在计划里 |
| 开局 | `castle-push`，预设与课程 v4 相同，`book` 为 `8459d351` |
| 示范与对手 | `rule`（`hold`，无护卫）对 `pressure`、`range-pressure` |
| 规模 | train 8、dev 4、calibration 4 个开局族，各 × 2 对手 × 2 镜像，共 64 局 |
| Q 分叉 | train 和 dev 每局在 60、300、900 秒各探测一次，每次最多 4 个合法动作，最多续打 576 次 |
| 编号 | 从 2231000 起，盐为 `ab-loop-reference-pilot-001`，与仓库里其他学习计划和攻城课程不重合 |

除名称、盐、编号、`purpose`、开局族数量和 PPO 预算外，计划与 `siege-hold-v2` 逐项相同，门槛没有改。

- **不能开始训练。** `purpose: reference-pilot` 让 `fit`、`qualify`、`assess`、PPO 和 `cycle` 直接报错。8 个训练族刚好等于 `min_families`，因此需要这道限制。正式规模另写新计划。
- **封存分区不打开。** 计划为 `qualification`、`test`、`league` 等预留了编号，只登记，不开局。报告发现这些阶段的目录就拒绝。
- **不挑局。** 64 局的顺序在第一局之前冻结。`--upto N` 表示顺序中的前 N 局，重复执行只会续跑。

## 运行

`$NEW` 是 `a4d23fc2` 的独立普通 clone。先取消 `GIT_EDITOR` 之类的 `GIT_*` 变量。单进程运行，同一试点不要同时开两个 `collect`。

```sh
PLAN="--plan experiments/learning/reference-pilot-v1.json --engine $NEW --profile build/siege-profile"
TOOL="python -B -m tools.loop_reference_pilot"
python -B -m tools.loop_siege_course profile --course experiments/learning/siege-course-v4.json --engine "$NEW" --out build/siege-profile
$TOOL preview $PLAN                              # 不写文件，不开局
$TOOL freeze  $PLAN --data-root "$DATA"          # 输出 home，即下面的 $STUDY
$TOOL collect $PLAN --data-root "$DATA" --upto 4 # 第一个开局族
$TOOL replay  $PLAN --data-root "$DATA" --upto 4 --branches
$TOOL report  "$STUDY"                           # 只读，不需要引擎
$TOOL collect $PLAN --data-root "$DATA" --upto 64
```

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
| `replayed`、`forks_replayed` | 已从自身指令带重放并核对的对局和分叉 |

镜像和两个对手共用一个开局，独立样本数看 `families`，不看局数。首 4 局只属于一个开局族，只能检查流程和耗时。

## 之后的条件

1. 首 4 局重放一致，再决定是否打完 64 局。
2. 数据规模和是否训练，由完整的质量报告决定，并另立计划。
3. G 使用这些父局之前，两边要各自验收，再明确联合方式。
