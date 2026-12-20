# 工作档数值证据的席位范围

[检查程序](../tools/sim_input_scope.py) · [合成与公开计数测试](../tests/test_sim_input_scope.py) · [工种档说明](sim-work.md) · [公开计数](../experiments/catalog/work-v1.json)

`work-v1` 暂缓了 52 条工种指令（见[工种档说明](sim-work.md#会影响哪些文明)）。这些效果不在模拟器里，所以一局中只要有席位用到相关文明，它和对手的收入都可能有偏差。本工具按实际席位、队伍和文明列出每席受到的影响，供离线试验和标签筛选参考。它只读输入，不改规则、准入条件、主程序、验收程序或训练。

## 输入

| 参数 | 含义 |
|---|---|
| `--seat ID:TEAM:CIV` | 每席一次。ID 为任意正整数，无需连续。TEAM 为整数，`-` 表示独立席位（与 `Slot.team=None` 相同）。CIV 为文明键，`-` 表示模拟器的无文明基线，留空或 `?` 表示未提供 |
| `--evidence` | `sim.work.v1` 汇总，默认使用公开的 `work-v1.json` |
| `--rules`、`--openings` | 同一工作档的 `match.rules.json` 和 `combined.json`，须同时给出或同时省略 |
| `--output` | 新 JSON 文件，按需创建上级目录。文件已存在时拒绝写入 |

加载汇总时会核对：总数等于取用、中性和暂缓之和；暂缓总数分别按来源和按范围相加后保持一致；规则、开局、采集三个指纹都是 64 位十六进制。提供工作档时还会重新计算 `Rules.fingerprint`、开局摘要和 `Harvest` 指纹，并核对文明数、单位数、科技数，以及汇总点名的文明是否都在规则中。任何一项不符就退出，不输出部分结果。

## 每席输出

| 字段 | 内容 |
|---|---|
| `civ_status` | `known`：已在工作档中找到，或未给工作档但被汇总点名；`unverified`：未给工作档且汇总未点名，无法确认名称存在；`unknown`：工作档中没有该文明；`not_provided`：未提供；`generic`：无文明基线 |
| `own` | 本方文明范围的暂缓指令数 |
| `team_provided` | 本方提供的团队范围暂缓指令数。是否对提供者本人生效仍待核对，按受影响处理 |
| `ally_team` | 同队其他席位提供的团队项。文明未知、未提供或未确认的盟友记为对应状态，不记为 0 |
| `enemy_indirect` | 敌方席位的文明项和团队项，以及未知状态 |
| `unassigned` | 汇总中无法归到任何文明的暂缓数，计入每一席 |
| `offline_trial` | `allowed`：工作档指纹已核对，且本席文明在档内或为基线。否则为 `unchecked`，原因列在 `offline_reasons` |
| `real_game_label` | 有任一原因时为 `excluded`，原因列在 `label_reasons`。没有原因时为 `not_excluded_by_this_check`，仅说明本检查未排除，不代表数值已经实机校准 |

同一个 `side` 视为同队，独立席位只和自己同队。所以 2 对 1、混战和多人组队都用同一规则，结果不依赖席位顺序或队伍编号的取值，测试中对换序和重新编队做了镜像核对。暂缓指令的判断不设阈值，计数大于 0 就列出。

由于 `work-v1` 的 `calibrated` 为 `false`，任何席位都不能用于实机收益标签。`label_reasons` 中始终包含 `profile_uncalibrated`。

## 复算

在项目根目录运行，只需 Python 3.11+ 标准库：

```powershell
py -3.11 -E -S -B -m unittest tests.test_sim_input_scope -v
# 仅用公开计数，2 名真人（1、4 号）对 1 名 AI（7 号）
py -3.11 -E -S -B -m tools.sim_input_scope --seat 1:1:mayans --seat 4:1:muisca --seat 7:2:khmer --output build/scope/2v1-public.json
# 本机已生成 work-v1 档时，核对指纹后输出
$profile = 'build/sim-data/work-v1'
py -3.11 -E -S -B -m tools.sim_input_scope --rules "$profile/match.rules.json" --openings "$profile/combined.json" --seat 1:1:mayans --seat 4:1:muisca --seat 7:2:khmer --output build/scope/2v1-work-v1.json
```

用公开计数运行时，`profile.status` 为 `not_provided`，所有席位的离线试验状态为 `unchecked`。上例中，1 号自身有 25 条，另从盟友 4 号获得 3 条团队项；4 号提供 3 条团队项；7 号自身有 2 条，从敌方间接获得 28 条。输出只写入指纹与计数，不含输入文件路径。

测试共 16 项。合成部分用 `sim/reference.json` 加三个虚构文明和公开的 `sim/combined.json` 生成指纹一致的小档，覆盖 2 对 1、四席混战、镜像换号、未知与未提供文明、未归属暂缓、已校准对照，以及规则、开局、采集指纹错配、只给一半档案、汇总计数矛盾、错误席位和覆盖已有输出等反例。公开部分只读取已提交的 `work-v1.json`，检查 2 对 1 和八席混战。

## 未完成与边界

- 本次没有读取本机私有 `build/sim-data/work-v1`。实际档的指纹核对只在合成档上验证过，需在本机按上面的命令复测。
- 公开汇总只给出按文明聚合的计数，不含每条指令的时代、研究前置或作用工种。所以列出的影响是“可能受影响”的上界，不说明该局是否真的研究了相关科技。
- 团队效果是否作用于提供者本人、是否在独立席位下生效，汇总中无法判断，因此都按受影响处理。
- 敌方影响只表示相对比较可能有偏差，未估算偏差大小或方向。
- 本工具只检查工种暂缓项，不涵盖其他未建模的机制、路径、操作或实机强度。
