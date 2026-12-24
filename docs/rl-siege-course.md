# 攻城预留与攻城推进课程

[预留与护卫](../training/loop/siege.py) · [冲车微操](sim-siege-orders.md) · [课程工具](../tools/loop_siege_course.py) · 冻结课程 [v1](../experiments/learning/siege-course-v1.json)、[v2](../experiments/learning/siege-course-v2.json)、[v3](../experiments/learning/siege-course-v3.json)、[v4](../experiments/learning/siege-course-v4.json) · 训练计划 [hold v1](../experiments/learning/siege-hold-v1.json)、[hold v2](../experiments/learning/siege-hold-v2.json)、[push](../experiments/learning/siege-push-v1.json) · [静态测试](../tests/test_loop_siege.py) · [待运行的模拟测试](../tests/test_loop_siege_sim.py)

**当前结论：用 `hold`，不用 `push` 和 `threat`。**

| 方案 | 状态 | 用途 |
|---|---|---|
| `hold`，`escorts: 0` | 建议验收。默认关闭，需主动开启 | 训练计划 `siege-hold-v1`（旧引擎）、`siege-hold-v2`（新引擎） |
| `push`、`threat`，`escorts` 大于 0 | 未晋级实验 | 只作对照，不用于训练或发布 |

现有对局只说明固定规则的护卫和等待没有变好，不能证明 `hold` 提高胜率。何时进攻、撤退和补兵，留给价值网络和后续任务层学习。

隔离由代码执行：训练计划摘要里 `experimental` 为 `true`，联赛评审给出 `experimental-siege-plan` 并拒绝晋级。数据准入、奖励和原有门槛没有改。

## 引擎版本

| 课程和计划 | 引擎 | 提交 / tree |
|---|---|---|
| 课程 v1–v3，计划 `siege-hold-v1`、`siege-push-v1` | 旧 | `85603a49` / `167ab36c` |
| 课程 v4，计划 `siege-hold-v2`、[`reference-pilot-v1`、`reference-pilot-v2`](rl-reference-pilot.md) | 新 | `a4d23fc2` / `6feb0a1a` |

两个引擎的公开规则、默认开局和课程预设指纹完全相同，只有代码不同。只核对规则和开局时，v3 可以在新引擎上照常开跑，结果却不能和旧对局比较。现在由 [engines](../training/loop/engines.py) 核对引擎本身：

- **新课程和新计划写明引擎。** `engine` 字段给出提交、tree、内核指纹、代码指纹、规则和默认开局。进程里实际加载的内容必须逐项相同，检出目录还要通过 Git 对象、文件和 index 的逐一核对。请使用独立的普通 clone，运行时带 `-B`，不要继承 `GIT_EDITOR` 之类的 `GIT_*` 变量。
- **没有 `engine` 的课程只能用 `85603a49`。** 没有 `engine` 的训练计划只能用这个字段出现之前的三个版本：`472b7a85`、`31865b97`、`85603a49`。内嵌的 `sim` 子模块没有改。
- **新计划还写明 `profile`。** 漏传 `--profile` 会报错，不会改用默认开局。
- **一个输出目录只属于一份课程、代码和引擎。** 不一致时 `run` 和 `verify` 都拒绝，不写入任何文件。
- **v4 的每局归档另存代码指纹 `build`。** `report` 不需要引擎也能查出不是在指定引擎上录制的对局。

新引擎的 Governor 多记一项 `carriers`，即被抽去重建存放点的载货村民。它已纳入控制器记忆指纹。旧引擎没有这一项，指纹算法对它不变。

## 已有对局

### v1，16 局

由 Dot 在云端运行，代码为 PR #53 的 `a3cbf813`。v1 课程的前 2 个开局、同一对手 `pressure`、双方换边，四组共 16 局。16 局都能重放，没有失败或拒单。同一赛程还有 48 局未玩。

| 组 | 胜 / 负 / 未决 | 冲车付款 / 完工 | 对建筑伤害 | 拆毁 |
|---|---|---|---:|---:|
| base | 2 / 2 / 0 | 24 / 24 | 37678 | 24 |
| audit | 2 / 0 / 2 | 10 / 10 | 26906 | 20 |
| hold | 4 / 0 / 0 | 22 / 22 | 41648 | 32 |
| push | 0 / 4 / 0 | 10 / 10 | 25146 | 14 |

`push` 共有 410 拍在暂缓冲车，每拍 3 游戏秒，平均每局约 5 分钟。只有一个对手和两个开局，这些数字只用来决定下一步查什么。

### v2，16 局

同样由 Dot 运行，代码为 PR #60 的 `8de57cdc`。两个种子各对一个对手，双方换边。16 局全部自然终局并能重放，没有失败或拒单，还有 48 局未玩。

| 组 | 对 `economy`，种子 2218100 | 建筑伤害 | 对 `rule`，种子 2218101 | 建筑伤害 |
|---|---|---:|---|---:|
| base | 2 胜 | 22800 | 2 负 | 0 |
| hold | 2 胜 | 23900 | 2 负 | 10936 |
| push | 2 负 | 17026 | 2 负 | 5400 |
| threat | 2 负 | 17026 | 2 负 | 3508 |

对 `economy` 时，`push` 和 `threat` 的终局完全相同，而且一次都没有等待。所以变差不只是等待造成的。`threat` 没有达到开跑前定下的条件，继续用 `hold`。

### v3，16 局

由 Dot 运行，代码为 PR #64 的 `6226896f`。前 2 个种子、两个对手、双方换边，共 16 局。全部能重放，没有失败或拒单，还有 48 局未玩。

| 组 | 胜 / 负 / 未决 | 冲车付款 / 完工 / 损失 | 对建筑伤害 |
|---|---|---|---:|
| base | 4 / 2 / 2 | 82 / 80 / 64 | 76288 |
| hold | 4 / 2 / 2 | 40 / 40 / 36 | 79524 |

自然终局 12 局，占 75%，没有达到 90%。种子 2221001 对 `range-pressure` 的 4 局都打满 3000 秒未决。这些数字不改变时限、门槛、奖励或战术，`hold` 仍需主动开启。

## 原来的问题

底座 Governor 开启 `siege_reserve` 后，会为首辆冲车和缺失的工坊留住资源。Runner 只把配置里的静态 `reserve` 传给菜单，不知道底座此刻留了多少。学习策略因此能合法买下弓兵，把留给冲车的木材和黄金花掉，底座下一拍就放弃攻城计划。

最小复现在 [siege_cases](../tests/siege_cases.py)：库存 (120,120,75,0)，底座要留 160 木 75 金。旧菜单推荐 `archer_full`，新菜单拒绝，原因是 `resources-or-escrow`。

## 控制器选项

在 controller 或训练计划的 `settings` 中加 `siege`。不写时走原来的代码路径，对局头、菜单和决策记录都不新增字段。

```json
{"schema": "ab.loop.siege.v1", "escrow": "hold", "escorts": 4}
{"schema": "ab.loop.siege.v2", "escrow": "hold", "escorts": 4, "pace": "threat"}
```

`v2` 只多一个 `pace` 字段。`v1` 的写法和含义不变。

| 字段 | 含义 |
|---|---|
| `escrow: hold` | 决策当拍、额外动作和窗口内续单都不能动用预留，也不能超出冲车名额。被预留的单位本身仍可购买 |
| `escrow: audit` | 菜单与旧版相同，学习策略可以改计划，但每个会动用预留或超出名额的动作都列在 `breaches`，选中时记 `replanned: true` |
| `escorts: 0` | 不改底座的部队指令 |
| `escorts: N` | 已有冲车而士兵不足 N 时暂缓后续冲车。集齐 N 名后由最近的 N 名护送，冲车指令交给原微操修饰器 |
| `pace: threat` | 同上，但只在可见敌兵多于己方士兵时才暂缓，并且等待有上限 |

- **预留从哪里来。** `siege.held` 用同一份 View 重放 Governor 自己的 `Decisions`，要求订单与刚才发出的完全一致，再读取攻城计划、选址是否失败和工坊是否缺失。没有写死兵种、价格或席位。订单对不上就报错。
- **每一拍重新计算。** 冲车已下单、已排队、没有接触或选址失败时，底座不再预留，菜单随即恢复。
- **不挡无关生产。** 预留在底座其他订单之后扣，最多把某种资源扣到零。只花食物的斥候仍可生产。
- **输入一致。** 观察中原有的 `reserved_*` 列填入静态预留加当前预留，与菜单使用的数值相同。观察格式和模型格式没有变。
- **不取消已付费队列。** 只过滤尚未发出的请求。

执行记录的每一行多一个 `siege` 字段，含状态、金额、违约动作、当拍名额、重新计时的原因、暂缓的冲车、护卫和冲车决策原因。同一行的回执和生产记录给出实际接单与付款。它只在裁判侧，不进入模型输入或训练行。

### 冲车名额

PR #53 只从底座订单里去掉被暂缓的冲车。菜单不知道这件事，`extras.train: ["ram"]` 仍可在同一拍、同一座工坊买下它，记录还写着 `replanned: false`。

现在每一拍只算一个名额 `siege.Gate`，底座订单、额外动作和窗口内续单都按它检查。底座自己的订单先占名额，已付款的队列计入数量但不会被取消。`hold` 下超出名额的动作不合法，原因是 `siege-pace`。只有 `audit` 可以超出，并且记为改计划。

| 状态 | 名额 | 条件 |
|---|---|---|
| `off` | 不限 | `escorts: 0` |
| `enough` | 不限 | 士兵达到 N，含已付款队列 |
| `no-source` | 不限 | 没有建筑能生产护卫，等待没有意义 |
| `clear` | 不限 | 仅 `threat`：可见敌兵不多于己方士兵 |
| `first` | 1 | 还没有冲车 |
| `closed` | 0 | 暂缓中 |
| `expired` | 1 | 仅 `threat`：等待到期 |

### 为什么固定人数会一直等

静态检查能确认三点：

- **底座把当拍的陆军订单用在了冲车上。** Governor 每拍最多下一个常规陆军订单。缺食物时骑士和长矛兵都买不起，它就选只花木材和黄金的冲车。冲车被去掉后，这一拍底座没有下任何士兵订单，护卫只能靠学习策略补。
- **判断不看局势。** `v1` 没有敌人在场也照样等，也不管等了多久。
- **伤亡会让人数重新不足。** 底座把士兵派去接敌，存活人数低于 N 就再次暂缓。

410 拍里各种原因各占多少，旧记录没有分开写，现在还不知道。新报告的 `pace` 字段给出等待次数、最长连续拍数、当时的士兵数，以及没有可见敌兵、敌兵更多、没有已知目标、已有冲车在生产的拍数。

### 实验方案 `threat`

- **只在处于劣势时等。** 比较的是本席可见的敌方士兵数和己方士兵数。看不到敌人时继续生产。
- **等待有上限。** 从买得起冲车的那一拍起算，上限是现有兵营、靶场和马厩补齐缺额所需的训练时间，取自规则表。到期放行一辆，付款后重新计算。敌兵短暂离开视野不会重新计时。
- **没有已知目标时不额外等待，只记录。** 冲车指令仍由原微操修饰器决定。

人数比较不看兵种和血量，护送和冲车微操与 `push` 相同。这里只修正计时错误，不再调整人数或时长。

#### 怎样判断许可已经用掉

PR #60 用“出现过的冲车数加排队总数”判断有没有新付款。旧工坊连同队列被毁、另一座工坊同时付款时，总数不变，过期许可会再放行一辆。

现在逐座工坊与上一拍比较，只用本席 View：

| 本席看到的变化 | 结果 | 记录 `pace.news` |
|---|---|---|
| 任一工坊的冲车队列变长，包括新工坊 | 许可作废，重新计时 | `paid` |
| 上一拍买得起冲车的空闲工坊消失 | 可能付过款，按已用处理 | `unknown` |
| 出现一辆队列解释不了的冲车 | 同上 | `unknown` |
| 队列只是被毁、取消或完工，或订单被拒 | 没有新付款，计时不变 | 空 |

底座和菜单只向空闲工坊下单，所以只丢失已有队列不算新付款。名额为 0 且不允许超额时，空闲工坊消失也不会重新计时，敌人不能靠拆工坊延长等待。

### 护卫规则

只使用本席 View。没有已知的敌方生产建筑、士兵不足 N、或基地 14 格内有敌军时，部队全部交还底座。否则最近的 N 名士兵：

1. 冲车 7.5 格内有敌军，先攻击离领头冲车最近的一个。
2. 离领头冲车 5 格以内，向目标建筑推进。
3. 走在前面就原地等，落在后面就回到冲车旁。

## 兼容性

- 未知版本、多余字段、外部脚本底座和岛屿 Governor 会被拒绝。岛屿底座在预算之后还会追加订单，读到的预留不可靠。
- `Pool.engine` 指纹新增冲车微操文件。训练代码本身也变了，所以旧研究须用当时的提交恢复，这与以往每次改动相同。
- 联赛评审把 `siege` 列入必须一致的控制权限。
- 只保护攻城预留。底座为升时代、农田留的资源仍可被学习策略使用，与以前一样。

## 对照课程

四份课程的开局预设、规则、每局上限和 0.1 的未决上限相同。

| 课程 | 种子 | 对手 | 组 | 用途 |
|---|---|---|---|---|
| v1 | 2216100–2216103 | `pressure`、`range-pressure` | base、audit、hold、push | 前 16 局已看过，只作回归 |
| v2 | 2218100–2218103 | `economy`、`rule` | base、hold、push、threat | 前 16 局已看过，只作回归和诊断 |
| v3 | 从 2221000 起 8 个 | `pressure`、`range-pressure` | base、hold | 旧引擎的训练前诊断，前 16 局已运行 |
| v4 | 已知的 2221001，另加从 2224000 起 8 个 | `pressure`、`range-pressure` | base、hold | 新引擎的训练前诊断，尚未运行 |

v2 和 v3 都没有使用训练计划留作陌生对手的 `screen-pressure` 和 `stable-pressure`。

### v1

四组使用相同的底座、种子、对手和换边，共 16 组配对、64 局，每局上限 3000 游戏秒。

| 组 | 决策 | 预留 | 护卫 |
|---|---|---|---:|
| base | 只有 Governor | 只记录 | 0 |
| audit | 可见规则，等同旧行为 | 只记录 | 0 |
| hold | 同一可见规则 | 不可动用 | 0 |
| push | 同一可见规则 | 不可动用 | 4 |

`hold` 对 `audit` 看预留本身，`push` 对 `hold` 看护卫和微操。开局双方已有兵营、靶场、马厩和工坊，这是预设局面，不代表自然发展。

```sh
ENGINE=/path/to/AOE2_sim@85603a49
python -B -m tools.loop_siege_course plan
python -B -m tools.loop_siege_course check --engine "$ENGINE"
python -B -m tools.loop_siege_course run --engine "$ENGINE" --out data/siege-course-v1 --workers 4 --pairs 1 --verify
python -B -m tools.loop_siege_course run --engine "$ENGINE" --out data/siege-course-v1 --workers 4 --verify
python -B -m tools.loop_siege_course report --out data/siege-course-v1
```

本次改动不应改变 v1 任何一局的物理过程。`same` 逐局比较两个目录的终局校验，`different` 应为空。下面的筛选正好是上文那 16 局。新旧代码的输出不能放在同一目录：

```sh
python -B -m tools.loop_siege_course run --engine "$ENGINE" --out data/siege-course-v1-new --workers 4 --opponent pressure --pairs 4
python -B -m tools.loop_siege_course same --out data/siege-course-v1-new --other data/siege-course-v1
```

### v2

预算固定为 16 组配对、64 局，按开局排序。先跑一个开局的 4 组配对，确认能重放、无拒单，再跑完其余部分。中途结果不改变规则或预算。

```sh
V2=experiments/learning/siege-course-v2.json
python -B -m tools.loop_siege_course run --course $V2 --engine "$ENGINE" --out data/siege-course-v2 --workers 4 --pairs 4 --verify
python -B -m tools.loop_siege_course run --course $V2 --engine "$ENGINE" --out data/siege-course-v2 --workers 4 --verify
python -B -m tools.loop_siege_course report --course $V2 --out data/siege-course-v2
```

**开跑前定下的取舍。** 默认保留 `hold`。只有同时满足以下各条，`threat` 才能替换它：

1. 64 局全部完成并能重放，没有失败，`terminal_coverage` 为 `sufficient`。
2. `by_opponent` 中两个对手的 `threat-hold` 都不为负：`wins`、`natural` 和 `building_damage`。
3. 两个对手的 `rams_lost` 都不高于 `hold`。

任何一条不满足就继续用 `hold`，`push` 和 `threat` 只留作对照。即使全部满足，也只说明这个预设局面，不代表总体胜率。

已完成的 16 局不满足第 2 条，结论已定，不需要为此补跑其余 48 局。

### v3：训练前诊断

只比较 `base` 和 `hold`。两组的底座、对手、换边、种子和控制权限都相同，权限就是训练计划 `siege-hold-v1` 的权限：`scope: period`、`escrow: hold`、`escorts: 0`。唯一差别是 `base` 每次保留底座订单，`hold` 由可见规则从同一菜单选择。

对手取训练计划的已知对手，因此未决率可以直接反映训练数据会遇到的情况。8 个开局与其他课程和训练计划都不重叠，共 32 组配对、64 局。

```sh
V3=experiments/learning/siege-course-v3.json
python -B -m tools.loop_siege_course check --course $V3 --engine "$ENGINE"
python -B -m tools.loop_siege_course run --course $V3 --engine "$ENGINE" --out data/siege-course-v3 --workers 4 --pairs 4 --verify
python -B -m tools.loop_siege_course run --course $V3 --engine "$ENGINE" --out data/siege-course-v3 --workers 4 --verify
python -B -m tools.loop_siege_course report --course $V3 --out data/siege-course-v3
```

第一条 `run` 是一个开局的 4 组配对，用来确认环境。它属于同一赛程，结果不能挑选或丢弃。

**开跑前定下的判断。** 报告的 `precheck` 全部为真，才进入原训练流程：

| 字段 | 条件 |
|---|---|
| `all_played` | 64 局全部完成 |
| `all_replayed` | 64 局各有一份自己的回放证明，并且没有任何被拒的证明，见[回放证明](#回放证明) |
| `no_failure` | 没有失败记录，重试成功也算失败过 |
| `one_version` | 所有对局和冻结日程来自同一份代码和引擎 |
| `natural_endings` | 每组未决率不超过 0.1，并且全部对局都有回放证明。没有重放过的终局不算数 |
| `plan_kept` | `hold` 权限下没有改计划、超额付款或重复使用许可 |

`precheck` 不看胜负，也不发放训练资格。`hold` 与 `base` 的差值见 `matched`、`by_opponent` 和 `by_opening`。同一开局的换边和不同对手并不独立，按 8 个开局解读，不按 64 局计算显著性。如果 `hold` 对两个对手的胜局都少于 `base`，先查原因再开训。

### v4：新引擎上的同一问题

开局预设、对手、换边、两组的控制权限和门槛都与 v3 相同，只换了引擎和种子。`controllers` 字段冻结了双方控制器的完整配置，代码给出的配置不同就拒绝加载。

- **先看原问题。** 种子 2221001 排在最前，两个对手、双方换边、两组，共 8 局。它在 v3 里已经看过，只作诊断，不是留出数据。
- **再看新开局。** 8 个新种子共 64 局，与所有课程和训练计划都不重叠。
- **已知种子不能帮忙过关。** 未决率按全部对局算一次，再只按新开局算一次，两次都不超过 0.1 才通过。报告的 `unresolved_new` 是后一个数。

先跑 8 个配对，即原问题 8 局加第一个新开局 8 局，再决定是否扩大。这 16 局属于同一赛程，没跑完时 `precheck` 不会通过：

```sh
NEW=/path/to/AOE2_sim@a4d23fc2
V4=experiments/learning/siege-course-v4.json
python -B -m tools.loop_siege_course check --course $V4 --engine "$NEW"
python -B -m tools.loop_siege_course run --course $V4 --engine "$NEW" --out data/siege-course-v4 --workers 4 --pairs 8 --verify
python -B -m tools.loop_siege_course report --course $V4 --out data/siege-course-v4
```

中断后重复同一条 `run` 即可续跑。决定扩大时去掉 `--pairs 8`。v3 和 v4 的差别同时来自引擎和种子，不要当作同种子配对。

### 报告规则

`plan` 不需要引擎，`check` 只搭建开局、不推进时间。`run` 可中断后继续，`--verify` 从快照重放每一局。

报告逐组列出冲车的请求、付款、完工、出场、损失和有护卫的拍数，付款时的名额状态 `pace.paid`，超额付款 `over_quota` 和重复使用许可 `stale` 的次数，护卫生产，对敌方建筑的实际伤害和拆毁，引擎拒单原因，以及自然终局和未决。每局的归档另存逐个目标的剩余 HP。规则如下：

- 失败和未玩的对局都留在分母里，失败记录在重试成功后也不删除。
- 未决就是未决，不折算奖励或胜负。任一组未决率超过 0.1，或赛程没有打完，`terminal_coverage` 为 `insufficient`。这个数与正式训练的 `max_censored` 相同，没有放宽。
- `training_eligible` 恒为 `false`。录制来源标为 `synthetic`，不能进入正式数据。

### 回放证明

以前只数 `verified/` 里的文件，把第一局的证明原样复制成第二个文件也算两局。现在按任务一一对应：

- 对局、证明和诊断使用同一个文件名，由代码版本、课程和任务算出。文件名对不上任何已玩对局的证明一律拒绝。
- 新证明逐项绑定课程、任务、代码版本、引擎、对局身份、终局校验、快照、执行账本和结果。缺字段、多字段或任何一项不同都拒绝。
- 回放会重新统计整份结果，与归档不同就记为失败。
- 两组可能打出完全相同的终局，所以按任务区分，不按终局校验去重。
- 报告的 `verified` 是有合格证明的任务数，`proofs.rejected` 列出每个被拒文件和原因。只要有一份被拒，`all_replayed` 就为假，即使其余证明齐全。

`report` 还会核对每一局归档自身：快照、账本、终局、种子、换边、规则、开局和双方控制器必须与任务一致，否则报错。输出目录里的冻结日程也必须是同一课程。

**旧证明只作历史记录。** `6226896f` 及以前的证明只有终局校验和任务，没有绑定结果。把两局真实超时的结果改成自然胜局，旧证明照样对得上，预检曾因此通过。现在旧证明只计入 `proofs.legacy`，不计入 `verified`，也不能让 `all_replayed` 为真。

**升级不用重打对局。** `verify` 只重放已有对局，不开新局。重放结果与归档一致时，完整证明另存到 `reverified/`，原来的对局、旧证明和日程一个字节都不改。结果对不上就记为失败，不产生证明。`run --verify` 遇到旧证明也会这样处理。

对局的身份包含 `training/loop` 的内容，所以旧目录要用录制它的代码重放。`--code` 指向那份 BOT 检出，工具本身仍用当前版本。v3 的 16 局用 `6226896f` 或 `e0c0f1bc` 都可以，两者的训练代码相同：

```sh
OLD=/path/to/AOE2_sim@85603a49
python -B -m tools.loop_siege_course verify --course $V3 --engine "$OLD" --code /path/to/AOE2_BOT@e0c0f1bc --out <副本> --workers 4
```

代码或引擎不对时会报出不同的字段并停止。同一任务在两个目录都有完整证明时，后一份按 `repeated` 拒绝。

### 未决原因

`--verify` 重放未决对局时，另存一份诊断到 `diagnosed/`。旧目录用[`verify`](#回放证明)补上。报告在 `undecided` 中按组统计，并列出每局。

诊断只用重放得到的裁判侧事实，在对局结束后读取，不会交给任何控制器。它不改变胜负、未决率、`precheck` 或训练资格。

| `cause` | 条件，按此顺序取第一个 |
|---|---|
| `storage-blocked` | 某席位有存活村民带着资源，没有任何已完工建筑能接收，也没有在建的存放点，最后 300 秒没有入库 |
| `progressing` | 某席位的生产建筑在最后 600 秒受到敌方伤害，总血量净减少至少 600 / 时限。按这个速度，剩余部分在再打一局的时间内会拆完。维修和新建已经抵扣 |
| `tactical-stall` | 没有上述情况，但仍有入库、付款、完工或对敌伤害 |
| `insufficient-evidence` | 没有诊断、诊断与对局不符、事件不完整、历史短于窗口、库存变化解释不清，或上面都不成立。原因写在 `missing` |

两个窗口长度和条件在诊断任何 v3 对局之前写定。`signals` 按席位列出所有成立的情况，包括没有选为原因的。`cargo-undelivered` 表示有存放点或正在建，但带着的资源没有送回，原因未知。

每个席位给出：

- **终局。** 库存、存活单位、生产建筑、存放点、在建建筑、村民携带量、其中无处存放的部分、已付款队列。队列与账本对不上时写 `unknown`。
- **`affordable_depots`。** 按时代、前置和库存，此刻买得起且能接收这些资源的建筑。不检查是否有已知空地。
- **`windows`。** 300 秒和 600 秒内的首末库存、入库、退款、支出、完工、伤害、损失、拆毁、生产建筑血量和发令数。
- **`last`。** 最后一次入库、付款和对敌方建筑造成伤害的时间。
- **`menu`。** 最后 300 秒内该席位自己的菜单允许、拒绝和选择了什么。
- **`production`。** 引擎 `sim.timeout_report` 给出的能否继续生产和受阻原因。

经济恢复由 [AOE2_sim#40](https://github.com/Halo103109/AOE2_sim/issues/40) 处理，已包含在 v4 使用的新引擎里。它能否减少未决，要看 v4 的实际对局。

## 接入训练

训练计划 `siege-hold-v2.json` 使用新引擎、同一开局、`hold` 和 `escorts: 0`，除名称、盐、种子、引擎和 `profile` 外与 `siege-hold-v1.json` 相同。`siege-push-v1.json` 只留作对照，不用于训练。

v4 的 `precheck` 通过后，在云电脑上走原来的入口。Q、V、PPO 各自的数据检查和门槛都在这些命令里，没有放宽，任何一步给出 `hold` 或报错就停下：

```sh
TRAIN="python -B -m training.loop"
PLAN="--engine $NEW --plan experiments/learning/siege-hold-v2.json --profile build/siege-profile"
python -B -m tools.loop_siege_course profile --course $V4 --engine "$NEW" --out build/siege-profile
$TRAIN plan $PLAN                   # 应显示 experimental 为 false
$TRAIN freeze $PLAN                 # 冻结编号和种子
$TRAIN reference $PLAN --workers 4  # 采样，正式数据只在这里产生
$TRAIN fit $PLAN                    # π、V、Q，各按原门槛
$TRAIN optimize $PLAN --workers 4   # PPO，只在前一步合格后运行
```

课程对局标为 `synthetic`，不能代替 `reference`。如果 `hold` 大量未决，先查冲车停在哪里，不应延长时限或降低门槛。

## 模拟回归

```sh
PYTHONPATH="$ENGINE:$PWD:$PWD/tests" python -P -B -m unittest -v test_loop_engines test_loop_siege test_loop_siege_sim
```

新旧引擎各跑一遍，`$ENGINE` 分别指向两份 clone。测试按加载的引擎选 v3 或 v4，另一份应被拒绝。固定引擎必须排在最前。否则已初始化的旧 `sim` 子模块会被先导入。

`test_loop_siege` 只用第 0 拍的观察、手写 View 和手写归档，未决诊断的用例直接改写第 0 拍的局面和时钟。`test_loop_siege_sim` 会真正推进对局，预期如下：

| 用例 | 预期 |
|---|---|
| 底座单独运行一拍 | 库存仍为 (120,120,75,0)，攻城计划仍是冲车 |
| 旧行为和 `audit` | 第 0 拍为弓兵付 (0,25,45,0)，下一拍预留消失。两者 200 秒的完整录制相同 |
| `hold`，两个席位、两个方向 | 首笔付款是冲车 (0,160,75,0)，没有违约和拒单，镜像付款序列相同 |
| 冲车付款之后 | 弓兵恢复购买，已付费的冲车和弓兵都能完工 |
| 分叉与快照恢复 | 三种模式继续运行后快照相同。`hold` 下强制买弓兵报错 |
| `push` 小场景 | 出现护卫，冲车对敌方建筑有实际伤害，冲车指令没有被拒 |
| 一辆冲车、没有护卫，两席两向，额外动作开或关 | 第二辆没有付款，记录为暂缓、未改计划。强制动作 40 报错 |
| 正例：不启用、`escorts: 0`、4 名护卫、`threat` 无敌兵 | 底座自己的第二辆照常付 (0,160,75,0) |
| `audit` 强制动作 40 | 付款，记录为改计划 |
| 学习策略每次都要冲车，整局 | 每拍的冲车订单不超过当拍名额，没有取消，没有重复使用许可，重放一致 |
| `threat`，旧工坊被敌军拆毁，同一拍另一座工坊付款，两席两向 | 下一拍为 `closed`、名额 0，重新计时。到新期限前没有付款 |
| 同上，旧工坊没有被拆 | 下一拍排队数为 2，同样重新计时 |
| 旧队列只是被毁或取消 | 期限不变，到期正常放行一辆 |
| 拆毁后复制整个局面继续 | 名额、付款、控制器状态和局面校验都相同 |
| v3 或 v4 首个配对截到 60 秒，完整走归档、重放、诊断和报告 | 两份证明有效，两局未决且写明历史不足，库存变化全部可解释。缺少或复制证明时 `all_replayed` 为假 |
| 同一配对配上旧证明，另存一份把两局超时改成自然胜局 | 两份都是 0 份有效证明。正确的一份重放后得到 2 份完整证明，旧文件不变，仍是未决。改过结果的一份记两次失败 |
