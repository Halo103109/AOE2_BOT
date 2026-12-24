# 攻城预留与攻城推进课程

[预留与护卫](../training/loop/siege.py) · [冲车微操](sim-siege-orders.md) · [课程工具](../tools/loop_siege_course.py) · [冻结课程](../experiments/learning/siege-course-v1.json) · [训练计划](../experiments/learning/siege-push-v1.json) · [静态测试](../tests/test_loop_siege.py) · [待运行的模拟测试](../tests/test_loop_siege_sim.py)

**当前只有实现和静态检查，没有任何对局结果。** 下文的整局命令尚未运行，不能据此说攻城推进或胜率有改善。

## 原来的问题

底座 Governor 开启 `siege_reserve` 后，会为首辆冲车和缺失的工坊留住资源。Runner 只把配置里的静态 `reserve` 传给菜单，不知道底座此刻留了多少。学习策略因此能合法买下弓兵，把留给冲车的木材和黄金花掉，底座下一拍就放弃攻城计划。

最小复现在 [siege_cases](../tests/siege_cases.py)：库存 (120,120,75,0)，底座要留 160 木 75 金。旧菜单推荐 `archer_full`，新菜单拒绝，原因是 `resources-or-escrow`。

## 控制器选项

在 controller 或训练计划的 `settings` 中加 `siege`。不写时走原来的代码路径，对局头、菜单和决策记录都不新增字段。

```json
{"schema": "ab.loop.siege.v1", "escrow": "hold", "escorts": 4}
```

| 字段 | 含义 |
|---|---|
| `escrow: hold` | 决策当拍、额外动作和窗口内续单都不能动用预留。被预留的单位本身仍可购买 |
| `escrow: audit` | 菜单与旧版相同，学习策略可以改计划，但每个会动用预留的动作都列在 `breaches`，选中时记 `replanned: true` |
| `escorts: 0` | 不改底座的部队指令 |
| `escorts: N` | 已有冲车而士兵不足 N 时暂缓后续冲车。集齐 N 名后由最近的 N 名护送，冲车指令交给原微操修饰器 |

- **预留从哪里来。** `siege.held` 用同一份 View 重放 Governor 自己的 `Decisions`，要求订单与刚才发出的完全一致，再读取攻城计划、选址是否失败和工坊是否缺失。没有写死兵种、价格或席位。订单对不上就报错。
- **每一拍重新计算。** 冲车已下单、已排队、没有接触或选址失败时，底座不再预留，菜单随即恢复。
- **不挡无关生产。** 预留在底座其他订单之后扣，最多把某种资源扣到零。只花食物的斥候仍可生产。
- **输入一致。** 观察中原有的 `reserved_*` 列填入静态预留加当前预留，与菜单使用的数值相同。观察格式和模型格式没有变。
- **不取消已付费队列。** 只过滤尚未发出的请求。

执行记录的每一行多一个 `siege` 字段，含状态、金额、违约动作、暂缓的冲车、护卫和冲车决策原因。它只在裁判侧，不进入模型输入或训练行。

### 护卫规则

只使用本席 View。没有已知的敌方生产建筑、士兵不足 N、或基地 14 格内有敌军时，部队全部交还底座。否则最近的 N 名士兵：

1. 冲车 7.5 格内有敌军，先攻击离领头冲车最近的一个。
2. 离领头冲车 5 格以内，向目标建筑推进。
3. 走在前面就原地等，落在后面就回到冲车旁。

首辆冲车从不暂缓。没有任何建筑能生产护卫时也不暂缓，避免一直等下去。

## 兼容性

- 未知版本、多余字段、外部脚本底座和岛屿 Governor 会被拒绝。岛屿底座在预算之后还会追加订单，读到的预留不可靠。
- `Pool.engine` 指纹新增冲车微操文件。训练代码本身也变了，所以旧研究须用当时的提交恢复，这与以往每次改动相同。
- 联赛评审把 `siege` 列入必须一致的控制权限。
- 只保护攻城预留。底座为升时代、农田留的资源仍可被学习策略使用，与以前一样。

## 对照课程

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

`plan` 不需要引擎，`check` 只搭建开局、不推进时间。`run` 可中断后继续，`--verify` 从快照重放每一局。

报告逐组列出冲车的请求、付款、完工、出场、损失和有护卫的拍数，护卫生产，对敌方建筑的实际伤害和拆毁，引擎拒单原因，以及自然终局和未决。每局的归档另存逐个目标的剩余 HP。规则如下：

- 失败和未玩的对局都留在分母里，失败记录在重试成功后也不删除。
- 未决就是未决，不折算奖励或胜负。任一组未决率超过 0.1，或赛程没有打完，`terminal_coverage` 为 `insufficient`。这个数与正式训练的 `max_censored` 相同，没有放宽。
- `training_eligible` 恒为 `false`。录制来源标为 `synthetic`，不能进入正式数据。

## 接入训练

训练计划使用同一开局和 `escorts: 4`。先导出规则与开局表，再走原来的入口：

```sh
python -B -m tools.loop_siege_course profile --engine "$ENGINE" --out build/siege-profile
python -B -m training.loop plan --engine "$ENGINE" --plan experiments/learning/siege-push-v1.json --profile build/siege-profile
```

该计划只通过了配置检查，没有冻结编号或采样。**建议先看课程的未决率再决定是否开训。** 如果 `push` 仍大量未决，下一步应先查护卫是否到场、冲车停在哪里，不应延长时限或降低门槛。

## 模拟回归

```sh
PYTHONPATH="$ENGINE:$PWD:$PWD/tests" python -P -B -m unittest -v test_loop_siege test_loop_siege_sim
```

固定引擎必须排在最前。否则已初始化的旧 `sim` 子模块会被先导入。

`test_loop_siege` 只用第 0 拍的观察。`test_loop_siege_sim` 会真正推进对局，预期如下：

| 用例 | 预期 |
|---|---|
| 底座单独运行一拍 | 库存仍为 (120,120,75,0)，攻城计划仍是冲车 |
| 旧行为和 `audit` | 第 0 拍为弓兵付 (0,25,45,0)，下一拍预留消失。两者 200 秒的完整录制相同 |
| `hold`，两个席位、两个方向 | 首笔付款是冲车 (0,160,75,0)，没有违约和拒单，镜像付款序列相同 |
| 冲车付款之后 | 弓兵恢复购买，已付费的冲车和弓兵都能完工 |
| 分叉与快照恢复 | 三种模式继续运行后快照相同。`hold` 下强制买弓兵报错 |
| `push` 小场景 | 出现护卫，冲车对敌方建筑有实际伤害，冲车指令没有被拒 |
