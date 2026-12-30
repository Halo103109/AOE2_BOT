# WHOLE-01 逐席授权和单次提交

协议 `ab.whole.v1` 以 BOT `d8adeb836ca7899ac9bb4f9946062ee36080bf72` 和 SIM
`4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb` 为基线。入口为
[WholeGame](../whole_game/host.py)。[整局设计](rl-whole-game.md)中的 π 在这里由公开测试的
确定性提议代替。验证范围限于 SIM 短场景内的指令、回执和可观察变化。没有模型、训练样本、整局胜率或 DE 实机结论。

本次修复基于 [原候选 17db99d 的三项审查意见](https://github.com/Halo103109/AOE2_BOT/pull/261#issuecomment-8188106279)。
`WholeGame(config, *, seed, modes=None, book=None, reverse=False)` 将严格布尔值
`reverse` 直接交给唯一的 `Session.match`。换边镜像出生位置，席号、权限和种子不变。
不接受整数或字符串代替布尔值，失败时不自动另开正向局。

## 接线和审计范围

| 路径 | 本协议的处理 |
| --- | --- |
| [Runner](../training/loop/runner.py) 的 `_proposal`、`_between`、`step` | 旧入口先请底座提议，中间拍主要过滤生产线。保留旧入口作 `kind=base` 对照。新入口每拍检查全部在租对象，包括未唤醒席 |
| [任务模型](../tools/task_model.py)、[只读适配器](../tools/task_host_adapter.py)、[任务控制器](../training/tasks/controller.py) | 沿用 `PlanCandidate`、`UnitOrderSpec`、`LeaseDirective`、`HostReceipt` 和 `IdentityTracker`。从 [CANDIDATE_SLOTS](../training/tasks/schema.py) 取继续、暂停和交还语义。保留只读旁路及权重禁用边界 |
| [CommandControl](../tools/command_control.py) 的 `flush`、`step` | 沿用独占租约、旧票作废、撤权保持已付队列和限对象保护。该执行器直接调用 World，不能叠加在 Session 上，整局入口不实例化它 |
| SIM `match.setup` → `settlement.py:142,1237,379` | 仅接受原生 Governor 开局。全关和纯影子席维持旧轨迹。任何域开启 policy 的席位用受限 Governor，保留避险、建设、采集、生产和可见目标选敌，禁用按敌方出生点搜索 |
| SIM `session/core.py:160,177` → `session/orders.py:94` | 所有席都设为 manual，活跃席逐一提供批次，包括空元组。Session 只替未提供批次的非手动席调用回调或原生控制器。若手动席、时钟或执行器改变，提交前阻断 |
| SIM `world.py:718,550,560,539,674` | Session 在副本上调用一次 advance，issue 解决冲突并由 commissioned 编号，随后推进物理 tick。保留 `combat.plan/travel` 的选敌、开火、寻路和 `economy.plan/produce` 的施工、采收、队列进度。BOT 不调用 World，不改单位或队列 |
| SIM `session/orders.py:15–40`、`model.py:182–228` | Receipt.serial 与 View.commands 均在默认数据类字段之外。显式检查并保存前者，与后者核对。付款测试另用 [Payments](../training/loop/trace.py) 对齐 queued 事件。全局事件只用于测试核验 |

适配器依赖固定版本的 `Session._native` 和 `_spec`。启动时核对 `sim.startup.ENGINE` 的 Python
源码摘要。仅支持默认命令执行器、无附加系统的 Governor。岛屿控制器、其他回调、非默认命令执行器、
未知源码版本都在推进前拒绝。若要兼容这些路径，SIM 至少要提供可独立复制和结算的底座提议接口，
以及逐席完整的写令来源、对象和序号。手动批次只能拦截新命令。以
`economy.py:659–748` 为例，田地完成或补种后内核可以直接把工人改为采集，此处没有新的
Session 命令或 serial。要接管该转换，需要 SIM 在自动转工前查询对象授权并回报实际转换。
当前禁止策略建造、接续此类地基或补种。没有更改 SIM。

### 策略席的视野边界

只要本席有一个域配置为 `policy`，从首拍起即生效，包含空提议、未唤醒和无租约的拍。
原生 `Decisions.fight` 查找记忆前会索引敌方出生点。受限底座构造时只传入本席起点作占位，
在返回提议前丢弃没有本席近期敌方记忆支持的规则 `assault`。保留可见目标的 `attack` 和
原生 45 游戏秒内的记忆追击。此前从未见过敌人的部队需要显式侦察或策略派遣。
没有删改已提交命令、当前命令、回执或裁判事件。Session 将 `occupied` 与 `no_landing`
统一公开为 `rejected`，底层原因只供裁判复核。

纯规则和纯影子席仍可执行旧版出生点搜索，其记录不具备策略席的视野保证。
比较学习开关时，两组必须使用相同的策略席权限和视野边界。

## 每拍的契约

1. 宿主持有 `game.beat`（局标识、读档代际、tick）。同一拍只能提交一次。读上拍本席回执，
   更新单位代际，先处理丢失、到期、拒绝和宿主指定的超时。期限为左闭右开，单位为物理 tick。
   如默认步长会跨过最近的期限，本拍在该期限结束。各席共用实际经过的时长。
2. `game.step(beat, wake={席号: 函数})` 给每个唤醒席独立的 [SeatFrame](../whole_game/protocol.py)
   副本，含本席 View、权限配置、有效授权和紧邻上拍的 Reply。所有函数产出完整提议后才运行底座。
   省略席位或返回空序列结束本拍选择，已有任务继续。无对象范围的回调异常中止整批，时钟不动。
3. [逐席仲裁](../whole_game/authority.py)按请求次序检查席位、代际、对象、域、版本和期限。
   [命令编译](../whole_game/orders.py)复用 SIM 的 prepare 校验可见地址。一个对象每拍至多写一次。
   先保留策略的即时扣款、人口及地块，再按底座原顺序合并。冲突有原因和被拦命令。
   原生 `Decisions.queue` 按观察顺序选择生产者。调用底座前，单独在规则视图中把受保护生产者
   稳定移到末尾，空闲的同类生产者先获提议。保留真实队列、人口、建筑条件、卸客和命令序号。
   策略看到的对象顺序不变。合并仍检查对象及预算，底座只调用一次。策略席每拍清理被拦及
   被拒的建造重试和调岗意图，即使没有租约也清理。没有跨拍储蓄、选址搜索或联合经济优化。
4. 唯一提交点调用 `Session.step`。返回的每席 Record 含实际时长、是否唤醒、状态、授权、事件和
   每条提交的 Reply。策略指令绑定局、代际、席、任务、对象及代际、授权序号、决策号和命令序号。
   每版授权至多写一条命令，命令序号取该版授权序号。同步拒绝有具体原因且 serial 为空。
   受理要求 serial 等于该对象的前一计数加一及本拍提交 tick。缺失、重复、错序、无法归属的
   受理或未获确认的保护性停止均阻断后续推进，禁止重试可能已付款的批次。受理本身不能证明位移、扣款或完成。
5. `save()` 保留一个进程内检查点，含 Session 录制、校验值和底座副本。`reload()` 由原生
   `Session.loads` 核验回放，开启新一代并清空授权、回执收件箱和计时。历史物理命令及付款按
   SIM 存档保留。要继续控制须重新观察、重新申请。旧任务不会自动恢复。

## 权限和对象

每席配置 `modes`。缺省 `rule`，`shadow` 只记录建议，`policy` 允许申请，
`unsupported` 禁用策略路径。`fallback` 由宿主限时触发，不能静态配置。
一个申请只占一个本席对象。没有租约的对象始终由规则管理。主动等待须用
`frame.wait(domain, actor, goal, ttl)` 明确占用对象，阻止新提议覆盖原任务，不写 `guard` 或
`idle`。已有移动、施工和付费队列继续执行。仅等待的授权没有任务目标，超时、撤销、到期均
不会生成保护性停止。交还后规则可以重新下令。单纯空提议不能阻止未授权对象的底座行为。

| 域 | 接通的最小目标和命令 | 覆盖边界 |
| --- | --- | --- |
| economy | 陆地工人对本席已知资源句柄 gather | 单名工人的采集任务，无全局配额 |
| construction | 指定工人、建筑和点 build，或对己方未完工地基 finish | 限非资源建筑。只占用此工人，其他工人仍可参与施工 |
| upgrade | 空队列研究指定时代或科技 research | 与生产互斥，无取消和退款权限 |
| production | 空队列 train 一项或明确保留空队列 | 等待期间不自动补单。无队列写入时仍允许底座 unload |
| scouting | 可移动战斗单位前往指定点 move | 无隐藏目标查询或路径预判 |
| tactics | 指定战斗单位 guard 或向指定点 assault | 保留内核选敌和开火，无跨编组调度 |
| lifecycle | 对现有授权继续、续期、暂停、恢复、撤回或交还 | 必须同时拥有对象所在域及生命周期权限。队列不能使用机动指令 |

`frame.claim` 将单对象目标封成候选。`frame.change(grant, operation, ...)` 必须带当前版本。
`continue_current` 不重发，`renew` 必须延长期限。`interrupt_pause` 阻止底座覆盖并在必要时让
移动单位守卫、工人停止。已付队列照常推进。`resume` 给新版本，移动和施工须提供重新评估的候选，
续建只能 finish。队列恢复不重复付款。`yield_to_base` 立即放行底座，`revoke` 和到期先撤权，
对有目标的机动或工人任务必要时用新序号做一次保护性停止。宿主传入 `faults={席号: [有效授权]}` 或收到拒绝时，只对命中的对象
回退一拍，随后进入暂停等待复核。失去单位或对象代际改变时直接撤权。

`game.seconds` 按（席、域、状态）累计本代游戏秒数。配置为 policy 但未占用对象时记 rule。
同域多个对象并存时按 fallback、policy、rule 的优先顺序计一次，具体范围看 Record 的 grants、
events 和每条命令来源。支持部分动作不代表整个域都已放开。

## 公开短场景复核

这一段可以单独观察底座提出的命令、拦截原因和 SIM 回执。只有首拍唤醒席 1。

```python
from tools.task_model import UnitOrderSpec
from whole_game.host import WholeGame

def opening(frame):
    tc, *_, scout = frame.view.own
    move = UnitOrderSpec(scout.id, "move", point=(30.5, 33.5))
    return [frame.wait("production", tc.id, "save", 24),
            frame.claim("scouting", "east", 24, move)]

game = WholeGame({"limit_s": 60}, seed=17,
                 modes={1: {"production": "policy", "scouting": "policy"}})
for i in range(4):
    row = game.step(game.beat, {1: opening} if i == 0 else {}, ticks=2)[1]
    print(row.beat.tick, [(e.reason, e.blocked) for e in row.events if e.blocked],
          [(r.command.source, r.command.order, r.accepted, r.serial) for r in row.replies])
```

将只暴露指定版本 `sim/` 包的父目录设为 `ENGINE`，避免 SIM 的 `tools` 遮蔽 BOT 同名包。
在 BOT 根目录用 Python 3.11 或以上运行。没有对应源码时部分测试会跳过，验收需确认
原 72 项和新增 12 项全部执行，无跳过。

```bash
PYTHONPATH="$ENGINE:tests:." python3 -P -B -m unittest -v test_whole_game test_command_control test_training_tasks_receipts
```

[公开测试](../tests/test_whole_game.py)使用种子 17。标准黑暗开局两席，时钟 2 Hz。
以下是分开的短场景，最长推进到第 52 个 tick。

| 检查 | 真实 Session 观测 |
| --- | --- |
| 全关及影子 | 与旧 Runner 分别推进 1、2、3、6 tick。每次录制摘要、事件、双方命令、视图、回执及额外序号一致 |
| 隐藏起点 | 各计划 wave=1。原生海岸间距 36 和 44，敌方起点 (52,15) 和 (60,15)。四拍策略输入和本席命令相同。另在同一地图初始化时仅将第二席锚点换为 (46,34) 和 (56,34)，两局至 tick 20 均无接触。tick 22 仅近局发现敌人，tick 24 仅近局向可见目标下达 attack |
| 等待和显式中断 | tick 0 付 50 食物训练村民并派斥候移动，tick 2 存读档后等待。tick 4 斥候横坐标从 20.05 增至 21.60。tick 50 村民完成一次，tick 52 双方各有 4 名村民，本席食物 150。另一次显式暂停与恢复分别收到 guard (2,4) 和 move (3,8)。已付房屋在等待时继续施工 |
| 两座 TC | 等待第一座时，第二座训练回执 (1,0)，至 tick 10 食物 150。交还首拍第一座训练回执 (1,10)，食物 100。两笔扣款各一次 |
| 换边 | 正反向本席 TC 分别位于 (16,34)、(52,34)。两方向分别与同方向旧 Runner 逐拍及存读档比对摘要 |
| 只在 tick 0 唤醒 | 席 1 的 TC 4294967297 等待，斥候 4294967301 收到一次 move 到 (30.5, 33.5)，serial 为 (1, 0)。在 tick 0、2、4、6 都拦到 train 和 guard。到 tick 8 斥候横坐标从 18.5 增到 24.7，TC 空队列、食物 200，席 2 已排村民 |
| 共享队列 | 公开开局表加磨坊、伐木场和 550 食物。两次独立干预分别得到 train villager 和 research feudal，queued 事件扣 50 和 500 食物。暂停、恢复和撤回均无重复排队 |
| 争用和施工 | 两座 TC 共 50 食物只支付一次。另一场景改派工人到木材 -4，指定建房点 (16, 39)，木材从 200 降至 175，暂停再 finish 后仍为 175 |
| 保留战斗微操 | 公开开局表将两斥候放到相距 1 格。席 1 用 guard 拦下规则 attack，席 2 继续 attack。首个 tick 双方生命从 45 降至 40 |

同图双起点测试只在开局构造时替换坐标，随后使用原生视野与物理推进。另有一个建房反例向规则选址注入
已占地块，实际内核拒绝后核对重试记忆。`FaultInjection` 单独注入重复、缺失或迟到回执、
单位编号复用和不可用宿主等反例，只用于验证拒绝逻辑。
