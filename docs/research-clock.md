# 研究与生产花费、计时实际口径与最小反例

对应独立核对测试：[sim/tests/test_research_clock.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_research_clock.py)（使用人工可算合成 `Rules` 与 `sim/reference.json`、`sim/standard.json` 公开配置）。

## 实际口径

1. **拍数换算与 `hz` 量化**（`sim/world.py:World.ticks`、`sim/economy.py:_queue`）
   - 单项队列任务拍数为 `max(1, ceil(seconds * hz - 1e-10))`，最小 1 拍（即使单位 `seconds=0` 也要经过 1 拍）。
   - `step(intents)` 在 `tick += 1` 之前执行 `issue()`，随后同拍执行 `produce()`；因此在 `t0` 拍入队、需 `N` 拍的任务，在 `t0 + N` 拍完成（`queued` 记在 `t0`，`trained`/`researched` 记在 `t0 + N`）。
   - 同建筑排队逐项独立取整，不跨任务结转小数余量，且相邻两项之间无空拍。例如两项 `2.5s` 训练在 `hz=1` 下需 `3 + 3 = 6s`（而非 `ceil(5.0) = 5s`），在 `hz=2` 下为 `2.5 + 2.5 = 5.0s`。
2. **速度与花费修饰**（`sim/civilizations.py:Effect.changes`）
   - 内核无单独的全局倍速参数，生产/研究耗时由 `seconds` 与文明/科技 `Effect`（先 `multiply` 后 `add`）决定。
   - 成本按 `floor(q * factor + 0.5)` 逐条 `Effect` 立即四舍五入（half-up，非银行家舍入，如 `25 * 0.9 = 22.5 -> 23`，`75 * 0.9 = 67.5 -> 68`）。
   - 公开规则 `sim/standard.json` 中，`agrarian` 的 `wheelbarrow` 研究耗时 `75s -> 60s`、`farm`/`mill` 木材 `-20%`；`cavalry` 的 `group:cavalry` 金币 `-10%`（`knight` `75 -> 68`），而 `stable` 的 `seconds * 0.85` 作用于马厩**建造**耗时（`50s -> 42.5s`），不改变骑士训练耗时（仍 `30s`）。
3. **并行、排队与取消**（`sim/economy.py`、`sim/world.py:issue`、`sim/construction.py`）
   - 同席多座建筑每拍并行推进各自的 `queue[0]`；单座建筑队列上限 5，同一次 `issue()` 对同一建筑发两条指令会全部报 `conflict`（需分次 `issue()` 或分拍叠加），对不同建筑则在一次 `issue()` 中按元组顺序依次扣费。
   - 同席不可跨建筑重复研究同一科技（`duplicate_tech`），不同席位可并行研究同一科技。
   - 若队首单位在 `ticks == 0` 时因人口上限阻塞，会挡住队列后续所有任务（包括 `pop=0` 的科技），直到人口空间恢复或队首被取消。
   - 基础 `cancel` 弹出队首 `queue[0]`，全额退还入队时记录的 `job.spent`，不保留已走进度；若在原本将完成的同一拍内发出 `cancel`，因 `issue()` 先于 `produce()`，可阻止完成并全额退款。建筑被毁触发 `interrupted`，**不退款**。
4. **升级完成对三类对象与同拍顺序的差异**（`sim/economy.py:_complete_tech`、`produce`）
   - **已有单位**（含残血、驻扎单位）：立即转换类型并按 `max(1, new.hp * hp / old.hp)` 等比缩放生命，读取新攻击/护甲/移速，不追溯补差或退差；已有农田不改当前储量（`horse_collar` 仅作用于新建或重播农田）。
   - **已入队任务**（含同建筑排在科技后面的单位，或另一建筑已入队的科技/单位）：单位名和人口预留随转换更新，但**保留入队时的已付花费与剩余拍数**；升级后再取消只退原已付花费（无差价套利）。
   - **后续入队任务**：旧兵种名报 `unknown_or_outdated_unit`，新兵种与受修饰科技按新花费和新耗时入队。
   - **同拍完成顺序**：`produce()` 按 `w.units.values()` 创建顺序遍历。转换科技所在建筑先于训练建筑时，`trained` 事件与 `w.produced` 记新兵种；反过来则先按旧兵种产出并记账，随后同拍被升级为新兵种。

## 最小反例（已证实的核算模块问题）

启用 `systems={"construction": {}}` 并使用 `cancel_job(target=idx)` 取消**非队首**任务（`idx > 0`）时，模拟器内核与 `sim.economy.audit(w)` 状态完全一致，但 `sim/accounting.py:308` 在处理 `cancelled` 事件时固定执行 `active_queues[actor].pop(0)` 而未读取 `ev.get("index", 0)`，导致事件重放对账误报退款不匹配、队列不匹配及科技未入队错误。

最小复现命令：

```bash
python3 -B -c '
from sim import Grid, Order, Rules, Slot, World
from sim.accounting import summarize
from sim.economy import audit

w = World(Grid.plain(20, 20), [Slot(1, stock=(1000, 1000, 1000, 1000), age=3)],
          rules=Rules.load("sim/standard.json"), hz=2, systems={"construction": {}})
tc = w.spawn(1, "town_center", (6, 6))
w.issue({1: [Order(tc, "research", item="loom")]})   # cost=(0,0,50,0), 25s=50t
w.issue({1: [Order(tc, "train", item="villager")]})  # cost=(50,0,0,0), 25s=50t
w.step()
w.issue({1: [Order(tc, "cancel_job", target=1)]})
w.advance(until=25)
audit(w)
print("stock:", w.players[1].stock, "techs:", w.players[1].techs)
print("accounting:", summarize(w)["reconciliation"])
'
```

实际数值与差异：
- 内核与 `audit(w)` 结果：通过，`stock = [1000, 1000, 950, 1000]`，`techs = ['loom']`，`cancelled` 事件为 `item='villager', index=1, refund=(50, 0, 0, 0)`。
- `summarize(w)["reconciliation"]` 结果：`ok = False`，误报三项错误：
  - `refund_cost_mismatch`：`refunded (50, 0, 0, 0) != paid (0, 0, 50, 0)`（把队首 `loom` 的花费当成了被取消项的花费）；
  - `researched_not_queued`：`researched loom without matching queued job`（队首 `loom` 已被误弹）；
  - `queue_mismatch`：`active queue costs [] != event-tracked [(50, 0, 0, 0)]`（残留未弹出的 `villager`）。
