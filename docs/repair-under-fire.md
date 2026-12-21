# 建造维修与交战同拍边界核验记录

对应独立离线测试：[test_repair_under_fire.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_repair_under_fire.py)（基于 `sim/standard.json` 与真实 `World` 逐拍校验，不代表决定版实机参数或胜率）。

## 已核验的高风险组合

以下 5 类组合均已逐拍核验 `0 < hp <= spec.hp`、库存非负、单实体最多永久移除一次、`sim.economy.audit(w)` 与 `sim.accounting.summarize(w)` 只读对账：

1. **双资源少库存多人边打边修**：3 名村民在仅剩 `(0, 1, 0, 2)` 木石下于骑士与弩手集火中修理受损箭塔，实际修复总量严格受 `2` 石头对应上限（`<= 27.2` HP）约束；`(0, 2, 0, 1)` 下石尽木余时原子停工（`repair_halted`），不扣剩余木材。
2. **未完地基边打边建、带伤落成转修与同拍竣工即毁**：3 名村民在民兵攻击下以 `finish` 建成房屋（`builders_needed > 0` 期间 `housing == 0`），带伤落成后转入 `repair` 边打边修并封顶至 `550.0`；房屋与启用 `harvest` 的农田在 `builders_needed: 1 -> 0` 的同一拍被双冲车击毁时，顺序记 `constructed` 后记 `death`（住房 `+5/-5` 同拍归零，次拍村民平滑转 `idle`）。
3. **同拍取消与致死交战**：
   - 弩箭命中拍对地基发 `cancel_build`：`issue()` 先于 `combat.resolve()` 执行，地基按剩余工时比例退款并移除一次，在途弩箭判 `miss`（`losses == 0`）。
   - 骑士致死拍对续种中残血农田发 `cancel_build`：`build_cancelled(renewing=True)` 退款并保留田体，随后同拍 `combat.resolve()` 击毁农田一次（`removed == 0, deaths == 1`）。
   - 冲车致死拍对兵营发非队首 `cancel_job(target=1)`：仅退中间任务费用并释放对应预留人口，其余两项任务记 `interrupted` 不退款。
4. **少木受损运输船边修边登船与多箭同拍沉没**：载有骑士与持粮村民的受损运输船在仅剩 `2` 木时由 2 名岸边村民边打边修至木尽停工；两艘战船致死箭同拍命中瞬间第 3 名骑士执行 `board`，首箭击沉运输船、次箭 `actual=0` 记 `overkill` 不重复击杀，3 名乘客各计一次 `carrier_lost` 且持粮全额记入 `cargo_lost`。
5. **沉没同拍部分卸载与范围溅射同拍双杀**：仅留 1 格可用岸砖时对即将沉没的运输船发 `unload`，1 名骑士脱险、其余 2 名记 `carrier_lost`；启用 `battlefield` 投石车溅射在 `repair_paid` 同拍同时击杀受损房屋与近侧修理村民，远侧幸存村民由 `on_death` 置 `idle`。

## 现有引擎明确不支持的语义边界

- **未完工地基不可执行 `repair`**：`Construction._cmd_repair` 对 `builders_needed > 0` 的建筑（含续种农田）返回 `"unfinished"`；未完阶段仅能通过 `finish` 推进施工与血量。
- **不支持盟友代修与有机兵种修理**：修理同队盟友建筑返回 `"unavailable"`，修理步骑弓等非建筑/非船只/非器械单位返回 `"not_repairable"`。
- **取消退款不按战损折减**：`cancel_build` 仅按 `floor(paid * remaining / total_ticks * cancel_refund_ratio)` 退还已登记地基/续种费用；已完工建筑报 `"already_finished"`，未登记的场景预置免费地基默认报 `"unregistered"`。
- **无决定版文明修理特例**：统一按 `spec.cost * repair_cost_ratio` 计算，未对城镇中心免石双倍木等实机特例做硬编码。

## 新发现：多人同拍修满遇同拍受击时的顺序不对称与额外起修扣费

### 现象与根因

在 [sim/construction.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/construction.py#L508-L511) 中，当修理达到满血（`finishing=True`）时，引擎立即弹出 `self._repair[host.id]` 账本并仅将**当前完成者 `u`** 置为 `idle`，未同步将本拍先前已参与修理该目标的其余工人（`ledger.workers`）置为 `idle`：

- 若**第 1 名**工人（`va`）先触达满血，同拍后执行的第 2 名工人（`vb`）会在 `combat.resolve()` 之前命中 `host.hp >= target.hp - 1e-9` 一并转 `idle`；同拍战损发生后次拍无人继续修理。
- 若**第 2 名**工人（`vb`）触达满血，`va` 在本拍已执行完毕而保留 `repair` 指令；若同拍 `combat.resolve()` 立即对该建筑造成伤害，则次拍 `va` 不会看到满血，而是自动沿用 `repair` 并**重建全新 `_RepairLedger`**，在总修血远不足 1 单位资源覆盖量时触发**第 2 次向上取整扣费**（同时 `vb` 保持 `idle`）。

### 最小可独立运行复现

```bash
python3 -E -S -B -c '
from sim import Grid, Order, Rules, Slot, World
from sim.accounting import summarize
from sim.economy import audit

rules = Rules.load("sim/standard.json")
for label, start_hp in (("va_finishes_first", 548.0), ("vb_finishes_second", 546.0)):
    w = World(Grid.plain(24, 16), [Slot(1, age=3, stock=(0, 10, 0, 0)), Slot(2, age=3)],
              rules=rules, systems={"construction": {}}, trace=True)
    house = w.spawn(1, "house", (12, 8), hp=start_hp)  # 550 HP, 25 wood -> 1 wood covers 44 HP
    va = w.spawn(1, "villager", (10.5, 8.0))
    vb = w.spawn(1, "villager", (10.5, 7.5))
    militia = w.spawn(2, "militia", (13.5, 8.0))       # 4 damage per hit
    w.issue({1: [Order(va, "repair", house), Order(vb, "repair", house)],
             2: [Order(militia, "attack", w.contact_id(2, house))]})
    w.step()
    s1 = (w.units[house].hp, w.players[1].stock[1], w.units[va].order.verb,
          w.units[vb].order.verb, w.counts["repaired"], w.counts["repair_paid"])
    w.step()
    s2 = (w.units[house].hp, w.players[1].stock[1], w.units[va].order.verb,
          w.units[vb].order.verb, w.counts["repaired"], w.counts["repair_paid"])
    audit(w)
    assert summarize(w)["reconciliation"]["ok"]
    print(label, "t1=", s1, "t2=", s2)
'
```

### 实测输出与理论预期

- **实测输出**：
  - `va_finishes_first`：`t1=(546.0, 9, 'idle', 'idle', 1, 1)`，`t2=(546.0, 9, 'idle', 'idle', 1, 1)`
  - `vb_finishes_second`：`t1=(546.0, 9, 'repair', 'idle', 1, 1)`，`t2=(549.125, 8, 'repair', 'idle', 1, 2)`（至第 3 拍共修 `8.0` HP 却扣 `2` 木，而房屋 `1` 木可覆盖 `44` HP）
- **理论预期**：同拍多人修理完成（触发 `repaired` 事件并结束本轮修理账本）时，结果不应依赖工人创建顺序与谁恰好补满最后一点血量——同目标的其余活跃修理工人应与完成者同步置为 `idle`（与 `on_death` / `cancel_build` 行为一致），使两种初血下第 1 拍结束时 `va`、`vb` 均为 `idle`，且不因半数残留自动新开账本重复起修扣费。
- **处理边界**：本单仅做核验与记录，未修改生产代码，也未将该不对称行为写入通过断言。

### 附注：统一修满停工修复与模拟引擎约定

- **修复方案**（[sim/construction.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/construction.py)）：在 `Construction._finish_repair(w, host, moves)` 中统一处理修满收尾——目标达到满血（`finishing=True`，以及进入 `plan()` 时已达满血或 `missing <= 0`）时，立即弹出 `self._repair[host.id]` 账本，并仅在该完成时刻将所有仍指向该目标的同席 `repair` 工人（含本拍已执行过回血或已写入 `moves` 的在途步行工人，以及本拍尚未轮到的同目标工人）同步置为 `idle`，同时撤销其本拍挂起的 `moves` 移动项。
- **隔离与复杂度边界**：
  - 仅在修满完成时刻清理关联同席工人，**不做逐拍全表扫描**；未满目标与普通修理拍不触发扫描。
  - 对同席其他修理目标及其账本、未满目标、修理途中受损、工人已改派的其他在途命令、其他单位与地图的寻路缓存（`path` / `path_goal` / `routes.revision`）以及多人向上取整材料结算均不产生影响。
  - 目标修满并在同拍 `combat.resolve()` 中再次受损后，不自动重启已结束的修理；后续如需继续修复，可按正常规则重新下发合法 `repair` 指令。
- **模拟引擎约定说明**（以下均为 `sim/` 独立模拟引擎的可复现规则约定，不代表决定版实机内部实现或胜率结论）：
  - 单拍阶段顺序固定为：`issue()` -> `plan()`（修理与移动规划）-> `combat.move()` -> `combat.release()` -> `combat.resolve()`。
  - 目标修满即结束该目标的本轮修理并令同席关联修理工人全部回空闲；同拍后到的战斗伤害不会自动延续或重开已结束的修理账本。
  - 多人修理的递减速率（`repair_extra_worker_rate`）与按轮次向上取整扣费（每轮独立 `_RepairLedger` 累计 `ceil(acc) - paid`，修满或目标死亡时清账）属于模拟引擎的统一抽象约定。
- **回归验证**：上述最小复现两种初血及互换工人顺序现均输出一致的 `t1=(546.0, 9, 'idle', 'idle', 1, 1)`、`t2=(546.0, 9, 'idle', 'idle', 1, 1)`；完整隔离与回归用例见 [test_repair_finish.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_repair_finish.py)。
