# 战中交接边界与成对反例复核（离线）

[独立边界测试](../tests/test_control_swap_boundaries.py) · [被复核示例](../tools/sim_control_swap.py) · [原对照说明](sim-control-swap.md) · [控制层](../tools/command_control.py) · [控制层说明](command-control.md) · [脚本接口证据](teacher-control.md)

**复核结论。** 在 `tools/sim_control_swap.py` 现有实现未修改的前提下，以公开合成规则（[reference.json](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/reference.json)）和正常对局操作构造多组成对反例后确认：
1. **未发现偷看隐藏信息。** 在隐藏驻军（含迷雾内正常 `board`）、迷雾内完工地基、隐藏敌方射程科技（`fletching`）、目标逃入迷雾和 2v1 盟友视野隔离反例中，`BlindChase`、`CautiousPursuit` 与 `EconomyController` 均仅依赖本席 `View`、授权与公开 `Rules` 决策。
2. **未发现重复付款。** 所有正常、低库存、队列撤销交接与 `TimeoutError` 后立即重授用例均满足 `duplicate_payments = 0` 且通过 `sim.economy.audit(world)` 复式账本核验。
3. **发现 4 项实现边界缺陷与 2 项停追副作用**（见下文最小复现），均属于 `tools/sim_control_swap.py` 控制器/驱动层问题，未破坏 `CommandControl` 底层原子锁与账本不变量。
4. **仅离线模拟结论。** 全程未接触游戏、未验证原生 PER 同席位多控制器交接，不宣称任何实机强度。

---

## 1. 可见性约束与无威胁正常进攻（成对反例实测）

所有反例均从相同或可验证的公开操作构造，结束均通过 `sim.economy.audit(world)`，且 `max_orders_per_actor_tick <= 1`、`duplicate_payments = 0`。

| 反例组 | 隐藏差异（正常操作构造） | 首帧 `View` 摘要 | `CautiousPursuit` 实测 | `BlindChase` 实测 | 结论 |
|---|---|---|---|---|---|
| 隐藏驻军（已侦察 + 迷雾 `board`） | 空 TC（`capacity_used=0`） vs 8 村民迷雾 `board`（`capacity_used=8`） | 完全一致（`bf77dd5877`） | 两组逐拍指令与结果完全一致：`danger=0.00s, hp_lost=0.0, hits=1, kill=0, sq=3` | 空 TC 击杀诱饵且无伤存活（`hp_lost=0.0, kill=1`）；满驻军阵亡（`hp_lost=100.0`） | 无偷看；暴露空 TC 误撤副作用 |
| 隐藏驻军（未侦察） | `garrison=0` vs `garrison=8`（`scouted=False`） | 完全一致 | 空 TC 击杀诱饵无伤（`hits=3, kill=1, sq=1`）；满驻军未见 TC 中箭撤退存活（`known=0.00s, hp_lost=15.0`） | 空 TC 无伤击杀；满驻军阵亡 | 未见威胁时正常进攻；受击后靠 `View.own` 脱险 |
| 迷雾完工地基 | 敌箭塔保持地基（`finished=False`） vs 16 村民迷雾 `finish` 完工（`memory.finished` 仍为 `False`） | 完全一致（`d4f06a432c`） | 地基组正常击杀（`danger=0.00s, hits=3, kill=1`）；完工组进入火力受 `3.0` 伤后撤离存活（`danger=4.25s`） | 地基组正常击杀；完工组受 `27.0` 伤（`danger=20.25s`） | 无偷看 `builders_needed`；未完工地基不误停追 |
| 隐藏射程科技 `fletching`（+1 射程） | 敌岸堡 `techs=()`（射程 8） vs `techs=("fletching",)`（射程 9），目标于 `(28.7, 19.0)` | 同频率下完全一致 | `hz=4`：宽裕度（`1.494 > 1.0`）掩盖差距（两组 `hp_lost=0.0`）；`hz=16`：窄裕度（`0.861 < 1.0`）下无科技击杀无伤，有科技入射程受 `50.0` 伤脱险（`danger=3.25s`） | — | 无偷看敌科技；高频下固定裕度不能覆盖未知射程升级 |
| 失去目标：高速轻骑逃入迷雾 | 敌 `scout`（速 `1.55` > 骑士 `1.35`）跑出视野 | — | 第 31 拍失视野，第 32 拍停于 `x=20.46` 转 `idle`（敌已在 `x=52.00`）；第 40 拍新敌入视野后同授权再击杀（`seq=2`） | 与 `CautiousPursuit` 一致，零误撤销，同授权再击杀（`seq=2`） | 不追踪隐藏坐标；`attack -> idle` 不误触发 `control_lost` |
| 失去目标：视野内 `board` 进空 TC | 诱饵跑入视野内空 TC（驻军 `0 -> 1`） | — | 见 TC 即撤回 `guard`（`hp=100.0`） | 失诱饵后切目标攻击已武装 TC（`hp=79.0`, TC 损 `49.0`） | 目标转 `inside` 后不崩溃、不追踪隐藏成员 |
| 2v1 盟友视野隔离 | 同队盟友（席位 6）轻骑看到敌 TC，主攻（席位 2）未见（未启用 `systems.relations`） | 盟友 `visible=1`，主攻 `visible=0, memory=0` | — | — | 同队无共享视野时不串视野；盟友 `grant` 主攻单位抛 `ValueError` |

---

## 2. 停追副作用与无威胁进攻边界

1. **空 TC 误撤（保守假阳性）。** 因 `View.Contact` 不暴露敌方驻军数，且 `town_center` 在公开规则中 `attack=5 > 0`，`CautiousPursuit` 对已侦察空 TC（`garrison=0`）必然与满驻军 TC 采取完全一致的停追撤退，放弃原本无伤击杀（`BlindChase` 在空 TC 下 `3` 击杀诱饵且 `hp_lost=0.0`）。
2. **`CautiousPursuit._retreat` 单向粘滞锁（无防御建筑反例）。** 在 `threat="none"`（全场无任何防御建筑）时，若敌方单个 `villager` 或 `militia` 处于 `guard` 姿态反击：
   - `BlindChase` 轻松击杀（击杀村民余 `97.0` HP，击杀民兵余 `92.0` HP）。
   - `CautiousPursuit` 只要损失 `1.0` HP（村民）或 `2.0` HP（民兵），即触发 `u.hp < self._hp[u.id]` 将 `self._retreat` 永久置为 `True`，在 `99.0` / `98.0` HP 时放弃必胜近战退回 `rally` 守卫；即便第 45 拍原反击单位离开、在集结点旁 `(15.0, 12.0)` 新出现被动空闲村民，同一控制器实例仍永久拒绝出击（`v2_killed=False`）。只有在第 50 拍经 `revoke` + 新 `grant` 替换为新的 `CautiousPursuit` 实例后才恢复正常击杀（`v2_killed=True`）。
3. **无真实威胁时可正常进攻的范围。** 在 `threat="none"` 逃跑诱饵、未完工敌箭塔地基（`finished=False`）、未侦察空 TC（杀完诱饵前未见 TC）、以及目标逃入迷雾后新目标入视野四类情形下，`CautiousPursuit` 均未误停追，正常击杀且无伤。

---

## 3. 频率、席位交换、2v1 与队列交接边界

| 复核项 | 实测结果 |
|---|---|
| 同物理时间换人（`t=7.0s`，`swap_tick=7*hz`，`ttl=50*hz`） | `hz ∈ {2, 4, 8, 10}` 全部 `danger=0.00s, hp_lost=0.0, survived=True, fallback_guards=1, reasons=('revoked','hold'), duplicate_payments=0`（注：`hz=2` 裕度较宽，换人前未及出手 `hits=0`；`hz=4,8,10` 均 `hits=1`） |
| 席位交换与 2v1 不变性 | 未侦察组 `(2, 7) ↔ (7, 2)` 在 `hz=2` 与 `hz=8` 下 23 项指标逐项一致；非对称 2v1（`(2, 7), ally_slot=6` ↔ `(7, 2), ally_slot=11`）在 `seed ∈ {3, 19}` 下 23 项指标逐项一致 |
| 队列 `TimeoutError` + `preserve_queue` + 立即交接（60s） | 第 1 名村民在 `World.issue` 提交后抛 `TimeoutError`，控制层返回 `unknown(reply_timeout)`、`revoked(dispatch_failed)`，次拍 `released(preserve_queue)`；立即重授新 `EconomyController(goal=2)` 后无重复扣费（每 50 食对应 1 名真实入队村民，账本通过）。**配额连续性边界**：新实例本地 `started=0`，60s 窗口共合法入队 `3` 名村民、完工 `2` 名、支出 `150` 食物（非重复付款，但超过原控制器 `goal=2` 上限，全局配额需由上层或 `View.own` 承接） |
| 低库存边界（`stock=(50,0,0,0), train_goal=2`） | 入队 `1`、完工 `1`、支出 `(50,0,0,0)`、`rejected=0`、`duplicate_payments=0` |

---

## 4. 发现的 4 项边界缺陷与最小复现（未修改源码）

### 缺陷 1：`_pick_target` 未按 `can_target` 过滤海上目标，海岸船只导致编队自毁撤销
- **位置**：`tools/sim_control_swap.py` 第 34–37 行（`_pick_target`）。
- **现象**：海岸图（包括 `prepare_raid("castle")` 自带岸线）上，若敌方运输船/船只进入骑士视野（例如诱饵登船后），`_pick_target` 未校验 `sim.combat.can_target`，`BlindChase` 与 `CautiousPursuit` 均对船发出 `attack`，`World.issue` 拒绝返回 `incompatible_target`，`CommandControl` 按失败关闭语义撤销整份编队授权（`rejected(incompatible_target) -> revoked(dispatch_failed) -> released(hold)`），骑士停在原地 `guard`。
- **复现**：见 `tests/test_control_swap_boundaries.py::ControlSwapBoundaryTests::test_target_lost_by_boarding_tc_and_coastal_transport_fail_closed`。

### 缺陷 2：多单位编队减员后的下一拍，调用 `BlindChase.decide` / `CautiousPursuit.decide` 抛 `KeyError`
- **位置**：`tools/sim_control_swap.py` 第 48 行（`BlindChase.decide`）与第 76–81 行（`CautiousPursuit.decide`）。
- **现象**：`CommandControl` 支持多单位 `squad`（如 `[k1, k2]`）。当成员 `k2` 阵亡但 `CommandControl.step()` 尚未执行 `actor_lost` 回收前，`view.own` 仅剩 `k1` 而 `lease.actors` 仍含 `(k1, k2)`；稳态下 `k1` 订单未变（或 `k1` 先亡、或处于 `_retreat=True`）时，控制器直接索引 `own[o.actor]` / `own[a]` 触发 `KeyError`。而 `CommandControl` 本身在调用 `step()` 后可正常原子回收（`revoked(actor_lost) -> guard -> released(hold)`）并允许立即重授给幸存者（已由单测独立验证）。
- **最小离线复现命令**：
  ```bash
  python3 -c 'from sim import Rules, Slot, World; from sim.map import Grid; from tools.command_control import CommandControl; from tools import sim_control_swap as s; r = Rules.load(); w = World(Grid.plain(40, 24), [Slot(2, team=1, age=3), Slot(7, team=2, age=3)], seed=11, rules=r); k1 = w.spawn(2, "knight", (10, 12)); k2 = w.spawn(2, "knight", (11, 12)); w.spawn(7, "villager", (15, 12)); b = CommandControl(w); sq = b.grant(2, "c", [k1, k2], kind="squad", ttl=20); p = s.CautiousPursuit(r, (5, 12)); b.send(sq, 1, p.decide(sq, w.observe(2), ()), observed_tick=w.tick); b.step(); w.kill(w.units[k2], 0); p.decide(sq, w.observe(2), ())'
  ```

### 缺陷 3：`default_suite` 与 `run_case` 以 tick 写死事件与 TTL，跨 `hz` 触发错位与提前超时
- **位置**：`tools/sim_control_swap.py` 第 149、250–255 行（`squad_ttl=400, queue_ttl=400, swap_tick=28, fault_tick=28, squad_ttl=16`）。
- **实测影响**：
  - `python3 -m tools.sim_control_swap --hz 2`：`swap_tick=28` / `fault_tick=28` 推迟至 `14.0s`（已是默认 `hz=4` 的两倍时间），`tc_swap_mid` 损 `30.0` HP、`castle_swap_mid` 损 `90.0` HP，`tc_bad_order` 落入 TC 火力后原地 `guard` 阵亡（`hp_lost=100.0, survived=False`）。
  - `python3 -m tools.sim_control_swap --hz 16`：`30s = 480 ticks > 400`，导致全部 11 项默认用例在 `25.0s` 提前触发 `timeout` 撤销，队列提前 `preserve_queue` 释放，生产从 `2` 名降至 `1` 名（`production_spent=(50,0,0,0)`），`no_threat_cautious` 等无故障用例多出意外 `fallback_guards=1`（但账本与零重复付款仍保持成立）。

### 缺陷 4：`post_loss_pursuit_ticks` 统计口径遗漏 `dispatch_failed` 撤销当拍的 1 拍惯性前移
- **位置**：`tools/sim_control_swap.py` 第 175–179 行。
- **现象**：`bad_order`（`rel=28`）在当拍返回 `rejected(no_visible_enemy)` 与 `revoked(dispatch_failed)`，但原已安装的 `attack` 命令在当拍继续执行 1 个物理步（实测骑士从 `x=27.3200` 前移至 `x=27.6575`，`dx=+0.3375`），直至 `rel=29` 才安装 `guard` 停步（`dx=0.0000`）。因 `run_case` 仅在 `ch["squad"][0] is None`（`released` 之后）计数，其报告的 `post_loss_pursuit_ticks` 仍为 `0`，建议区分“撤销后过冲拍数（`1`）”与“释放后追击拍数（`0`）”。

---

## 5. 模拟器与原生 PER 能力边界对照

下表严格依据仓库已有静态/离线证据（[command-control.md](command-control.md)、[teacher-control.md](teacher-control.md)、[sim/per/README.md](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/README.md)、[per_vm.py](../tools/per_vm.py)），不作未实测的外推。

| 能力维度 | 离线模拟器 + `CommandControl` | 模拟内 PER 子集 / 静态校验器（`sim/per`、`per_vm.py`） | 原生 AoE2 DE PER 引擎（仅静态接口证据，未跑实机） |
|---|---|---|---|
| 同席位拆权（编队 vs 生产）与互斥 `Lease` | 已验证：同一席位可授独立 `squad`/`queue` 授权，单拍单对象唯一写入 | 不支持多控制器同席互斥授权（每席单个 `Controller`） | 无内置 `Lease` 协议或第三方组授权交接机制；单脚本内全权执行 |
| 同步回执、失败关闭与撤销（`accepted`/`rejected`/`unknown`/`revoke`） | 已验证：每步同步返回逐单回执，超时/拒单触发 `hold` 或 `preserve_queue` | `sim/per` 仅本地记录 `blocked`；`per_vm.py` 为规则语法与顺序求值器，非引擎 | 无逐单同步回执；规则扫描、命令生效与引擎执行存在时差且未在实机校准 |
| 重复付款防护与账本审计 | 已验证：`World.issue` 原子扣费 + `preserve_queue` + `audit(world)` 复式账本 | `sim/per` 单轮内本地预留预算并经 `World.issue` 扣费 | 依赖 `can-train`/库存事实与队列状态，无 `CommandControl` 级幂等回执层 |
| 停追 / 守卫 / 撤离表达 | 已验证：`guard` 停追、`move` 撤离；`guard` 自身不撤离 | 仅支持有限直接控制与攻击移动近似，未重建原生姿态/巡逻往返 | 静态证据见 `up-find-local`/`up-create-group`/`up-target-point` 与 `action-stop`/`stance-stand-ground`/`stance-no-attack`，但未验证同席切换与岸堡诱饵识别 |
| 视野与隐藏状态约束 | 已验证：`View.Contact` 隐藏敌方驻军、敌方科技与迷雾完工状态 | `sim/per` 同样只接收本席 `View`（额外接收公开地图与出生点） | 实机存在原生对象搜索/距离过滤及规则数（10,000）与 `up-jump-direct` 拼接限制，需实机受控试验单独校准 |

---

## 6. 离线复现命令

```bash
python3 -m unittest discover -s tests -p "test_control_swap_boundaries.py" -v
python3 -m unittest discover -s tests -p "test_sim_control_swap.py" -v
python3 -m unittest discover -s tests -p "test_command_control.py" -v
```
