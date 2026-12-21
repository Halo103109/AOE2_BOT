# 第二座营地的回本时间与被分流交付测量

[测量脚本](../tools/sim_camp_payback.py) · [离线测试](../tests/test_sim_camp_payback.py) · [已有营地反事实试验](../tools/sim_camps.py) · [已有建成后生命周期诊断](../tools/sim_camp_lifetime.py) · [选址与派工接口](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/settlement.py) · [安全独占写入](../tools/sim_output.py)

本工具在不修改 `sim/` 引擎、不复刻既有空置营地诊断、不使用无限资源的前提下，在小型受控地图上为第二座伐木场或采矿营地测量**实际净交付差（分资源口径）**、**建造费用**、**首次回本与持续回本时间**、**未回本负例**以及**被第二座营地分流的交付**。全部数据由仓库内置公开合成规则（`Rules.load()`，即 `sim/reference.json`）与本机 Python 3.11+ 标准库离线生成，仅反映离线模拟器内的局部经济账，不代表实机强度。

## 与已有工具的分工与复用

| 工具 | 负责范围 | 本工具的复用方式 |
|---|---|---|
| `tools/sim_camps.py` | 耗竭前缀后的策略对照（`single` / `depleted` / `estimate`） | 复用 `CAMPS`、`ZERO`、`_dominance`（无兑换假定的向量优劣判定）及实扣规则造价思路 |
| `tools/sim_camp_lifetime.py` | 建成后营地生命周期、回程距离、隔障合规与 `sim.accounting` 对账 | 在每条试验臂上直接挂载 `CampLifetimeTracker` 并调用 `compare_mirror_diagnostics`，不重复编写空置诊断 |
| `sim/settlement.py` | 公共视野下的 `Governor`、`Decisions.site` 与 `Decisions.builder` | 复用于第二座营地的合规选址与派工，全部操作经 `World.issue` 发出真实可执行命令 |
| **`tools/sim_camp_payback.py`** | **同初态同工人下的 `none` / `immediate` / `delayed` 三臂对照** | **逐拍隔离真实净增交付、被分流交付、途中携带、工人异动与回本时刻** |

## 经济账、分流与回本口径

每组受控场景从同一份通过 `sim.economy.audit` 的初始世界快照 `source` 分叉出三条臂：`none`（不建）、`immediate`（分叉即补建）、`delayed`（推迟 `delay_s` 秒后补建）。运行前后核验 `source.checksum()` 未被修改，每条臂拥有完全一致的初始工人列表、初始仓库与资源分布，所有建造与采集均通过可执行 `Order`（`move` / `build` / `gather`）经模拟器扣费、扣工与结算。

1. **工人正常扣工与工时守恒**：
   - 建造工人从现有班组中抽调，不凭空刷人；奔赴工地与施工期间（含 `move` 接近与 `finish` 施工）记入 `building`，与 `walking`、`gathering`、`other`、`dead` 五项逐拍合计严格等于 `initial_count * horizon_s`。
   - 逐人汇总 `builder_delivery_delta`、`non_builder_delivery_delta` 与 `added_worker_delivery_delta`，严格核验三者之和等于总毛交付差 `gross_delivery_delta`。
2. **建筑付费、银行存量与途中携带分离**：
   - 建造花费取引擎实扣 `cost_delta = (spent_treat - spent_base) - (refund_treat - refund_base)`（按 `[food, wood, gold, stone]` 向量记录，覆盖自定义规则价格）。
   - 每拍校验 `cash == delivered - spent + refund == stock - branch_stock` 以及 `collected == delivered + in_transit + lost`。
   - `in_transit`（含 `returning_cargo` 与 `idle_cargo`）**绝不计入已入库存量或回本判定**，仅单独列示，防止将工人手中尚未交仓的货物误算为已回本。
3. **被分流的交付与去重计数**：
   - 使用单调递增事件游标将分叉后的每条 `delivery` 事件划入互斥的三个桶：`new_camp_delivered`、`existing_depot_delivered`、`other_depot_delivered`，每拍断言三桶之和精确等于 `delivered`。
   - 对每种资源 `r`：
     - `old_depot_drop[r] = D_old_base[r] - D_old_treat[r]`
     - `diverted_from_existing[r] = min(D_new[r], max(0, old_depot_drop[r]))`
     - `diverted_ratio[r] = diverted_from_existing[r] / D_new[r]`（当 `D_new[r] > 0`）
     - 满足恒等式 `D_new[r] - old_depot_drop[r] == gross_delivery_delta[r]`（当 `other_depot_delivered == 0`）。
   - 交付人数按集合容斥统计 `unique_deliverers = deliverers_to_new + deliverers_to_existing - overlap_deliverers`，并独立记录 `workers_switched_depot`、`workers_switched_resource`、`total_retarget_events` 与中途预定抽调事件，避免同一名跨仓/跨资源工人被重复计数。
4. **分资源回本状态（绝不假定跨资源兑换率）**：
   - **同资源营地**（如耗木建伐木场采木）：在建造付款后的拍次（`t > build_paid_tick`）检查全资源净差 `net_stock_delta[t] = cash_treat[t] - cash_base[t]`：
     - `first_payback_s`：首次满足全 4 项资源 `net_stock_delta >= 0` 的时刻（同时输出相对下单 `first_payback_from_order_s`、相对完工 `first_payback_from_completion_s` 与单看耗资资源的 `cost_resource_first_payback_s` / `cost_resource_sustained_payback_s`）；
     - `sustained_payback_s`：此后直至观测终局始终维持全 4 项 `>= 0` 的最早时刻；
     - 状态分为 `paid_back_sustained`（持续回本）、`paid_back_transient`（受交付节拍波动曾短暂触平但终局回落为负）与 `not_paid_back`（全程未回本）。
   - **跨资源营地**（如耗木建采矿营地采金或金石共用）：绝不把木、金、石按假定汇率相加；标记为 `cross_resource_trade`（耗木换得目标矿净增，`dominance == "trade"`）或 `cross_resource_worse`（耗木且目标矿净增 `<= 0`，任何正估值下均严格更差），并给出目标矿恢复建筑工机会成本的 `first_target_labor_recovery_s`。仅单目标矿（`far_gold`）给出描述性收支平衡比 `wood_cost / net_gold_gain`；金石共用（`shared_gold_stone`）保持 `breakeven_wood_per_unit = null`，仅列示分资源净差向量。
   - **未建造臂**（如资源在推迟期内已耗竭或木材不足）：标记为 `not_built` 并记录真实原因（`depleted_before_order`、`insufficient_resources` 等）。

## 小型受控地图实测结果（无威胁基准，单进程离线复现）

- 规则指纹：`f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4`（`sim/reference.json`，48×30 地图，`hz = 2`）。
- 全量 8 场景 × 3 臂 × 正/镜像 2 方向（48 次模拟）总耗时约 **13.6–15.3 秒**；`all_reconciled: true`（48/48 通过 `sim.accounting` 对账、0 隔障违例、0 局末滞留）；`all_mirrors_match: true`（8/8 正向与左右镜像反演后所有单位、工时、交付、分流、净差、回本时间与 `CampLifetimeTracker` 诊断 `diff_count == 0`）。

### 1. 立即补建（`immediate`）相对不建（`none`）

| 场景 ID | 覆盖条件 | 时长 (s) | 建造成本 | 新营毛收货 | 其中被分流（占比） | 毛交付差 | 净库存差 `[食, 木, 金, 石]` | 途中携带差 | 首次 / 持续回本 (s) | 状态 | `source` / `imm` 校验前缀 |
|---|---|---:|---|---:|---:|---:|---|---|---:|---|---|
| `far_wood` | 远距伐木 / 无威胁基准 | 360 | 100 木 | 630 木 | 280 (44.4%) | +350 木 | `[0, +250, 0, 0]` | `[0, +9, 0, 0]` | 145.5 / 145.5 | `paid_back_sustained` | `79bd56cc319b` / `6a6d558208f9` |
| `near_wood` | 近距伐木 / 短距负例 | 300 | 100 木 | 260 木 | 260 (100.0%) | 0 木 | `[0, -100, 0, 0]` | `[0, -3, 0, 0]` | 无 / 无 | `not_paid_back` | `cc3bb509258b` / `a5a0caf0e6da` |
| `contested_dropoff` | 争夺交付点（TC + 旧营夹击） | 300 | 100 木 | 180 木 | 170 (94.4%) | +10 木 | `[0, -90, 0, 0]` | `[0, -8, 0, 0]` | 无 / 无 | `not_paid_back` | `e1c9472bc847` / `1f9c65b84828` |
| `forest_retreat` | 森林退缩（动态阻路树 `blocks=True`） | 480 | 100 木 | 420 木 | 360 (85.7%) | +60 木 | `[0, -40, 0, 0]` | `[0, +23, 0, 0]` | 442.5 / 无 | `paid_back_transient` | `b429e0a91a7e` / `d824e7454bff` |
| `shared_gold_stone` | 金石共用采矿营地（金枯转石） | 360 | 100 木 | 200 金 + 360 石 | 150 金 (75.0%) + 140 石 (38.9%) | +50 金 + 220 石 | `[0, -100, +50, +220]` | `[0, 0, -7, +4]` | 目标矿劳力回收 53.5 | `cross_resource_trade` | `b88c017722fe` / `1ef974bff53e` |
| `thin_depletion` | 薄林资源耗竭（总量 100 木） | 240 | 100 木 | 100 木 | 100 (100.0%) | 0 木 | `[0, -100, 0, 0]` | `[0, 0, 0, 0]` | 无 / 无 | `not_paid_back` | `46d950c5e914` / `1999bbf7fa7d` |
| `far_gold` | 远距单金矿 / 跨资源基准 | 360 | 100 木 | 550 金 | 260 (47.3%) | +290 金 | `[0, -100, +290, 0]` | `[0, 0, -9, 0]` | 目标矿劳力回收 53.0（隐含 0.345 木/金） | `cross_resource_trade` | `42688b97fcb3` / `344928687dde` |
| `worker_churn_wood` | 工人异动（90s 抽调 2 人转采食物） | 420 | 100 木 | 535 木 | 250 (46.7%) | +285 木 | `[0, +185, 0, 0]` | `[-11, +17, 0, 0]` | 木 172.5 / 全资源 193.5→416.0 | `paid_back_sustained` | `6f32ce92c10f` / `6f243f979f2c` |

### 2. 推迟补建（`delayed`）对照与 `immediate` vs. `delayed`

| 场景 ID | `delay_s` | 选址（`imm` → `dly`） | `delayed` 状态 | `delayed` 净库存差 | `delayed` 首次 / 持续回本 (s) | `immediate` 相对 `delayed` 净差（优劣） |
|---|---:|---|---|---|---:|---|
| `far_wood` | 60 | `[29, 14]` → `[29, 14]` | `paid_back_sustained` | `[0, +190, 0, 0]` | 192.0 / 198.0 | `[0, +60, 0, 0]`（`better`） |
| `near_wood` | 60 | `[14, 13]` → `[14, 13]` | `not_paid_back` | `[0, -90, 0, 0]` | 无 / 无 | `[0, -10, 0, 0]`（`worse`） |
| `contested_dropoff` | 60 | `[15, 12]` → `[15, 12]` | `not_paid_back` | `[0, -90, 0, 0]` | 无 / 无 | `[0, 0, 0, 0]`（`same`） |
| `forest_retreat` | 150 | `[15, 14]` → `[21, 14]` | `paid_back_sustained` | `[0, +100, 0, 0]` | 322.5 / 355.0 | `[0, -140, 0, 0]`（`worse`，推迟显著占优） |
| `shared_gold_stone` | 60 | `[29, 14]` → `[29, 14]` | `cross_resource_trade` | `[0, -100, +50, +210]` | 目标矿劳力回收 110.5 | `[0, 0, 0, +10]`（`better`） |
| `thin_depletion` | 150 | `[27, 16]` → 未建 | `not_built`（`depleted_before_order`） | `[0, 0, 0, 0]` | 无 / 无 | `[0, -100, 0, 0]`（`worse`，推迟避免白建） |
| `far_gold` | 60 | `[28, 13]` → `[28, 16]` | `cross_resource_trade` | `[0, -100, +160, 0]` | 目标矿劳力回收 112.5 | `[0, 0, +130, 0]`（`better`） |
| `worker_churn_wood` | 60 | `[29, 14]` → `[29, 14]` | `paid_back_sustained` | `[0, +150, 0, 0]` | 230.0 / 230.0 | `[0, +35, 0, 0]`（`better`） |

### 3. 关键现象与边界复核

- **“有收货”不等于“有增益”**：在 `near_wood`、`contested_dropoff` 与 `thin_depletion` 中，第二座伐木场均收到 100–260 木真实交付，但 94.4%–100.0% 为从既有仓库（旧伐木场或城镇中心）分流而来，扣除 100 木造价与建造工时后净库存差均为 `-90` 至 `-100` 木。
- **森林退缩中的时机反转**：`forest_retreat` 使用真实 `blocks=True` 阻路树。立即补建（`t=0`）时工人尚在砍伐紧贴旧营的前排树，第二座营地落在 `[15, 14]`，85.7% 交付属于分流，仅在 442.5s 短暂触平后终局回落至 `-40` 木（另有 `+23` 木在途中未入库，不计为回本）；推迟至 150s 待前排 6 棵树被伐空（`trees_cleared = 6`）后再建，新营地推进至 `[21, 14]`，355.0s 持续回本，终局净增 `+100` 木，反超立即补建 `+140` 木。
- **工人异动与跨资源节拍影响**：`worker_churn_wood` 中 2 名固定工人于 90s 转采 TC 旁食物，出现 `workers_switched_resource = 2`、`workers_switched_depot = 2`、`overlap_deliverers = 2`、`unique_deliverers = 6`。木材自身在 `172.5s` 即持续回本（比 6 人不减员的 `far_wood` 慢 27s），但因最后一次交木走新营与旧营的耗时差略微错开了两人转采食物的交付节拍，全 4 资源严格 Pareto 持续回本延后至 `416.0s`。
- **金石共用与不假定兑换**：`shared_gold_stone` 中 200 金在中途耗竭后 2 名金矿工自动转采石矿（`workers_switched_resource = 2`），单座采矿营地同时分担金、石回程，给出净差 `[0, -100, +50, +220]` 而不引入金石汇率。
- **横向偏移（`dx ∈ {-1, 0, +1}`）与方向复核**：对 `far_wood`、`near_wood`、`thin_depletion`、`far_gold` 四个场景各做 `dx = -1, 0, +1` 共 12 组偏移并跑正/镜像复核，12/12 组镜像 `diff_count == 0`。其中 `far_wood`（3/3 持续回本）、`thin_depletion`（3/3 未回本 `-100` 木）、`far_gold`（3/3 跨资源交换 `+290~+300` 金）方向稳定；`near_wood` 在 `dx = -1`（`-110` 木）与 `dx = 0`（`-100` 木）均未回本，而在 `dx = +1` 越过临界距离转为 `+50` 木（`first_payback_s = 188.0s`），印证短距边界对单格几何高度敏感，不能把单一距离当硬阈值。

## 局限与边界说明

- 本文 8 个默认场景均为**无威胁受控微地图**，未引入敌军袭扰、造兵竞争木材或整局科技节奏；含威胁和补员折损的对照见 [`docs/sim-camps.md`](sim-camps.md)，正常整局建成后生命周期见 [`docs/sim-camp-lifetime.md`](sim-camp-lifetime.md)。
- 离线模拟器采用合成采集率、软碰撞与简化路径模型，测得回本秒数和净交付差仅用于核对本模拟器的机制与决策口径，不可换算为《帝国时代 II》实机胜率或固定开局阈值。

## 可重放离线命令

```bash
# 1. 快速单场景双方向冒烟（约 1.2s）
python3 -m tools.sim_camp_payback --scenarios thin_depletion

# 2. 全量 8 场景（含正/镜像方向复核，单进程约 14s，可加 --output 保存完整 JSON）
python3 -m tools.sim_camp_payback

# 3. 单独测试推迟时间敏感性（示例：forest_retreat 推迟 150s）
python3 -m tools.sim_camp_payback --scenarios forest_retreat --delay-s 150

# 4. 离线单元与集成测试（13 项，含实扣自定义造价、途中货物隔离、分流负例、森林退缩、金石共用、工人异动、偏移镜像与独占写入）
python3 -m unittest -v tests.test_sim_camp_payback
```

> `--output` 通过 [`tools/sim_output.py`](../tools/sim_output.py) 独占写入新文件，若目标已存在或为指向缺失目标的符号链接则拒绝写入。
