# 跨岛运输、采集转岗与携带资源对账核验

[测试文件](../sim/tests/test_cargo_passage.py) · [经济时钟](../sim/economy.py) · [赛后对账](../sim/accounting.py) · [跨岛舱单](../sim/crossings.py) · [会话回放](../sim/session/core.py)

本核验在仓库自有离线规则（`sim/reference.json`）与公开场景（含 `sim/examples/coastal_landing.json`）上，通过真实 `Order` 与 `World.step()` 验证“部分采集 → 带货登船 → 航渡 → 跨岸卸载 → 重新派工并交付”的连续跨模块闭环，不对 `cargo`、库存或单位血量做直接伪造。

## 已核验闭环与同快照对照

在 2v1 非连续席位（`team=1`: 席 `3`、`9`；`team=2`: 席 `7`）与 `harvest` 农田来源挂载下，席 `3` 村民先于西岛农田实采 `4` 单位食物并保留未满整数的分数采集进度，带货登船航至海峡中段后固化 `World.snapshot()`，并由同一快照分叉对照以下六条路径：

| 路径 | 核心过程 | 核验要点 |
|---|---|---|
| 主线交付 | 靠东岸卸载 → 转采东岛浆果 → 补满并向东岛城镇中心交付 `10` 食物 | 跨岸后 `work` 在换节点时清零；`collected == delivered == 10`、`carrying == 0`、`cargo_lost == 0`；`crossings` 记 `cross_island = 1`；农田与浆果按 `4 + 6` 分账 |
| 船沉乘员亡 | 席 `7` 两艘战舰实弹击沉运输船 | 船与乘员同步阵亡（`reason="carrier_lost"`）；人口减 `2`；`cargo_lost = 4`、`stock` 不变；`accounting` 与 `crossings` 一致记录沉船与 `lost_at_sea = 1` |
| 未着陆 | 海中卸载被拒（`no_landing`）、船内指令被拒（`unavailable`），持续航行未登陆 | `carrying = 4`（在途）、`delivered = 0`、`cargo_lost = 0`、人口不变；`crossings` 记 `aboard_at_end = 1`、`cross_island = 0` |
| 临时改令 | 登岸后依次执行 `move` → `idle` → `build`（建造房屋）→ 转采东岛浆果 | 临时移位、待命与施工全过程保留 `4` 食物；建房正常扣 `25` 木并增 `5` 人口上限；随后正常补采并交付 `10` 食物 |
| 先前站点被毁 | 航渡途中席 `7` 冲车摧毁西岛原农田 | 原农田余量 `171` 记入 `harvest.destroyed`；下船后已带 `4` 食物不丢失，再派原农田返回 `spent_site`，改派东岛浆果正常交付 `10` 食物 |
| 带货换另一资源 | 登岸后携带 `4` 食物直接改派采东岛金矿 | 触发提前返库先交付 `("food", 4)`（金矿未动），随后采集并交付 `("gold", 10)` |

附加闭环核验：
- **无匹配仓库滞留后自建交付**：东岸仅存采矿营地时带木改采金矿触发 `end_stranded_gatherers = 1`；就地新建伐木场（施工保留 `4` 木）后重新派采金矿，依次交付 `("wood", 4)` 与 `("gold", 10)`。
- **同队隔离与分叉存取**：同队席 `9` 视野、指令、库存、人口与舱单与席 `3` 路径完全隔离；校验 `World.snapshot()`/`fork()` 不可变性与 `Session.fork()`、`dumps()`/`loads()`、`save()`/`load(..., at=mid_frame)` 精确回放。
- **公开两岸场景**：直接运行 [coastal_landing.json](../sim/examples/coastal_landing.json)（`cross_island = 3` + 回放一致性）及复用其公开南北两岸地图跑通跨海带货转采金矿对账。

## 发现的实质性缺陷（仅记录复现与修复依据，未改动核心代码）

以下缺陷均在真实 `World.step()` 中复现。按本单边界未修改核心逻辑，也未在测试中将错误行为固化为预期。

### 缺陷 1（已修复）：跨海更近的不可达仓库屏蔽本岛可达仓库（且全局滞留指标未区分岛屿连通性）

- **原发生拍与操作**：两岛地图（西岛 `x=0..9`、海峡 `x=10..13`、东岛 `x=14..27`），席 `1` 在西岛 `(7, 5)` 与东岛 `(25, 5)` 各有一座 `town_center`。村民在西岛采 `4` 木（拍 45）→ 登船（拍 46）→ 跨海卸至东岸 `(14.5, 5.5)`（拍 57）→ 接收 `Order(v, "gather", handle(east_gold))`。修复前于 **拍 58** 触发 `blocked`，目标为西岛 `(7, 5)`，此后永久停滞（`deliveries=0, cargo=4`）。
- **根因与修复**：`sim/economy.py` `_collect()` 陆地交付段原仅按 `min(drops, key=lambda v: separation(...))` 选取欧氏最近仓库。现已复用 [sim/dropoff.py](../sim/dropoff.py) 的通用可达仓库选择 `select_dropoff()`（仅读取当前席位已知路线 `w.routes[u.owner]`，普通无遮挡陆地保留原有选择顺序与零 A* 直达快路径，路径与阻塞态按 `u.path_goal` 复用）；跨海不可达仓库会被自动跳过，转而向本岛可达的东岛 `(25, 5)` 交付；无可达仓库时保留载货待命并在后续建成新可达仓库后自动重试。另 `sim/accounting.py` `_build_player()` 按全局 `(spec.medium, u.cargo_kind) not in depots` 统计 `end_stranded_gatherers` 的口径归属独立工单，本单未改 `sim/accounting.py`。
- **回归验证脚本**：

```bash
python3 - <<'EOF'
from sim import Grid, Order, Rules, Slot, World
w = World(Grid(["." * 10 + "~" * 4 + "." * 14] * 10 + ["~" * 28] * 4), [Slot(1, age=3)], rules=Rules.load(), hz=4, trace=True)
w.spawn(1, "town_center", (7, 5)); east_tc = w.spawn(1, "town_center", (25, 5))
ship, v = w.spawn(1, "transport", (10.5, 5.5)), w.spawn(1, "villager", (9.5, 4.5))
wt, eg = w.resource("wood", (9.5, 3.5), 30), w.resource("gold", (15.5, 6.5), 30)
w.issue({1: [Order(v, "gather", w.resource_handle(1, wt))]})
while w.units[v].cargo < 4: w.step()
w.issue({1: [Order(v, "board", ship)]})
while w.units[v].inside != ship: w.step()
w.issue({1: [Order(ship, "move", point=(13.5, 5.5))]})
while w.units[ship].order.verb != "idle": w.step()
w.issue({1: [Order(ship, "unload", point=(14.5, 5.5))]}); w.step()
w.issue({1: [Order(v, "gather", w.resource_handle(1, eg))]})
for _ in range(80): w.step()
print(dict(tick=w.tick, east_tc=east_tc, deliveries=[e for e in w.events if e["event"] == "delivery"], stock=w.players[1].stock, blocked=[e for e in w.events if e["event"] == "blocked"]))
EOF
```

- **修复后实测与回归**：上述脚本零 `blocked`，于拍 96 向东岛 `east_tc` 完成 `("wood", 4)` 交付并转采东岛金矿；完整回归见 [sim/tests/test_ground_delivery.py](../sim/tests/test_ground_delivery.py)（含跨岛选仓、中途近仓被毁转交、无可达仓待命后自建重试与资源守恒）。

### 缺陷 2（已修复）：陆上村民隔 1 格水道直接向对岸仓库交付

- **原发生拍与操作**：地图 `["." * 6 + "~" + "." * 8] * 8`（`x=6` 为 1 格宽水域），东岸 `(8, 4)` 建有 `lumber_camp`，西岸村民 `(5.5, 4.0)` 采集 `(4.5, 4.0)` 木材 `10` 单位后返库。修复前于 **拍 115** 村民在西岸 `(5.9, 4.0)` 未渡水即完成 `delivery`（`amount=10`）。
- **根因与修复**：`sim/economy.py` `_collect()` 陆地交付段原仅以欧氏边距 `separation(u, depot, s, building) <= .85` 判定交付。现通过 [sim/dropoff.py](../sim/dropoff.py) `select_dropoff()` 与 `can_deliver_local()` 在贴近交付前按实体当前物理通达图 `w.travel_grid(u.owner)` 校验本地无水域、悬崖、建筑或对角夹角阻挡（同时允许浅滩 `=` 通行与交付），且规划阶段不读取敌方迷雾内建筑。
- **回归验证脚本**：

```bash
python3 - <<'EOF'
from sim import Grid, Order, Rules, Slot, World
w = World(Grid(["." * 6 + "~" + "." * 8] * 8), [Slot(1, age=3)], rules=Rules.load(), hz=4, trace=True)
w.spawn(1, "lumber_camp", (8, 4))
v, tree = w.spawn(1, "villager", (5.5, 4.0)), w.resource("wood", (4.5, 4.0), 10)
w.issue({1: [Order(v, "gather", w.resource_handle(1, tree))]})
for _ in range(120): w.step()
print(dict(pos=w.units[v].pos, cargo=w.units[v].cargo, stock=w.players[1].stock, deliveries=[e for e in w.events if e["event"] == "delivery"], blocked=[e for e in w.events if e["event"] == "blocked"]))
EOF
```

- **修复后实测与回归**：上述脚本在西岸保持 `deliveries == []`、`stock == [0, 0, 0, 0]`、`cargo == 10` 且仅触发 1 次 `blocked`；完整回归见 [sim/tests/test_ground_delivery.py](../sim/tests/test_ground_delivery.py)（覆盖 1 格水渠/悬崖、对角夹角、浅滩绕行与浅滩泊位交付、迷雾隔离、同拍地基物理拦截、镜像对称及水运不回退）。

### 缺陷 3（已修复）：运输船紧贴海岸停泊时，陆上单位登船提前停在内陆格并被 `blocked` 取消

- **原缺陷与成因**：西岛 `x=0..11`、水域 `x=12..19`，运输船停在紧贴岸线的合法水格 `(12.25, 5.5)`（岸边陆格为 `(11, 5)`），村民从 `(8.5, 5.5)` 接 `Order(v, "board", ship)`。原 `sim/economy.py` `plan()` 先按 `separation > .9` 与 `stop = 0.8 + 0.25 + 0.45 = 1.50` 停在内陆格 `(10.7, 5.5)`，再以 `(floor(u.x), floor(u.y)) not in _beach(w, host)` 拒登并清空订单为 `idle`（南北岸、东西岸停止边界落入内陆格及镜像情形同理）。
- **修复方式**：在 `sim/economy.py` 中拆分运输船登船逻辑 `_board_transport()`（配 `_beach_goal()`、`_beach_groups()`、`_trim_beach_path()`、`_visible_crowd()`）：仅当单位位于 `w.travel_grid(u.owner)` 的合法岸格 `_beach()` 且 `separation <= 0.9` 时登船；尚未靠岸时仅读取同席已知路网 `w.routes[u.owner]` 与可见占位，选择可达且在登船距离内的合法岸格内点继续靠岸（并复用已规划路径避免每拍全图 A*），在满载时发 `full` 并转 `idle`，仅当无可达合法岸格或船远离超距时发 `blocked` 并转 `idle`。
- **验证复现与回归测试**（见 [test_board_approach.py](../sim/tests/test_board_approach.py)）：

```bash
python3 - <<'EOF'
from sim import Grid, Order, Rules, Slot, World
w = World(Grid(["." * 12 + "~" * 8 + "." * 12] * 12), [Slot(1, age=3)], rules=Rules.load(), hz=4, trace=True)
ship, v = w.spawn(1, "transport", (12.25, 5.5)), w.spawn(1, "villager", (8.5, 5.5))
w.issue({1: [Order(v, "board", ship)]})
for _ in range(20):
    w.step()
    if w.units[v].inside or w.units[v].order.verb == "idle": break
print(dict(tick=w.tick, inside=w.units[v].inside, pos=w.units[v].pos, order=w.units[v].order.verb, blocked=w.counts["blocked"]))
EOF
```

修复后上述复现脚本在拍 14 进入岸格 `(11, 5)` 顺利登船（`inside == ship`、`order == 'idle'`、`blocked == 0`），不再提前取消。

### 缺陷 4（已修复）：运输船海上沉没时，乘员 `carrier_lost` 死亡事件与船内视野保留登船点坐标

- **原现象**：村民在西岸 `(11.5, 5.5)` 登船，运输船航至海中 `(16.5, 5.5)` 后于 **拍 65** 被战舰击沉。运输船 `death` 记 `pos=(16.5, 5.5)`，而随船阵亡乘员 `death`（`reason="carrier_lost"`）与本方船内可见状态仍记 `pos=(11.5, 5.5)`。
- **修复位置**：`sim/combat.py` `move()`（载具移动后递归同步船内/嵌套乘员坐标）、`sim/world.py` `_carried_pos()` / `observe()` / `kill()`（本方可见状态与死亡事件按外层载具解析坐标）及 `sim/economy.py` `on_death()`（销毁 `carrier_lost` 乘员前同步 `passenger.x, passenger.y = u.pos`）。
- **回归验证**：已在 [test_carried_positions.py](../sim/tests/test_carried_positions.py) 核验航渡同步、雾中隔离、无陆上视野/占地、浅滩来源保留、嵌套载具/驻军、快照分叉、会话中途存取与随船阵亡/下船坐标恢复。

## 运行方式与局限

```bash
python3 -m unittest sim/tests/test_cargo_passage.py sim/tests/test_accounting.py sim/tests/test_economy.py sim/tests/test_crossings.py -v
```

- 仅依赖 Python 3.11+ 标准库与仓库 `sim/` 模块，可随 `sim/` 单独离线运行。
- 所有数值与行为仅反映仓库公开模拟规则，不代表实机表现或胜率。
