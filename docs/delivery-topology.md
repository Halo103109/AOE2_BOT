# 陆海交货、跨岛、浅滩与多仓路线独立拓扑核验

[独立核验测试](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_delivery_topology.py) · [交付规划](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/dropoff.py) · [赛后对账](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/accounting.py) · [经济时钟](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/economy.py) · [网格寻路](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/map.py) · [既有陆地交付回归](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_ground_delivery.py) · [既有滞留统计测试](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_stranded_access.py) · [既有码头可达回归](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_dock_access.py)

本核验基于候选提交 `0116697b699a13cce24db180e405fcb442890eff`，仅使用项目公开规则（`Rules.load()`，即 `sim/reference.json`）、人工合成规则与本机 Python 3.12 标准库离线运行。全部结论仅对应离线模拟器的离散网格与交货契约，不代表实机引擎行为，不宣称实机胜率或实机校准结论。

> 修复状态：下文两处缺陷的现象记录于候选 `3950284` 及以前（行号同该版本），已在 `aoe-sim-dropoff-recovery-r8d` 分支修复，见文末[修复记录](#修复记录routefix8d)。

## 独立四邻连通对照（Oracle）口径

在 [sim/tests/test_delivery_topology.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_delivery_topology.py) 中独立实现四邻连通判定（不调用 `sim/dropoff.py` 或 `sim/accounting.py` 的任何内部辅助函数）：

1. **物理可通行矩阵**：直接由 `world.grid.rows`（陆地接受 `.`/`=`，水面接受 `~`/`=`）、`world.grid.forest`（阻挡树木）、`world.grid.solid`（非 `walkable` 建筑）及 `relations` 已生效门禁权限构造布尔矩阵。
2. **仓库四邻泊位**：对 `footprint >= 1` 的本席已完工、同介质且接收携货品种的仓库，取占地外缘四向相邻（不含仅对角相接格）以及占格内可通行格；对 `footprint == 0` 仓库，取所在格（若不可通则取四邻开放格）。
3. **四邻 BFS 判定**：从带货工人当前格 `(floor(x), floor(y))` 仅沿上下左右四邻做 BFS（与 `Grid.route` 禁止对角切角的连通分量数学等价）。至少访问到一个仓库泊位则判为**可达**，否则判为**不可达**。
4. **逐拍与终局核对**：所有用例均通过真实 `Order(u, "gather", ...)`（及跨岛 `board`/`move`/`unload`/`build`/`gate_allow`）采集到返程；每拍验证 `economy.audit(w)` 与 `w.grid.allows(u.pos, medium)`；返程前与终局核对 `accounting.summarize(w)` 的 `reconciliation.ok`、`end_stranded_gatherers` / `end_stranded_gatherer_ids`、`delivery` 目标是否属于可达集合、不可达时是否保留载货且 `blocked == 1`。

## 固定种子有界筛查与测试覆盖

### 纳入测试套件的 5 个用例

[sim/tests/test_delivery_topology.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_delivery_topology.py) 在避开 `test_ground_delivery.py`、`test_dock_access.py`、`test_stranded_access.py` 既有布局的前提下，用独立四邻 BFS 对照覆盖跨岛带货、狭缝、浅滩、多仓、动态改道与固定种子多布局矩阵：

| 测试方法 | 核验重点 |
|---|---|
| `test_cross_island_carry_orders_stranded_and_local_recovery` | 公开规则 `Rules.load()` 真实 `Orders` 跨岛交付：陆地村民西岛采木 -> `board`/`move`/`unload` 跨 4 格海峡登东岛 -> 转采东岛金矿触发携木返程（西岛 `town_center` 不可达，`blocked=1, stranded=1`）-> 东岛新建非贴身 `lumber_camp`（地基期仍滞留，完工后交付且滞留与受阻均清零）；水面 `fishing_ship` 隔 2 格海岛受阻后，岸边村民建成西湾 `dock` 恢复交付 |
| `test_real_orders_gather_return_slits_diagonals_shallows_and_edge_depots` | `Rules.load()` 真实 `gather` 订单：陆地单格狭缝被视野内敌墙封堵 vs 浅滩 `=` 绕行、水面海峡被敌方 `3×3` 码头封堵 vs 浅滩 `=` 绕行；对角近距（`separation <= 0.85`）单邻格受阻时拒绝隔角交付并下步至四邻泊位交付；地图四角仓库开放与封闭对照 |
| `test_four_way_split_berth_groups_and_three_depot_detour_selection` | 陆海双介质：单仓被 4 枚对角阻挡切成 4 个不连通泊位组（仅远端东侧经 U 型廊道可达）；三仓并存（欧氏最近不可达 + 欧氏次近长绕行 + 欧氏最远但浅滩直达）准确选中最短可达仓 |
| `test_mid_return_route_mutation_and_recovery_wall_gate_and_tree` | 陆海双介质返程中途视野内建墙堵唯一狭缝（有备仓改道 / 无备仓 `blocked=1, stranded=1` 后拆墙恢复）；盟友门禁直接位于仓库唯一泊位上（`gate_allow` 前受阻、放行后交付）；单格狭缝阻挡树被另一村民砍通后自动恢复交付 |
| `test_compact_fixed_seed_oracle_matrix_and_mirror_symmetry` | 固定种子有界多布局矩阵（合成规则 `seed=20261220, 20261221` 共 24 布局 + 公开规则 `seed=20261222` 共 8 布局）与 8 组陆海水平镜像（`facing=1` vs `-1`） |

### 本机同步核验计数

| 筛查项与固定种子 | 规则与介质 | 实测数 | 通过数 | 失败数 | 核验明细 |
|---|---|---:|---:|---:|---|
| 合成多布局矩阵（`seed=20261220, 20261221`） | `SYN`（`footprint ∈ {1..4}` 陆 + `footprint ∈ {1..3}` 海，含狭缝/对角/浅滩/多岛/视野内墙） | 24 | 24 | 0 | 陆地 12（可达 9 / 不可达 3），水面 12（可达 9 / 不可达 3） |
| 公开规则矩阵（`seed=20261222`） | `Rules.load()`（`villager` + `lumber_camp`/`town_center`/`wall`；`fishing_ship` + `dock`） | 8 | 8 | 0 | 陆地 4（可达 2 / 不可达 2），水面 4（可达 2 / 不可达 2） |
| 水平镜像对称对照 | `SYN` 陆海狭缝与浅滩（`facing=1` vs `-1`） | 8 | 8 | 0 | 轨迹、交付拍、目标仓库坐标、`blocked` 与 `end_stranded` 全一致 |
| 零占地定向短测（`seed=20261224`） | 合成 `footprint=0` 仓库 `cart`（8×8 随机岩障与墙体） | 24 | 19 | **5** | 暴露核心缺陷 2：`reachable_no_delivery = 5`（修复前；修复后复测见文末） |

在 `footprint >= 1` 常规建筑范围内，全部 **40 / 40** 个固定种子矩阵/镜像布局及定向跨岛/改道/复通场景均与独立四邻 BFS 对照完全一致；针对“阻塞后贴身立即交付恢复”和 `footprint == 0` 分支的边界探测，复现了 **2 处真实内核缺陷**（不修改内核、不在测试中固化错误预期）。

## 发现的真实缺陷（修复前历史现象，未将错误作为预期）

### 缺陷 1：阻塞态工人经“贴身立即交付”恢复后，`u.blocked` 与 `u.path_goal` 未清零，导致对账持续误报受阻

- **涉及位置**：[sim/dropoff.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/dropoff.py#L218-L224)（Step 1 立即交付返回 `depot` 未重置 `u.blocked`/`u.path_goal`）与 [sim/economy.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/economy.py#L512-L522)（`_collect()` 在资源未枯竭时未重置 `u.blocked`/`u.path_goal`）。
- **根因**：工人因无可达仓库进入阻塞态（`u.blocked > 0`、`u.path_goal = ('dropoff_blocked', ...)`）后，若在未枯竭资源点旁新建相邻仓库完工（或紧邻仓库的障碍被移除且工人已在 `separation <= 0.85` 内），`select_dropoff()` 在 Step 1 直接返回 `depot` 完成交付，全程不调用 `travel()`，资源也未枯竭（不触发 `u.assign(idle)`），导致 `u.blocked` 保留阻塞时的历史正值。只要工人留在资源采集半径内继续采集，`accounting.summarize(w)` 就会将已恢复正常采集的工人持续计入 `end_blocked_units` / `end_blocked`。
- **实测首次分歧**：
  - 陆地 `Rules.load()` 最小复现：第 `113` 拍首次阻塞；第 `259` 拍紧邻新建伐木场完工并成功交付 `10` 木（`deliveries == 1`, `stock[1] == 110`, `end_stranded_gatherers == 0`），**首次分歧发生在第 `259` 拍**——此时 `v.blocked` 仍为 `145`、`v.path_goal` 仍为 `('dropoff_blocked', ...)`；继续推进 20 拍至第 `279` 拍，村民已重新采集 `1` 木，`accounting.summarize(w)` 仍报告 `end_blocked_units = 1`（`blocked_ticks = 145, blocked_s = 36.25`），预期为 `0`。
  - 水面合成最小复现：第 `5` 拍因单格水缝被敌方 `sea_wall` 堵住而阻塞；第 `10` 拍拆墙，**第 `11` 拍**立即交付 `4` 食物且 `deliveries == 1`、`end_stranded_gatherers == 0`，但 `boat.blocked` 仍为 `6`；推进至第 `14` 拍船只已新采 `3` 食物，对账仍报 `end_blocked_units = 1`（`blocked_ticks = 6, blocked_s = 1.5`）。
- **最小复现命令（陆地 `Rules.load()`，仓库根目录运行）**：

```bash
python3 -E -S -B -c '
from sim import Grid, Order, Rules, Slot, World
from sim.accounting import summarize

w = World(Grid(["." * 6 + "~" + "." * 8] * 8), [Slot(1, age=3, stock=(0, 200, 0, 0))], rules=Rules.load(), hz=4, limit_s=200, trace=True)
w.spawn(1, "lumber_camp", (8, 4))  # 跨 x=6 水道不可达
v = w.spawn(1, "villager", (3.5, 4.5))
b = w.spawn(1, "villager", (2.5, 2.5))
tree = w.resource("wood", (3.2, 4.5), 100)
w.issue({1: [Order(v, "gather", w.resource_handle(1, tree))]})
while w.counts["blocked"] == 0:
    w.step()
w.issue({1: [Order(b, "build", point=(5, 5), item="lumber_camp")]})  # 紧邻 v 的 (3,4) 泊位
while w.counts["delivery"] == 0:
    w.step()
del_tick = w.tick
for _ in range(20):
    w.step()
acct = summarize(w)
print("del_tick=", del_tick, "now_tick=", w.tick, "deliveries=", w.counts["delivery"],
      "v.cargo=", w.units[v].cargo, "v.blocked=", w.units[v].blocked,
      "end_blocked=", acct["players"]["1"]["idle_and_stuck"]["end_blocked"])
'
```

### 缺陷 2：零占地仓库（`footprint == 0`）在墙后/对角夹角处死锁停摆且不记 `blocked`（并屏蔽远处可达仓）

- **涉及位置**：[sim/dropoff.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/dropoff.py#L273-L285)（`if not building.footprint:` 分支；对应对账口径见 [sim/accounting.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/accounting.py#L859-L868)）。注：公开规则 `sim/reference.json` 当前仓库均为 `footprint >= 2`，该分支面向零占地自定义/移动交货单位。
- **根因**：`select_dropoff()` 对 `footprint == 0` 仓库直接调用 `routes.route(u.pos, depot.pos, spec.medium, stop, facing)`（`stop = 0.8 + spec.radius`，`radius = 0.25` 时为 `1.05`），未检查路径终点是否满足 `can_deliver_local(routes, end, depot, ...)`（即 `routes.straight(end, depot.pos)`）。`Grid.route` 找到距 `depot.pos` 欧氏距离 `<= 1.05` 的开放格（即便隔墙或隔对角夹角）即返回路径；工人抵达该格后，Step 1 因 `grid.straight` 穿墙/切角返回 `False` 拒绝交付，Step 3 跳过，Step 5 仍命中同格，而 `travel()` 因 `distance <= stop + 1e-8` 直接返回不移动，导致工人永久停摆且 `blocked == 0`。
- **实测首次分歧**：
  - **2a（墙后可达零占地仓永久停摆）**：在 `8×8` 平地放置 `cart` `(4.5, 2.5)` 与敌墙 `(4.5, 3.5)`，工人 `(3.5, 5.5)` 采 4 木后经四邻可绕 `(3, 2)` 抵达（四邻对照与 `accounting` 均判可达、`end_stranded_gatherers == 0`）；第 `9` 拍到达 `(3.853553, 3.146447)` 后于**第 `10` 拍**起停滞不前，至第 `40` 拍仍 `deliveries = 0, blocked = 0, cargo = 4`。
  - **2b（对角夹角不可达零占地仓屏蔽远处可达仓，且独仓时不报 `blocked`）**：`cart` 封在 `(4.5, 3.5)` 四周岩障口袋内，工人从对角 `(5.5, 4.5)` 采 4 木返程，另有远处可达 `cart` `(1.5, 6.5)`；第 `5` 拍到达 `(5.146447, 4.146447)` 后于**第 `6` 拍**起永久停滞，既不转向远处可达仓也不报 `blocked`（`deliveries = 0, blocked = 0`）；移除远处可达仓后，`accounting` 正确报告 `end_stranded_gatherers = 1`，但 `w.counts["blocked"]` 始终为 `0`（预期为 `1`）。
- **最小复现命令（仓库根目录运行）**：

```bash
python3 -E -S -B -c '
from sim import Grid, Order, Rules, Slot, World
from sim.accounting import summarize
from sim.rules import Spec

rules = Rules("repro-fp0", specs=[
    Spec("cart", hp=150, sight=12.0, medium="land", footprint=0, radius=0.4, pop=0, group="building", accepts=("wood",)),
    Spec("wall", hp=150, sight=2.0, medium="land", footprint=1, pop=0, group="building"),
    Spec("worker", hp=32, speed=2.0, sight=12.0, medium="land", radius=0.25, group="worker", gathers=("wood",), capacity=4),
], rates={"food": 1.0, "wood": 4.0, "gold": 1.0, "stone": 1.0})

# 2a: 墙后可达零占地仓停摆（第 9 拍停位，第 10 拍起无进展）
w1 = World(Grid.plain(8, 8), [Slot(1, age=3), Slot(2, age=3)], rules=rules, hz=4, limit_s=100, trace=True)
w1.spawn(1, "cart", (4.5, 2.5))
w1.spawn(2, "wall", (4.5, 3.5))
u1 = w1.spawn(1, "worker", (3.5, 5.5))
n1 = w1.resource("wood", (3.5, 5.5), 4)
w1.issue({1: [Order(u1, "gather", w1.resource_handle(1, n1))]})
for _ in range(40):
    w1.step()
print("2a:", dict(deliveries=w1.counts["delivery"], blocked=w1.counts["blocked"], cargo=w1.units[u1].cargo,
                  pos=w1.units[u1].pos, stranded=summarize(w1)["players"]["1"]["idle_and_stuck"]["end_stranded_gatherers"]))

# 2b: 对角夹角不可达零占地仓屏蔽远处可达仓（第 5 拍停位，第 6 拍起无进展）
rows = ["........", "........", "....#...", "...#.#..", "....#...", "........", "........", "........"]
w2 = World(Grid(rows), [Slot(1, age=3)], rules=rules, hz=4, limit_s=100, trace=True)
w2.spawn(1, "cart", (4.5, 3.5))
w2.spawn(1, "cart", (1.5, 6.5))
u2 = w2.spawn(1, "worker", (5.5, 4.5))
n2 = w2.resource("wood", (5.5, 4.5), 4)
w2.issue({1: [Order(u2, "gather", w2.resource_handle(1, n2))]})
for _ in range(40):
    w2.step()
print("2b:", dict(deliveries=w2.counts["delivery"], blocked=w2.counts["blocked"], cargo=w2.units[u2].cargo,
                  pos=w2.units[u2].pos, stranded=summarize(w2)["players"]["1"]["idle_and_stuck"]["end_stranded_gatherers"]))
'
```

## 本地验证命令

```bash
python3 -E -S -B -m unittest sim.tests.test_dropoff_recovery sim.tests.test_delivery_topology sim.tests.test_ground_delivery sim.tests.test_dock_access sim.tests.test_stranded_access -v
```

- 单进程、离线标准库运行，不联网、不读取本机游戏目录或外部数据。
- 复测修复时复跑上述两段最小复现命令与整组交付单测，确认 `end_blocked_units == 0`、零占地仓可达即交付、不可达上报 `blocked == 1` 且无回归。

## 修复记录（routefix8d）

基于 `3950284`（并入 `main` 的 `0536795`、`60c185f` 协作约定），只改 [sim/dropoff.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/dropoff.py)，新增 [sim/tests/test_dropoff_recovery.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_dropoff_recovery.py)，旧测试与场景未改。

**改法**

- 缺陷 1：`select_dropoff()` 第 1 步判定可立即交付时，清零 `u.blocked`、`u.path_goal` 与 `u.path`。未改 `sim/economy.py`。
- 缺陷 2：`footprint == 0` 仓改为以零半径 A* 进入仓所在格（`Grid.route` 本就禁止切角），按路径长减交货距离计价，到达途中满足第 1 步即交付。隔墙或隔对角的近邻格不再算可达；所在格不可达的仓直接跳过，不再屏蔽远处有路的仓；独仓不可达时报一次 `blocked`。路径缓存只在仓仍处原格时复用（`_is_valid_berth_goal`），受阻缓存键加入各仓所在格，仓移动后重新规划。工人逐拍步行，不瞬移。
- `footprint >= 1`：规划逻辑不变。受阻缓存键多取仓坐标的 `floor`，仅在受阻工人身上计算。

**修复后最小复现（本机 Python 3.12，仓库根目录）**

| 复现 | 修复前 | 修复后 |
|---|---|---|
| 缺陷 1 陆地（上文命令） | `del_tick=259`，`v.blocked=145`，`end_blocked` 1 条 | `del_tick=259`，`v.blocked=0`，`end_blocked=[]` |
| 缺陷 1 水面（新测：敌方 `sea_wall` 隔开船与 `dock1`，拆墙后船原地交付） | 交付拍 `blocked=5`，`path_goal` 仍为 `dropoff_blocked`，`end_blocked_units=1` | `blocked=0`，`path_goal=()`，`end_blocked_units=0`，继续采集并第二次交付 |
| 缺陷 2a | 停在 `(3.853553, 3.146447)`，`deliveries=0, blocked=0` | `deliveries=1`，交到墙后 `cart` |
| 缺陷 2b（含远处仓） | 停在 `(5.146447, 4.146447)`，`deliveries=0, blocked=0` | `deliveries=1`，交到远处 `cart` |
| 缺陷 2b（独仓） | `blocked=0` | `blocked=1`、保留货物、`end_stranded=1`；仓移到可达格后受阻清零并交付 |

**新测与计数**（`test_dropoff_recovery.py`，5 个用例，复用 `test_delivery_topology` 的独立四邻 BFS 对照）

- 陆地 `Rules.load()` 与水面合成规则两种受阻恢复：交付后状态清零，继续采集并完成第二趟，未新增受阻事件，对账 `ok`。
- 零占地 2a、2b（含远处仓 / 独仓 / 仓移动后失效）；移动中的 `cart`（真实 `move` 指令）：工人每拍位移不超过 `speed/hz`，交付时距仓位于交货距离内。
- 零占地固定种子矩阵：自建 8×8 随机岩障加 0–2 段敌墙、1–2 个 `cart`，`seed=20261224, 20261225` 各 12 布局，每布局正反镜像各跑一次，共 48 次。修复后 48/48 与四邻对照一致（每方向可达 20、不可达 4；单仓 5+2，双仓 15+2），镜像的可达性、目标仓、交付拍与受阻计数全部相同。修复前同一矩阵有 16/48 次为“可达却不交付”。说明：原 `seed=20261224` 短测的生成器未入库，本矩阵是新写的，数值不能与上表“24/19/5”直接对比。
- 修复前代码上新测 5 个中 4 个失败（移动 `cart` 用例在旧代码上也通过，只作回归保护）；修复后全过。

**正常局对照**（`sim.acceptance.skirmishes(240)` 四图：开阔、海岸三方、群岛、开阔三方，单进程）

- `seed=17, 18` 正反向共 16 局：交付数、受阻数、对账均与修复前相同。`checksum()` 含 `asdict(u)`，因交付后 `path_goal` 被清空，终局校验和全部不同。逐项比较 `seed=17` 正向四局的完整事件流与单位坐标、血量、货物、指令，与修复前完全一致。
- `seed=17, 18` 正向 8 局的网格调用计数与修复前完全相同：`route` 259、`straight` 21190、`open` 135883；其中 `select_dropoff` 内为 8 / 641 / 3787，共 980 次调用。本机负载约 8–10，计时波动大，未据此下性能结论。

**全仓单测**：单进程 `python3 -E -S -B -m unittest discover -s sim/tests -t .` 共 945 个，跳过 2，失败 1：`test_progression_match.ProgressionMatchIntegrationTests.test_synthetic_disabled_scout_stable_house_combo_match`（`w.produced[2, pikeman/spearman] == 0`）。修复前的合并树 `3c7ad84` 单跑同样失败，与本修复无关，未处理。

**已知限制**

- 零占地仓所在格在本席已知网格上不可通时直接视为不可达（不取四邻），与原对照“所在格不通则取四邻”的写法不同；移动单位正常站在可通格上，矩阵中未出现此情形。
- 已知网格与实际网格不一致（未探明障碍）时，第 1 步按实际网格判定，与 `footprint >= 1` 的既有行为相同，本次未改。
- 仓每跨过一格就重算一次 A*，持续移动的零占地仓会增加规划次数。
