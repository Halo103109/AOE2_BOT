# 渔船采集、提前返航与升级交付核验

[测试文件](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_fish_delivery.py) · [码头可达回归](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_dock_access.py) · [水面交付规划](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/dropoff.py) · [经济时钟](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/economy.py) · [采集来源](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/harvest.py) · [对局世界](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/world.py)

本核验使用仓库自有合成 `Rules` 与合成 `sim.harvest.v1` 配置，在真实 `World` 上逐拍推进水面采集、码头交付、研究升级与事件对账。所有参数均为人工合成值，不引用任何实际游戏数值或外部数据。

## 合成规则与逐拍不变量

- 合成单位与科技：`dock`（2x2 水上码头，接收 `food`/`wood`）、`land_depot`（2x2 陆上仓库）、`boat`（水上渔船，起始容量 `6`）、`builder`（陆上工人）；两条依赖科技 `hull_a`（`+3`，容量 `6 -> 9`）与 `hull_b`（依赖 `hull_a`，`+4`，容量 `9 -> 13`）。
- 逐拍对账（每执行一拍 `w.step()` 即全量校验）：
  - `economy.audit(w)`（含已挂载时的 `harvest.audit(w)`）通过；
  - 每次 `delivery` 事件数量为正，且各席位各资源的 `delivery` 事件累计值严格等于 `player.totals["delivered"]`；
  - `collected == delivered + held + lost`、`stock == slot.stock + delivered + refund - spent`；
  - 全局守恒：`sum(node_initial) == sum(node.amount) + sum(collected) + sum(decayed) + sum(destroyed)`，无凭空增减；
  - 渔船每拍坐标满足 `w.grid.allows(u.pos, "water")` 且 `0 <= u.cargo <= w.spec(u).capacity`。

## 已核验场景

| 场景 | 验证要点 |
|---|---|
| 研究前后与科技依赖 | `hull_a` 完成前 `hull_b` 被拒（`locked`）且不扣库存；满载交付序列依次为 `6 -> 9 -> 13`；未研究席位保持 `6` |
| 中途升级边界 | 采集中完成（`cargo < 6`）与满载当拍 `produce()` 完成（`returning` 尚未置位）均续采至新容量 `9`；已返航中（`returning == True`）完成则先交付 `6`、下趟按 `9`；`hull_b` 中途完成续采至 `13` |
| 余鱼不足、满载与腐败 | 余鱼 `< 6`、恰等于 `6`、`2*6 + 4` 分趟余数及 `spoiling_shoal` 腐败耗尽均触发正确返航、`depleted` 与收支守恒 |
| 码头被拆与重建 | 唯一码头被拆后保留载货等待，不向陆上仓库、敌方码头或未完工地基交付；陆上工人建成新码头后交付原载货；双可达码头拆近转远；拆正在研究的码头触发 `interrupted`；沉船记入 `lost` 不入库存 |
| 换目标不同来源 | 同资源不同 `Harvest` 来源（`coastal_shoal -> deep_shoal`）清零 `work` 保留 `cargo` 并按节点分账；跨资源种类（`food -> wood`）触发提前返航先交 `food` 再采 `wood`；耗尽提前返航时改采新鱼点取消返航并补满；非法陆上来源返回 `unknown_resource` |
| 同一资源竞争 | 双席抢最后 1 鱼（总量 `7`）、抢单鱼（总量 `1`、零载货落败船直接 `idle`）、三船双席竞争带准备时间节点（总量 `10`）、陆上工人与渔船跨媒介共采 `coastal_shoal`（总量 `9`） |
| 无陆上抄近路（已通过边界） | 2 格宽陆地半岛强制绕行水面端头且耗时严格长于开阔水面；1 格陆地地峡可阻止跨陆采集（`cargo == 0`、`blocked >= 1`） |

## 已修复缺陷与严格回归

以下两条曾记录的交付路径缺陷已通过独立模块 [sim/dropoff.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/dropoff.py) 与 [sim/economy.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/economy.py) `_collect()` 内水面交付分支修复，并在 [sim/tests/test_dock_access.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_dock_access.py) 中固化为严格回归：

- 规划层仅读取当前席位已知障碍图层 `w.routes[u.owner]`，复用 `Grid.straight` / `Grid.route` 与既有 `travel()` 接口；开放水域直达走零 A* 快路径（保留原有同水域与陆地交货时钟），绕行路径与无路阻塞态分别经 `u.path_goal` 复用，避免每拍全图扫描。
- 实际交货前按 `w.travel_grid(u.owner)` 校验真实局部通达（禁止隔单格陆障、未见建筑/同拍地基或对角陆角夹缝交付），支持 2x2 / 3x3 码头、浅滩 `=`、四向与对角方位以及左右镜像 `facing` 对称；所有码头均不可达时保留载货并仅记一次 `blocked`。

### 缺陷 1（已修复）：单格陆障隔陆交付（跨地峡交付与跨单格半岛抄近路）

- 原根因：`sim/economy.py` `_collect()` 仅凭欧氏间距 `separation(u, depot, s, building) <= 0.85` 判定交付，且向 `travel()` 传入 `0.8 + s.radius + building.footprint / 2` 停止半径，导致水面采集者在隔 1 格陆地的水格直接完成交付。
- 回归脚本（仓库根目录运行）：

```bash
python3 - <<'EOF'
from sim import Grid, Order, Rules, Slot, World
from sim.rules import Spec

rules = Rules(
    "repro-cross-land-delivery",
    specs=[
        Spec("dock", hp=200, sight=8, medium="water", footprint=2, pop=0, group="building", accepts=("food",)),
        Spec("boat", hp=40, speed=2.0, sight=8, medium="water", radius=0.25, group="ship",
             producer="dock", gathers=("food",), capacity=6),
    ],
    rates={"food": 2.0, "wood": 1.0, "gold": 1.0, "stone": 1.0},
)
# x=5 为贯穿全图的 1 格宽陆地地峡，左右两片水域完全不连通
w = World(Grid(["~~~~~.~~~~~~"] * 10), [Slot(1)], rules=rules, hz=4, limit_s=100)
w.spawn(1, "dock", (7.0, 5.0))   # 占 x=[6,8), y=[4,6)
boat = w.spawn(1, "boat", (3.5, 5.0))
fish = w.resource("food", (2.5, 5.0), 6, medium="water")
w.issue({1: [Order(boat, "gather", w.resource_handle(1, fish))]})
for _ in range(30):
    w.step()
print("observed:", dict(deliveries=w.counts["delivery"], stock=w.players[1].stock[0], cargo=w.units[boat].cargo, blocked=w.counts["blocked"], pos=w.units[boat].pos))
EOF
```

- 修复后实测与回归断言：`deliveries == 0, stock == 0, cargo == 6, blocked == 1`（保留载货且不跨陆）；若 `x=5` 为可绕行的 1 格半岛（如 `y=8..9` 为水域），渔船沿水面绕过端头到达与码头水路相邻的泊位后再完成交付，且耗时严格长于开阔水面。

### 缺陷 2（已修复）：欧氏更近但水路不可达的码头屏蔽同海域可达码头

- 原根因：`sim/economy.py` `_collect()` 按欧氏距离 `min(drops, ...)` 选码头而不检查水路连通性，导致被陆障隔断的更近码头锁死渔船并触发 `blocked`。
- 回归脚本（仓库根目录运行）：

```bash
python3 - <<'EOF'
from sim import Grid, Order, Rules, Slot, World
from sim.rules import Spec

rules = Rules(
    "repro-unreachable-dock",
    specs=[
        Spec("dock", hp=200, sight=10, medium="water", footprint=2, pop=0, group="building", accepts=("food",)),
        Spec("boat", hp=40, speed=2.0, sight=10, medium="water", radius=0.25, group="ship",
             producer="dock", gathers=("food",), capacity=6),
    ],
    rates={"food": 2.0, "wood": 1.0, "gold": 1.0, "stone": 1.0},
)
# x=8,9 为 2 格宽陆地地峡：左侧海域有船、鱼与可达码头，右侧孤立水域有欧氏更近的不可达码头
w = World(Grid(["~~~~~~~~..~~~~~~"] * 12), [Slot(1)], rules=rules, hz=4, limit_s=100)
w.spawn(1, "dock", (11.0, 5.0))  # 不可达但欧氏更近
w.spawn(1, "dock", (1.0, 5.0))   # 同海域可达但欧氏更远
boat = w.spawn(1, "boat", (6.5, 5.0))
fish = w.resource("food", (7.5, 5.0), 6, medium="water")
w.issue({1: [Order(boat, "gather", w.resource_handle(1, fish))]})
for _ in range(80):
    w.step()
print("observed:", dict(deliveries=w.counts["delivery"], stock=w.players[1].stock[0], cargo=w.units[boat].cargo, blocked=w.counts["blocked"]))
EOF
```

- 修复后实测与回归断言：自动跳过水路不可达码头，改向同海域可达码头 `(1.0, 5.0)` 完成交付（`deliveries == 1, stock == 6, cargo == 0, blocked == 0`）；近处可达码头被毁后亦可改道剩余可达码头，无路时保留载货直至新可达码头建成。

## 运行方式与局限

```bash
python3 -m unittest sim/tests/test_dock_access.py sim/tests/test_fish_delivery.py sim/tests/test_haul_capacity.py sim/tests/test_harvest.py sim/tests/test_integrated_economy.py sim/tests/test_worker_multipliers.py sim/tests/test_economy.py -v
```

- 仅依赖 Python 3.11+ 标准库与仓库 `sim/` 模块，不联网、不读取本机游戏目录。
- 本次修复限定于水面采集者交付路径，以保持既有陆地交货时钟与历史校验和不变；陆地采集者隔单格水障/不可达陆上仓库的同类问题为独立议题，未在本单改动。
- 本核验只覆盖合成规则与仓库默认规则下的离线经济与交付契约，不涉及实机校准、AI 策略或实机胜率。
