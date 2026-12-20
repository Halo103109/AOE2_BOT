# 渔船采集、提前返航与升级交付核验

[测试文件](../sim/tests/test_fish_delivery.py) · [经济时钟](../sim/economy.py) · [采集来源](../sim/harvest.py) · [对局世界](../sim/world.py)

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

## 发现的真实缺陷（仅记录与复现，不改生产代码）

以下两条均为 `sim/economy.py` 交付路径上的真实缺陷。按本单约束未修改生产代码、未将错误行为断言为正确，也未在测试套件中提交必红或 `skip` 用例；以下给出可直接独立运行的最简复现与期望行为。

### 缺陷 1：单格陆障隔陆交付（跨地峡交付与跨单格半岛抄近路）

- 根因定位：`sim/economy.py` `_collect()` 仅用欧氏距离 `separation(u, depot, s, building) <= 0.85` 判断是否可交付，且调用 `travel()` 时停止半径为 `0.8 + s.radius + building.footprint / 2`（对 `footprint=2, radius=0.25` 为 `2.05 > 1 + 1.0`）。当码头与渔船之间仅隔 1 格陆地时，`Grid.route()` 会将陆地另一侧的水格视为已进入停止半径，`_collect()` 随即隔陆完成 `delivery`，不校验水路连通或水体相邻。
- 独立最简复现（仓库根目录运行）：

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
print("observed:", dict(deliveries=w.counts["delivery"], stock=w.players[1].stock[0], pos=w.units[boat].pos))
EOF
```

- 实测结果：`deliveries=1, stock=6, pos=(4.95, 5.0)`（渔船在 `x=4` 水格隔着 `x=5` 陆地向 `x=[6,8)` 码头完成交付；若将 `x=5` 改为带绕行端头的 1 格半岛，船同样在 `y=5.0` 直接隔陆交付而不绕行）。
- 期望结果：地峡完全阻断水路时应 `deliveries == 0, stock == 0, cargo == 6`（不得隔陆交付）；若是可绕行的 1 格半岛，渔船必须沿水面绕过半岛端头到达与码头水路相邻的位置再交付。

### 缺陷 2：欧氏更近但水路不可达的码头屏蔽同海域可达码头

- 根因定位：`sim/economy.py` `_collect()` 通过 `depot = min(drops, key=lambda v: separation(u, v, s, w.spec(v)))` 选码头，未检查水路可达性。当存在一个隔着 2 格陆障的更近码头和一个同海域更远的可达码头时，渔船锁定不可达码头并触发 `blocked` 后永久滞留，不会改选可达码头。
- 独立最简复现（仓库根目录运行）：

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
print("observed:", dict(deliveries=w.counts["delivery"], cargo=w.units[boat].cargo, blocked=w.counts["blocked"]))
EOF
```

- 实测结果：`deliveries=0, cargo=6, blocked=1`。
- 期望结果：忽略水路不可达码头，改向同海域可达码头 `(1.0, 5.0)` 航行并完成交付（`deliveries == 1, stock == 6, cargo == 0`）。

## 运行方式与局限

```bash
python3 -m unittest sim/tests/test_fish_delivery.py sim/tests/test_economy.py sim/tests/test_harvest.py sim/tests/test_integrated_economy.py -v
```

- 仅依赖 Python 3.11+ 标准库与仓库 `sim/` 模块，不联网、不读取本机游戏目录。
- 本核验只覆盖合成规则下的离线经济与交付契约，不涉及实机校准、AI 策略或实机胜率。
