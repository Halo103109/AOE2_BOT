# 封锁下造船出港、人口与未出港船只账目核验

[核验测试](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_dock_blockade.py) · [经济与生产](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/economy.py) · [水域靠泊与交货](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/dropoff.py) · [寻路与出港格](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/map.py) · [对账汇总](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/accounting.py) · [世界内核](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/world.py)

本核验使用仓库内置公开规则（`Rules.load()`，即 `sim/reference.json`）与真实 `World` 接口，在离线标准库环境下核对码头水面出港、进港驻扎、人口预留、事件与 `accounting.summarize()` 对账结果。以下相邻泊位与局部水域可通行规则均为**离线模拟器约定（待实机校准）**，不声称等同实机规则或实机胜率。

## 离线泊位与靠泊约定（待实机校准）

- **水面出港与卸船泊位**：水面单位从水面建筑（如 `3×3` 码头或自定义 `2×2` 水面建筑）出生（`economy.produce`）或出港（`economy._unload`）时，沿用 `Grid.around()` 原有距离与朝向（`facing`）排序，并严格过滤到该建筑占地外缘四向几何相邻（不含仅对角相接格）、可通行（水格 `~` 或浅滩 `=`）且未被占格的格位（复用 `dropoff.adjacent_berths` / `_berth_map`）。正常无遮挡时出船顺序与原 `Grid.around()` 一致，多船按顺序逐格占位；无可用泊位时维持既有队列阻塞、人口预留、取消退款与毁坏记 `interrupted`。码头被摧毁触发 `on_death -> _unload` 时，额外允许驻扎船只落回已释放的原码头占地水格，但仍不得跨陆障出到孤立海域。
- **码头进港（`board`）局部水域校验**：水面单位 `board` 水面建筑时复用 `dropoff.select_water_dropoff(..., reach=0.9)` 与 `can_deliver_local`，按真实物理通行网格校验局部水域连通并按已知寻路图绕行障碍，禁止隔陆/岩障或对角夹角跨岸靠泊；封锁建筑拆除后通道重开可自动继续进港。
- **不影响范围**：运输船载卸陆兵、陆军建筑生产与陆地驻扎、生产队列机制、海上渔船交货（默认 `reach=0.85`）均保持原逻辑；敌军仅以武器射程覆盖空泊位仍不封锁出生。

## 真实模型核验结论（修复后）

| 核验项 | 修复后 `World` 真实行为与账目结论 |
|---|---|
| 付费、排队、完工阻塞 | 排队即扣库存并增加 `reserved`，不检查出港格；队首计时归零（`ticks == 0`）后若相邻泊位无可用水格则原地阻塞，后排队列暂停不倒计时，`produced` 不增，`accounting` 对账通过 |
| 岸边不许出到陆地 | 成立：`Grid.open(x, y, "water")` 仅接受 `~` 和浅滩 `=`，完全陆围码头绝不将船出到陆地 `.` |
| 敌军/自身建筑与地基占位 | 成立：敌方码头、己方未完工码头地基（`builders_needed > 0`）均写入 `grid.solid` 阻塞出船；实战斗拆毁敌方码头在同拍（`combat.resolve` 先于 `economy.produce`）立即出船，`cancel_build` 撤除己方地基后下拍出船 |
| 敌军/己方单位与浅滩占位 | 成立：`_occupied(w)` 排除所有非驻扎无占地单位（含敌船与站在浅滩 `=` 上的敌军陆地单位）；占位单位离开或被击沉后于当拍释放出港 |
| 武器射程是否封锁出生 | 否：敌方战船仅以武器射程覆盖空置出港格（未实际占格）不会阻塞出生；船只按期出港并随即承受实弹火力 |
| 等待时毁掉码头 / 取消 / 多单位队列 | 成立：阻塞态 `cancel` / `cancel_job` 按实付额退库并扣减 `reserved`、`queued_active`；等待态码头被摧毁时，所有在队项（含已完工 `ticks == 0` 的未出港船）全部记为 `interrupted`（不退款、不计入 `produced` 或船只战损），`reserved` 清零且 `accounting` 全项平衡 |
| **是否允许同点叠船** | **生产与卸船不允许**：`produce()` 每生成一船即重算 `_occupied(w)`，`_unload()` 逐船更新 `taken`，单码头连造与双码头同拍争唯一水格均不叠船。（注：行进软碰撞会推开汇聚船只而非同点重合，但连续坐标可同落一个 `1×1` 格；裁判直接调用 `World.spawn()` 不拦截移动单位重叠。） |
| **是否允许隔岸出船（原缺陷 1）** | **已修复（禁止）**：`produce()` 过滤到 `adjacent_berths()` 后，跨 `1~2` 格陆障 `.` / 岩障 `#` 或仅对角相接的水格均不再出船，船只阻塞于队列直至合法相邻水格/浅滩释放 |
| **是否允许越圈远端出生（原缺陷 2）** | **已修复（禁止）**：码头被 `1~2` 圈敌船围死时新船不再越圈瞬移至外圈；仅释放对角格仍阻塞，释放四向相邻泊位后于该格出船 |
| **码头隔岸进出港（原缺陷 3）** | **已修复（禁止）**：`board` 复用 `dropoff.select_water_dropoff(..., reach=0.9)` 校验局部水域可通行性并支持绕行半岛或通道重开恢复；`_unload` 过滤到 `adjacent_berths()`，含目标点偏移时仍禁止跨岸卸船 |

## 测试覆盖

| 测试用例 | 核验重点 |
|---|---|
| `test_terrain_landlocked_dock_never_spawns_on_land_multi_queue_cancel_and_destroy` | `>=3` 格陆地全封闭码头：3 船连排、队首 `ticks==0` 阻塞且后排冻结、绝不出到陆地；分叉对照阻塞态连续 `cancel` 退款与阻塞态毁码头全额 `interrupted` 损失 |
| `test_enemy_dock_and_own_foundation_blockade_vs_legal_unblock_control` | 6×3 封闭泻湖中对比无封锁对照、敌方码头占位（实战斗拆毁同拍出船与次船准点出港）、己方未完工码头地基占位（`cancel_build` 退款并释放） |
| `test_enemy_occupancy_shallows_and_no_same_tile_stacking` | 敌军村民占唯一浅滩 `=` 阻塞与移走释放、首船停驻阻塞次船不叠船、双码头同拍抢唯一水格不叠船、敌船占唯一出港格被陆军弓手击沉同拍释放 |
| `test_enemy_weapon_range_alone_does_not_block_spawning` | 敌方战船在码头射程外以 `guard` 火力覆盖唯一出港格：验证射程不阻塞出生，新船准点出港并承受真实伤害 |
| `test_construction_cancel_job_by_index_while_head_stalled_and_destroy_remainder` | 启用 `systems={"construction": {}}` 时，队首阻塞下按索引 `cancel_job` 取消第 2 项，随后毁码头核对 `refund` 与 `interrupted` 分账 |
| `test_defect1_no_cross_barrier_or_diagonal_spawn_vs_legal_and_reopen_controls` | 缺陷 1 回归：`1~2` 格陆地/岩石屏障与纯对角水格均阻塞出船；单格相邻水格 `~` 与浅滩 `=` 合法对照准点出船 |
| `test_defect2_enemy_ship_ring_blockade_reopen_facing_order_and_2x2_dock` | 缺陷 2 回归：`1~2` 圈敌船封锁阻塞、释放对角仍阻塞、释放四向泊位即出船；验证 `facing=1/-1` 无遮挡原顺序及 `2×2` 水面建筑 8 泊位与防跨岸兼容 |
| `test_defect3_dock_board_and_unload_barriers_reopen_detour_and_offset` | 缺陷 3 回归：隔陆/岩障与对角夹角禁止 `board` 与 `unload`、绕半岛进港、拆敌方码头通道重开自动进港、毁码头回落原占地水格、以及不同朝向与目标点偏移卸船 |

## 三处已复现缺陷的修复前后对照

### 缺陷 1：隔岸出船（跨 1~2 格陆障向不连通水域出生）

- **首个不合理时间点（修复前）**：`tick = 160`（`t = 40.0s`，`hz = 4`，`fishing_ship` 完工当拍）。
- **修复位置**：`sim/dropoff.py` `adjacent_berths()` 与 `sim/economy.py` `produce()`。
- **最小复现命令**（仓库根目录运行）：

```bash
python3 - <<'EOF'
from sim import Grid, Order, Rules, Slot, World

rules = Rules.load()
for wall_w in (1, 2, 3):
    rows = [
        "".join("~" if (1 <= x <= 3 and 3 <= y <= 5) or x >= 4 + wall_w else "."
                for x in range(12))
        for y in range(9)
    ]
    w = World(Grid(rows), [Slot(1, stock=(0, 500, 500, 0), age=2)], rules=rules, hz=4, limit_s=100)
    w.spawn(1, "house", (1.0, 1.0))
    dock = w.spawn(1, "dock", (2.5, 4.5))
    w.issue({1: [Order(dock, "train", item="fishing_ship")]})
    for _ in range(165):
        w.step()
    trained = [(e["tick"], w.units[e["target"]].pos) for e in w.events if e["event"] == "trained"]
    print(f"wall_w={wall_w}: trained={trained}, queue={len(w.units[dock].queue)}")
EOF
```

- **修复前结果**：`wall_w=1` 在 `tick=160` 跨 `x=4` 陆地于 `(5.5, 4.5)` 出船；`wall_w=2` 在 `tick=160` 跨 `x=4,5` 两格陆地于 `(6.5, 4.5)` 出船；仅 `wall_w=3` 时因距离 `5.0 > 4.0` 才阻塞。
- **修复后结果**：`wall_w=1`、`wall_w=2`、`wall_w=3` 均为 `trained=[], queue=1`，船只阻塞在队列内等待合法相邻泊位。

### 缺陷 2：越过敌船封锁圈的不合理远端出生

- **首个不合理时间点（修复前）**：`tick = 160`（`t = 40.0s`，`hz = 4`，`fishing_ship` 完工当拍）。
- **修复位置**：`sim/dropoff.py` `adjacent_berths()` 与 `sim/economy.py` `produce()`。
- **最小复现命令**（仓库根目录运行）：

```bash
python3 - <<'EOF'
from sim import Grid, Order, Rules, Slot, World

rules = Rules.load()
rows = ["." * 13] * 2 + ["~" * 13] * 11
for ring in (1, 2):
    w = World(Grid(rows), [Slot(1, stock=(0, 500, 500, 0), age=2), Slot(2)], rules=rules, hz=4, limit_s=100)
    w.spawn(1, "house", (2.0, 1.0))
    dock = w.spawn(1, "dock", (6.5, 7.5))  # 占 x=5..7, y=6..8
    for y in range(6 - ring, 9 + ring):
        for x in range(5 - ring, 8 + ring):
            if not (5 <= x <= 7 and 6 <= y <= 8):
                w.spawn(2, "fishing_ship", (x + 0.5, y + 0.5))
    w.issue({1: [Order(dock, "train", item="fishing_ship")]})
    for _ in range(165):
        w.step()
    trained = [(e["tick"], w.units[e["target"]].pos) for e in w.events if e["event"] == "trained"]
    print(f"ring={ring}: trained={trained}, queue={len(w.units[dock].queue)}")
EOF
```

- **修复前结果**：`ring=1`（贴身 1 圈 16 格全被敌船占满）于 `tick=160` 跳过封锁圈出到 `(3.5, 7.5)`（距码头中心 `3.0`、距外缘 `1.5` 格）；`ring=2`（2 圈 40 格全满）仍于 `tick=160` 跳过两层敌船出到 `(2.5, 7.5)`（距中心 `4.0`、距外缘 `2.5` 格）。
- **修复后结果**：`ring=1` 与 `ring=2` 均为 `trained=[], queue=1`，不再越圈远端瞬移出生。

### 缺陷 3（关联）：码头隔单格陆障进港与卸船

- **首个不合理时间点（修复前）**：隔岸 `board` 于 `tick = 2`（`t = 0.5s`）生效；隔岸 `unload` 于发令当拍 `tick = 1`（`t = 0.25s`）生效。
- **修复位置**：`sim/dropoff.py` `adjacent_berths()` / `select_water_dropoff(..., reach=0.9)` 与 `sim/economy.py` `plan()` / `_unload()`。
- **最小复现命令**（仓库根目录运行）：

```bash
python3 - <<'EOF'
from sim import Grid, Order, Rules, Slot, World

rules = Rules.load()
rows = [
    "".join("~" if (1 <= x <= 3 and 3 <= y <= 5) or (x == 0 and y == 4) or x >= 5 else "."
            for x in range(10))
    for y in range(9)
]
w = World(Grid(rows), [Slot(1, age=2), Slot(2, age=2)], rules=rules, hz=4, limit_s=100)
dock = w.spawn(1, "dock", (2.5, 4.5))
ship = w.spawn(1, "fishing_ship", (0.5, 4.5))
w.issue({1: [Order(ship, "board", dock)]})
w.step()
w.spawn(2, "fishing_ship", (0.5, 4.5))  # 堵住西侧唯一水格
res = w.issue({1: [Order(dock, "unload")]})
print("unload:", res, "tick:", w.tick, "ship_pos:", w.units[ship].pos, "inside:", w.units[ship].inside)

w2 = World(Grid(rows), [Slot(1, age=2), Slot(2, age=2)], rules=rules, hz=4, limit_s=100)
dock2 = w2.spawn(1, "dock", (2.5, 4.5))
ship2 = w2.spawn(1, "fishing_ship", (5.5, 4.5))
w2.issue({1: [Order(ship2, "board", dock2)]})
for _ in range(10):
    w2.step()
print("board:", "ship_pos:", w2.units[ship2].pos, "inside:", w2.units[ship2].inside, "blocked:", w2.counts["blocked"])
EOF
```

- **修复前结果**：西侧被堵后 `Order(dock, "unload")` 跨过 `x=4` 陆障卸载到东侧孤立水域 `(5.5, 4.5)`；东侧 `(5.5, 4.5)` 的船下达 `board` 在 `tick=2` 于 `(5.2125, 4.5)` 隔 `x=4` 陆障进入码头。
- **修复后结果**：`unload` 返回 `((1, dock, 'no_landing'),)` 且船留在码头内（`inside == dock`）；东侧船 `board` 触发 `blocked=1`，保持 `inside=0` 不跨岸靠泊。

## 验证命令与局限

```bash
python3 -m unittest sim.tests.test_dock_blockade sim.tests.test_dock_access sim.tests.test_concurrent_production sim.tests.test_accounting sim.tests.test_crossings sim.tests.test_fish_delivery -v
```

- 仅依赖 Python 3.11+ 标准库与仓库 `sim/` 模块，`sim/` 可独立复制，不联网也不读取任何游戏原始数据。
- 以上四向相邻泊位与局部水域可通行判定为离线合成引擎约定，待后续实机校准；不包含实机规则断言或实机胜率结论。
