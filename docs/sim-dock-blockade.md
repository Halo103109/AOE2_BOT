# 封锁下造船出港、人口与未出港船只账目核验

[新增测试](../sim/tests/test_dock_blockade.py) · [经济与生产](../sim/economy.py) · [寻路与出港格](../sim/map.py) · [对账汇总](../sim/accounting.py) · [世界内核](../sim/world.py)

本核验使用仓库内置公开规则（`Rules.load()`，即 `sim/reference.json`）与真实 `World` 接口，在离线标准库环境下核对码头水面出港点受地形、建筑或单位封闭时的生产、人口预留、事件与 `accounting.summarize()` 对账结果。不修改核心代码、不调参数、不固化已知缺陷，也不主张实机规则或胜率。

## 真实模型核验结论

| 核验项 | 当前 `World` 真实行为与账目结论 |
|---|---|
| 付费、排队、完工阻塞 | 排队即扣库存并增加 `reserved`，不检查出港格；队首计时归零（`ticks == 0`）后若 `Grid.around()` 无可用水格则原地阻塞，后排队列暂停不倒计时，`produced` 不增，`accounting` 对账通过 |
| 岸边不许出到陆地 | 成立：`Grid.open(x, y, "water")` 仅接受 `~` 和浅滩 `=`，完全陆围码头绝不将船出到陆地 `.` |
| 敌军/自身建筑与地基占位 | 成立：敌方码头、己方未完工码头地基（`builders_needed > 0`）均写入 `grid.solid` 阻塞出船；实战斗拆毁敌方码头在同拍（`combat.resolve` 先于 `economy.produce`）立即出船，`cancel_build` 撤除己方地基后下拍出船 |
| 敌军/己方单位与浅滩占位 | 成立：`_occupied(w)` 排除所有非驻扎无占地单位（含敌船与站在浅滩 `=` 上的敌军陆地单位）；占位单位离开或被击沉后于当拍释放出港 |
| 武器射程是否封锁出生 | 否：敌方战船仅以武器射程覆盖空置出港格（未实际占格）不会阻塞出生；船只按期出港并随即承受实弹火力 |
| 等待时毁掉码头 / 取消 / 多单位队列 | 成立：阻塞态 `cancel` / `cancel_job` 按实付额退库并扣减 `reserved`、`queued_active`；等待态码头被摧毁时，所有在队项（含已完工 `ticks == 0` 的未出港船）全部记为 `interrupted`（不退款、不计入 `produced` 或船只战损），`reserved` 清零且 `accounting` 全项平衡 |
| **是否允许同点叠船** | **生产与卸船不允许**：`produce()` 每生成一船即重算 `_occupied(w)`，`_unload()` 逐船更新 `taken`，单码头连造与双码头同拍争唯一水格均不叠船。（注：行进软碰撞会推开汇聚船只而非同点重合，但连续坐标可同落一个 `1×1` 格；裁判直接调用 `World.spawn()` 不拦截移动单位重叠。） |
| **是否允许隔岸出船** | **允许（缺陷 1）**：`produce()` 用固定半径 `2.5 + footprint/2 = 4.0` 调用 `Grid.around()`，不校验水路连通，可跨 `1~2` 格陆障/岩障在孤立水域出船 |
| **是否允许不合理远端出生** | **允许（缺陷 2）**：码头四周被 `1~2` 圈敌船完全围死时，新船仍可跳过封锁圈在距码头中心 `3.0~4.0`（距码头外缘 `1.5~2.5` 格）处出生 |
| 相关进出港几何边界 | **存在同源缺陷（缺陷 3）**：船只可隔 `1` 格陆障 `board` 进入码头，或从码头 `unload` 跨 `1` 格陆障出到另一片海域 |

## 新增测试覆盖（补充 `test_concurrent_production.py` 未覆盖场景）

| 测试用例 | 核验重点 |
|---|---|
| `test_terrain_landlocked_dock_never_spawns_on_land_multi_queue_cancel_and_destroy` | `>=3` 格陆地全封闭码头：3 船连排、队首 `ticks==0` 阻塞且后排冻结、绝不出到陆地；分叉对照阻塞态连续 `cancel` 退款与阻塞态毁码头全额 `interrupted` 损失 |
| `test_enemy_dock_and_own_foundation_blockade_vs_legal_unblock_control` | 6×3 封闭泻湖中对比无封锁对照、敌方码头占位（实战斗拆毁同拍出船与次船准点出港）、己方未完工码头地基占位（`cancel_build` 退款并释放） |
| `test_enemy_occupancy_shallows_and_no_same_tile_stacking` | 敌军村民占唯一浅滩 `=` 阻塞与移走释放、首船停驻阻塞次船不叠船、双码头同拍抢唯一水格不叠船、敌船占唯一出港格被陆军弓手击沉同拍释放 |
| `test_enemy_weapon_range_alone_does_not_block_spawning` | 敌方战船在码头射程外以 `guard` 火力覆盖唯一出港格：验证射程不阻塞出生，新船准点出港并承受真实伤害 |
| `test_construction_cancel_job_by_index_while_head_stalled_and_destroy_remainder` | 启用 `systems={"construction": {}}` 时，队首阻塞下按索引 `cancel_job` 取消第 2 项，随后毁码头核对 `refund` 与 `interrupted` 分账 |

## 发现的真实缺陷（仅记录与复现，不改核心代码）

### 缺陷 1：隔岸出船（跨 1~2 格陆障向不连通水域出生）

- **首个不合理时间点**：`tick = 160`（`t = 40.0s`，`hz = 4`，`fishing_ship` 完工当拍）。
- **需修复的函数**：`sim/economy.py` `produce()` 与 `sim/map.py` `Grid.around()`（出生点筛选须检查与码头边界的水域相邻或水路可达，不能仅按欧氏距离 `<= 4.0` 扫格）。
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

- **实测结果**：`wall_w=1` 在 `tick=160` 跨 `x=4` 陆地于 `(5.5, 4.5)` 出船；`wall_w=2` 在 `tick=160` 跨 `x=4,5` 两格陆地于 `(6.5, 4.5)` 出船；仅 `wall_w=3` 时因距离 `5.0 > 4.0` 才阻塞。
- **期望行为**：码头所在 3×3 水域与东侧海域完全不连通，`wall_w=1` 与 `wall_w=2` 均应在 `tick=160` 阻塞于队列中（`trained=[]`）。

### 缺陷 2：越过敌船封锁圈的不合理远端出生

- **首个不合理时间点**：`tick = 160`（`t = 40.0s`，`hz = 4`，`fishing_ship` 完工当拍）。
- **需修复的函数**：`sim/economy.py` `produce()`（出港半径 `2.5 + footprint/2 = 4.0` 过大且未限制在紧邻码头或无单位阻断的连通水域内）。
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

- **实测结果**：`ring=1`（贴身 1 圈 16 格全被敌船占满）于 `tick=160` 跳过封锁圈出到 `(3.5, 7.5)`（距码头中心 `3.0`、距外缘 `1.5` 格）；`ring=2`（2 圈 40 格全满）仍于 `tick=160` 跳过两层敌船出到 `(2.5, 7.5)`（距中心 `4.0`、距外缘 `2.5` 格）。
- **期望行为**：码头紧邻水格已被封死时，船只不应越过封锁圈远端瞬移出生。

### 缺陷 3（关联）：码头隔单格陆障进港与卸船

- **首个不合理时间点**：隔岸 `board` 于 `tick = 2`（`t = 0.5s`）生效；隔岸 `unload` 于发令当拍 `tick = 1`（`t = 0.25s`）生效。
- **需修复的函数**：`sim/economy.py` `plan()`（非运输船驻扎仅判 `separation <= 0.9`，未验水路连通）与 `_unload()`（非运输船卸客用 `Grid.around(shore, 1.75 + footprint/2)` 达 `3.25`，未验水路连通）。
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
EOF
```

- **实测结果**：`tick=1` 从西侧 `(0.5, 4.5)` 进港并被封堵后，`Order(dock, "unload")` 直接将船跨过 `x=4` 陆障卸载到东侧孤立水域 `(5.5, 4.5)`。
- **期望行为**：西侧水域被堵且东侧与码头不连通时，`unload` 应返回 `"no_landing"`。

## 验证命令与局限

```bash
python3 -m unittest sim.tests.test_concurrent_production sim.tests.test_accounting sim.tests.test_dock_blockade -v
```

- 仅依赖 Python 3.11+ 标准库与仓库 `sim/` 模块，`sim/` 可独立复制，不联网也不读取任何游戏原始数据。
- 核验范围限定于公开合成规则下 `World` 引擎与 `accounting` 的离线行为对账，不包含实机校准或实机胜率结论。
