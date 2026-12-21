# 综合局正反方向首个物理分歧定位

[诊断脚本](../tools/sim_mirror_probe.py) · [离线测试](../tests/test_sim_mirror_probe.py)

本记录只做诊断定位，不改动试验参数、模拟物理或策略逻辑。换边对比用来检查空间对称机制下的确定性行为，不把“换边”强行等同于任意两局所有汇总数字必然一致。

## 核查基线与输入

- 代码基准：`origin/main`（`bc09386`），纯 Python 3.11+ 标准库离线运行。
- 构造入口：`sim.match.setup`，规则 [sim/standard.json](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/standard.json)（指纹 `24ddde3f958eca968e93975b2f2f37be3dfd255d7c7562459f721c00cb6d9583`），开局 [sim/combined.json](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/combined.json)（摘要 `d536ca1564b378468a8ea1cb14224ecc1826b6bacf3e6db9d5f5483edd61cddb`）。
- 主场景：`seed=17`、`terrain="open"`、`teams=(None, None)`、默认策略 `("balanced", "balanced")`、`limit_s=4200`（`hz=2`、`interval=3`、地图 `68×68`）。
- 备选场景：当主场景未检出实质差异时，`--case auto` 自动回退至同种子开地三人 FFA（`teams=(None, None, None)`、`strategies=("balanced", "rush", "boom")`）。本轮主场景已直接复现，未触发回退。

## 首个实质分歧（可核验片段）

两方向并进对比时，以 `x' = width - x`（整格坐标 `cx' = width - 1 - cx`）恢复横坐标，忽略不超过 `--pos-tol`（默认 `1e-5`）的连续位置极小舍入差。

- **第 0–5055 拍（0.0–2527.5 秒）**：全部指令、回执、事件（11,894 条）、在途投射物、单位状态、资源与采集状态、席位账本在反射后完全一致；连续位置最大误差 `max_pos_err = 0.0`。
- **第 5056 拍（2528.0 秒，事件索引 11899）**：出现首处实质差异，类型为 `damage` 事件的 `damage` 与 `hp` 数值分歧：

```json
// forward (reverse=False)
{"tick": 5056, "event": "damage", "actor": 4294967422, "target": 8589934658, "damage": 12.65, "weapon": "knight", "overkill": 0.0, "hp": 132.34999999999948}
// mirrored (reverse=True)
{"tick": 5056, "event": "damage", "actor": 4294967422, "target": 8589934658, "damage": 11, "weapon": "knight", "overkill": 0, "hp": 133.9999999999995}
```

| 实体 | 方向 | 原始坐标 `raw_pos` | 取样格 `floor(pos)` | `grid.elevation(pos)` | 占地格与高度 `footprint_heights` |
|---|---|---|---|---|---|
| 攻击方 `4294967422`（席位 1 `knight`） | forward | `(41.18301482498646, 33.78213565796614)` | `(41, 33)` | `2` | 移动单位（无占地） |
| 攻击方 `4294967422`（席位 1 `knight`） | mirrored | `(26.816985175013542, 33.78213565796614)` | `(26, 33)` | `2` | 移动单位（无占地，反射误差 `0.0`） |
| 受击方 `8589934658`（席位 2 `farm`，`footprint=2`） | forward | `(43.0, 34.0)` | `(43, 34)` | `1` | `(42,33):1, (43,33):1, (42,34):2, (43,34):1` |
| 受击方 `8589934658`（席位 2 `farm`，`footprint=2`） | mirrored | `(25.0, 34.0)` | `(25, 34)` | `2` | `(24,33):1, (25,33):1, (24,34):1, (25,34):2` |

## 根因倒追与后续扩散

1. **地形本身严格镜像**：[sim/landscape.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/landscape.py) 在镜像时对高程数组整行反转，农田 `8589934658` 的 2×2 占地高程在两方向严格互为镜像（forward 为 `[(42,34)=2, 其余=1]`，mirrored 为 `[(25,34)=2, 其余=1]`）。
2. **偶数占地中心落在整数横坐标，触发 `floor(x)` 单边偏置**：所有偶数占地建筑（`footprint` 为 2 或 4，如 `farm`、`house`、`mill`、`town_center`、`gate` 等）的中心横坐标都是精确整数（此处 `43.0` 与 `68 - 43.0 = 25.0`）。[sim/battlefield.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/battlefield.py) 的 `Battlefield.adjust()` 通过 [sim/map.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/map.py) 的 `Grid.elevation(point)` 以单点 `heights[floor(y)][floor(x)]` 读取高程。在整数 `x` 上，`floor(43.0) = 43` 与 `floor(25.0) = 25` 都偏向世界坐标 `+x` 一侧，而不是互为镜像格（`43` 的镜像格是 `68 - 1 - 43 = 24`，`25` 实际对应 forward 的 `42`）。
3. **高地系数在混合高程建筑上分叉**：农田跨过高程 1 与高程 2 的坡线，导致 `Battlefield.adjust()` 读出 forward 目标高程 `1`（高差 `2 - 1 = +1`，套用 `high_multiplier = 1.15`，伤害 `11 × 1.15 = 12.65`），而 mirrored 读出目标高程 `2`（高差 `2 - 2 = 0`，伤害 `11`）。此前第 5009–5056 拍弩手多次命中同一农田却未分叉，是因为那些弩手站在高程 `0`，无论目标高程是 `1` 还是 `2`，高差均小于 0，统一套用 `low_multiplier = 0.85`（`5.1` 伤害）。
4. **后续级联到战损与驻军计数**：由于正向每击多 1.65 伤害，农田 `8589934658` 在正向提前于第 5070 拍（2535.0 秒）被毁，同拍决策中席位 1 的 4 名弩手立即改换攻击目标，反向仍在攻击残血农田；此后战斗节奏逐步错位，整局至 4200 秒结束时演变为开火次数（`5906` 对 `11799`）及城镇中心驻军进出次数（`boarded`/`unloaded` 为 `164` 对 `123`）等宏观计数差异。

## 重跑方法

均从仓库根目录运行，不写大文件，总耗时受 `--max-wall-s` 约束：

```bash
# 短测（验证脚本、反射容差与 auto 回退，约 5–8 秒）
python3 -m tools.sim_mirror_probe --seconds 60

# 主场景完整定位（定位到首个实质分歧即停，通常约 1 分钟内完成）
python3 -m tools.sim_mirror_probe --case auto --max-wall-s 180

# 输出紧凑 JSON 片段（便于自动核验）
python3 -m tools.sim_mirror_probe --case primary --max-wall-s 180 --json

# 单独探测备选三人 FFA（可用 --seconds 做短测）
python3 -m tools.sim_mirror_probe --case ffa --seconds 60

# 离线单元测试
python3 -m unittest tests.test_sim_mirror_probe -v
```

## 修复方案与修复后证据

### 取样修复与未标定说明

- 在 [sim/battlefield.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/battlefield.py) 的 `_elevation_at(grid, point)` 中，保留 `Grid` 的通行、落点、视野与 `Grid.elevation(point)` 原始行为不变；当连续坐标的 `x` 或 `y` 恰落在地图内部整数边界（`x == floor(x)` 且 `floor(x) > 0`，或 `y == floor(y)` 且 `floor(y) > 0`）时，对几何中心相邻的对称格子（2 格或 4 格）高程求算术平均。
- 该规则同时用于 `Battlefield.adjust()` 中的攻击方与目标地势计算，并满足：
  - 2×2、4×4 等偶数占地建筑（几何中心为整数）以及恰好落在整数坐标上的移动单位，在水平、垂直与两轴镜像下取样结果一致；
  - 1×1、3×3 等奇数占地建筑中心、普通非整数地面、地图边缘、无高度场旧网格以及关闭 `elevation` 时的行为保持不变。
- [tools/sim_mirror_probe.py](../tools/sim_mirror_probe.py) 的实体诊断字段 `elevation` 同步调用同一个 `sim.battlefield._elevation_at(w.grid, u.pos)`，原始单格高度另存于 `cell_elevation`。
- **尚未实机标定说明**：上述“整数边界取相邻对称格算术平均”是用于消除偶数占地与整数坐标单边 `floor` 偏置的确定性镜像约定，尚未对照实机游戏进行高地判定标定。

### 修复后复测结果

在当前分支运行 `python3 -m tools.sim_mirror_probe --case auto --max-wall-s 400`：

- **主场景 `primary`**（`seed=17`、`open`、1v1 `balanced` vs `balanced`、`limit_s=4200`）：
  - `status=matched`，完整跑至对局结束 **第 7815 拍（3907.5 秒）**，`elapsed=121.512s`，`max_pos_err=0.000e+00`。
  - 原第 5056 拍 2×2 农田高程伤害分歧已消除（双方农田取样高程均为 `1.25`，骑士高程 `2.0`，高地修正后伤害一致）。
- **自动回退备选场景 `ffa`**（`seed=17`、`open`、三人 FFA `balanced/rush/boom`）：
  - 因主场景全程无差异，`--case auto` 自动进入 `ffa`，在 **第 5216 拍（2608.0 秒）** 报告新的首个非高程差异（`elapsed=141.344s`）：
    - `stage=units`，差异字段仅 `pos`，`max_pos_err=1.284e-05`（略超默认 `--pos-tol=1e-5`）。
    - 实体 `4294967398`（席位 1 `pikeman`）：forward 位置 `[54.228990506380796, 16.27075571939349]`（`cell=[54, 16]`），mirrored 反射后位置 `[54.22898977994919, 16.270742882043123]`（原始 `[19.77101022005081, 16.270742882043123]`，`cell=[19, 16]`）。
    - 双方高程均为 `elev=0.0`（`cell_elev=0`），所有离散单位状态、指令、事件、在途投射物与席位账本一致；属于连续运动/软碰撞浮点坐标累积微小漂移，与高程取样无关，本单不改动其他物理或策略逻辑。

## 走位半刻度舍入修复与 FFA 复测

- **根因与最小修复**：`ffa` 第 5216 拍超差最早源于第 5179 拍长枪兵 `4294967404`（地图宽 74）从 `(53.149387527257204, 17.1869622990489)`（反向 `20.850612472742796`）向 `(54.5, 17.5)` 前进 0.5 格。旧算式直接将 `dx * ratio` 加到不同量级的绝对坐标 `u.x`，乘 `2^28` 后两方向小数分别为 `.5` 与 `.500001`，在 `_steering` 量化时产生 `2^-28` 最小刻度差并在后续软接触中放大。在 [sim/combat.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/combat.py) 的 `travel` 中新增 `_step_x`：仅对有朝向（`axis != 0`）、`u.x` 位于 `2^-28` 固定点格上且局部增量 `axis * (dx * ratio) * 2^28` 落在半刻度容带 `ulp(float(width)) * 2^28` 内的提案，先在共同局部参考系 `round(local)` 后叠加到 `u.x`（若落到整格边则按 `axis / 2^28` 偏移）；其余提案、无朝向单位、非网格起点及原生 `native` 路径均保持不变。
- **回归测试**：新增 [sim/tests/test_travel_mirror.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_travel_mirror.py)，固定第 5179 拍精确反例（证明旧算式失配、新实现双侧物理一致），并覆盖正反向半刻度、非半刻度保原、无朝向与非网格起点、墙体障碍与地图边界、贴身软接触及纯移动落点。
- **整局复测结果**（纯 Python、`standard.json` + `combined.json`、`seed=17`、`open`、`limit_s=4200`、`pos_tol=1e-5`）：
  - `python3 -m tools.sim_mirror_probe --case ffa --max-wall-s 400 --json`：`status=matched`，完整跑至正常终局 **第 5668 拍（2834.0 秒）**，`elapsed=230.999s`，`max_pos_error=0.0`。
  - `python3 -m tools.sim_mirror_probe --case primary --max-wall-s 300 --json`：`status=matched`，完整跑至正常终局 **第 7815 拍（3907.5 秒）**，`elapsed=125.875s`，`max_pos_error=0.0`。

## 与整局结果交叉核对

探针按方向保留开局状态、最终状态和有序事件列表的摘要。用[复核程序](../tools/sim_release_review.py)比较同一方向两次独立执行的三个摘要，再按地形、队伍、策略、时限、种子、规则、采集设置和数值容差核对逐拍轨迹。普通整局和逐拍复测都必须在同一拍完成。两种方向的地图坐标相反，方向间比较先还原坐标，无需两个方向的原始摘要相同。

开启目标系统时，初始可见记忆已在首帧统一同步，读取各席视野的先后顺序不会改变开局校验。修正前的开局摘要保留在早期报告中。上文时间和终局是相应分支的历史结果，跨岸交付修复后需以新验收报告为准。

## 局限

- 高程整数边界取样约定尚未对照实机游戏标定；本轮走位修复仅针对有朝向且 `u.x` 在 `2^-28` 固定点格上的近半刻度 `dx * ratio` 提案，不处理未量化起点的首拍或 `stop > 0` 路径终点自身的浮点舍入。
- 整局镜像复测仅在纯 Python 路径与指定基准（`standard.json` + `combined.json`、`seed=17`、`open` 的 `primary` 与 `ffa`）完成；未扩展到其他地图、种子、文明组合或原生 Rust 加速路径。
