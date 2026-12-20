# 综合局正反方向首个物理分歧定位

[诊断脚本](../tools/sim_mirror_probe.py) · [离线测试](../tests/test_sim_mirror_probe.py)

本记录只做诊断定位，不改动试验参数、模拟物理或策略逻辑。换边对比用来检查空间对称机制下的确定性行为，不把“换边”强行等同于任意两局所有汇总数字必然一致。

## 核查基线与输入

- 代码基准：`origin/main`（`bc09386`），纯 Python 3.11+ 标准库离线运行。
- 构造入口：`sim.match.setup`，规则 [sim/standard.json](../sim/standard.json)（指纹 `24ddde3f958eca968e93975b2f2f37be3dfd255d7c7562459f721c00cb6d9583`），开局 [sim/combined.json](../sim/combined.json)（摘要 `d536ca1564b378468a8ea1cb14224ecc1826b6bacf3e6db9d5f5483edd61cddb`）。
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

1. **地形本身严格镜像**：[sim/landscape.py](../sim/landscape.py) 在镜像时对高程数组整行反转，农田 `8589934658` 的 2×2 占地高程在两方向严格互为镜像（forward 为 `[(42,34)=2, 其余=1]`，mirrored 为 `[(25,34)=2, 其余=1]`）。
2. **偶数占地中心落在整数横坐标，触发 `floor(x)` 单边偏置**：所有偶数占地建筑（`footprint` 为 2 或 4，如 `farm`、`house`、`mill`、`town_center`、`gate` 等）的中心横坐标都是精确整数（此处 `43.0` 与 `68 - 43.0 = 25.0`）。[sim/battlefield.py](../sim/battlefield.py) 的 `Battlefield.adjust()` 通过 [sim/map.py](../sim/map.py) 的 `Grid.elevation(point)` 以单点 `heights[floor(y)][floor(x)]` 读取高程。在整数 `x` 上，`floor(43.0) = 43` 与 `floor(25.0) = 25` 都偏向世界坐标 `+x` 一侧，而不是互为镜像格（`43` 的镜像格是 `68 - 1 - 43 = 24`，`25` 实际对应 forward 的 `42`）。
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

## 局限

- 本诊断只锁定首个影响物理的分歧及其直接成因，未修补 `Grid.elevation` / `Battlefield.adjust`，也未穷举在修复该点后更晚拍次是否还存在其他镜像分歧。
- 仅在纯 Python 路径与指定基准（`standard.json` + `combined.json`、`seed=17`、`open`）完成实测；未扩展到其他地图、种子、文明组合或原生 Rust 加速路径。
