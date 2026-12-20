# 攻击时序与投射物飞行量化核对

以合成 `sim.rules.v1` 配置、真实 `World`、已知边到边距离 `d` 与静止目标核对 [sim/combat.py](../sim/combat.py) 与 [sim/world.py](../sim/world.py) 的离散时钟量化，验证脚本见 [sim/tests/test_combat_timing_integrated.py](../sim/tests/test_combat_timing_integrated.py)。未修改引擎代码或游戏数据。

## 时钟基准与手算规则

`World.ticks(s) = ceil(s * hz - 1e-10)`。设 `W = ticks(windup)`、`R = ticks(reload)`、`D = 0`（`projectile == 0`）或 `max(1, ticks(d / projectile))`（`projectile > 0`）。

| 阶段 | 现有引擎实际拍数 | 结论 |
|---|---|---|
| 零前摇近战首次出手/命中 | `T1 = 1`，`impact = 1`，`flight_ticks = 0` | 与时钟一致，同拍结算且无残留 `Shot` |
| 零前摇近战装填与复射 | `T2 = 1 + R`，`T3 = 1 + 2R` | 在 `hz = 1, 2, 4, 5, 10` 下与理论拍数一致 |
| 首次攻击前摇（`windup > 0`） | `T1 = 1 + W` | 相对首评估拍 `tick = 1` 为 `W` 拍（与 `test_pursuit.py`、`test_world.py` 一致）；相对发令时刻 `t = 0` 固定多 1 拍（`+1/hz` 秒），与 `economy.produce`（第 `W` 拍完成）口径不同 |
| 首个弹丸飞行与命中 | `flight_ticks = D`，`impact = damage_tick = T1 + D` | 无多扣/少扣；`projectile > 0` 且 `d = 0` 或 `d / v < 1 / hz` 时按设计保底 1 拍 |
| 靠近整数边界 | 整数下侧与 `<= 1e-10` 浮点噪声归入该整数，超出 `1e-10` 向上取整 | 避免 `2.1 / 7.0 * 10` 等 IEEE-754 误差多进 1 拍；注意 `0 < s * hz <= 1e-10` 时 `ticks(s) == 0` |
| 二次攻击装填（`W < R`） | `T2 = T1 + R` | 在严格 `W < R` 时正确 |
| 二次攻击装填（`W >= R`） | `T2 = T1 + 1 + W` | **已确认缺陷 #1：多扣 1 拍** |
| 最小射程边界（`d == minimum`） | 无 `- 1e-8` 容差，与 `reach + 1e-8` 不对称 | **已确认缺陷 #2：近身误拒或误退** |

## 整拍对照示例（`windup = 0.5s, reload = 2.0s, projectile = 8.0, d = 4.0`）

| `hz` | `W` | `D` | `R` | 首次出手 `T1` | 首次命中 | 二次出手 `T2` | 二次命中 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 1 | 4 | 2 | 3 | 6 | 7 |
| 4 | 2 | 2 | 8 | 3 | 5 | 11 | 13 |
| 8 | 4 | 4 | 16 | 5 | 9 | 21 | 25 |
| 10 | 5 | 5 | 20 | 6 | 11 | 26 | 31 |

## 已确认缺陷与最小反例

新增测试中未将以下缺陷写成预期，而是以真实理论拍数断言并标注 `@unittest.expectedFailure` 保留复现。

### 缺陷 #1：量化后 `W >= R` 时二次攻击多扣 1 拍（含 `0 < windup < reload`）

- **根因**：`combat._launch`（[sim/combat.py](../sim/combat.py#L119-L120)）在 `T1` 拍清空 `u.aiming = 0`；下一拍 `T1 + 1`，`combat.plan`（[sim/combat.py](../sim/combat.py#L185-L188)）对同一静止目标重新锁定并写入 `u.windup = (T1 + 1) + W`，使 `T2 = max(T1 + R, T1 + 1 + W)`。
- **最小反例**：静止目标 `d = 4.0`，`projectile = 0.0`：
  - `windup = 0.4, reload = 0.5`（连续时间严格满足 `windup < reload`），`hz = 4`（`W = 2, R = 2`）：`T1 = 3`，理论复射间隔 `2` 拍（`T2 = 5`），实际 `T2 = 6`（间隔 `3` 拍，慢 50%）。
  - 同参数在 `hz = 2`（`W = 1, R = 1`）：`T1 = 2`，理论间隔 `1` 拍（`T2 = 3`），实际 `T2 = 4`（间隔 `2` 拍，射速减半）。同武器在 `hz = 10`（`W = 4 < R = 5`）则正常为 `5` 拍。
  - `windup = 0.5, reload = 0.5, hz = 10`（`W = 5, R = 5`）：`T1 = 6`，理论间隔 `5` 拍（`T2 = 11`），实际 `T2 = 12`（间隔 `6` 拍）。

### 缺陷 #2：最小射程判定缺少 `- 1e-8` 容差，导致精确临界距离拒射或多余后撤

- **根因**：最大射程在 `can_fire`、`_target` 与 `plan` 均允许 `<= spec.reach + 1e-8`（[sim/combat.py](../sim/combat.py#L36)、[L59](../sim/combat.py#L59)、[L174](../sim/combat.py#L174)），但最小射程使用严格 `d < spec.minimum`，无浮点下溢容差。
- **最小反例**（双方 `radius = 0.25`，`minimum = 1.0, reach = 5.0, windup = 0.0, reload = 1.0, projectile = 4.0, hz = 4`）：
  - **轴向静止/固定单位**：`attacker = (1.3, 10.0)`，`target = (2.8, 10.0)`，精确边距 `1.0`，`separation()` 得 `0.9999999999999998`。理论第 `1` 拍出手、第 `2` 拍命中；实际 `speed = 0` 或 `guard` 时 `0` 发（永不开火）；`speed = 1.0` 的 `attack` 单位先误后撤 1 拍，推迟到第 `2` 拍出手、飞行升至 `2` 拍、第 `4` 拍命中。
  - **斜向 3-4-5 精确临界**：`attacker = (10.0, 10.0)`，`target = (10.9, 11.2)`，精确边距 `1.5 - 0.5 = 1.0`，`separation()` 得 `0.9999999999999996`。理论第 `1` 拍出手；实际 `speed = 0` 时 `0` 发。
  - **近身后撤落点下溢**：`attacker = (10.0, 10.0)`，`target = (11.1, 10.0)`（`d0 = 0.6`），`speed = 0.8`（每拍退 `0.2`）。2 拍后精确边距已达 `1.0`（浮点 `0.9999999999999982`），理论第 `3` 拍出手；实际多退 1 拍到 `d = 1.2`，第 `4` 拍才出手。

## 局限说明

- 本核对仅覆盖合成配置下的静止目标单向交火，未覆盖移动目标提前量、实机游戏帧率映射或多人碰撞拥堵。
- 是否将首次前摇 `T1 = 1 + W` 保持为既有契约（兼容 `test_pursuit.py` / `test_world.py`），或与 `economy.produce` 统一为 `max(1, W)`，需由主控在引擎层决定。
