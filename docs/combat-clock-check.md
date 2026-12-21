# 攻击时序与投射物飞行量化核对

以合成 `sim.rules.v1` 配置、真实 `World`、已知边到边距离 `d` 与静止/切换目标核对 [sim/combat.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/combat.py) 与 [sim/world.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/world.py) 的离散时钟量化，验证脚本见 [sim/tests/test_combat_timing_integrated.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_combat_timing_integrated.py)。未读取或修改游戏原始数据。

## 时钟基准与手算规则（仿真假设）

本节所述离散拍时钟属于**仿真器自身的设计假设**（用于可复现、与 `hz` 显式挂钩的离散时间演化），并非对实机逐帧内部调度的逐一复刻，也不代表实机胜率结论。

`World.ticks(s) = ceil(s * hz - 1e-10)`。设 `W = ticks(windup)`、`R = ticks(reload)`、`D = 0`（`projectile == 0`）或 `max(1, ticks(d / projectile))`（`projectile > 0`）。

| 阶段 | 引擎实际拍数 | 结论 |
|---|---|---|
| 零前摇近战首次出手/命中 | `T1 = 1`，`impact = 1`，`flight_ticks = 0` | 与时钟一致，同拍结算且无残留 `Shot` |
| 零前摇近战装填与复射 | `T2 = 1 + max(1, R)`，`T3 = T2 + max(1, R)` | 在 `hz = 1, 2, 4, 5, 10` 及极小 `R = 0` 下与理论拍数一致 |
| 首次攻击前摇（`windup > 0`） | `T1 = 1 + W` | 保持既有仿真契约：相对首评估拍 `tick = 1` 为 `W` 拍（与 `test_pursuit.py`、`test_world.py` 一致）；与 `economy.produce`（第 `W` 拍完成）口径区分 |
| 首个弹丸飞行与命中 | `flight_ticks = D`，`impact = damage_tick = T1 + D` | 无多扣/少扣；`projectile > 0` 且 `d = 0` 或 `d / v < 1 / hz` 时按设计保底 1 拍 |
| 靠近整数边界 | 整数下侧与 `<= 1e-10` 浮点噪声归入该整数，超出 `1e-10` 向上取整 | 避免 `2.1 / 7.0 * 10` 等 IEEE-754 误差多进 1 拍；注意 `0 < s * hz <= 1e-10` 时 `ticks(s) == 0` |
| 同一静止目标连续复射 | `T_{k+1} = T_k + max(1, W, R)` | **已修正（原缺陷 #1）**：不再因 `W >= R` 多扣 1 拍 |
| 最小射程边界（`d == minimum`） | `minimum - 1e-8 <= d <= reach + 1e-8` | **已修正（原缺陷 #2）**：最小/最大射程容差对称，覆盖 `can_fire`、`_target` 与 `plan` |

## 整拍对照示例（`windup = 0.5s, reload = 2.0s, projectile = 8.0, d = 4.0`）

| `hz` | `W` | `D` | `R` | 首次出手 `T1` | 首次命中 | 二次出手 `T2` | 二次命中 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 1 | 4 | 2 | 3 | 6 | 7 |
| 4 | 2 | 2 | 8 | 3 | 5 | 11 | 13 |
| 8 | 4 | 4 | 16 | 5 | 9 | 21 | 25 |
| 10 | 5 | 5 | 20 | 6 | 11 | 26 | 31 |

## 已修正缺陷、反例与切换约束

以下两项原以 `@unittest.expectedFailure` 保留的反例已在原断言不变的前提下全部通过并转为常驻回归测试，同时补充了连射与切换反例。

### 缺陷 #1（已修正）：量化后 `W >= R` 时二次攻击多扣 1 拍（含 `0 < windup < reload`）

- **原根因**：`combat._launch` 原在 `T1` 拍清空 `u.aiming = 0`，下一拍 `T1 + 1` 由 `combat.plan` 重新锁定并写入 `u.windup = (T1 + 1) + W`，导致 `T2 = max(T1 + R, T1 + 1 + W)`。
- **修正方案**：`combat._launch`（[sim/combat.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/combat.py#L119-L121)）在记录 `u.ready = w.tick + w.ticks(spec.reload)` 的同时保留 `u.aiming = target.id` 并设置 `u.windup = w.tick + w.ticks(spec.windup)`；在 `combat.plan`（[sim/combat.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/combat.py#L169-L171)）失能分支（`not armed`）同样清空 `u.aiming = u.windup = 0`。
- **效果与切换不变式**：
  - 首发维持 `T1 = 1 + W`；同一静止目标连续发射间隔为 `max(1, W, R)`：原反例 `windup = 0.4, reload = 0.5` 在 `hz = 2, 4` 与 `windup = 0.5, reload = 0.5, hz = 10` 均恢复为间隔 `(1, 2, 5)` 拍，`W > R` 及极小 `R = 0` 也满足 `max(1, W, R)`。
  - **换目标、出界、目标丢失、撤退、卸载失能或偷偷切单**（如 `attack -> idle -> attack`、`attack -> guard`、`attack -> move -> attack`）均经由 `Unit.assign` 或 `plan` 清零 `u.aiming` 与 `u.windup` 且保留 `u.ready`：再次锁定必重新支付完整前摇 `W`，且不会丢掉装填冷却。

### 缺陷 #2（已修正）：最小射程判定缺少 `- 1e-8` 容差，导致精确临界距离拒射或多余后撤

- **原根因**：最大射程在 `can_fire`、`_target` 与 `plan` 均允许 `<= spec.reach + 1e-8`，但最小射程使用严格 `d < spec.minimum`，对精确边距 `1.0` 的 IEEE-754 下溢（如 `0.9999999999999998`）误判为过近。
- **修正方案**：将最小射程边界统一放宽 `1e-8`（`spec.minimum - 1e-8`），覆盖 `can_fire`（[sim/combat.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/combat.py#L38-L40)）、自动选敌 `_target`（[sim/combat.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/combat.py#L61-L63) 及焦点保持调用 `can_fire`）与主动追击/后撤 `plan`（[sim/combat.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/combat.py#L173-L176)）。
- **已验证反例**（双方 `radius = 0.25`，`minimum = 1.0, reach = 5.0, windup = 0.0, reload = 1.0, projectile = 4.0, hz = 4`）：
  - **轴向静止/移动/守卫/强攻**：`attacker = (1.3, 10.0)`、`target = (2.8, 10.0)`（`separation() = 0.9999999999999998`）均第 `1` 拍直接出手、第 `2` 拍命中且不误后撤。
  - **斜向 3-4-5 精确临界**：`attacker = (10.0, 10.0)`、`target = (10.9, 11.2)`（`separation() = 0.9999999999999996`）第 `1` 拍正常出手。
  - **近身后撤落点下溢**：`attacker = (10.0, 10.0)`、`target = (11.1, 10.0)`、`speed = 0.8` 退 2 拍至 `0.9999999999999982` 后第 `3` 拍即出手，不再多退 1 拍；严格位于最小射程内侧（如 `1.0 - 1e-6`）仍拒射或正常后撤。

## 局限说明

- 本核对与修正均基于合成配置与仿真离散时钟假设，仅验证单机离线 `World` 逻辑，不涉及实机帧率映射、多人碰撞拥堵校准或实机胜率结论。
- 首次攻击前摇维持 `T1 = 1 + W` 以兼容既有 `test_pursuit.py`、`test_world.py` 及集成快照，未与 `economy.produce` 合并口径。
