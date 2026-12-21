# 正常对局营地建成后生命周期与回程诊断

[诊断脚本](../tools/sim_camp_lifetime.py) · [离线测试](../tests/test_sim_camp_lifetime.py) · [边界回归与独立归约核对](../tests/test_sim_camp_edges.py) · [交货与局部通道](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/dropoff.py) · [对账汇总](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/accounting.py) · [对照组：反事实营地决策](../tools/sim_camps.py) · [对照组：选址占位诊断](../tools/sim_siting.py)

本工具在**不修改 `Governor` / `IslandGovernor`、不改选址策略、不改模拟器引擎**的前提下，为正常 `Match` 整局及公开离线场景提供独立的营地建成后（post-construction）生命周期与回程交货诊断。所有结果均基于仓库内置公开合成规则（`Rules.load()`，即 `sim/reference.json`）与 Python 3.11+ 标准库离线生成，仅反映离线模拟器行为，不代表实机强度。

## 与 `tools/sim_camps.py`、`tools/sim_siting.py` 的分工对照

| 工具 | 研究阶段 | 控制变量 / 是否改策略 | 核心回答的问题 |
|---|---|---|---|
| `tools/sim_camps.py` | 反事实单资源微场景 | 固定前缀后分叉对比多种建营策略 | 给定新矿/新林时，建营策略相对 `single` 能否带来净收益 |
| `tools/sim_siting.py` | 建基下单与占地阶段 | 对照 `baseline` 与多种 `siting` 试验臂 | `build` 命令为何被 `occupied` 拒单、暴露火力与局部改选址分支效果 |
| **`tools/sim_camp_lifetime.py`** | **正常整局建成后生命周期与回程阶段** | **纯只读旁路观测，绝不改动控制器或引擎** | **第 2 座及后续伐木场/采矿营地建成后是否真有人交货、延迟多久、旧营地是否仍在工作、回程距离/滞留与隔障送货合规性** |

## 观测口径与只读约束

1. **事件与路径真相来源**：
   - 营地生命周期直接取自 `world.events` 的真实 `spawn`、`foundation`、`constructed`、`build_cancelled`、`death`、`removed` 与 `delivery` 事件。
   - 已知路线规划距离（`planned_route_distance`）通过只读复刻 `sim.dropoff.select_dropoff` 在席位已知路由层 `w.routes[owner]` 上计算，绝不泄露战争迷雾。
   - 物理可达性、局部隔障交货校验（`illegal_cross_barrier_deliveries`）与局末滞留（`end_stranded_gatherers`）在只读物理通行层（含当前有效城门授权）上计算，不调用 `w._refresh()`，不修改 `w._dirty`、`w.routes` 或 `w.passage.physical`，并与 `sim.accounting.summarize(w)` 自动对账。
2. **精确回程距离 vs 采样可证明下界**：
   - `sample_ticks == 1`（`distance_mode = "exact"`）：逐拍累计工人处于 `returning` 状态的折线位移，精确记录每趟完成交货的回程距离，并校验交货当拍是否满足 `separation <= 0.85` 且 `can_deliver_local(...) == True`。
   - `sample_ticks > 1`（`distance_mode = "sampled_lower_bound"`）：仅在采样拍累加连续观测位移，交货时仅在同趟未经历装卸船或 `accepted` 指令重置的前提下，加上末次观测点 `P_last` 到目标仓库的可证明终点下界 `max(0, separation(P_last, depot) - 0.85)`（由欧氏距离到凸占地框的 1-Lipschitz 性质及三角不等式保证 `0 <= distance_lower_bound <= exact_distance`）。
3. **路上滞留与路线变化指标**：
   - `blocked_return_events` / `blocked_return_ticks`：回程期间的引擎 `blocked` 事件与持续拍数。
   - `terrain_stranded_ticks` / `end_stranded_gatherers`：物理上无任何可达己方完工对应仓库的回程拍数与局末人数（与 `sim.accounting` 逐席核对）。
   - `congestion_stall_ticks`：物理可达且未 `blocked` 但单拍零位移的拥挤停滞拍数。
   - `bypassed_closer_unreachable_trips`：绕开直线更近但物理不可达（如隔水/隔崖）己方仓库、转向可达仓库的趟数。
   - `depot_redirected_trips` / `route_revision_changed_trips` / `unblocked_by_new_camp_trips`：中途因原仓库被毁、新仓库建成或已知障碍变更（如伐倒阻路树、城门开关）而改道或解困的趟数。

## 第 2 座及后续营地分类规则（`ordinal >= 2`）

按 `(owner, kind)` 独立编号，第 1 座标记为 `initial_camp`，第 2 座及后续营地按以下确定性优先级分为四类（所有阈值可配置，默认 `rebuild_radius = 8.0` 格、`min_post_window_s = 30.0` 秒）：

1. **`rebuild`（重建）**：在本座营地开建（`foundation_tick`，直生则为 `ready_tick`）之前，存在未被更早重建营地认领的已毁同类型旧营地，且满足以下任一条件：
   - 完工时同类型旧营地存活数为 0（`replaced_sole_destroyed_prior`）；或
   - 本座营地与该已毁旧营地位于同一静态陆地/浅滩连通块且距离 `<= rebuild_radius`（`replaced_nearby_destroyed_prior`，不跨不可通行河道/海峡误认领对岸废墟）。
   - 同拍内的开工、完工、交货与损毁按世界事件流序号先后判定，避免同时完工仓库或同拍先开建后失旧营被误分类。
   - `unblocked_by_new_camp_trips` 仅计入实际受阻且在对应新营地完工前（或同拍已滞留）启程的那一趟，不向后续正常趟次或船运转运后的新趟次蔓延。
   - 每个已毁旧营地最多被认领一次，防止第 3 座正常扩张营地重复认领早期废墟；同时营地记录仍独立汇报 `has_delivery` 与 `idle_status`。
2. **`indeterminate`（无法推断 — 建成后未交货或建造中失旧营）**：
   - 建成后全程 0 交货：`no_new_camp_delivery`（并区分 `idle_destroyed` 与 `idle_end_of_match`）；
   - 建造期间旧营地全部被毁：`prior_lost_during_construction`。
3. **`expansion`（扩张）**：新营地有交货、完工时存在存活旧营地，且旧营地在 `first_delivery_tick` 及之后仍有交货（`prior_deliveries_concurrent > 0`，原因 `prior_and_new_both_active`）。
4. **`relocation`（迁移） vs `indeterminate`（窗口不足 / 旧营从未工作）**：
   - 若旧营地无并发交货，取新旧营地共同存活的观测终点 `coexist_end = min(new_obs_end, max_prior_alive_until)` 与交接起点 `window_start` 计算共窗时长 `post_window_s`；
   - 若 `post_window_s < min_post_window_s`，归为 `indeterminate`（分别记为 `prior_lost_shortly_after_ready` 或 `short_post_window`，避免将旧营被毁误判为迁移）；
   - 若旧营地此前从未交货，归为 `indeterminate`（`prior_never_worked`）；
   - 否则归为 `relocation`（`prior_stopped_after_new` 或 `prior_stopped_after_handover`）。

## 普通对局面板观测结果（单进程离线复现）

规则指纹：`f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4`（`sim/reference.json`）。

### 1. 默认 6 场逐拍精确面板（`sample_ticks=1`，总耗时 58.6s，全部对账通过）

| 对局标识 | 地形 / 席位 | 时长 (s) | 后续营地 (伐/采) | 有交货 / 闲置 | 分类 (扩/迁/重/难断) | 首交延迟中位 / 最大 (s) | 后续营地回程均距 (格) | 隔障违例 / 局末滞留 |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `open_1v1:s9` | `open` 1v1 | 1200 | 6 (4/2) | 6 / 0 | 3 / 2 / 0 / 1 | 15.5 / 28.0 | 0.005 | 0 / 0 |
| `coast_1v1:s9` | `coast` 1v1 | 1400 | 6 (4/2) | 6 / 0 | 2 / 2 / 0 / 2 | 5.25 / 27.0 | 0.050 | 0 / 0 |
| `islands_1v1:s9` | `islands` 1v1 | 1400 | 6 (4/2) | 6 / 0 | 2 / 3 / 0 / 1 | 8.75 / 35.5 | 0.014 | 0 / 0 |
| `river_1v1:s11` | `open+river` 1v1 | 1200 | 6 (4/2) | 6 / 0 | 6 / 0 / 0 / 0 | 9.25 / 27.0 | 0.013 | 0 / 0 |
| `two_vs_one_open:s21` | `open` 2v1 | 1200 | 9 (6/3) | 9 / 0 | 9 / 0 / 0 / 0 | 27.0 / 30.0 | 0.018 | 0 / 0 |
| `ffa3_open:s22` | `open` FFA3 | 1200 | 9 (6/3) | 8 / 1 | 8 / 0 / 0 / 1 | 26.0 / 135.5 | 0.024 | 0 / 0 |
| **合计 (6 局)** | — | — | **42 (28/14)** | **41 / 1** | **30 / 7 / 0 / 5** | **13.5 / 135.5** | — | **0 / 0** |

观察到的真实诊断现象（不改动策略，仅如实记录）：
- 全部 6 局 `reconciliation.ok == True`，`illegal_cross_barrier_deliveries == 0`，`blocked_return_events == 0`，`terrain_stranded_ticks == 0`，`end_stranded_gatherers == 0`，无隔水送货或近仓锁死复发。
- 42 座后续营地中 41 座实际收到交货（交货人数中位数 3、均值 4.02、最大 9；旧营地继续工作的有 31 座）；另有 **1 座第 3 伐木场**（`ffa3_open:s22` 席位 2，611.0s 完工）直至局末 0 交货（`idle_end_of_match`）。
- 有 **4 座第 1 采矿营地**（分布于 `open_1v1`、`coast_1v1`、`islands_1v1`）建成后全程 0 交货，导致后续第 2 采矿营地虽有交货却因旧营从未工作而归入 `indeterminate`（`prior_never_worked`），提示早期采矿营地建成时机与实际派矿节奏存在可研究空间。

### 2. 多地形镜像一致性核验（`limit_s=800, sample_ticks=4, --mirror`，总耗时 21.3s）

- 覆盖 `open_1v1:s9`、`coast_1v1:s9`、`islands_1v1:s9`、`river_1v1:s11` 四种地形；
- `all_reconciled: true`，`all_mirrors_match: true`（4/4 场左右镜像反演后诊断字段 `diff_count == 0`）。

## 精简可重跑命令

```bash
# 1. 快速单场镜像冒烟（约 2s）
python3 -m tools.sim_camp_lifetime --cases open_1v1 --limit-s 400 --mirror

# 2. 多地形采样镜像核验（约 21s）
python3 -m tools.sim_camp_lifetime --cases open_1v1 coast_1v1 islands_1v1 river_1v1 --limit-s 800 --sample-ticks 4 --mirror

# 3. 完整 6 场逐拍精确面板（单进程，约 58s，可加 --output 保存完整 JSON）
python3 -m tools.sim_camp_lifetime

# 4. 离线单元与集成测试（含分类、跨岸、路径变化、负对照、下界证明、只读性与镜像）
python3 -m unittest -v tests.test_sim_camp_lifetime

# 5. 边界回归与独立事件归约交叉核对（含 --output 独占创建/拒绝写穿符号链接、同拍多仓首次交货、转运、跨河与多席位换源）
python3 -m unittest -v tests.test_sim_camp_edges
```

> `--output` 通过[统一写入函数](../tools/sim_output.py)保存完整报告。若该文件名已被占用，包括指向缺失文件的符号链接，程序会拒绝写入。以上结果仅验证公开合成规则下的模拟行为。
