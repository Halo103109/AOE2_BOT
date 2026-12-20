# 封港解除后的可逆产能和经济变化对照

[诊断脚本](../tools/sim_port_recovery.py) · [单元测试](../tests/test_sim_port_recovery.py) · [上游海岸链基准](sim-coast-chain.md) · [封港与出港核验](sim-dock-blockade.md)

本诊断复用上游 `tools.sim_coast_chain` 的公开合成规则（`Rules.load()` / `sim/reference.json`）、真实控制器（`DefenderPolicy` / `AttackerPolicy`）、同初始快照分叉机制与裁判汇总，在离线 Python 3.11+ 标准库环境下外挂只读逐拍探针 `PortProbe`，**不改动物理内核、策略或场景参数**，用于量化区分封港解除前后的可逆产能、经济变化与出口受阻原因。

> 所有数值均属于**离线研究代理（待实机校准）**，不代表实机强度或胜率结论。

## 与上游 `tools.sim_coast_chain` 的核对边界与补齐项

上游 `ChainReferee` 已统计敌方封锁期完工阻塞时长 `sealed_stalled_s`、其他阻塞时长 `other_stalled_s`、泊位拥堵时长 `berths_congested_s`、封锁阻塞船释放数及释放后离港/20 秒存活窗，但仍缺少以下精细归因与同时刻对照：

1. **三类受阻原因拆分**：
   - **码头自己拥堵（`wait_total_s.self`）**：队首已完工且非人口受限时，全部四向相邻水泊位仅被己方/盟友无占地单位占据。
   - **遭拦截（`intercepted` / `intercepted_total`）**：船只已通过 `trained` 事件实际下水，但在驶离生产船坞 `exit_radius`（5.5 格）前受到敌方有效伤害（`damage > 0`）。
   - **实际丧失出口（`wait_total_s.sealed` + `jobs.lost`）**：队首已完工且非人口受限时，全部泊位仅被敌方单位占据；或码头被毁导致已付款队列 `interrupted` 损失。
2. **无法可靠归因的数据显式标明（`unattributable`）**：
   - `mixed_wait`：泊位同时被己方/盟友与敌方单位混占，无法单归为己方拥堵或敌方封锁。
   - `unexplained_wait`：仍有空泊位且未卡人口上限，但队首仍未出港。
   - `queue_fifo_mismatch`：事件重构的 FIFO 队列长度与引擎活队列长度不一致。
   - `survival_censored`：`post` 窗口内下水的船只临近终局，不足完整 `survival_s`（20 秒）存活观测窗。
   - `no_recovery_observed`：发生过 `sealed` 等待，但终局前既未解封出港也未换口出船，无法建立释放后对比锚点。
   - 人口上限阻塞单列 `wait_total_s.pop`，不混入拥堵或封锁。
3. **按席位事件而非坐标写死**：码头、主/备用港区分、已付款队列（`queued` / `trained` / `cancelled` / `interrupted`）、船只归属、伤害与死亡全部由 `World.events` 与席位同盟关系重构，脚本内不含地图坐标常量。
4. **同快照、同时刻、同窗口对照**：`baseline`、`port_switch` 与零事件对照 `no_blockade` 从同一 `World` 快照分叉；`no_blockade` 分别在 `baseline` 与 `port_switch` 的恢复锚点 `anchor` 上输出精确同拍 `at_anchor` 快照与 `[anchor-30s, anchor)` / `[anchor, anchor+30s)` 窗口，并记录事件流相对 `no_blockade` 首次分叉时刻 `control_diverges_s`。
5. **上游原轨迹逐字节复核**：每局将 `trace_run` 产出的上游摘要哈希与未改动的 `tools.sim_coast_chain.run_chain(...)` 摘要逐字节核对（含 `trace_sha256`、`final_checksum`、`accounting_ok` 与 `rejected`），并交叉核验 `sealed_stalled_s` 与 `other_stalled_s`。

## Seed 41 原同配置镜像与零事件对照

固定上游默认配置：`hz = 4`、`limit_s = 250.0`、`interval_s = 1.0`、`exit_radius = 5.5`、`survival_s = 20.0`、`window_s = 30.0`、规则指纹 `f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4`、席位 `defender = 7` / `attacker = 2`。资源向量顺序均为 `[食物, 木材, 黄金, 石料]`。

- **6 / 6 局**（3 变体 × `reverse=False/True`）：`all_upstream_match = true`、`all_accounting_ok = true`、`all_cross_checked = true`、`all_jobs_balanced = true`、`rejected_total = 0`。
- **3 / 3 镜像对**（`41/baseline`、`41/port_switch`、`41/no_blockade`）全部诊断视图（`views`）逐字段一致（`mirror_views_equal` 全 `true`），`pairs_sha256 = 2aa5dee64704620c3b9fb1c095d56e5af5f3e451b47b1b446d391cef584fa32a`。
- **原轨迹指纹（与上游 `run_chain` 逐字节一致）**：
  - `reverse=False`：`baseline` `trace_sha256 = 4f85713e…9577046`、`port_switch` `cf127623…e403d78`、`no_blockade` `656f1f49…5ab214b9`。
  - `reverse=True`：`baseline` `trace_sha256 = 25c6bd4e…c103437`、`port_switch` `4cc4f7f5…0c7cd84`、`no_blockade` `ccabca4b…723b794`。

### 1. 释放前后关键时间点、队列延续与三类受阻统计（Seed 41）

| 指标 | `baseline`（解封） | `no_blockade`（@107.75s） | `port_switch`（换口） | `no_blockade`（@186.0s） | `no_alt_cove`（无备用湾负例） |
|---|---:|---:|---:|---:|---:|
| 相对无事件首次分叉 `control_diverges_s` | 43.0s | — | 43.0s | — | —（异地形） |
| 敌方封锁等待 `first..last`（总时长） | 90.0..107.5s（17.75s） | 无（0.0s） | 90.0..227.75s（138.0s） | 无（0.0s） | 90.0..250.0s（160.25s） |
| 己方拥堵 / 混合 / 人口 / 未解释等待 | 全 0.0s | 全 0.0s | 全 0.0s | 全 0.0s | 全 0.0s |
| 恢复锚点 `recovery_s`（模式 / 上游模式） | 107.75s（`unblock` / `unblock`） | 无（`none`） | 186.0s（`port_switch` / `both`） | 无（`none`） | 无（`none`） |
| 锚点后首个新排队 `first_queued_s` | 108.0s | 135.0s | 225.0s | `null` | — |
| 锚点后首个下水 `first_launch_s` | 107.75s | 135.0s | 186.0s | 225.0s | — |
| 锚点后首个离港 `first_exit_s` | 136.25s | 137.5s | 190.0s | 227.5s | — |
| 锚点后首个有效伤害 `first_effective_damage_s` | 108.5s | `null` | 201.0s | `null` | — |
| 锚点后首次承伤 `first_damage_taken_s` | `null` | `null` | `null` | `null` | — |
| 全程遭拦截 / `post` 窗遭拦截 | 1 / 0 | 0 / 0 | 1 / 0 | 0 / 0 | 1 / — |
| 队列结账：下水 / 跳过 / 损失 / 在队 | 5 / 0 / 0 / 1 | 5 / 0 / 0 / 1 | 3 / 0 / 0 / 2 | 5 / 0 / 0 / 1 | 1 / 0 / 0 / 2 |
| 跨锚点延续已付款队列（总 / 下水 / 仍在队） | 2（2 / 0） | 2（2 / 0） | 3（2 / 1） | 2（1 / 1） | 0（无锚点） |
| 队列已付 / 退款 / 平衡 | `[0,540,180,0]` / 0 / `true` | `[0,540,180,0]` / 0 / `true` | `[0,450,150,0]` / 0 / `true` | `[0,540,180,0]` / 0 / `true` | `[0,270,90,0]` / 0 / `true` |
| 无法可靠归因标记 `unattributable` | `[]` | `[]` | `[]` | `[]` | `["no_recovery_observed"]` |

### 2. 同一时刻与同一 30 秒窗口的产能及经济变化对照（Seed 41）

| 对比组 | 切片 | 排队 / 下水 / 离港 | 20s 存活窗（存活/可观测/截断） | `damage_dealt` | 交付增量 `delivered` | 总支出增量 `spent` | 队列实付 `queued_paid` |
|---|---|---:|---:|---:|---|---|---|
| `baseline` vs `no_blockade`（锚点 107.75s） | `pre` `[77.75, 107.75)` | 0/0/0 vs 1/1/1 | 0/0/0 vs 1/1/0 | 0 vs 0 | `[0,30,10,0]` vs `[0,30,10,0]` | `[0,0,0,0]` vs `[0,90,30,0]` | `[0,0,0,0]` vs `[0,90,30,0]` |
| `baseline` vs `no_blockade`（锚点 107.75s） | `post` `[107.75, 137.75)` | 1/1/1 vs 1/1/1 | 1/1/0 vs 1/1/0 | 60.0 vs 0 | `[0,30,10,0]` vs `[0,30,10,0]` | `[0,90,30,0]` vs `[0,90,30,0]` | `[0,90,30,0]` vs `[0,90,30,0]` |
| `port_switch` vs `no_blockade`（锚点 186.0s） | `pre` `[156.0, 186.0)` | 0/0/0 vs 1/1/1 | 0/0/0 vs 1/1/0 | 0 vs 0 | `[0,30,10,0]` vs `[0,30,10,0]` | `[0,0,0,0]` vs `[0,90,30,0]` | `[0,0,0,0]` vs `[0,90,30,0]` |
| `port_switch` vs `no_blockade`（锚点 186.0s） | `post` `[186.0, 216.0)` | 0/1/1 vs 0/0/0 | 1/1/0 vs 0/0/0 | 50.0 vs 0 | `[0,30,20,0]` vs `[0,30,10,0]` | `[0,0,0,0]` vs `[0,0,0,0]` | `[0,0,0,0]` vs `[0,0,0,0]` |

**精确同拍与终局经济对账（Seed 41）**：

- **锚点 `107.75s`（`baseline` vs `no_blockade`）**：累计交付完全相同（`[0, 90, 30, 0]`）；`baseline` 仅因封港顶满 2 格队列而少排队 1 艘（`queued = 3 vs 4`，`spent = [0, 270, 90, 0] vs [0, 360, 120, 0]`），库存相应多留 1 艘船价（`stock = [0, 200, 80, 0] vs [0, 110, 50, 0]`）。解封后 0.25 秒（`108.0s`）即补排第 4 艘，到 `250.0s` 终局时两者库存 `[0, 80, 50, 0]`、累计交付 `[0, 240, 90, 0]`、累计支出 `[0, 540, 180, 0]` 与总下水 `5` 艘（在队 `1` 艘）**完全一致**——表现为**可逆产能延迟**（下水相位平移约 `+17.75s`，未产生永久经济损失）。
- **锚点 `186.0s`（`port_switch` vs `no_blockade`）**：备用港耗费 `150` 木并抽调采金村民建港，使 `port_switch` 在 `186.0s` 时累计交付已落后 `20` 黄金（`[0, 180, 40, 0] vs [0, 180, 60, 0]`），已下水落后 `2` 艘（`2 vs 4`）。到 `250.0s` 终局仍存在**不可逆切换代价**：交付 `[0, 240, 70, 0]`（`-20` 金）、支出 `[0, 600, 150, 0]`（含 150 木新港）、库存 `[0, 20, 60, 0]`、仅下水 `3` 艘（另 `2` 艘仍在队，其中主港第 3 艘在 46.0s 付款后跨锚点持续未出港）。
- **封港前拦截对照**：在 `baseline`、`port_switch` 与 `no_alt_cove` 中，第 1 艘于 `45.0s` 下水的 `galley` 在防守方压向港湾途中于 `51.25s` 遭拦截承伤、未离港并于 `70.75s` 沉没（`intercepted_total = 1`）；而 `no_blockade` 同船于 `49.25s` 顺利离港（`intercepted_total = 0`）。
- **无备用湾负例（`no_alt_cove`）**：无合法备用岸线时主港持续封锁 `160.25s`，交付未受损（`[0, 240, 90, 0]`）但支出停在 `[0, 270, 90, 0]`（库存积压至 `[0, 350, 140, 0]`），`rejected = 0`、`accounting_ok = true`、镜像完全一致，明确标为 `no_recovery_observed`。

## 多种子稳健性（5 种子 × 2 镜像 × 3 变体 = 30 局）

使用上游同组 5 种子（`29, 41, 53, 67, 79`）与双镜像复跑：

- **30 / 30 局** `all_upstream_match = true`、`all_accounting_ok = true`、`all_cross_checked = true`、`all_jobs_balanced = true`、`rejected_total = 0`。
- **15 / 15 镜像对**全部视图一致（0 镜像差异），`pairs_sha256 = f841fa476ac01363f7f3e2019dd466035971fd16f57c9ccb5d85f6d655b5e369`。

| 种子 | `baseline` 封锁时长 / 锚点 | `baseline` 锚点后排队 / 离港 / 首有效伤害 | `baseline` 全程 / `post` 拦截 | `port_switch` 封锁时长 / 锚点 | `port_switch` 首有效伤害 / 终局下水 | 终局交付（`base` / `ps` / `ctrl`） |
|---:|---|---|---:|---|---|---|
| 29 | 17.75s / 107.75s | 108.0s / 136.5s / 108.5s | 1 / 0 | 141.0s / 186.0s | 204.0s / 3 | 90G / 70G / 90G |
| 41 | 17.75s / 107.75s | 108.0s / 136.25s / 108.5s | 1 / 0 | 138.0s / 186.0s | 201.0s / 3 | 90G / 70G / 90G |
| 53 | 19.0s / 109.0s | 109.0s / 136.75s / 109.5s | 1 / 0 | 141.0s / 186.0s | 201.0s / 3 | 90G / 70G / 90G |
| 67 | 18.5s / 108.5s | 109.0s / 138.5s / 109.5s | 1 / 0 | 141.0s / 186.0s | 201.0s / 3 | 90G / 70G / 90G |
| 79 | 19.0s / 109.0s | 109.0s / 139.5s / 109.5s | **2 / 1** | 144.0s / 186.0s | 201.0s / 3 | 90G / 70G / 90G |

- 所有 5 个种子的 `baseline` 终局交付（`[0, 240, 90, 0]`）、支出（`[0, 540, 180, 0]`）与总下水（`5` 艘）均与 `no_blockade` 一致；`port_switch` 均呈现 `-20` 金交付损失与终局 `3` 艘下水。
- **种子 79 检出真实的解封后港内拦截**：`baseline` 解封船于 `109.0s` 下水、`109.5s` 造成有效伤害，但在驶出 `5.5` 格离港半径（`139.5s`）前于 `135.5s` 受到敌方火力命中（`post.intercepted = 1`，`intercepted_total = 2`），虽最终存活离港，但上游 `sim_coast_chain` 的 `exited/survived` 指标未能区分此项。

## 最小港湾反例夹具核验（`tests/test_sim_port_recovery.py`）

除真实上游复跑外，单元测试以最小可控港湾夹具（含镜像）独立验证三类原因和账目边界：

| 用例 | 构造条件 | 核验结论 |
|---|---|---|
| `test_lost_exit_then_unblock_counts_carried_paid_job` | 2 艘敌船封泊，55s 撤离（双镜像） | `recovery_mode = unblock`，`sealed > 0`、`self = 0`，跨锚点延续已付款船 `1/1`，无拦截，队列平衡 |
| `test_own_congestion_is_not_a_lost_exit` | 2 艘己方战船停在泊位（双镜像） | `self > 30s`、`sealed = 0`，`recovery = (None, "none")`，不误报为丧失出口 |
| `test_reopened_berth_under_fire_is_interception` | 敌船 55s 退离泊位、62s 原地 `guard` 封火（双镜像） | 船下水后未离港即遭火力命中：`post.intercepted = 1`、`exited = 0`、`first_damage_taken_s` 非空 |
| `test_mixed_berths_are_flagged_unattributable` | 1 敌船 + 1 己船分占 2 泊位 | 计入 `wait_total_s.mixed`，`unattributable` 明确标出 `mixed_wait` |
| `test_cancelled_and_destroyed_dock_jobs_reconcile` | 封锁态排队 3 船、取消 1 船、60s 击毁码头 | `skipped = 1` 全额退 `[0,90,30,0]`、`lost = 2`、`balanced = true`、`unattributable` 标出 `no_recovery_observed` |
| `test_cli_raw_refuses_existing_path_and_writes_new_file` | `--raw` 指向已有路径 | 以退出码 2 拒绝且不覆盖原文件；新路径写入有效 JSON 样本 |

## 复现命令

全部命令在仓库根目录单进程离线运行；原始逐拍样本统一写入被 `.gitignore` 忽略的 `build/` 下尚不存在的路径：

```bash
# 1. 单元测试（含反例夹具、Seed 41 双镜像上游复核、no_alt_cove 负例与 CLI 保护）
python3 -E -S -B -m unittest tests.test_sim_port_recovery -v

# 2. Seed 41 双镜像对照（原始样本写入忽略目录）
python3 -E -S -B -m tools.sim_port_recovery --seeds 41 --mirror --raw build/port-recovery/seed41_raw.json

# 3. 5 种子双镜像对照（29, 41, 53, 67, 79）
python3 -E -S -B -m tools.sim_port_recovery --seeds 29,41,53,67,79 --mirror --raw build/port-recovery/seeds5_raw.json
```

## 已知局限

- 仅基于上游固定 72×36 港湾场景与 `sim/reference.json` 公开合成规则，未覆盖其他地图族、多码头并发拥堵或陆海联合作战。
- `port_switch` 中备用港先于 `186.0s` 下水（选作恢复锚点），主港随后在约 `228–234s` 因备用港战船反打而顺带解封（上游记为 `both`），该次主港解封落在默认 30 秒 `post` 窗口 `[186, 216)` 之外，仍可从 `last_sealed_wait_s` 与 `jobs.launched` 观察到。
- `intercepted` 定义为下水后、驶离 `exit_radius`（5.5 格）前受到任一敌方有效伤害，不包含离港后在航道上的交火；若出口半径或船坞几何变化，拦截计数会相应变化。
- 经济对比依赖真实 `World` 每拍 `stock`/`delivered`/`spent` 快照；若 `--window-s` 跨出 `[0, end_tick]`，经济增量自动截断到有效拍范围。
