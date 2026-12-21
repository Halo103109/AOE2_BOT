# 承诺营地与实际交付断层核查

[诊断脚本](../tools/sim_unused_camps.py) · [合成单测](../tests/test_sim_unused_camps.py) · [营地生命周期基线](../tools/sim_camp_lifetime.py) · [基线说明](sim-camp-lifetime.md) · [公开验收场景](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/acceptance.py) · [交货与局部通道](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/dropoff.py)

本工具在**不修改 `Governor` / `IslandGovernor`、不改选址策略、不改模拟器内核**的前提下，复用 [`tools/sim_camp_lifetime.py`](../tools/sim_camp_lifetime.py) 的 `CampLifetimeTracker` 与真实 `world.events` 事件流，只读采集已建成但零交付营地的缺口证据。所有数据均基于仓库内置公开规则 [`sim/standard.json`](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/standard.json) 与综合开局 [`sim/combined.json`](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/combined.json) 及本机 Python 3.11+ 标准库离线复现，仅反映离线模拟器行为，不代表实机强度。

## 只读观测与归因口径

1. **零扰动与基线一致性**：`UnusedCampTracker` 仅在决策下单前（`before_issue`）、步进前（`before_step`）与事件推进后（`observe`）做只读读取，不调用 `world._refresh()`，不改动 `world._dirty`、`world.routes` 或 `world.passage`。开启 `--verify-parity` 时会独立重跑同配置未插桩基线（`sim.run.run`），逐比特核对 `initial_checksum`、`final_checksum`、`tick`、`status` 与 `digest(world.events)`。
2. **五维证据采集**：对每座营地（`lumber_camp` / `mining_camp`）围绕 `service_radius = camp_distance`（综合开局为 `5.0` 格）与 `context_radius = max(camp_distance + 3.0, 8.0)` 记录：
   - **建造时资源与工人主张**：下单前快照记录建造者原命令、周边可见/真实资源余量、本席与他席主张人数，以及建造者是否为该资源唯一主张者；
   - **近端可替代仓库**：列举本席已完工的可收货陆地仓库（含 `town_center` 及既有同类型营地），比较资源点中心与工人实际返程/交付站位到新营地及替代仓库的 `separation` 与已知路径距离；
   - **完成后相邻可见资源与实际交付点**：记录完工拍可见非空资源、完工后建造者首条新命令与首次交付、本席后续采集主张、服务区内资源流向各实际交付仓库的次数/总量/站位距离，以及盟友或敌席的采集与局末余量；
   - **死亡、摧毁、不可达或僵持**：记录营地被毁时刻、物理可达性、本地工人死亡/入城避难/`blocked`/跨障滞留、连续原地 `sidestep` 僵持（同工人连续 `>= 3` 次相邻位移 `< 0.25` 格）及交付前改派；
   - **时间不足**：对照完工后存续窗口 `lifespan_s` 与 `min_post_window_s`（默认 `30.0s`）。
3. **严格证据归因与 `unknown` 回退**：仅当上述可观测判据满足明确条件时才标为 `confidence = "observed_trace"`，否则一律标为 `gap_cause = "unknown"`（`confidence = "unknown"`），同时原样保留已观测到的 `contributing_factors`，绝不用推测充当实锤。

## 目标两局复核（`sim.acceptance.skirmishes(4200)`，seed 17，正向）

- 公开规则指纹（`sim/standard.json`）：`24ddde3f958eca968e93975b2f2f37be3dfd255d7c7562459f721c00cb6d9583`
- 综合开局摘要（`sim/combined.json`）：`d536ca1564b378468a8ea1cb14224ecc1826b6bacf3e6db9d5f5483edd61cddb`
- 完整诊断文件已保留至本机忽略目录 `build/unused-camps-seed17-v2.json`（逐拍 `sample_ticks=1`，单进程总耗时 `348.144s`，含正向、独立基线一致性核验与镜像核验）。

### 1. 覆蓋、未使用数、末态/事件一致性与镜像核对

| 对局（`skirmishes(4200)`） | 结局 / 结束时刻 | 建成营地（首营 / 后续 / 未完工地基） | 无交付营地（首营 / 后续） | 账目对账 | 未插桩基线一致（末态 + `events_digest`） | 正反镜像一致（`gap` / `lifetime` 差异） |
|---|---|---:|---:|:---:|:---:|:---:|
| 第 2 局 `coast_112:s17`（海岸 `1,1,2`） | `timeout` / `8400` 拍（`4200.0s`） | `25`（`6 / 19 / 0`） | **`2`**（`1 / 1`，均为 `mining_camp`） | `True` | **`True`**（`final=dddcf083…`，`events=05f5bebb…`） | **`True`**（`0 / 0`） |
| 第 4 局 `ffa3_open:s17`（三人混战） | `win` 席 3 / `5329` 拍（`2664.5s`） | `20`（`6 / 14 / 0`） | **`1`**（`0 / 1`，为 `mining_camp`） | `True` | **`True`**（`final=2308e4b1…`，`events=ac240549…`） | **`True`**（`0 / 0`） |
| **合计（2 局）** | — | **`45`**（`12 / 33 / 0`） | **`3`**（`1 / 2`，`unknown=0`） | **`2/2`** | **`2/2`** | **`2/2`** |

完整校验摘要：
- `coast_112:s17`：`initial_checksum = 84e1020669fff399bf1d83f12057a6c2147a4c220c2fe1c8e95500a3865d29bb`，`final_checksum = dddcf083ed729ceca500fa459d1714d2b24c70de2fa7864f43129eab1578c187`，`events_digest = 05f5bebbad496113612b9fe0edb4ce1e71233a9466ddd3a999da1c7a9abe4e6d`。
- `ffa3_open:s17`：`initial_checksum = 49b5319d89195cd6d48c84c8e0c9795ec2977cbb471e1b9e109d847518484ed1`，`final_checksum = 2308e4b16f789b77324aa15141c71a3f0d7c4fa08fe2b2f2385620a86f614727`，`events_digest = ac240549610d630d8a4728c3930f2c67f2467f3696a90787c44342078d3e1eaf`。

### 2. 三座无交付营地逐座取证

| 对局 | 营地 | 坐标 | 开建 / 完工 / 存续 | 确认主因（`gap_cause`） | 关键实测证据（全部来自真实 trace 与只读状态） |
|---|---|---|---|---|---|
| `coast_112:s17` | 席 2 `mining_camp #1`（`8589934627`） | `[58.0, 12.0]` | `1608` / `1685`（`842.5s`） / 存活 `2291.5s`（`3134.0s` 战毁） | `alternative_depot_preferred` | **城镇中心吸收全部交付**：服务区唯一可见金矿 `-18`（`[55.5, 12.5]`，距营地 `2.55`，完工余量 `504`）本席完工后共完成 **55 次交付（494 金）直至采尽**，**55/55 全部交给 `town_center` `[52.0, 15.0]`**（其中 `52` 次为零步行即时交货），实际交货站位到 `town_center` 均距 `0.474` 格，远近于到本营地的 `2.757` 格。建造者 `8589934626` 完工次拍即改派采食物 `-14`。 |
| `coast_112:s17` | 席 2 `mining_camp #4`（`8589934661`） | `[10.0, 4.0]` | `3588` / `3662`（`1831.0s`） / 存活 `2369.0s`（至终局） | `worker_death_or_disruption` | **唯一主张者转建改派 + 完工后两次本席主张分别改派与原地 `sidestep` 僵持 + 盟友采尽**：开建前（`t=3588`）建造者 `8589934613` 是本席在远端盟友区金矿 `-90`（`[8.5, 4.5]`，距席 2 城镇中心 `43.42` 格，已有 3 名席 1 盟友开采）上的**唯一主张者**；完工后 `t=3666` 建造者被改派伐木 `-56`（交付至 `lumber_camp #3`）。完工后席 2 对服务区金矿（`-89/-90/-86`，距营地 `1.58–2.12` 格）仅产生 **2 次采集主张**：工人 `8589934620`（`t=3720`）在抵达前 6 拍即改派农田（`t=3726`）；工人 `8589934594`（`t=3786`）行至 `-90` 边缘 `(8.243, 5.495)` 后触发 **19 次原地 `sidestep` 僵持**直至 `t=3912` 被改派 `move`，未能交付。随后盟友席 1 将 `-90/-89/-86` 共采走 **197 次交付（1,970 金）**至席 1 营地并全部采尽（终局余量均为 `0`）。 |
| `ffa3_open:s17` | 席 1 `mining_camp #3`（`4294967360`） | `[6.0, 39.0]` | `2628` / `2704`（`1352.0s`） / 存活 `1312.5s`（至终局） | `alternative_depot_preferred` | **城镇中心吸收全部交付**：开建前石矿 `-9`（`[10.5, 39.5]`，余量 `1723`）因距离既有两座 `mining_camp`（`[13, 29]`、`[19, 33]`）均 `>= 5` 格而触发补建（策略仅检查 `by_type["mining_camp"]`，不计 `town_center` `[16.0, 37.0]`）；新营地落于 `-9` 西侧 `[6.0, 39.0]`（距 `-9` `4.528` 格，中心分离度 `3.25` 对 `town_center` `3.286`）。实际采石工人 `4294967361` 从东侧靠近 `-9` 并站于 `(11.37–11.77, 38.85–38.91)`，其返程起点到 `town_center` 均距 `2.047` 格，远近于到本营地的 `4.453` 格，导致完工后 **6/6 次交付（60 石）全部交给 `town_center`**，建造者 `4294967311` 完工后亦改派伐木 `-6` 并于后续阵亡。 |

> 以上三例均未出现时间不足（存续 `1312.5s–2369.0s`）、未出现营地与相邻资源物理隔断（完工时 `camp_physically_reachable = True`），也未出现施工期内资源枯竭。

## 真实反例与跨种子对照

### 1. 同局正常交付反例（已使用营地对比）

同一批保存于 `build/unused-camps-seed17-v2.json` 的 `used_camps_detail` 提供了直接几何对照：
- **海岸 `coast_112:s17` 三席首座 `mining_camp` 对比**：
  - 席 1 `#1`（`4294967326`，`[19.0, 11.0]`）与席 3 `#1`（`12884901924`，`[85.0, 11.0]`）均紧贴近基地金矿（`dist_to_camp = 1.581`，`camp_separation_from_node = 0.25` 显著小于 `town_center` 的 `1.331`），分别收获 **131** 次与 **56** 次交付（其中服务区金矿贡献 `51/51` 与 `45/53` 次交付）；
  - 唯独席 2 `#1`（`8589934627`，`[58.0, 12.0]`）落点被推远一格至金矿外侧（`dist_to_camp = 2.550`，`camp_separation = 1.25` 逼近 `town_center` 的 `1.331`），结果 55/55 交付全部流回 `town_center`。
- **混战 `ffa3_open:s17` 席 2 `#1` 反例**：
  - 席 2 `#1`（`8589934632`，`[44.0, 48.0]`）虽与近矿 `-16` 中心分离度同为 `3.25`（`-16` 另有 32 次交付回 `town_center`），但服务区内另一矿点 `-17`（`[48.5, 47.5]`）到 `town_center` 分离度达 `5.25`，因此该营地仍收获 **39** 次有效交付；
  - 反观席 1 `#3`（`4294967360`，`[6.0, 39.0]`）服务区仅有单一石矿 `-9`，工人站位全面偏向 `town_center`，故零交付。

### 2. 跨场景与跨种子对照（seed 19，1800s，镜像一致）

使用同套公开 `sim/standard.json` + `sim/combined.json` 跑 `open_1v1` 与 `ffa3_open`（seed 19，1800s，`sample_ticks=6`，`--mirror`，结果保存至 `build/unused-camps-seed19-check.json`，总耗时 `55.7s`）：
- **`open_1v1:s19`（零无交付反例）**：共建成 `11` 座营地（`4` 首营 + `7` 后续营地），**`0` 座无交付**，账目通过，正反镜像完全一致（`gap_diff_count=0`, `lifetime_diff_count=0`）。
- **`ffa3_open:s19`（首营选址超出 `camp_distance` 反例）**：共建成 `14` 座营地（`6` 首营 + `8` 后续营地），其中 `1` 座无交付——席 1 `mining_camp #1`（`4294967327`，`[22.0, 39.0]`，存续 `1011.0s`）。因首营选址不受 `dist(p, desired) < camp_distance` 约束，其最近金矿 `-7`（`[19.5, 34.5]`）距离营地达 `5.148` 格（超出 `5.0` 格，分离度 `3.558` 对 `town_center` `1.331`），完工后 `-7` 的 **44 次交付全部归 `town_center`**（`gap_cause = "alternative_depot_preferred"`），账目与镜像均完全一致（`0 / 0`）。

## 可重跑命令与已知限制

```bash
# 1. 快速离线合成单测（10 项，约 3.5s，覆盖全部分支、unknown 回退、只读不变量、镜像与独占写入）
python3 -m unittest -v tests.test_sim_unused_camps

# 2. 目标两局完整诊断（seed 17, 4200s, 逐拍精确 + 未插桩基线一致性 + 镜像核验 + 已用营地对照，单进程约 5.8 分钟）
python3 -m tools.sim_unused_camps \
  --cases coast_112 ffa3_open --seeds 17 --seconds 4200 --sample-ticks 1 \
  --rules sim/standard.json --openings sim/combined.json \
  --mirror --verify-parity --include-used-camps \
  --output build/unused-camps-seed17-rerun.json

# 3. 跨场景/跨种子有界对照（seed 19, 1800s, 采样 6 拍 + 镜像，单进程约 56s）
python3 -m tools.sim_unused_camps \
  --cases open_1v1 ffa3_open --seeds 19 --seconds 1800 --sample-ticks 6 \
  --rules sim/standard.json --openings sim/combined.json \
  --mirror --output build/unused-camps-seed19-rerun.json
```

**已知限制**：
- 本工具只读采集现有控制器与引擎的缺口证据，不修改 `Governor` 选址或交付逻辑，也不修改引擎寻路与碰撞。
- `--output` 经由 [`tools/sim_output.py`](../tools/sim_output.py) 独占创建，拒绝覆盖已有文件及悬空符号链接。
- 诊断结论仅针对公开离线合成规则（`sim/standard.json` + `sim/combined.json`）下的模拟行为，不宣称任何实机强度或对局策略收益。
