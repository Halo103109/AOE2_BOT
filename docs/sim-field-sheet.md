# 经济实机校准试次表与校验工具

[工具脚本](../tools/sim_field_sheet.py) · [合成边界单测](../tests/test_sim_field_sheet.py) · [工种与数值说明](sim-work.md) · [诱敌校准参考](sim-calibration.md) · [移动靶校准参考](sim-shot-calibration.md)

**当前实机样本为 0，经济校准状态为 `未校准 (uncalibrated)`。** 本工具仅依赖 Python 3.11+ 标准库，完全离线运行，不读取游戏目录或未发布文件，不启动游戏，不把模拟器输出或单测合成数据当作实机证据。

## 覆盖的成对工种（默认 11 对 / 22 试次每轮）

每对试次由同一 `pair_id` 下的 `control` 与 `variant` 组成，便于用少量真实自定义对局隔离单项变量：

| `work_type` | 对照编号 | 成对内容 |
|---|---|---|
| `deep_fish` | `DF` | 渔船深海：近码头（4 格往返）vs 远码头（10 格往返），分离采集与航行耗时 |
| `shore_fish_ship` | `SFS` | 渔船同距对照：深海 vs 近岸 |
| `shore_fish_villager` | `SFV` | 近岸跨工种对照：渔船近岸 vs 村民岸鱼 |
| `fishing_ship_tech` | `FT1`、`FT2` | 渔船两阶段科技：无科技 vs 钓线；钓线 vs 钓线+刺网 |
| `civ_control` | `CIV_JP`、`CIV_DR` | 普通与文明对照：普通 vs 日本（深海工速）；普通 vs 达罗毗荼（深海载量） |
| `farm` | `FARM` | 农田新建与首趟采交：普通村民 vs 斯拉夫村民 |
| `fish_trap` | `TRAP` | 鱼陷阱新建与首趟采交：普通渔船 vs 马来渔船 |
| `gather_then_dropoff` | `GTD_SEA`、`GTD_LAND` | 采集后交付：海上渔船与陆上村民各做短/长往返对照，核验入库仅发生在首次到账时刻 |

默认每类工种至少需要 `2` 个完整实机有效对（`--min-pairs 2`）。单轮 `--replicates 1` 仅作试填排查，汇总会明确标注 `未校准 (uncalibrated)`；完整实机采集建议生成 `--replicates 2` 或更多轮次。

## 直接可执行的命令

以下操作只读写当前指定的本地输出目录，默认拒绝覆盖已有文件（需覆盖时显式传 `--overwrite`）。Windows PowerShell 可将 `python3` 替换为 `py -3.11`。

```bash
# 1. 生成只填计划、不预填任何实测值的空白模板（支持 CSV 或 JSON）
python3 -E -S -B -m tools.sim_field_sheet plan build/field-sheet/pilot.csv --replicates 2
python3 -E -S -B -m tools.sim_field_sheet plan build/field-sheet/pilot.json --replicates 2

# 仅生成部分工种的模板（示例：渔船两阶段科技与鱼陷阱）
python3 -E -S -B -m tools.sim_field_sheet plan build/field-sheet/water-subset.csv --replicates 2 --work-types fishing_ship_tech,fish_trap

# 2. 校验格式、重复、缺失、时序与来源隔离（有错误时返回退出码 1）
python3 -E -S -B -m tools.sim_field_sheet check build/field-sheet/pilot.csv

# 3. 汇总成对指标与样本充分性（支持 JSON 或 CSV 输出）
python3 -E -S -B -m tools.sim_field_sheet summary build/field-sheet/pilot.csv
python3 -E -S -B -m tools.sim_field_sheet summary build/field-sheet/pilot.csv --format csv --output build/field-sheet/summary.csv

# 4. 运行纯合成离线边界单测
python3 -E -S -B -m unittest tests.test_sim_field_sheet -v
```

## 填写约定

### 固定计划列与空白实测列

- 计划列（`schema_version` 至 `plan_note`）由 `plan` 生成，记录期间不要修改或重排；
- 实测列（`status` 至 `notes`）在模板中全部留空（CSV 为空串，JSON 为 `null`），工具不会预填任何实测数字。

### 必录的观测维度

| 字段 | 说明 |
|---|---|
| `status` | 区分 5 种状态：`unmeasured`（或留空，未测）、`ok`（完成交付）、`blocked`（受阻）、`ship_lost`（丢船/单位损毁）、`true_zero`（真实零） |
| `evidence_source`、`evidence_ref` | 仅 `live_game` 计入实机校准样本；`sim` 与 `synthetic` 永远不会计入实机校准。同一场实机录像记录多个试次时可共用 `evidence_ref`，但 `(evidence_ref, initial_time_ms)` 不可重复 |
| `game_version`、`observed_civ` | 实际游戏版本（如 `DE-188329`）与当局文明。同一 `pair_id` 两臂必须同版本；若计划文明非 `generic`，实测文明须与计划一致 |
| `timebase` | 测量时基：`game_ms`（游戏内时钟毫秒）、`real_ms_1x`（1.0 倍速录屏毫秒）、`real_ms_1_7x`（1.7 倍速标准联机录屏毫秒）；`sim_tick_ms` 仅限 `sim`，禁止用于 `live_game`。同一 `pair_id` 两臂须同一时基 |
| `initial_time_ms`、`initial_stock`、`initial_node_amount` | 试次起始时刻、起始资源库存、资源点初始储量（不可见可填 `-`） |
| `first_work_ms`、`full_load_ms`、`return_start_ms`、`first_dropoff_ms` | 分开记录首次开工、满载、开始回程、首次到账四个时刻（非负整数毫秒；未发生且状态允许时填 `-`） |
| `carry_load`、`delivered_amount` | 本趟实际载量与首次到账库存增量，分开记录 |
| `round_trip_tiles` | 实测往返距离（格，非负实数） |

### 状态区分规则

| 状态 | 含义 | 填写要求与校验规则 |
|---|---|---|
| `unmeasured` / 留空 | 未测 | 除可选 `notes` 外其余实测列必须留空 |
| `ok` | 完成一次完整采交 | 四个时刻全为整数且满足 `initial_time_ms <= first_work_ms < full_load_ms <= return_start_ms <= first_dropoff_ms`，且 `carry_load > 0`、`delivered_amount > 0` |
| `blocked` | 采集或回程受阻未交付 | 允许记录受阻前的部分时刻（须保持递增），但禁止填写 `first_dropoff_ms` 或正的 `delivered_amount` |
| `ship_lost` | 渔船或工人在交付前损毁 | 允许记录损毁前的部分时刻（须保持递增），禁止填写 `first_dropoff_ms` 或正的 `delivered_amount` |
| `true_zero` | 完整观测下真实产出/到账为零 | 必须显式填写 `delivered_amount = 0` 与非负整数 `carry_load`，`first_dropoff_ms` 填 `-`；若 `carry_load = 0` 则不能填写 `full_load_ms` |

## 校验与未校准判定

- **结构与重复校验**：拦截缺失/多余列、CSV 残行、重复 `trial_id`、重复 `(pair_id, pair_role)`、缺对臂、重复 `(evidence_ref, initial_time_ms)`、非法布尔/小数/负数/NaN。
- **来源隔离**：若 `evidence_source = live_game` 但使用 `sim_tick_ms` 或以 `sim:`/`sim-`/`synthetic:`/`fixture:` 等前缀作为 `evidence_ref`，直接判校验失败。
- **样本与状态结论**：
  - `invalid`：存在任意校验错误（CLI 退出码为 `1`）。
  - `uncalibrated`（`未校准`）：空模板、任一工种缺失、任一工种实机完整对数少于 `--min-pairs`、仍有 `unmeasured` 行，或包含任意 `sim`/`synthetic` 数据。
  - `ready_for_review`：全部 8 类工种均达到 `--min-pairs` 个纯 `live_game` 完整对且无未测行和校验错误；此时 `calibrated` 仍保持 `false`，需人工复核原始录像、地图布置与受阻/丢船比例后再决定是否采纳。
