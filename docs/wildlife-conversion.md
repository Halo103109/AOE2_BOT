# 野生动物真实数据转换与版本绑定

[转换器](../tools/sim_wildlife.py) · [RMS 提取器](../tools/wildlife_rms.py) · [合成与 SIM 读者测试](../tests/test_sim_wildlife.py) · [覆盖核对总览](conversion-coverage.md) · [DAT 严格读入](sim-data.md#dat-严格读入)

> **边界与未验证声明**　本模块仅包含公开转换代码、契约校验与合成测试，不含真实游戏文件或原版数值。所有产出固定声明 `calibrated=false`、`training_eligible=false`，**不宣称完整原版等价**。真实合法安装目录的 DAT 解码、物种 ID 审阅、原版 `.rms` 地图核对与长局实测留由用户/Dot 在合法本机环境独立完成。

## 契约核对

对照 `AOE2_sim` PR #106（主分支 `3eae0434ddac4658a07382aa0c5f1d00f301847d`）的 `sim/wildlife.json`、`sim/wildlife.py`、`sim/converted.py`、`sim/wildlife.md`，以及本仓库现有的 `sim_data.py`、`dat_strict.py`、`conversion_release.py`、`sim_work.py` 与 `export_studio.py`：

- 导出格式严格遵循 `sim.wildlife.v1`，顶层仅允许 `schema`、`label`、`provenance`、`species`、`hunters`、`sources`、`replaces`、`groups`。
- `provenance` 固定输出 `kind="converted"`、`build="<Build>"`（字符串）和 64 位小写十六进制 `rules_sha256`，其值取自目标联合规则加载后的 `Rules.fingerprint`（与 `sim.rules.digest(rules.export())` 一致，不含末尾换行），绝不允许 `illustrative` 混入转换档。
- 严格复用 `sim_data.read_dat()` 与 `dat_strict` 准入链，拒绝未准入、残缺、版本未登记或含未知操作码的 DAT，不绕过现有 188329 锁定来源核对。
- 旧规则（`rules.json`）、旧开局（`openings.json`）、既有档（`catalog-v1`、`work-v1`、`combat-v1`、`live-v1`）与所有冻结研究均保持只读不变，默认不启用野生动物模块。

## 四类字段来源分级

覆盖报告 `wildlife.coverage.json` 对每个物种、猎人、采集与地图字段强制标注以下四类来源之一，并保存原始值与导出值：

| 分级 | 含义 | 典型字段 |
| --- | --- | --- |
| `direct_source` | 合法源文件直接给出的数值 | DAT 的 `hit_points`、`speed`、`line_of_sight`、`reload_time`、`resource_decay`、猎人弓 `max_range`/`reload_time`、无额外攻防类的 `attack`/`armor`、无动态缩放/未建模约束时的 RMS `number_of_objects`/`number_of_groups`/`min_distance_to_players`/`max_distance_to_players`/`group_placement_radius` |
| `provable_derivation` | 由直接数值可证推导、无启发调参 | 多条食物存储项整数求和 `food`、别名与主物种全字段一致时的 `{"as": "<主物种>"}`、采集有效速率 `work_rate * task.work * player_multiplier`、无动态缩放的单只动物 `spread=0`、省略 `number_of_groups` 时的 `repeats=1`、`start_random` 按分支聚合后与导出均匀抽样完全一致（如 `50/50`、`25+25/50` 或聚合为单物种 `100%`）、`rules_sha256` |
| `engine_approximation` | 源数据信息更细，为适配 `sim.wildlife.v1` 做的有界简化 | 近战 `max_range=0` 折叠碰撞半径为 `reach`、存在额外攻击类或远程攻击映射至近战咬击的 `attack`、近/远程护甲不同或存在其他护甲类折叠为单一 `armor`、猎人省略精度/弹道/前摇、物种腐败率与共享 `harvest` 来源不同、RMS 中 `avoid_forest_zone`/`min_distance_group_placement`/按分支聚合后非均匀的 `percent_chance`（在审计中完整保留原始分支、聚合权重与均匀抽样偏差）以及单一 `set_scaling_to_map_size`/`set_scaling_to_player_number` 动态规模在 `sim.wildlife.v1` 中固定导出基准 `count`/`repeats` |
| `unknown` | DAT 未提供、缺少版本匹配补充来源，或缩放/约束冲突无法可证解析 | 缺少补充来源时的 `capture_radius`（驯化）、`flee_distance`（逃跑）、`alarm_radius`（警戒，可选）、`leash`（追击上限），冲突的 `set_scaling_to_map_size`+`set_scaling_to_player_number`、动态缩放 `count` 且缺少散布参数，或缺失地图分布/距离/散布参数 |

### 硬阻断规则（禁止盲填演示值）

以下任一情况均会阻断 `publish` 发布（`--report-only` 返回退出码 `3` 并完整列出阻断项，草稿中保留 `null` 且绝不宣称版本匹配或可训练，绝不回填 `sim/wildlife.json` 的演示参数）：

- 物种 ID 重复绑定、与可游玩科技树目录（`lookup.json`）冲突、跨物种别名链（`A -> B -> C`）、别名与主物种行为/采集来源不一致，或别名 DAT 数值与主物种不同却要求合并为 `{"as": ...}`。
- 必填字段为 `null`/非正数、食物为小数或零、猛兽携带食物存储、被动动物（`herd`/`prey`）具有正攻击力、动物护甲为负（SIM 要求 `armor >= 0`）、碰撞为矩形、猎人男女形态（如 `122`/`216`）参数不一致、工人采集任务缺失或冲突。
- `supplement` 缺失、Build 不一致、`dat_sha256` 不一致，或 `supplement.rules_sha256` **缺失、`null`、空字符串、非法格式或与目标联合规则不匹配**（绝不以目标规则指纹自动填入替代真实绑定；仅允许 `--report-only` 生成明确标示 `version_matched=false`、`publishable=false`、`calibrated=false`、`training_eligible=false` 的独立未发布草稿报告），或来源标记为 `illustrative`。
- **地图不齐或依赖/缩放不可信**：任一必需地形（默认 `open`、`coast`、`islands`）缺少合法来源、同一地形重复定义、RMS 含任何按空白/词法解析的未解析/未授权/畸形/循环/未知 `#include`/`#include_drs`/`#include_xs` 等预处理指令（含普通空格、双空格、制表符 `\t` 与混合空白）、未声明 `if` 条件、非零 `resource_delta`、冲突的 `set_scaling_to_map_size`+`set_scaling_to_player_number`、缺失距离上下界、多只或动态缩放 `count` 分组缺少散布、表格组重复物种名，或 `count` 超过整格点容量 `lattice_capacity(spread)`。

## 从用户合法安装目录运行转换

以下命令在仓库根目录执行（Windows 可用 `py -3.11` 替换 `python3`）。程序只读取指定本地目录，不启动游戏、不联网、不上传官方文件。

### 1. 准备版本匹配的绑定与补充来源（留在本机）

1. **只读探查本机 DAT 中的 Gaia 动物槽位**（仅输出候选列表，不会发布）：

```powershell
$game = 'D:/Steam/steamapps/common/AoE2DE'
py -3.11 -B -E -m tools.sim_wildlife discover --game $game
```

2. **编写审阅后的物种与工种编号绑定表** `bindings.json`（`schema: "ab.wildlife.bindings.v1"`，留在本机）：
   - `species.<物种名>`：明确给出 `unit_id`、`behavior`（`herd`/`prey`/`defensive`/`predator`）、可选 `alias_of`、`harvest_source`（食物物种必填，猛兽必须省略/为空）、可选 `expected_class_id` 和 `food_storage_types`。
   - `workers`：可选，默认沿用 `sim_work.py` 已审阅的牧羊人 `(592, 590)` 与猎人 `(122, 216)`。

3. **仅用 DAT 提取原始快照并检查缺口**（不要求已有补充文件，便于核对 DAT 直接可得字段与未知项）：

```powershell
py -3.11 -B -E -m tools.sim_wildlife extract --game $game --build 188329 --bindings build/local/wildlife-bindings.json --output build/sim-data/releases/188329/wildlife-source.json
py -3.11 -B -E -m tools.sim_wildlife publish --source build/sim-data/releases/188329/wildlife-source.json --build 188329 --bindings build/local/wildlife-bindings.json --rules E:/AOE2_sim/data/profiles/live-v1/rules.json --openings E:/AOE2_sim/data/profiles/live-v1/openings.json --lookup E:/AOE2_sim/data/profiles/live-v1/lookup.json --sim E:/AOE2_sim --report-only
```

若尚未提供版本匹配的 `supplement.json`（非 DAT 行为参数与合法 `.rms`/地图分布表），`--report-only` 会以退出码 `3` 结束，逐项报告未知字段与缺失地形，且不写任何发布文件。

### 2. 绑定联合规则并发布版本化私有 Profile

准备好与同一 Build、`dat_sha256`、`rules_sha256` 精确匹配的 `supplement.json`（`schema: "ab.wildlife.supplement.v1"`，其中 `maps` 可直接指向合法安装目录下的 `.rms` 文件并校验其 SHA-256，或指向带文件 SHA-256 与依据的版本化地图表）后执行：

```powershell
py -3.11 -B -E -m tools.sim_wildlife publish `
  --source build/sim-data/releases/188329/wildlife-source.json `
  --build 188329 `
  --bindings build/local/wildlife-bindings.json `
  --supplement build/local/wildlife-supplement-188329.json `
  --rules E:/AOE2_sim/data/profiles/live-v1/rules.json `
  --openings E:/AOE2_sim/data/profiles/live-v1/openings.json `
  --lookup E:/AOE2_sim/data/profiles/live-v1/lookup.json `
  --sim E:/AOE2_sim
```

### 3. 输出位置与防覆盖保证

输出默认写入被 Git 忽略的版本化私有目录：`build/sim-data/releases/<Build>/wildlife-<rules_sha256前12位>/`（写一次目录；重复写入相同内容幂等通过，不同内容直接拒绝，绝不覆盖旧档）：

| 文件 | 用途与去向 |
| --- | --- |
| `wildlife.json` | 符合 `sim.wildlife.v1`、`kind="converted"`、绑定目标 `rules_sha256` 的转换档，留在本机私有 profile |
| `wildlife.coverage.json` | 逐物种、逐字段来源分级、猎人/采集核对、RMS 未建模条件与指纹审计清单，**留在本机，不提交 GitHub** |
| `wildlife.summary.json` | 脱敏统计摘要（仅计数、来源分布、阻断数与指纹，不含名称、编号、数值或路径） |
| `release.json` | 写一次清单，记录全部文件 SHA-256、`rules_sha256`、`dat_sha256`，且强制 `calibrated=false`、`training_eligible=false` |

**校验已发布目录**（核对清单完整性、规则指纹及真实 SIM PR #106 建局与账本守恒）：

```powershell
py -3.11 -B -E -m tools.sim_wildlife check `
  --profile build/sim-data/releases/188329/wildlife-<rules_sha前12位> `
  --build 188329 `
  --rules E:/AOE2_sim/data/profiles/live-v1/rules.json `
  --openings E:/AOE2_sim/data/profiles/live-v1/openings.json `
  --sim E:/AOE2_sim
```

**在独立 SIM 中手动试用（不自动改动 `live-v1`）**：

```powershell
# 在 AOE2_sim 根目录显式指定规则、开局和本机导出的 wildlife.json；不修改 live-v1，不影响旧冻结研究
py -3.11 -E -S -B -m sim match `
  --rules data/profiles/live-v1/rules.json `
  --openings data/profiles/live-v1/openings.json `
  --wildlife E:/AOE2_BOT/build/sim-data/releases/188329/wildlife-<rules_sha前12位>/wildlife.json `
  --seed 17 --seconds 120
```

## SIM 正式接入所需接口与兼容需求

本次工作严格限定在 `AOE2_BOT`，**未跨仓修改 `AOE2_sim`**。对照 `AOE2_sim` PR #106（`3eae0434ddac4658a07382aa0c5f1d00f301847d`），若后续要在 SIM 正式固定并默认支持版本化转换野生动物档，建议在 `AOE2_sim` 单独开单推进以下接口（全部缺省向后兼容，不改变现有 `live-v1` 与非 wildlife 局指纹）：

| 编号 | 现有 SIM 限制 | 建议新增接口 | 兼容性与验收要求 |
| --- | --- | --- | --- |
| W1 | `sim/converted.py` 仅查固定路径 `live-v1/wildlife.json`，且无固定摘要（界面显示「指纹未经仓库核验」）；直接写入 `live-v1/` 易与旧冻结档混淆 | 新增按 `rules_sha256` 索引的固定摘要表（如 `WILDLIFE_DIGESTS[rules_sha]`）与可选版本化目录/参数选择，核验通过后才标注已核验 | 未启用 wildlife 或缺少配置时，`LIVE`/`INDEX`/`BOOK`/`CIVS`/`WEAPONS` 摘要与行为保持 100% 不变 |
| W2 | `Species` 仅有单一非负标量 `armor`，`_bite` 仅扣目标近战护甲且不支持攻击/护甲类别 | `Species` 增加可选 `melee_armor`、`pierce_armor`、`attacks`、`armors`（允许负护甲，与 `sim/rules.py` 一致）；`Hunter` 增加可选 `pierce`/`attacks` | 省略新增字段时完全沿用 `sim.wildlife.v1` 单标量伤害公式 |
| W3 | `Species` 无 `radius` 字段且要求 `reach > 0`，导致 DAT 近战动物 `max_range=0` 须折叠碰撞半径 | `Species` 增加可选 `radius`，当 `radius > 0` 时允许 `reach >= 0`，并在 `_fight` 与 `_defend` 统一使用 `combat.separation()` 几何 | 省略 `radius` 时保持现有 `reach > 0` 校验与距离判定不变 |
| W4 | `wildlife.opening()` 将所有映射到 `herd`/`hunt` 的物种直接复制同一 `harvest.sources[base]`，无法按物种覆盖 `decay_rate` | `sim.wildlife.v1`（或 `v2`）允许物种级可选 `decay_rate`（及可选采集覆盖），在 `opening()` 派生 `harvest.sources[sp.kind]` 时生效 | 省略时继续沿用 `deepcopy(sources[base])` |
| W5 | `sim/wildlife.md` 记录腐败从首次采集开始，而非击倒产生尸体时开始 | `sim/harvest.py` 增加可选 `decay_start="on_kill"`，由 `Wildlife._die()` 触发 | 默认维持现有 `decay_start`，不破坏旧回放与测试 |
| W6 | 猎人与动物战斗忽略 `accuracy`、弹道速度与 `frame_delay`（前摇） | `Hunter` 与 `Species` 支持可选 `accuracy`、`projectile`、`windup` | 省略时维持当前即时命中模型 |
| W7 | `groups` 无法表达 RMS 的非均匀 `percent_chance` 权重、组间最小间距、避林/避崖与按图幅缩放 | `groups` 增加可选 `weights`、`min_group_separation` 与地图条件字段 | 省略时保持现有抽样流与放置坐标完全一致 |
| W8 | `AOE2_BOT` 固定的 `sim/` 子模块版本（0.6.8）早于 PR #106 | 升级 BOT 子模块与 `experiments/simulator-source.json` 须作为独立工单，单独回归既有冻结实验 | 本工单保持 `.gitmodules` 与 `experiments/simulator-source.json` 不变，通过 `--sim` 或 `AOE2_SIM_ROOT` 对接 PR #106+ 读者 |

## 本次验证边界

- **已验证（VPS 共享环境短软件验证）**：
  - 合成公开数据覆盖羊群（含别名）、鹿、野猪（含别名）、猛兽（含别名）、村民猎人/牧羊人、完整与缺失 RMS（含普通空格/双空格/制表符/混合空白/嵌套的 `#include` 与 `#include_drs`、未知/畸形/越权/循环依赖阻断、`if/else`、`start_random` 均匀/非均匀与重复物种权重聚合、`set_scaling_to_map_size`/`set_scaling_to_player_number` 动态规模审计与冲突阻断、`avoid_forest_zone`、非每席中立生成、异常指令）。
  - 覆盖 `supplement.rules_sha256` 缺失/`null`/空字符串/非法格式/跨规则版本全部阻断正式发布与 `--report-only` 未绑定草稿核对、ID 重复映射、别名链与数值不符、可游玩目录 ID 冲突、错误/缺失字段、禁止演示回填、跨 Build 拒绝、地图不齐阻断、写一次防覆盖、旧规则/开局不变及脱敏摘要检查。
  - 真实 `AOE2_sim` PR #106（`3eae0434ddac4658a07382aa0c5f1d00f301847d`）`sim.wildlife` 读者对合法合成输出建局（`open`/`coast`/`islands`）、`preflight`、`batch`、`Session` 保存/重载/分支、世界与经济审计及食物守恒账本全部通过；对跨规则指纹、空/非法指纹、未绑定草稿、演示伪造、额外字段与未补全 `null` 草稿全部拒绝。
- **未验证（留由 Dot / 合法本机环境独立核验）**：
  - 真实 AoE2 DE 安装目录（如 Build 188329）的真实 DAT 与真实 `.rms` 解析。
  - 真实原版动物参数与游戏实机行为的数值核对、长局模拟和训练资格评估。
