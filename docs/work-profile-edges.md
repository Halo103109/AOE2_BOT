# 工种转换、采集边界与归因离线核验说明

[测试文件](../tests/test_work_profile_edges.py) · [工种转换](../tools/sim_work.py) · [效果筛选](../tools/sim_work_effects.py) · [采集引擎](../sim/harvest.py) · [公开计数](../experiments/catalog/work-v1.json) · [既有说明](sim-work.md)

本说明记录在**完全无私人 DAT、无本地游戏安装、无完整缓存副本**前提下，仅用仓库公开规则（`sim/reference.json`）与小型合成切片对 `tools/sim_work.py`、`tools/sim_work_effects.py` 与 `sim/harvest.py` 的边界核验结果。所有数值均来自合成对照与离线真实 `World` 推进；公开计数（包括 `experiments/catalog/work-v1.json` 中的 `calibrated: false`、`worker_commands` 分类计数等）仅反映转换筛选范围，**不可声称为实机数值准确度或实机强度**。

## 合成对照与负例覆盖（避免与既有单测重复）

既有 `tests/test_sim_work.py`、`sim/tests/test_worker_multipliers.py`、`sim/tests/test_source_effects.py`、`sim/tests/test_supply_upgrade.py`、`sim/tests/test_fish_delivery.py` 与 `sim/tests/test_haul_capacity.py` 已分别覆盖单点配置校验与独立模块语义。本单重点补齐跨模块串联与转换边界：

| 维度 | 小型合成样本与关键校验 | 负例 / 边界核验 |
|---|---|---|
| 文明叠加与研究顺序 | `farm` 配置 `gatherer_capacities["villager"]=10`、`aztecs`（`+3`）、`heavy_plow`（`+1`）、`wheelbarrow`（`×1.25`）、`hand_cart`（`×1.5`）：真局交付中 `aztecs` 先 `heavy_plow` 后 `wheelbarrow` 交 `18`、反序交 `17`；通用文明先 `heavy_plow` 后 `hand_cart` 交 `17`、反序交 `16`；`berry` 不受 `heavy_plow` 串扰（两序均为 `16`）。`unit_effects` + `boat_upgrades` + `verify_upgrades` 验证 `japanese` 时代触发乘子与 `fishing_lines`/`gillnets` 可交换连乘且 `hp` 翻倍、`dravidians` 渔船容量 `15+15+5+5=40`、`romans` 仅改村民工速 | `unit_effects` 拒绝小数载量增量（`15.5`）与错误时代前置触发；暴露 **缺陷 #1**（`accounting._initial_techs` 漏掉 `on_research` 时代触发，见下文） |
| 渔船与村民共采同一资源 | 经 `sim_work.work` 转换 `shore_fish`（村民 `0.43/s, cap 10`；渔船 `0.24/s, cap 15`），同局同节点共采并分别交 `town_center` 与 `dock`。研究 `fishing_lines`+`gillnets` 仅将渔船升至 `290,400 μ/s, cap 25`（村民仍 `430,000 μ/s, cap 10`）；研究 `wheelbarrow` 仅将村民升至 `cap 13`；`dravidians`+两类科技下村民 `31`、渔船 `35` | 未登记 `source="shore_fish"` 的水面食物点拒绝陆地村民（`unknown_resource`），仅允许渔船，不会悄悄放行跨媒介采集 |
| 科技在半载或返程生效 | `boat_upgrades` 下基础船载 `10 -> 15`（`×1.1`）：半载完成（`0 < cargo < 10, returning=False`）保留载货与小数工时，次拍起以 `1,100,000 μ/s` 续采并在同趟交付 `15`；返程途中完成（`cargo=10, returning=True`）不中断返航，先交 `10` 再在第二趟交 `15`。带 `growth` 的 `farm` 上 `heavy_plow` 半载完成同趟交 `11` 并同步比例扩容、`wheelbarrow` 返程完成先交 `11` 次趟交 `14` | 同拍研究时长严格等于 `world.ticks(tech.seconds)`，研究完成前不提前提速或扩容 |
| 科技后新增已采田地比例 | `scale_existing_supplies=True` 下连续两项供给科技 `collar`（`175->250`）与 `heavy_plow`（`250->375`）：`collar` 前已采至 `100/175` 的旧田扩至 `143`（`+43`）；席位 2 自定义 `starting_supplies=200` 采至 `100/200` 按自身基数 `200->275` 中点向上扩至 `138`（`137.5->138`）；`collar` 后新建田直接为 `250`（无 `upgraded` 字段、不二次加成），采至 `101/250` 后经 `heavy_plow` 中点向上扩至 `152`（`151.5->152`），旧田再扩至 `215`（`143×1.5=214.5->215`）。另直测 `fx.growth` 与 `fx.resources`（`fish_trap` 总量 `700+15=715`、马来 `2130+15=2145` 与 `0.67` 折扣） | `fx.resources` 拒绝重复定义 `fish_trap`、非整数储备、文明科技树缺失可用记录；`fx.growth` 拒绝 `50`/`1187` 农田模板倍率不一致 |
| 换岗及已交付账目 | 单村民连续换岗链：`hunt(cap 20)` 载 `14` 转 `berry(cap 6)` 清零小数 `work` 且不截断整货交 `14` -> `forest` 载 `4` 木后 `repair` 受损 `dock`（携带木材不抵扣维修费） -> 转 `shore_fish` 先向 `town_center` 交 `4` 木再采 `3` 鱼 -> 携 `3` 鱼建造 `farm`，完工清零 `work` 并补采 `7` 食物合并交 `10`；逐节点 `collected`、交付事件总和与 `accounting.summarize` 全对平。另验 `2v1` 不对称多席位（`seed ∈ {0, 7, 17}`）确定性复现与席位隔离 | 仅存只收食物的 `mill` 时携 `5` 木转采 `berry`，保留 `5` 木既不混交也不丢弃；该工人阵亡后 `5` 木仅入 `lost`、已交付 `10` 食物账目保持不变 |
| `worker_commands` 归因与缺失来源 | 同文明同时含 `tree`（含已选/中性）、`team`、本文明 `research` 与跨文明 `civ_id=-1` 共享研究，及 `goths` `402`（`attr=14` 选中、`attr=13`/`op=1` 暂缓）：`by_deferred_scope` 严格将 `team`（`{"aztecs": 1, "muisca": 3}`）与 `civilization`（`{"aztecs": 1, "goths": 2, "muisca": 3}`）及 `unassigned`（`1`）分离。缺失来源/无 `harvest` 系统/无 `farm_sources`/错误 `sidecar`/无 `--game` 均硬失败；`work-v1.json` 明确 `calibrated=false, training_updates=0` | 暴露 **缺陷 #2**（`coverage` 对缺失非负 `effect_id` 与缺失索引科技静默归零）与 **缺陷 #3**（`tree:(15,18,23)` 与 `covered_research` 按 ID 粗白名单误将额外未处理命令计为 `selected`） |

## 跨 Hz 确定性对照（`hz ∈ {1, 2, 4, 8}`）

1. **无交付轮次干扰的同墙钟守恒**：
   - `shore_fish` 村民与渔船共采至 `T=10.0s`：四档 `hz` 结果完全一致，均得 `villager.cargo=4, ship.cargo=2, remaining=94, collected=6`。
   - 带 `growth`（`rate=0.4, capacity=15, initial=0`）的 `farm` 采 `10.0s` 后研究 `collar`（`4.0s`）至 `T=14.0s`：四档 `hz` 精确一致，均得 `remaining=244, collected=4, upgraded=73, ripe=8/5`。
2. **含完整交付往返的 `sim_work.trip` 跨 Hz 实测**：

| `hz` | `shore_fish` 村民 (`work`, `qty`, `loaded`, `delivered`) | `shore_fish` 渔船+`fishing_lines` (`work`, `qty`, `loaded`, `delivered`) | `farm`+`growth` (`work`, `qty`, `loaded`, `delivered`, `delivered/hz`) |
|---:|---|---|---|
| 1 | `430,000`, `10`, `25`, `26` | `264,000`, `20`, `76`, `77` | `400,000`, `10`, `25` (`25.0s`), `27` (`27.00s`) |
| 2 | `430,000`, `10`, `48`, `49` | `264,000`, `20`, `152`, `153` | `400,000`, `10`, `50` (`25.0s`), `53` (`26.50s`) |
| 4 | `430,000`, `10`, `95`, `96` | `264,000`, `20`, `304`, `305` | `400,000`, `10`, `100` (`25.0s`), `104` (`26.00s`) |
| 8 | `430,000`, `10`, `189`, `190` | `264,000`, `20`, `607`, `608` | `400,000`, `10`, `200` (`25.0s`), `206` (`25.75s`) |

3. **渔船中途升级跨 Hz（`hz ∈ {1, 2, 4, 8}`）**：
   - 半载完成：`loads == [15]`、升级后微单位速率 `1,100,000 μ/s`、研究耗时 `3 * hz` 拍，四档 `hz` 全一致并通过对账。
   - 返程完成：`loads == [10, 15]`、升级后微单位速率 `1,100,000 μ/s`、研究耗时 `3 * hz` 拍，四档 `hz` 全一致并通过对账。

## 发现的实质缺陷（未改核心，未固化错误）

以下 3 处实质缺陷均在 `tests/test_work_profile_edges.py` 中以 `@unittest.expectedFailure` 保留正确契约断言（修复核心后将转为 `unexpected success`，提醒移除装饰器转为硬回归）。

### 缺陷 #1：`sim/accounting.py:_initial_techs` 遗漏 `civ.on_research` 时代触发，导致 `age>=2` 对账失败

- **定位**：[sim/accounting.py](../sim/accounting.py#L97-L105) vs [sim/world.py](../sim/world.py#L78-L85)
- **原因**：`World.__init__` 在按起始时代装载初始科技时检查 `or tech.name in triggers`（其中 `triggers = dict(faction.on_research)`）并按 `(t.new_age, t.name)` 排序；`sim_work_effects.unit_effects` 正是通过 `on_research` 挂载日本渔船的封建/城堡/帝王时代提速。但 `accounting._initial_techs` 遗漏了 `or t.name in triggers` 与 `t.name` 排序键。在时代科技本身无全局效果的规则集（含公开 `sim/reference.json`、`sim/standard.json` 及合成规则）上，从 `age >= 2` 开局会使 `accounting.summarize()` 报 `techs_mismatch`，连带导致 `tools.sim_work.trip()` 抛出 `ValueError: trip does not balance`。
- **最小复现**：

```bash
python3 -E -S -B -c "
from sim import Grid, Rules, Slot, World, accounting
data = Rules.load('sim/reference.json').export()
data['civilizations'] = {'maritime': {'label': 'M', 'on_research': {'feudal': [{'targets': ['fishing_ship'], 'multiply': {'work_multiplier': 1.1}}]}}}
w = World(Grid.plain(16, 12, water_y=6), [Slot(1, age=2, civ='maritime')], rules=Rules.from_dict(data), trace=True)
print(w.players[1].techs, accounting.summarize(w)['reconciliation']['errors'])
"
```

- **实测输出**：`['feudal'] [{'code': 'techs_mismatch', 'scope': 'player:1', 'detail': "player techs ['feudal'] != replayed []"}]`
- **修复依据**：使 `accounting._initial_techs` 与 `World.__init__` 保持同一筛选与排序条件（读取 `faction = world.rules.civilizations.get(slot.civ)` 与 `triggers = dict(faction.on_research) if faction else {}`，按 `(t.new_age, t.name)` 排序并包含 `or t.name in triggers`）。

### 缺陷 #2：`tools/sim_work_effects.py:coverage` 对缺失非负 `effect_id` 与缺失索引科技静默归零

- **定位**：[tools/sim_work_effects.py](../tools/sim_work_effects.py#L190-L196)（及 [tools/sim_catalog_effects.py](../tools/sim_catalog_effects.py#L23-L25) `fx.commands`）
- **原因**：`records()` 使用 `cache["effects"].get(str(eid), ())` 及 `fx.commands(cache, tid)`，将任意缺失的非负 `effect_id`（而非仅 `-1` 无效果标记）静默当作空命令列表 `()`；同时只遍历 `cache["techs"].items()`，不校验 `index["techs"]` 中的科技 ID 是否实际存在于 `cache["techs"]`。若缓存截断或索引漂移，统计将静默返回 `total=0, deferred=0` 而非失败。
- **最小复现**：

```bash
python3 -E -S -B -c "
from tools import sim_work_effects as fx
index = {'civilizations': {'alpha': {'id': 99}}, 'techs': {'missing': {'id': 555}}}
roles = {'berry': {'villager': ((120, 354), 7, -1, 16)}}
cache = {'civs': {'99': {'tree_effect_id': 900, 'team_effect_id': 901}}, 'techs': {}, 'effects': {}}
print(fx.coverage(cache, index, roles, {'multipliers': {'16': 1.0}}))
"
```

- **实测输出**：`{'command_groups': 0, 'total': 0, 'selected': 0, 'neutral': 0, 'deferred': 0, 'by_deferred_source': {}, 'by_deferred_scope': {'civilization': {}, 'team': {}, 'unassigned': 0}}`
- **修复依据**：对 `tree_effect_id`、`team_effect_id` 与科技 `effect_id` 仅在 `eid == -1` 时视为空，非负 `eid` 缺失于 `cache["effects"]` 时抛出 `ValueError`；并校验 `tech_ids <= {int(k) for k in cache["techs"]}`。

### 缺陷 #3：`tools/sim_work_effects.py:coverage` 按 `(origin, key)` 粗白名单归类 `selected`，未校验具体命令是否实际转换

- **定位**：[tools/sim_work_effects.py](../tools/sim_work_effects.py#L206-L210)
- **原因**：除 `key == 402` 单独检查 `attr == 14` 外，所有 `origin == "tree" and key in (15, 18, 23)` 以及 `origin == "research" and key in covered_research` 内的全部相关命令均被直接计入 `selected`，未核对 `(op, uid, group, attr)` 是否确实被 `workers()`/`unit_effects()`/`resources()`/`growth()`/`boat_upgrades()` 消费。若新版本或缓存向上述白名单文明树/科技新增未实现的采集速度或资源命令，会被误报为 `selected` 而漏出 `by_deferred_scope`。另 `op == 6, amount == 1` 的中性资源倍率未纳入 `neutral`。
- **最小复现**：

```bash
python3 -E -S -B -c "
from tools import sim_work_effects as fx
index = {'civilizations': {'aztecs': {'id': 15}}, 'techs': {}}
roles = {'berry': {'villager': ((120, 354), 7, -1, 16)}}
cache = {'civs': {'15': {'tree_effect_id': 10, 'team_effect_id': -1}}, 'techs': {}, 'effects': {'10': [[4, -1, 4, 14, 3], [5, 120, -1, 13, 1.5]]}}
print(fx.coverage(cache, index, roles, {'multipliers': {'16': 1.0}}))
"
```

- **实测输出**：`selected=2, deferred=0`（额外未转换的 `[5, 120, -1, 13, 1.5]` 被误计为 `selected`）
- **修复依据**：将 `selected` 判定收紧至实际转换消费的 `(origin, key, op, uid, group, attr)` 集合（或由转换步骤显式登记已消费命令键），避免白名单 ID 掩盖新增未处理命令。

## 离线验证命令与边界说明

```bash
python3 -E -S -B -m py_compile tests/test_work_profile_edges.py
python3 -E -S -B -m unittest tests.test_work_profile_edges -v
python3 -E -S -B -m unittest tests.test_sim_work -v
```

- `tests.test_work_profile_edges` 共 `17` 项测试：`14` 项通过、`3` 项 `@unittest.expectedFailure`（对应上述 3 处实质缺陷）。
- `tests.test_sim_work` 共 `14` 项测试：`13` 项通过、`1` 项因无本机私有 `inputs.json` 缓存跳过（原有 `@unittest.skipUnless`）。
- 本核验全流程离线运行于 Python 3.11+ 标准库，不读取私人 DAT、本机游戏目录或外部服务，不构成实机校准或实机胜率结论。
