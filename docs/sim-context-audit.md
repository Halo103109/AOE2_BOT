# 按文明、时代与队伍核验实际生效的规则

[工具](../tools/sim_context_audit.py) · [测试](../tests/test_sim_context_audit.py) · [逐机制覆盖审计](sim-mechanism-audit.md) · [规则目录](sim-catalog.md) · [席位范围检查](sim-input-scope.md)

[逐机制审计](sim-mechanism-audit.md)说明每个单位形态转换了什么。本工具再往前一步：给定一局的席位、队伍、文明、起始时代和已研究科技，逐条说明源效果是否真正改变了该席的规则。

它不改转换结果、模拟器或训练门槛，也不补做未支持的文明加成。结论只针对离线规则，**不是实机校准**。输出中的 `calibrated` 固定为 `false`，`native_trials` 固定为 `0`。

## 运行

先按[规则目录](sim-catalog.md)生成本机文件，并初始化 `sim` 子模块。

```powershell
# 2 对 1。默认只读，向终端输出聚合计数
py -3.11 -m tools.sim_context_audit --seat 1:1:britons:3:fletching,crossbows --seat 4:1:franks:2 --seat 7:2:khmer:3
# 另存逐条记录，再核对
py -3.11 -m tools.sim_context_audit --seat 1:1:britons:3:fletching --seat 7:2:khmer:3 --output build/sim-data/contexts-v1
py -3.11 -m tools.sim_context_audit --seat 1:1:britons:3:fletching --seat 7:2:khmer:3 --output build/sim-data/contexts-v1 --check
```

席位写作 `ID:TEAM:CIV:AGE[:科技,科技]`。前三项与[席位范围检查](sim-input-scope.md)相同：`-` 分别表示独立席位和无文明基线，文明留空或写 `?` 表示未提供。时代为 1 至 4。科技按研究顺序填写规则名或 `tech<ID>`。时代科技由时代决定，不能写在科技列表里。同一科技写两次会被拒绝，两种写法混用也一样。

写入规则与逐机制审计相同：只有给出 `--output` 才写 `contexts.json`，目录必须位于 `build/sim-data/` 之下，不覆盖内容不同的文件，也不能通过符号链接写到外面。

## 状态

| 状态 | 含义 |
|---|---|
| `effective` | 去掉这条效果后重新派生，该席规则确实不同。`fields` 列出变化的字段。可用性条目表示该席现在可以使用，生产地点条目表示该席能建成并使用这个地点 |
| `inactive` | 已有配置，但在该席没有作用，例如未研究、时代未到、文明禁用、目标已升级替换、取整后无变化 |
| `unmapped` | 源数据有此效果，规则没有承载 |
| `unknown` | 现有数据无法判断，例如未审阅的条件加成、隐藏科技、资源类间接效果、未提供的文明 |
| `not_applicable` | 不涉及该席，例如对方队伍的团队效果、本文明没有的单位 |

每条记录另有三项，用来分清来源、配置和生效情况：`source`、`provider`、`commands` 指向源科技、提供席位和指令序号；`configured` 说明规则中是否有对应内容；`active` 说明来源在当前局面下是否成立。记录只含编号、名称、字段名和是否成立，不复制数值。已有配置的生产地点另有 `place`、`waiting`、`trial`，见[生产与研究地点](#生产与研究地点)。

摘要由记录重新计数，不含文明、单位和科技名称。`open_items` 是 `unmapped` 与 `unknown` 之和，只有为 0 时 `all_settled` 才为 `true`。`production_places` 汇总地点的列出、可用、被替换、可立即执行和试跑完成数，以及引擎的拒绝原因。

## 如何判定生效

1. 复用逐机制审计的校验：核对构建号和摘要，并从同一缓存重新转换，要求规则与索引一致。
2. 按来源拆分规则中的效果，再合并回去。结果必须与原规则完全相同，否则停止。
3. 用固定版本引擎的 `World` 建立席位，得到单位、科技、采集率、供给、升级和禁用表。可用条件由引擎的 `unlocked` 核对。
4. 逐条去掉一个效果，用引擎的 `derive` 重新派生。有差异才算 `effective`。
5. 全部席位放进同一局再比较一次。某席规则若受其他席位影响，工具会停止，避免沿用错误的团队结论。

重复或抵消的指令这样处理：

- 同一效果分别指向规范形态和另一形态（如两种村民）时合为一条，不重复计算。只指向另一形态时为 `command_for_other_form_only`。
- 源数据中重复写出的相同指令合为一条记录，`commands` 保留全部序号。
- 同一来源内互相抵消的指令记为 `cancelled_within_source`。

## 各类记录

| 类别 | 内容 |
|---|---|
| `availability` | 该席可用的单位、建筑和科技，以及不可用的全部原因。假设经济充足，且开局已有城镇中心和村民 |
| `production_site` | 科技树列出的替代研究地点，以及单位的其他生产地。按该席的文明替换解析到实际建筑 |
| `age_form` | 建筑各时代形态的字段。已转换的字段还会与源形态的数值核对 |
| `research_effect`、`research_conversion` | 科技的属性、采集和供给效果，以及兵种升级 |
| `civilization_bonus`、`technology_tree` | 本文明的常驻加成，以及科技的费用和时间修正 |
| `team_effect` | 本席与同队席位的团队效果。目前全部未转换。对提供者本人是否生效无法确认，另列 `effect_on_provider_unconfirmed` |

无法在当前时代或前置下研究的科技不会传给引擎，原因列在该席的 `refused` 中，相关效果为 `inactive`。

## 生产与研究地点

源数据可能写修道院，而该文明实际建造的是强化教堂。工具先用该席引擎派生出的替换表，把源地点解析成实际建筑，再核对它是否属于引擎认可的生产者。三件事分开记录，互不代替：

| 字段 | 回答的问题 |
|---|---|
| `status` 与 `place` | 这个地点能不能用。`source` 是源数据写的建筑，`actual` 是该席实际使用的建筑，`blocked` 列出建不成的原因。`inherited_time` 表示源数据没有给出实际建筑的用时，沿用首个地点的 |
| `waiting` | 该席现在为何还不能下达这项研究或训练，例如时代未到、缺前置、已研究、文明禁用。空列表表示可以 |
| `trial` | 引擎试跑结果：是否建成（`built`）、拒绝原因（`refused`）、是否按该席价格全额付款（`paid_in_full`）、是否完成（`completed`） |

因此 `effective` 只说明地点可用。已研究的科技仍可能是 `effective`，同时 `waiting` 为 `already_researched`，试跑被 `duplicate_tech` 拒绝。

试跑使用固定版本的 `World`。村民先建造该地点，再下达一次研究或训练。资源恰好等于两项费用，其他前置建筑视为已建成。试跑与推断不一致时工具会停止。它只证明引擎接受并执行了指令，**不是实机证据**。

公开合成数据中的例子：血统（435）首个地点为马厩，另一地点为修道院，费用为 150 食物和 100 黄金，用时 30 秒，每秒一拍。

| 席位 | 地点 | 结果 |
|---|---|---|
| alpha，城堡时代 | 修道院 | 建成，付款 150/100，30 拍完成 |
| beta，城堡时代 | 修道院 → 强化教堂 | 建成，付款 150/100，30 拍完成 |
| beta，城堡时代 | 不经替换，直接建修道院 | 引擎以 `locked` 拒绝，未付款 |
| beta，封建时代 | 修道院 → 强化教堂 | `inactive`，时代未到，建造被拒。同一科技仍可在马厩研究 |
| beta，已研究 | 修道院 → 强化教堂 | 地点可用，重复研究被 `duplicate_tech` 拒绝 |
| gamma，去掉修道院 | 修道院 | `inactive`，文明禁用，建造被拒 |

其他情形：

- 科技树直接写替换后的建筑，或单位的另一生产地正是替换后的建筑时，转换器会留下 `unverified_location` 或 `first_producer_only`。如果该席的替换确实通向那里，记为 `effective`，理由为 `reached_through_replacement`。其余仍为 `unmapped`。
- 源数据给实际建筑写了不同用时，会另列一条 `unmapped`，理由为 `location_specific_duration`。规则仍用首个地点的用时。
- 可用性条目中的 `other_producer_only` 表示规则写的首个建筑在该席不可用，实际在替换建筑或其他地点进行。

## 标量变化与成对护甲

`effective` 只表示离线规则的字段变了，不保证伤害随之改变。引擎在双方有成对攻击和护甲类别时，只按类别计算伤害，不看 `armor` 和 `shield` 标量。

例如某时代形态的 `shield` 升到 9，而基础形态没有类别 3 的护甲。此时会同时出现两条记录：

- `effective`，`fields` 只有 `shield`：标量确实变了。
- `unmapped`，理由为 `armors_change_not_translated`：成对类别 3 没有加入，引擎忽略类别 3 的攻击。

`fields` 同时含 `shield` 与 `armors`，才说明成对数值也变了。本工具只报告这一差别，不改伤害。

## 限制

- 只核验基础规则目录。弹道、范围伤害等[可选战斗配置](sim-improvements.md)仍由逐机制审计的 `--combat` 负责。
- 单位的其他生产地若不能由该席的替换到达，一律记为 `first_producer_only`，不区分该文明是否拥有那座建筑。无文明基线没有科技树，不列生产地点。
- 只判断对单位、建筑和科技的直接效果。科技先后影响取整，因此结果只对所填顺序成立。
- 隐藏科技每条只列一次，不推断触发条件。真实数据中这类条目可能很多，`all_settled` 通常为 `false`。
- 测试只用公开合成数据，没有读取本机游戏缓存，因此不给出真实版本的数字。本工具不代表 FID-06 已完成，实机测量仍按[验证方案](net-validation.md)进行。
