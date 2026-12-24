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
| `effective` | 去掉这条效果后重新派生，该席规则确实不同。`fields` 列出变化的字段。可用性条目表示该席现在可以使用 |
| `inactive` | 已有配置，但在该席没有作用，例如未研究、时代未到、文明禁用、目标已升级替换、取整后无变化 |
| `unmapped` | 源数据有此效果，规则没有承载 |
| `unknown` | 现有数据无法判断，例如未审阅的条件加成、隐藏科技、资源类间接效果、未提供的文明 |
| `not_applicable` | 不涉及该席，例如对方队伍的团队效果、本文明没有的单位 |

每条记录另有三项，用来分清来源、配置和生效情况：`source`、`provider`、`commands` 指向源科技、提供席位和指令序号；`configured` 说明规则中是否有对应内容；`active` 说明来源在当前局面下是否成立。记录只含编号、名称和字段名，不复制数值。

摘要由记录重新计数，不含文明、单位和科技名称。`open_items` 是 `unmapped` 与 `unknown` 之和，只有为 0 时 `all_settled` 才为 `true`。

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
| `production_site` | 科技树列出的替代研究地点，以及被省略的其他生产地 |
| `age_form` | 建筑各时代形态的字段。已转换的字段还会与源形态的数值核对 |
| `research_effect`、`research_conversion` | 科技的属性、采集和供给效果，以及兵种升级 |
| `civilization_bonus`、`technology_tree` | 本文明的常驻加成，以及科技的费用和时间修正 |
| `team_effect` | 本席与同队席位的团队效果。目前全部未转换。对提供者本人是否生效无法确认，另列 `effect_on_provider_unconfirmed` |

无法在当前时代或前置下研究的科技不会传给引擎，原因列在该席的 `refused` 中，相关效果为 `inactive`。

## 限制

- 只核验基础规则目录。弹道、范围伤害等[可选战斗配置](sim-improvements.md)仍由逐机制审计的 `--combat` 负责。
- 只判断对单位、建筑和科技的直接效果。科技先后影响取整，因此结果只对所填顺序成立。
- 隐藏科技每条只列一次，不推断触发条件。真实数据中这类条目可能很多，`all_settled` 通常为 `false`。
- 测试只用公开合成数据，没有读取本机游戏缓存，因此不给出真实版本的数字。本工具不代表 FID-06 已完成，实机测量仍按[验证方案](net-validation.md)进行。
