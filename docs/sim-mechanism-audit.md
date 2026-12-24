# 规则转换的逐机制覆盖审计

[工具](../tools/sim_mechanism_audit.py) · [测试](../tests/test_sim_mechanism_audit.py) · [规则目录](sim-catalog.md) · [席位实际生效核验](sim-context-audit.md) · [可选战斗配置](sim-improvements.md) · [数值核对](sim-numeric.md)

一个单位进入规则目录，只说明它有一份可运行的近似属性。本工具逐个形态列出各项机制的转换状态，并同时保留所有原因。它复用现有转换器，不生成第二份目录，也不判断单位能否用于训练。

**`mapped` 表示配置与源字段一致，不表示已在实机验证。** 输出中的 `calibrated` 固定为 `false`，`native_trials` 固定为 `0`。

## 运行

先按[规则目录](sim-catalog.md)生成本机文件，并初始化 `sim` 子模块。

```powershell
py -3.11 -m tools.sim_mechanism_audit
py -3.11 -m tools.sim_mechanism_audit --combat build/sim-data/combat-v1
py -3.11 -m tools.sim_mechanism_audit --combat build/sim-data/combat-v1 --output build/sim-data/mechanisms-v1
py -3.11 -m tools.sim_mechanism_audit --combat build/sim-data/combat-v1 --output build/sim-data/mechanisms-v1 --check
```

- 默认只读，向终端输出聚合计数。`--source`、`--catalog`、`--reference` 可指定其他本机输入。
- 只有给出 `--output` 才写入 `mechanisms.json`，且目录必须位于 `build/sim-data/` 之下。已有内容不同时拒绝覆盖。`--check` 只比对。
- 加上 `--combat` 后，才会把弹道、范围伤害和新增攻城器的可选配置计入。`accepted_by_pinned_engine` 另外说明仓库固定的 `sim` 子模块是否认识各系统。目前它只认识 `battlefield`，`timing` 和 `projectiles` 需要外部引擎。

## 状态

| 状态 | 含义 |
|---|---|
| `mapped` | 源字段有值，转换后的配置与之一致。合法零值带 `explicit_zero` |
| `approximate` | 已有配置，但使用代理、只转换一部分，或由另一形态代表 |
| `missing_value` | 机制适用，源记录的值为空。模拟器补零时另列 `no_animation_delay_assumed_zero` |
| `unmapped` | 源数据显示有此机制，当前配置没有承载。未转换的单位另列 `type_not_converted` |
| `disabled` | 被审阅名单明确停用，或在所有文明中均被禁用。只用于 `availability` |
| `not_applicable` | 源字段足以说明不适用，例如范围半径为零，或既无普通攻击也无其他相关证据 |
| `unknown` | 现有字段无法确认是否适用，或缺少判断所需的字段。不计入已映射，也不计入 `forms_with_several_gaps` |

每个形态还有一个关联类型。`own` 是规则条目的源形态，`alias` 是解析到同一条目的其他形态，`excluded` 是被排除的候选，`unindexed` 只存在于缓存。后两类没有规则名，也不会借用相似单位的结果。`layer` 说明配置来自基础规则还是可选系统。

每条本机记录可追溯到两端：`entry_form_id` 是实际承载配置的源形态，`source_fields` 列出各字段类机制读取了哪些源字段。这里只记字段名，不复制数值。

## 机制与依据

| 机制 | 依据与限制 |
|---|---|
| `attack_delay`、`reload`、`accuracy` | 逐值比对源字段与规则 |
| `projectile_flight`、`projectile_technology` | 弹速可比对，轨迹、散射和误中始终算近似。弹道学与扳指命令来自科技效果，需要可选系统，详见下节 |
| `area_damage` | 依据源范围半径判断，不要求有普通攻击。没有转换备注时也会报告遗漏 |
| `multi_projectile`、`burst_timing` | 分别处理弹丸数量和各段间隔。副弹与主弹不同而配置只复制主弹时，算近似。缓存没有间隔字段，因此多弹单位的间隔为 `unknown` |
| `continuous_fire`、`special_form` | 依据已审阅的编号名单。名单只能证明存在，不在名单上仍为 `unknown` |
| `garrison_fire`、`garrison_capacity` | 建筑箭数沿用代理。移动单位驻军的效果无法从字段确认 |
| `age_forms`、`production_sites` | 检查时代形态中未随升代转换的字段（含主攻击类别），以及被省略的其他生产地 |
| `availability` | 列出全部筛选原因。目录索引仍只保存首个原因 |
| `civilization_bonuses`、`team_effects`、`research_effects` | 只追踪直接指向该单位编号或类别的属性命令，并用现有转换器重放。资源、启用、脚本等间接影响不作判断。隐藏或条件性加成未经审阅时单列原因 |
| `aura` | 缓存没有光环条件字段，全部为 `unknown` |

`unread_source_fields` 列出已提取但转换从未使用的字段，例如 `garrison_firepower` 和 `blast_level`。本工具不推断它们的含义。生命、成本、护甲等数值由[数值核对](sim-numeric.md)负责。

## 逐形态判断

**主弹与副弹。** 每个形态用自己的主弹、副弹编号匹配弹道学命令，再与规则条目实际携带的配置比较。

| 原因 | 含义 |
|---|---|
| `projectile_lead_not_applied`、`tracking_mode_3_not_applied` | 命令指向该形态的弹体，配置没有承载 |
| `secondary_projectile_lead_not_applied` | 命令指向副弹，配置没有承载。若转换只保留主弹，同时列出 `primary_rock_only_no_satellites` |
| `secondary_projectile_represented_by_primary` | 配置把额外弹丸当作主弹的副本，因此只算近似 |
| `primary_lead_also_on_secondary_projectile` | 命令只指向主弹，配置却让副本一起提前瞄准 |
| `secondary_projectile_use_unconfirmed`、`secondary_projectile_missing` | 有副弹编号但弹丸数不超过一，或编号缺值。字段存在不等于实际发射 |

**时代形态。** 可选系统只按规则条目的源形态生成。其他形态的命令、范围半径、弹丸数或驻军与之不同时，列出 `differs_from_canonical_form`，不沿用主形态的结论。主形态没有对应配置时，列出 `canonical_form_has_no_value`。

升代只修改主形态已有攻击类别的数值，不会改变类别。某个时代形态的主攻击在穿刺（3）与近战（4）之间变化时，`age_forms` 列出 `primary_attack_class_not_converted`，即使攻击值相同或后续时代又变回来。其余类别逐项比较，不看合计。

**没有普通攻击。** 自毁等特殊动作可以没有普通攻击值。审阅名单中的自毁单位若有范围半径，`area_damage` 为 `unmapped`。不在名单上但留有半径或弹体编号的单位为 `unknown`，因为残留字段既不能证明机制存在，也不能排除它。

**缺值。** 缺值、合法零和非零分别处理。筛选字段缺值时，`availability` 列出 `<字段>_missing`，并保留其余全部原因。目录索引记录的首个原因及其报错行为不变。类型错误等非法结构仍会被拒绝。

## 校验与发布边界

工具先核对构建号和摘要，再从同一缓存重新执行转换，要求规则、索引和战斗配置逐节一致。混合构建、错误形态编号、遗漏类型、错误别名、重复关联、缺少来源以及重复 JSON 键均会被拒绝。出现未登记的转换备注时也会停止，避免静默漏报。

终端摘要由逐形态记录重新计数得出，不含编号、名称、原始数值或路径。`mechanisms.json` 含逐形态记录，只留在被忽略的本机目录，不提交、不外传。公开摘要前，仍需由主控确认输入为授权的锁定版本。

## 下一步校准

1. 主控在本机对锁定版本运行上面的命令，核对 `own_totals` 和各机制原因计数。
2. 从本机记录中选取待测对象。先看 `missing_value` 和 `approximate`，再看训练场景会用到的 `unknown`。
3. 按[验证方案](net-validation.md)做实机测量，把结果写入独立证据。测量结论不回写本审计的状态。
4. 源字段或转换器有改动时，重新生成并另存审计目录。

测试只使用公开合成数据，没有读取本机游戏缓存，也没有运行训练或实机。因此这里不给出真实版本的覆盖数字。
