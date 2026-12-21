# 学徒单单位可见几何特征（`training.apprentice.local_view`）

[实现](../training/apprentice/local_view.py) · [离线测试](../tests/test_apprentice_local_view.py) · [配套动作菜单](apprentice-intents.md)

本模块为学徒动作菜单 `training.apprentice.intents.menu` 补充单单位可见几何特征，将单个己方席位当前公开视野（`sim.model.View`）与公开规则（`sim.rules.Rules`）映射为固定顺序、固定集合的 49 个普通整数特征 `dict[str, int]`，供骑兵、冲车、舰船及其他合法移动战斗单位共用。`training/apprentice` 为 PEP 420 命名空间包，不创建 `__init__.py`。

## 接口与教学行约定

- `features(view, actor_id, rules, home, bounds) -> dict[str, int]`
  - 参数列表与 `training.apprentice.intents.menu` 完全一致：
    - `view`：`sim.model.View`（兼容 `SystemsView`）。只读取本席当前 `own`、`visible`、`allies`、`owner`、`civ`、`techs`、`active_players`；绝不读取 `view.memory`、`view.tick`、`view.hz`、`unit.order`、未来状态、对局结果或教师标签。
    - `actor_id`：己方单位编号（普通 `int`，拒绝 `bool`）。
    - `rules`：`sim.rules.Rules`（兼容 `sim/reference.json`、`sim/standard.json` 及合法自定义规则）。
    - `home`：己方公开集合点 `tuple[float, float]`，有限数且满足 `0 <= x < width`、`0 <= y < height`。
    - `bounds`：地图尺寸 `tuple[int, int]`，两项均为正整数 `>= 1`。
  - 资格校验与 `intents.menu` 一致：仅支持己方已完成、非驻军、可移动、有有效武器且非工人的战斗单位；类型错误抛 `TypeError`，语义/边界不合法抛 `ValueError`。
- **与教学行（5 键 dict）的衔接**
  - 每条教学行结构为 `{"topic": str, "group": str, "x": dict[str, int], "legal": list[str], "label": str}`。
  - `x = features(view, actor_id, rules, home, bounds)` 的键顺序固定为 `FEATURE_NAMES`（49 项，不超过 60 项），所有值严格满足 `type(v) is int`，不包含组号、地图、随机种子、席位编号、对象编号、绝对 `(x, y)`、时间刻或动作标签。
  - 骑兵、冲车、舰船等不同主题共用同一特征键集合，无需任务标签；调用方按主题分开建模，并按整组 `group` 切分训练/验证/测试集。

## 常量、单位与缺失哨兵

| 常量 | 数值 | 说明 |
| --- | ---: | --- |
| `NEAR_RADIUS` | `10.0` 格 | 近处敌方类别计数半径（边缘间距 `sep <= 10.0`） |
| `SUPPORT_RADIUS` | `8.0` 格 | 局部可用友军支援计数半径（边缘间距 `sep <= 8.0`） |
| `MISSING_DIST` | `99999` | 无可见对应实体时的距离哨兵（真实距离截断于 `[0, 99998]` 厘格，永不冲突） |
| `MISSING_MARGIN` | `99999` | 无可见已完工敌方火力建筑或无可见经济目标时的余量哨兵（真实余量截断于 `[-99998, 99998]` 厘格，永不冲突） |
| `MISSING_FLAG` | `-1` | 无可见可攻击敌方经济目标时的路径火力区标志哨兵（与 `0`/`1` 严格分离） |

所有距离与余量均先按 `1e-6` 网格整数化以消除镜像浮点尾差，再换算为**厘格**（`ct`，即 `1 格 = 100 厘格`）整数。

## 49 项整数特征清单

### 1. 自身与归队（10 项）

| 特征名 | 单位 | 含义 |
| --- | --- | --- |
| `self_hp` | HP | 自身当前生命值（四舍五入非负整数） |
| `self_hp_pct` | % (`0..100`) | 自身当前血量占本席科技解析后上限 `actor.hp` 的百分比 |
| `self_is_water` | 0/1 | 自身是否水面介质（`actor.medium == "water"`） |
| `self_is_ranged` | 0/1 | 自身是否远程（`actor.reach >= 1.0`，与 `sim.combat.can_target` 同阈） |
| `self_is_cavalry` | 0/1 | 自身是否骑兵组（`actor.group == "cavalry"`） |
| `self_is_siege` | 0/1 | 自身是否攻城组（`actor.group == "siege"`） |
| `self_speed_ct` | 厘格/秒 | 自身移动速度（已含本席公开科技与文明加成） |
| `self_reach_ct` | 厘格 | 自身最大射程（已含本席公开科技加成） |
| `self_sight_ct` | 厘格 | 自身视野半径（已含本席公开科技加成） |
| `home_dist_ct` | 厘格 | 自身中心到公开集合点 `home` 的直线欧氏距离 |

### 2. 局部可用友方支援（7 项）

友方包含除自身外本席已完成非驻军单位（`view.own`，按 `rules.profile` 解析属性，需乘员建筑检查 `capacity_used > 0`）以及视野中已完成盟友单位（`view.visible` 中 `owner in view.allies` 且 `owner != view.owner`，因他席驻军数不公开，`needs_crew=True` 盟友建筑不计为已激活防御）。所有支援均要求 `attack > 0` 且 `sim.combat.can_target(ally_spec, actor_spec)`，并排除采集/商贸经济单位。

| 特征名 | 单位 | 含义 |
| --- | --- | --- |
| `ally_support_near` | 个 | `SUPPORT_RADIUS`（8 格）内可支援本单位的友方武装移动单位数 |
| `ally_same_medium_near` | 个 | 8 格内与自身同介质的友方武装移动支援数 |
| `ally_ranged_near` | 个 | 8 格内友方远程移动支援数（`reach >= 1.0`） |
| `ally_support_hp_near` | HP | 8 格内友方武装移动支援当前总生命值 |
| `ally_support_dist_ct` | 厘格 | 最近可见可支援友方武装移动单位的边缘间距（无则 `99999`） |
| `ally_same_medium_dist_ct` | 厘格 | 最近可见同介质友方武装移动支援的边缘间距（无则 `99999`） |
| `ally_defense_dist_ct` | 厘格 | 最近可见已激活友方防御建筑的边缘间距（无则 `99999`） |

### 3. 敌方分类近处数量与最近距离（11 类 × 2 = 22 项）

对每个类别 `b`，成对提供 `enemy_{b}_near`（`NEAR_RADIUS = 10.0` 格内数量，单位：个）和 `enemy_{b}_dist_ct`（所有可见同类敌方中的最小边缘间距，单位：厘格；无则 `99999`）。敌方统一只使用 `view.visible` 中 `owner not in allies` 的可见实体与公开基础规则 `rules.types[contact.kind]`。

| 类别 `b` | 判定规则（复用 `sim.combat.can_target` 与 `Spec` 字段） |
| --- | --- |
| `threat` | 已完工、非经济、`attack > 0`、可潜在开火（排除 `needs_crew and garrison <= 0`）且能反击本单位（`can_target(spec, actor)`）的可见敌方（含活跃防御建筑） |
| `spear` | 属于移动 `threat` 且对 `"cavalry"` 具正加伤（如 `spearman`、`pikeman`） |
| `melee_threat` | 属于移动 `threat` 且 `reach < 1.0` |
| `ranged_threat` | 属于移动 `threat` 且 `reach >= 1.0`（含陆地弓箭手/投石车与可跨岸打击的敌方战舰） |
| `eco` | 可被本单位攻击（`can_target(actor, spec)`）的非建筑经济单位（`gathers` 非空或 `group in {"worker", "merchant"}`，如村民、商车、渔船、商船） |
| `defense` | 敌方武装防御建筑（`footprint > 0`、`attack > 0`、可潜在开火且 `can_target(spec, actor)`，含未完工塔/堡/TC 地基，便于冲车与突袭识别） |
| `building` | 可被本单位攻击的敌方建筑（`footprint > 0` 且 `can_target(actor, spec)`） |
| `prod_bldg` | 可被本单位攻击的敌方产兵建筑（属于 `rules.types` 中任一移动单位的 `producer`/`producers`） |
| `eco_bldg` | 可被本单位攻击的敌方经济建筑（位于 `rules.supplies`、具 `accepts` 或 `housing > 0`） |
| `warship` | 已完工、非建筑、非经济、`attack > 0`、可潜在开火、`medium == "water"` 且与本单位可单向或双向交战（`hit_them or hit_me`）的敌方水面战舰；**渔船、商船、运输船绝不计入 `warship`** |
| `siege` | 已完工、非建筑、非经济、`attack > 0`、可潜在开火、`group == "siege"` 且与本单位可单向或双向交战的敌方攻城单位（如 `ram`、`mangonel`） |

### 4. 交战态势、火力半径余量与经济路径火力区（10 项）

| 特征名 | 单位 | 含义 |
| --- | --- | --- |
| `enemy_in_reach` | 个 | 处于自身有效射程 `[actor.minimum, actor.reach]` 内且可攻击的可见敌方数 |
| `enemy_threatening_here` | 个 | 自身当前位置落入其有效射程 `[spec.minimum, spec.reach]` 内的可见敌方 `threat` 数（区分塔/堡近身盲区 `minimum=1` 与 TC 零盲区 `minimum=0`） |
| `local_force_diff` | 个 | 局部兵力差：`ally_support_near + 1 - enemy_mobile_threat_near`（可为负） |
| `enemy_mobile_threat_hp_near` | HP | 10 格内可见敌方移动 `threat` 当前总生命值 |
| `defense_fire_margin_ct` | 厘格 | 到最近已完工敌方火力建筑（驻防 + 固定）的火力半径余量 `min(sep - reach)`；负值表示在火力半径内，无则 `99999` |
| `garrison_fire_margin_ct` | 厘格 | 到最近已完工需驻防敌方建筑（`needs_crew=True` 且 `garrison>0`，如 TC、码头）的火力半径余量 `min(sep - reach)`；无则 `99999` |
| `fixed_fire_margin_ct` | 厘格 | 到最近已完工固定防御建筑（`needs_crew=False`，如塔、城堡）的火力半径余量 `min(sep - reach)`；无则 `99999` |
| `in_defense_fire_count` | 个 | 当前位置落入其火力半径（`sep <= reach`）的已完工敌方火力建筑数量 |
| `eco_path_in_fire` | `-1/0/1` | 直赴最近可攻击敌方经济目标的直线段是否进入任何已完工敌方火力建筑半径（`-1`=无可见经济目标，`0`=安全或无可见敌方火力建筑，`1`=经过火力区） |
| `eco_path_fire_margin_ct` | 厘格 | 直赴最近可攻击敌方经济目标的直线段到全部已完工敌方火力建筑半径的最小余量 `min(seg_sep - reach)`；无可见经济目标或无可见火力建筑时为 `99999` |

## 介质区分、不变性与无泄漏保证

- **介质与阵营复用 `sim` 规则**：
  - 交互判定完全复用 `sim.combat.can_target(sa, sb)`（同介质或 `sa.reach >= 1` 或 `sb.footprint > 0`），因此陆地近战单位（骑士、冲车）不会把水面渔船计为可打经济目标，也不会把岸上敌方近战步兵计为舰船威胁；跨岸远程单位与战舰可按真实交战规则互认。
  - `fishing_ship` 与 `trade_ship` 均满足经济单位判定（`gathers` 非空或 `group == "merchant"`），`transport` 的 `attack == 0`，三者均不会被误判为 `warship`。
  - 友军统一通过 `allies = frozenset((*view.allies, view.owner))` 识别，兼容静态组队与 `sim.relations` 动态结盟，绝不把友军误判为敌人。
- **对称性、重映射与顺序无关**：
  - 所有几何量均基于相对距离、边缘间距及线段-正方形最短距离，不包含任何绝对坐标或世界方向符号，因此对**左右镜像、上下镜像、180° 旋转和平移**严格不变。
  - 所有计数、最小值与血量求和均在 `1e-6` 量化后的整数上完成，不依赖遍历顺序，且从不读取 `contact.id`、非自身的 `own.id`、席位数值或动作顺序，因此对**对象/席位编号重映射**和 **`view.visible` / `view.own` 任意重排**严格不变。
  - **平距不用 ID 选特征**：当多个敌方经济目标与本单位严格平距时，`eco_path_in_fire` 与 `eco_path_fire_margin_ct` 对所有平距目标与所有火力建筑取最小余量（最保守聚合），彻底消除平距下的 ID 或顺序偏差。

## 点位、半径与路径近似说明

本模块仅接收公开 `View`、`Rules`、`home` 与 `bounds`，**不接收地图地形网格 `Grid`、不运行 A\* 寻路、也不偷看敌方隐藏状态**，因此以下点位与半径特征本质上是快速几何近似：

1. **实体碰撞盒与边缘间距近似**：沿用 `sim.combat.separation` 的几何模型，将移动单位近似为圆（半径 `spec.radius`）、建筑近似为轴对齐正方形（边长 `spec.footprint`），按圆-圆或圆-正方形欧氏边缘间距计算，并以 `1 厘格 = 0.01 格` 量化。
2. **局部计数半径（`NEAR_RADIUS = 10.0`、`SUPPORT_RADIUS = 8.0`）**：采用直线边缘间距截断，不反映墙体、悬崖、树林或海峡造成的实际绕行路程；跨水陆交互仅通过 `sim.combat.can_target` 与 `spec.medium` 过滤。
3. **归队距离 `home_dist_ct`**：为自身中心到公开点 `home` 的直线欧氏距离近似，不保证 `home` 所在点位无障碍或与当前介质连通（与 `intents.menu` 对 `home` 的边界约定一致）。
4. **驻防与固定防御火力半径近似**：`Contact` 不暴露敌方建筑内的实际驻军数，也不暴露敌方隐藏射程科技（如箭羽/锥头箭）。因此 `garrison_fire_margin_ct` 对所有已完工且 `needs_crew=True, garrison>0` 的敌方建筑保守假设其随时可能驻军开火，并统一采用公开基础 `spec.reach` 估算外缘余量 `sep - reach`；塔/堡的近身 `minimum` 盲区不从余量中扣减，而是通过 `enemy_threatening_here` 的 `[minimum, reach]` 精确区间另行给出。
5. **到最近经济目标路径火力区近似**：`eco_path_in_fire` 与 `eco_path_fire_margin_ct` 解析计算从 `unit.pos` 到最近可攻击经济目标中心 `contact.pos` 的**直线段**到每个已完工敌方火力建筑正方形占地的精确最小边缘间距再减去 `spec.reach`。它不模拟 A\* 绕开建筑/地形的路径、不提前在 `actor.reach` 攻击距离处止步，也不预测目标移动；若多个经济目标平距，按全部平距目标中最危险（最小余量）的一条给出保守估计。
