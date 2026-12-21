# 学徒军事动作词表（`training.apprentice.intents`）

[实现](../training/apprentice/intents.py) · [离线测试](../tests/test_apprentice_intents.py)

本模块把单个己方席位的公开视野（`sim.model.View`）与公开规则（`sim.rules.Rules`）映射为学生可直接执行的有限军事动作菜单，并提供从 `sim.model.Order | None` 到动作键的严格反向编码。`training/apprentice` 为 PEP 420 命名空间包，不创建 `__init__.py`。

## 接口约定

- `menu(view, actor_id, rules, home, bounds) -> dict[str, Order | None]`
  - `view`：`sim.model.View`（兼容 `SystemsView`）。只读取本席 `own`、`visible`、`allies`、`owner`、`civ`、`techs`、`active_players`，绝不读取示范者决定或世界隐藏状态。
  - `actor_id`：己方单位编号（普通 `int`）。
  - `rules`：`sim.rules.Rules`（兼容 `sim/reference.json`、`sim/standard.json` 及合法自定义规则）。
  - `home`：己方集合点 `tuple[float, float]`，必须为有限坐标且满足 `0 <= x < width`、`0 <= y < height`。
  - `bounds`：地图尺寸 `tuple[int, int]`，两项均为正整数 `>= 1`。
  - 返回有序且键值均唯一的非空 `dict[str, Order | None]`：所有键均为非空纯语义动作字符串（不包含组号、地图、随机种子、席位编号或对象编号），可直接作为教学行中的 `legal = list(m.keys())`；所有非 `None` 值均为可立即提交给 `sim.World.issue` 的合法 `Order`。
- `encode(menu, order) -> str | None`
  - 对 `order`（`sim.model.Order | None`）做严格值匹配（拒绝布尔伪装整数或非法字段）。
  - `order is None` 匹配值为 `None` 的动作键（默认首项 `"keep"`）。
  - 若 `order` 不等于 `menu` 中的任何候选，严格返回 `None`，不做近似替换，也不回补候选。

## 支持对象与资格校验

`menu` 仅支持**己方已完成、非驻军、可移动、有有效武器且非工人的战斗单位**。以下情形统一抛出 `ValueError`（类型错误抛 `TypeError`）：

- `actor_id` 不在 `view.own` 中，或本席已战败（`view.active_players` 非空且不含 `view.owner`）。
- 单位未完成（`not unit.finished`）或处于驻军/登船状态（`unit.inside != 0`）。
- 不可移动建筑或零速实体（`spec.footprint > 0` 或 `spec.speed <= 0`）。
- 工人/采集单位（`bool(spec.gathers)` 或 `spec.group == "worker"`，如 `villager`、`fishing_ship`）。
- 无武器单位或需乘员但当前空载的单位（`spec.attack <= 0`，或 `spec.needs_crew and unit.capacity_used <= 0`，如 `transport`、`fishing_ship`、`trade_ship`、`trade_cart`、`monk`）。

己方单位属性通过 `rules.profile(view.civ, view.techs)` 按公开科技与文明解析（例如射程升级会影响 `sim.combat.can_target`）；敌方目标统一仅用公开基础规则 `rules.types[contact.kind]`，不读取敌方隐藏科技或文明。

## 固定动作顺序与目标分组

菜单按固定语义顺序生成，并对重复 `Order` 按首次出现位置去重，保证无重复候选：

| 顺序 | 动作键 | 对应 `Order` | 语义说明 |
| --- | --- | --- | --- |
| 1 | `keep` | `None` | 固定首项：不发新命令，由基础执行层维持单位当前行为 |
| 2 | `guard` | `Order(actor, "guard")` | 原地警戒，仅向射程内合法敌方开火、不追击 |
| 3 | `withdraw` | `Order(actor, "move", point=home)` | 向己方公开集合点 `home` 撤退 |
| 4 | `attack_threat` | `Order(actor, "attack", h)` | 最近可见活跃威胁：已完成、非工人、`attack > 0` 且能反击本单位（`can_target(target, actor)`） |
| 5 | `attack_economy` | `Order(actor, "attack", h)` | 最近可见移动经济单位（`not footprint` 且具 `gathers` 或 `group in {"worker", "merchant"}`，覆盖陆地村民/商车与水面渔船/商船） |
| 6–12 | `attack_<group>` | `Order(actor, "attack", h)` | 按兵种分组的最近可见非经济移动目标：依次为 `infantry`、`cavalry`、`archer`、`skirmisher`、`siege`、`ship`、`support`（若自定义规则出现其他移动分组则按字典序追加，并避免与保留键冲突） |
| 13 | `attack_building` | `Order(actor, "attack", h)` | 最近可见敌方建筑（`footprint > 0`），便于冲车与攻城单位拆建 |
| 14 | `attack_defense` | `Order(actor, "attack", h)` | 最近可见武装/防御建筑（`footprint > 0` 且 `attack > 0`，含未完工塔/堡地基） |
| 15 | `attack_production` | `Order(actor, "attack", h)` | 最近可见产兵建筑（`footprint > 0` 且属于 `rules` 中任意移动单位的 `producer`/`producers`） |
| 16 | `attack_eco_building` | `Order(actor, "attack", h)` | 最近可见经济建筑（`footprint > 0` 且属于 `rules.supplies`、含 `accepts` 或 `housing > 0`） |

所有攻击候选均只来自 `view.visible`，严格排除：
- 己方及友军（`contact.owner == view.owner` 或 `contact.owner in view.allies`，同时兼容静态队伍与 `sim.relations` 动态结盟/停战）；
- 不可打目标（`not sim.combat.can_target(actor_spec, target_spec)`，例如陆地近战单位与冲车不能攻击水面舰船，但可攻击近岸码头；远程陆军与战舰可跨海岸线互打）；
- 与已有候选完全相同的重复 `Order`。

## 方向/ID 偏差控制、命令稳定性与镜像

同一分组内按十元组升序选取最近目标（所有浮点量按 `1e-6` 网格四舍五入为整数，消除镜像浮点尾差）：

1. 边缘战斗间距 `_separation`（与 `sim.combat.separation` 同式，镜像与换座不变）；
2. 中心欧氏距离（处理贴身重叠 `separation == 0` 情况）；
3. 是否当前攻击目标（`unit.order.verb == "attack" and contact.id == unit.order.target` 优先）：距离持平时维持当前目标以提升命令稳定性；
4. 目标生命值 `contact.hp`（低血优先，与 `sim.combat._target` 一致）；
5. 目标到己方 `home` 的距离（等距时优先拦截逼近本阵的目标，镜像不变）；
6. 完工状态（已完成优先于未完工地基）；
7. 公开类型名 `contact.kind`；
8. 基于 `home`、单位位置与 `bounds` 推导的局部镜像协变相对坐标 `((ex - ux) * sx, (ey - uy) * sy)`，消除世界坐标系绝对方向偏差；
9. 仅在所有几何与公开属性完全重合时，才用 `contact.id` 作最终确定性全序兜底。

几何边界说明：若 `home` 与单位同时恰好位于某条地图中轴线上（例如 `hy == height / 2` 且 `uy == hy`），水平反射不翻转纵轴而 180° 旋转会翻转纵轴，此时局部纵轴退化为 `sy = 1`，保持水平镜像一致；只要基地或单位偏离中轴，水平/垂直镜像与 180° 旋转均严格对称。

## 四类边界情形处理约定

1. **命令已有**：若单位当前 `unit.order` 已等于 `guard`、`withdraw` 或某个 `attack_*` 候选，该候选仍保留在 `menu` 中不删除。
   - 若示范器像 `sim.settlement.Governor.send` 一样抑制重复指令而输出 `None`，`encode(m, None)` 映射为 `"keep"`，不改写路径/前摇/瞄准状态；
   - 若示范器显式重复发出同一 `Order`，`encode(m, order)` 仍能精确命中对应动作键，且 `sim.World._command` 对 `u.order == order` 为幂等空操作，同样不重置路径或前摇；
   - 若两个同类目标严格等距，排序规则优先保留当前攻击目标 `unit.order.target`，避免来回抖动。
2. **目标丢失**：当先前攻击的目标退入战争迷雾、被消灭或登船时，它可能仍留在 `view.memory`，但已不在 `view.visible`。
   - `menu` 绝不从 `view.memory` 构造攻击候选（否则 `sim.World.issue` 会以 `no_visible_enemy` 拒收）；
   - `encode(m, Order(actor, "attack", lost_handle))` 返回 `None`；
   - `"keep"` 仍合法：若学生选 `"keep"`，由 `sim.combat.plan` 沿最后观测位置追寻记忆目标或自然转入 `idle`。
3. **不可在候选中精确表达**：对于任意非 `home` 移动点、`assault`、`idle`、`board`、`gather`、同组中非最近的敌方目标、友军/迷雾/不可打目标或他人单位指令，`encode(m, order)` 严格返回 `None`。`menu` 从不读取示范者决定，也不按示范命令动态补插候选。
4. **撤退点不保证可达/受阻**：`menu` 只接收地图尺寸 `bounds`，不接收地形网格 `Grid`，因此仅保证**指令协议合法性**（`home` 落在 `[0, width) x [0, height)` 内，确保 `sim.World.issue` 受理 `Order(actor, "move", point=home)`），不保证物理路径可达。
   - 若 `home` 落在己方实心建筑（如城镇中心占地）、墙体围死区域，或陆地集合点被用于水面舰船，`sim.World.issue` 仍正常受理该指令，随后 `sim.combat.travel` 在步进时发出 `blocked` 事件并令单位安全停在原地，不报错、不穿障；
   - 调用方应尽量按陆/海兵种提供开阔且介质匹配的己方集合点。
