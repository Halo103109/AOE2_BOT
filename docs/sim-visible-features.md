# 无人格学生的战争迷雾战术观测接口

模块：[training/sim_env/visible_features.py](../training/sim_env/visible_features.py) · 单测：[tests/test_sim_visible_features.py](../tests/test_sim_visible_features.py) · 依赖公开视图：[sim/model.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/model.py) · [sim/rules.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/rules.py)

本模块把 `sim.model.View`（兼容 `SystemsView`）投影为固定边界、无席位人格、无裁判信息泄漏的 seat-local 战术观测接口，只依赖 Python 3.11+ 标准库和仓库内 `sim/` 的公开静态规则。不修改现有训练输入，不读取 `World`、裁判报告、其他席位视图或外部文件，也不宣称任何真实教师或实机行为。

## 1. 接口边界与隔离约定

- **唯一输入**：`VisibleFeatureProjector.observe(view, *, focus_point=None)` 与无状态快捷入口 `project_view(view, ...)` 仅接受不可变的 `sim.model.View` 实例（拒绝 `World` 或任意字典），以及公开静态 `Rules` 与 `ProjectionConfig`。
- **禁止泄漏项**：
  - 不读取 `World`、裁判日志、随机流或敌方资源库存。
  - 不把 `view.owner`、`view.allies` 原始编号或顺序、`view.active_players` 原始编号、己方 `Own.id`、接触句柄 `Contact.id`、`Contact.owner`、`building_workers` 句柄、己方 `Order` 原始目标或资源句柄输出为特征，也不以句柄或席位号作为排序 tie-breaker。
  - 己方最大血量与属性由本席 `rules.profile(view.civ, view.techs)` 推导；对可见或记忆中的外方对象，**仅**使用公开基准 `rules.types`，绝不猜测或读取敌方隐藏科技、文明加成或隐藏驻军。
- **任意人数与不对称队伍**：不假设 1 号席、2 号席或上限 8 席。按 `frozenset(view.allies) | {view.owner}` 划分同盟与敌方，直接支持 1v1、2v1（如两名真人组队对一名 AI）、1v2、多人混战、非连续正整数席位号及超过 8 席场景；同盟席位编号重排或换序时输出逐字段一致。
- **有界性与时序连续性**：
  - 全部单位与建筑由公开 `Spec` 属性确定性归入 11 个固定战术类别 `TACTICAL_CATEGORIES`（`worker`、`infantry`、`anti_cavalry`、`cavalry`、`archer`、`skirmisher`、`siege`、`naval`、`support`、`defensive_building`、`other_building`）。
  - 危险位置列表 `hazards.items` 受 `ProjectionConfig.max_hazards`（默认 `8`）硬性截断并记录 `truncated_count`；所有距离受 `distance_cap`（默认 `128.0`）封顶；`flat_features()` 始终输出定长、有限浮点向量与同步 `known_mask`。
  - 同一拍重复传入相同 `View` 保持幂等；同拍查询不同 `focus_point` 不污染步间历史；同拍传入矛盾 `View`、跨席位混用或时间倒退均显式抛 `ValueError`，换局调用 `reset()`；支持 `copy.deepcopy` 以便与 `Environment.fork()` / `SessionAdapter.fork()` 同步分叉。

## 2. 未知值与已知零分离

所有可能受战争迷雾、无侦察、无己方参考点、无历史步或无盟友影响的标量均封装为 `Measured(value, known, reason)`：

- **已知值**（含已知零）：`known=True`、`value` 为有限数值、`reason=""`。例如：第 2 步未掉血时 `damage.recent_hp_loss == Measured.of(0.0)`；己方无骑士时 `own.counts["cavalry"] == 0`；无盟友对局中 `support.ally_visible_combat_count == Measured.of(0)`；`flat_features()` 中对应 `(0.0, True)`。
- **未知值**：`known=False`、`value=None`、`reason` 为显式原因字符串（如 `"no_history"`、`"no_visible_enemy"`、`"no_visible_combat_enemy"`、`"no_scouted_hazard"`、`"memory_expired"`、`"no_own_anchor"`、`"no_vision"`、`"no_allies"`、`"no_visible_ally"`、`"no_active_roster"`）；`flat_features()` 中对应 `(0.0, False)`，避免把“未侦察 / 无历史”混同为数值 `0`。

## 3. 六类特征摘要与记忆撤销语义

| 特征域 | 主要结构字段 | 记忆与边界说明 |
|---|---|---|
| 己方已知构成 | `own.counts`（11 类）、`combat_count`、`worker_count`、`building_count`、`foundation_count`、`garrisoned_count`、`queued_count`、`hp_ratio`、`combat_hp_ratio`、`age`、`pop`、`pop_limit`、`pop_headroom`、`stock` | 仅统计本席 `view.own` 与本席已交付库存；未完工地基单列 `foundation_count`，不计入受伤或掉血。 |
| 可见敌人类别与距离 | `enemies.visible_counts`、`visible_nearest_distance`、`nearest_distance`、`nearest_combat_distance`、`min_hp_ratio`、`visible_building_workers`、`visible_distinct_factions` | 仅统计当前 `view.visible` 中 `owner not in allies` 的对象；无可见敌人或无视野时距离与最小血量比均为 `Measured.unknown(...)`；`visible_building_workers` 仅计入当前可见的敌方施工工人，不暴露句柄与未生效订单。 |
| 附近支持 | `support.own_combat_count`、`own_combat_hp`、`own_defensive_cover_count`、`ally_visible_*`、`nearest_visible_ally*_distance`、`total_nearby_combat_count` | 以显式 `focus_point` 或本席活跃作战/移动单位质心为局部锚点，统计 `support_radius` 内己方与可见盟友战斗力，以及公开射程覆盖锚点的己方/可见盟友防御建筑；兼容 `SystemsView` 共享视野标记 `shared_vision_active`，绝不读取视野外未见盟友。 |
| 本方掉血 | `damage.damaged_unit_count`、`missing_hp_total`、`recent_hp_loss`、`recent_units_lost`、`recent_hp_loss_rate` | 首帧（或无状态 `project_view`）步间掉血为 `Measured.unknown("no_history")`；后续帧按本席内部前后拍对比计算掉血与减员，未受伤明确返回 `Measured.of(0.0)`；己方建筑施工增血不触发误报。 |
| 已侦察危险位置 | `hazards.items`（`ScoutedHazard` 元组，上限 `max_hazards`）、`visible_count`、`memory_count`、`in_danger_zone_count`、`nearest_distance`、`nearest_defensive_building_distance`、`max_danger_radius` | 覆盖当前可见及未过期记忆中的已完工敌方战斗单位与防御建筑（`attack > 0 and not gathers and finished`）；未完工敌方防御地基不计为开火危险；按公开 `Spec.reach + hazard_margin` 估算危险半径并保留 `needs_crew` 公开属性，不泄漏敌方隐藏驻军；不含句柄与席位号。 |
| 撤销过期记忆 | `enemies.memory_counts`、`memory_total`、`expired_memory_count`、`revoked_since_last`、`scout_state` | 对 `view.memory` 中敌方条目按类别分别施加有限 TTL：`mobile_memory_ttl_s`（默认 15s）与 `building_memory_ttl_s`（默认 60s）。超过 TTL 的旧记忆立即从 `memory_counts` 与 `hazards` 中撤销；在 TTL 前重侦空地导致内核清空 `view.memory` 时同步撤销并计入 `revoked_since_last`；同条目不重复计次，重新进入视野后恢复为 `source="visible"`、`age_s=0.0`。盟友记忆条目与视野内击杀不触发敌方记忆撤销计数。 |

## 4. 特征类别与仓库内 PER 资料的对应关系

下表**严格依据本仓库已有源码与静态分析文档**整理，不引用外部未核验材料，亦不推断真实游戏或外部教师的运行行为。仓库无实证支持的项均明确标为**待核**。

| 本接口特征类别 | 仓库已有 PER 对应线索 | 依据文件 | 缺口与待核项 |
|---|---|---|---|
| **己方已知构成**（兵种/建筑/人口/时代/己方库存） | `unit-type-count`、`unit-type-count-total`、`building-type-count`、`building-type-count-total`、`population`、`military-population`、`civilian-population`、`housing-headroom`、`population-headroom`、`current-age`、`food/wood/gold/stone-amount`；局部编组可用 `up-find-local` + `up-get-search-state`。 | [sim/per/language.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/language.py)、[sim/per/controller.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/controller.py)、[sim/per/bindings.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/bindings.py)、[tools/per_vm.py](../tools/per_vm.py)、[docs/teacher-control.md](teacher-control.md) | 11 类战术归类与原生负数兵种线/类 ID（如 `-287`、`cavalry-class`）及全部文明替代单位的完整映射仅覆盖子集；驻军内部精确计数与全军总血量比无单一 PER 事实，**待核**。 |
| **可见敌人类别与距离** | `players-unit-type-count`（在 `sim.per` 中近似为当前可见计数）；`sn-focus-player-number` + `up-find-remote` + `up-filter-distance` + `up-clean-search`（`object-data-distance`, 44）+ `up-set-target-object` + `up-get-point`（`position-object`, 12）+ `up-get-point-distance`；可见施工工人对应 `up-remove-objects ... object-data-action != actionid-build`（5 / 602）。 | [sim/per/targeting.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/targeting.py)、[sim/per/README.md](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/README.md)、[docs/per-protocol.md](per-protocol.md)、[docs/teacher-control.md](teacher-control.md)、[docs/teacher-flow.md](teacher-flow.md)、[tools/teacher_tactics.py](../tools/teacher_tactics.py) | `players-unit-type-count` 与 `up-find-remote` 在实机迷雾下是否含残留建筑记忆、与 `up-point-explored == 15` 联用边界，以及多敌方席位（1v2/混战）轮询 `sn-focus-player-number` 聚合最近敌距与预算开销，仓库无实机验证证据，**待核**。 |
| **附近支持**（己方近邻、可见盟友及防御建筑覆盖） | 己方近邻可用 `up-set-target-point` + `up-filter-distance` + `up-find-local` + `up-get-search-state`；盟友身份识别有 `player-in-game`、`stance-toward <p> ally`、`players-stance <p> ally`；`sim.per` 的 `up-find-remote` 允许把 `sn-focus-player-number` 设为任意席位。 | [sim/per/targeting.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/targeting.py)、[sim/per/controller.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/controller.py)、[tools/per_vm.py](../tools/per_vm.py) | 仓库对官方与第三方镜像的静态统计（[teacher-control.md](teacher-control.md)、[teacher-flow.md](teacher-flow.md)）未见盟友附近支援计数、盟友防御建筑射程覆盖或动态外交共享视野区分的实证规则，**待核**。 |
| **本方掉血与减员** | 粗粒度受袭标记有 `town-under-attack`（`sim.per` 仅为近似）；事件类 `up-get-threat-data` 在 `sim.per` 属缺失通道（写入 `-1`），在 `tools/per_signals.py` 仅作离线夹具；单对象血量属性有 `object-data-hitpoints`（10）。 | [sim/per/controller.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/controller.py)、[sim/per/bindings.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/bindings.py)、[tools/per_signals.py](../tools/per_signals.py)、[tools/teacher_tactics.py](../tools/teacher_tactics.py) | 原生 PER 无单拍己方总掉血量、掉血速率与精确单步减员事实；以 Goal 跨拍差分 `unit-type-count` 会与新造单位抵消，逐对象读取 `object-data-hitpoints` 受 240 列表上限与 32 元素/规则预算约束（[per-budget.md](per-budget.md)），均无实机验证，**待核**。 |
| **已侦察危险位置与撤销过期记忆** | 远端搜索城堡（`82`）、城镇中心（`109`）、长枪系并读 `up-get-point position-object`；点可见性复查有 `up-point-explored <pt> == 15`；时间戳与超期判断有 `game-time`、`up-get-fact 0`、`enable-timer` / `timer-triggered` 与 Goal 寄存器。 | [sim/per/language.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/language.py)、[sim/per/targeting.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/targeting.py)、[docs/teacher-flow.md](teacher-flow.md)、[tools/per_signals.py](../tools/per_signals.py) | 原生 PER 没有内置多槽危险记忆表与自动 TTL 撤销；[teacher-flow.md](teacher-flow.md) 明确记录远端城堡搜索未证实连到规避撤离；Goal 槽位维护、清空策略、以及 `needs_crew` 建筑隐藏驻军不可观测边界，均无实机验证，**待核**。 |
| **未知值与已知零分开** | `sim.per` 与 `per_signals.py` 用 `-1` / `(-1, -1)` 标示无选中对象或缺失通道，`up-get-search-state` 返回命中数；项目审计口径（[teacher-trials.md](teacher-trials.md)、[sim-input-scope.md](sim-input-scope.md)）明确区分 `unknown` 与 `0`。 | [sim/per/targeting.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/targeting.py)、[sim/per/controller.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/controller.py)、[tools/per_signals.py](../tools/per_signals.py)、[docs/teacher-trials.md](teacher-trials.md)、[docs/sim-input-scope.md](sim-input-scope.md) | 原生引擎在空搜索、索引越界或目标失效时可能保留旧目标或旧 Goal 值（[teacher-flow.md](teacher-flow.md) 第 5 条），各类 `up-*` 查询无结果时究竟写 `-1`、写 `0` 还是保持旧值尚无实机对照表，脚本侧必须显式初始化有效标志位，**待核**。 |

## 5. 最小使用示例与离线复测

```python
from sim.match import Match
from training.sim_env.session_adapter import SessionAdapter
from training.sim_env.visible_features import ProjectionConfig, VisibleFeatureProjector

cfg = Match(teams=(6, 6, 9), terrain="coast", limit_s=120)
env = SessionAdapter.match(cfg, manual=(1, 2), seed=42, max_steps=10)

projector = VisibleFeatureProjector(
    config=ProjectionConfig(mobile_memory_ttl_s=15.0, building_memory_ttl_s=60.0, max_hazards=8)
)
obs0 = projector.observe(env.observe(1))
names, values, known_mask = obs0.flat_features()
step = env.step({1: [], 2: []})
obs1 = projector.observe(step[1].next_view)
```

在仓库根目录用 Python 3.11+ 标准库离线执行：

```bash
python3 -E -S -B -m unittest tests.test_sim_visible_features -v
```

## 6. 已知限制与未完成项

- 本模块仅完成模拟器 `View` 到 seat-local 有界特征的离线投影与单测，尚未接入任何策略训练循环，未修改既有训练输入或导出格式，也未在真实《帝国时代 II》引擎中校验与原生 PER 事实的逐拍一致性。
- 危险半径 `reach + hazard_margin` 基于公开规则静态射程，不估计敌方未知铁匠铺射程升级或城镇中心/码头隐藏驻军状态。
- 未提供默认奖励函数或人格权重；不同风格或风险偏好的上层策略应在本观测接口之外独立决策。
