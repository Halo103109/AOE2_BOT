# 无人格通用版采集与工地决策可见性复核

2026-12-20 · 交叉依据：[战术脚本](teacher-tactics.md) · [工地对照](teacher-foundations.md) · [分配表适配](teacher-schedule.md) · [调工模仿](worker-clone.md) · [工种范围](sim-input-scope.md) · [工种数值](sim-work.md) · [原生边界](native-ai.md) · [PER 预算](per-budget.md)

本复核独立交叉核对当前仓库的模拟器观察边界、仅评估量与自研 PER 生成/解释能力。**不新增门禁、不重复全局计划、不编造游戏机制或新接口名、不凭 `.per` 词法计数断言实际发令；无实测凭据项一律记作未知。**

## 1. 证据来源分层

| 来源类别 | 本仓对应对象 | 强度与边界 |
|---|---|---|
| 第三方静态筛选 | 标称 Immortal 0.10f / Barbarian 2.18 镜像（[teacher-control.md](teacher-control.md)、[teacher-flow.md](teacher-flow.md)、[teacher-tactics.md](teacher-tactics.md)） | 仅内存词法与短路径静态计数；原包一致性、授权、分支可达性、坐标换算与实机发令均**未知** |
| 官方对手 | 本机 Build 188329 `PromiDE.per2` 树（26 PER + 2 XS，[teachers-audit.md](teachers-audit.md)、[tools/per_profile.py](../tools/per_profile.py#L74-L117)） | 已校验文件摘要，合并全部条件分支计数；单局实际启用的规则、接单与胜负贡献均**未知** |
| 公开分配模板 | Strategy Builder 1.0 Alpha 与 10 月快照（两版输入一致仅计 1 份，[teacher-schedule.md](teacher-schedule.md)） | 仅 54 行 `fixed` 节点表达明确整时代配额；68 条 `build-order`、147 个 `maybe`、6 项重调工开关均无执行证据 |
| 自己合成的标签 | 离线模拟生成的反事实与模仿数据（[worker-clone.md](worker-clone.md)、[teacher-foundations.md](teacher-foundations.md)、[site-policy.md](site-policy.md)、[sim-camps.md](sim-camps.md)） | 来自自研控制器与公开/参考规则，仅作离线因果与误差对照，非原版教师轨迹或实机强度证据 |

## 2. 调工、开矿/补木、工地救援与转岗能力对照

| 决策项 | 模拟器控制器此刻可见与可执行 | 仅评估可见（策略禁用） | 现有自研 PER 可读/可发或待实机核验 | 来源强度与路径/函数/行引用 |
|---|---|---|---|---|
| 调工：基础资源配比与采集点派工 | `View` 暴露 `stock`/`age`/`own`（`order`/`cargo`/`cargo_kind`/`resource_id`）、本席首见负句柄 `resources`、`SystemsView.harvest_sources`；`prepare()` 仅放行本席命名空间 `gather`/`idle` | 未侦察点及真实余量、他席农田、`Unit.work` 定点进度、`Harvest` 内部 `prep_left`/`decay_acc`/`ripe`/`yield` 及双分录审计 | 0.5.6 仅在 `economy()` 按 `DUE`（15 游戏秒脉冲）写 `sn-*-gatherer-percentage`，`Plan('BF')` 另控开局农田/科技门控，无单工人 `gather` 或 `up-retask-gatherers`；`sim/per` 靠 `Budget.quotas` 近似；实机引擎调工节奏与配额维持率**待实机核验（未知）** | 公开分配模板 + 自己合成的标签 + 模拟器内核：[sim/model.py](../sim/model.py#L138-L190)、[sim/world.py](../sim/world.py#L326-L358)、[sim/session/orders.py](../sim/session/orders.py#L70-L116)、[sim/economy.py](../sim/economy.py#L189-L210)、[sim/harvest.py](../sim/harvest.py#L963-L1061)、[tools/per_program.py](../tools/per_program.py#L69-L76)、[tools/per_economy.py](../tools/per_economy.py#L20-L45)、[tools/opening_plan.py](../tools/opening_plan.py#L21-L55)、[sim/per/budget.py](../sim/per/budget.py#L44-L53)、[tools/teacher_schedule.py](../tools/teacher_schedule.py#L43-L100)、[training/worker_clone/model.py](../training/worker_clone/model.py#L59-L91) |
| 调工：文明工种倍率、载量与田/渔场续造 | `View.civ`/`techs`/`disabled`、`Own.resource_id` 与已见 `resources` 零余量；农田/鱼陷阱耗尽无占用时发 `renew` | `work-v1` 未套用的 52 条暂缓工种指令（7 文明含 `muisca` 团队项）、`calibrated=false` 校准缺口、田地 `ripe` 上限与升级缩放 | 0.5.6 仅按村民数/时钟/木量上限发 `(build farm)`，无渔船、鱼陷阱或文明专属调工；`sim/per` 由 `Budget.build_site` 将耗尽田转为 `renew`；实机自动续种、高棉免往返与暂缓加成**待实机核验（未知）** | 本机数值静态筛选 + 模拟器内核：[sim/economy.py](../sim/economy.py#L162-L186)、[sim/settlement.py](../sim/settlement.py#L187-L208)、[tools/per_economy.py](../tools/per_economy.py#L78-L83)、[sim/per/budget.py](../sim/per/budget.py#L73-L86)、[tools/sim_input_scope.py](../tools/sim_input_scope.py#L114-L176)、[sim-work.md](sim-work.md) |
| 开矿/补木：远矿与伐木营地补建触发 | 已见资源坐标与上次目击余量、己方营地位置与间距、己方库存与采集人数；满足 `camp_distance`/`min_remaining` 或收益估计时发 `build` | 未侦察资源与敌堡火力、反事实分支净增量（`cash`/`adjusted`）、建成后是否实际产生首笔交货 | 0.5.6 仅在 `building-type-count-total < 1` 时建首座伐木场/采矿场，旧营仍在时无补建第 2 座路径，未写营地最大距离 SN；官方用 `wood-building`/`gold-building` 别名建造、镜像含营地搜索与距离 SN 写入均仅静态计数；实机补建触发与回本**待实机核验（未知）** | 第三方静态筛选 + 官方对手 + 模拟器反事实：[sim/settlement.py](../sim/settlement.py#L502-L526)、[tools/per_economy.py](../tools/per_economy.py#L55-L64)、[tools/per_profile.py](../tools/per_profile.py#L97-L106)、[tools/sim_camps.py](../tools/sim_camps.py#L100-L156)、[teacher-control.md](teacher-control.md)、[sim-camps.md](sim-camps.md) |
| 开矿/补木：选址占位、火力避让与回程交付 | 己方 `own`/`visible`/`memory` 占位、`siting` 自记未确认下单缓存、`survey()` 检格心可见、已知路由层 `w.routes[owner]`（迷雾林木未再侦察前仍视为阻挡）；视野内下 `build`，交付按 `select_dropoff` 选仓 | 迷雾内真实阻挡物坐标（`Session` 将 `occupied`/`no_landing` 遮蔽为 `rejected`）、砍空林木瞬间打开的物理通路 `Passage.harvested`、物理层 `travel_grid` 局部隔障与逐拍回程折线 | 0.5.6 仅发无坐标 `(build ...)`，未用 `up-set-placement-data`/`up-pending-placement`；`sim/per` 将 `build`/`can-build` 标为近似并复用公共选址；实机引擎落点、被堵重试与回程拥挤**待实机核验（未知）** | 模拟器内核与离线诊断：[sim/economy.py](../sim/economy.py#L114-L140)、[sim/settlement.py](../sim/settlement.py#L347-L411)、[sim/dropoff.py](../sim/dropoff.py#L192-L240)、[sim/passage.py](../sim/passage.py#L40-L66)、[sim/session/core.py](../sim/session/core.py#L218-L222)、[sim/per/bindings.py](../sim/per/bindings.py#L44-L46)、[sim-siting.md](sim-siting.md)、[sim-camp-lifetime.md](sim-camp-lifetime.md) |
| 工地救援：未完工地基增援与取消 | 己方 `Own` 的 `finished=False`/`hp`/`pos`/`order`、`visible` 敌军；可发 `finish` 增援，启 `construction` 后可发 `cancel_build` 按剩余工时比例退款 | 地基 `builders_needed` 剩余工时、多人施工小数余量 `_BuildProgress.remainder`、敌方目标命令与埋伏骑兵、合成分数 `utility` 与反事实三动作收益 | 0.5.6 仅设 `sn-cap-civilian-builders=7`，0 条 `up-target-objects`，无低血地基筛选、撤工或取消；`sim/per` 的 `Targeting.attack` 仅支持攻击，未把对象令映射到 `finish`/`cancel_build`；实机工人接单、精确点换算与完工率**待实机核验（未知）** | 第三方静态筛选（Immortal 焦点设己方查未完 TC/城堡低血首项）+ 自己合成的标签：[sim/economy.py](../sim/economy.py#L211-L231)、[sim/construction.py](../sim/construction.py#L227-L368)、[tools/per_economy.py](../tools/per_economy.py#L5-L16)、[sim/per/targeting.py](../sim/per/targeting.py#L82-L88)、[tools/teacher_tactics.py](../tools/teacher_tactics.py#L91-L138)、[tools/site_agents.py](../tools/site_agents.py#L24-L41)、[training/site_policy/model.py](../training/site_policy/model.py#L14-L46) |
| 工地救援：完工受损修补与基地驻防撤离 | 己方 `Own` 的 `finished=True`/`hp`/`capacity_used` 与 `visible` 来袭敌军；启 `construction` 可对完工建筑/船/器械发 `repair`（地基返 `unfinished`），主基地可发 `board`/`unload` | `_RepairLedger` 精确余数与同拍多工收尾顺序、敌方真实驻军数量（`exposed()` 仅按建筑类型估计射程） | 0.5.6 无定向 `repair`、无主基地手动驻防/卸载命令，仅靠 `town-under-attack` 触发封建补枪兵或求援信号；`sim/per` 无 `repair`/`board`/`unload` 动作映射；实机引擎自动修补与鸣钟躲避阈值**待实机核验（未知）** | 模拟器内核与边界核验：[sim/construction.py](../sim/construction.py#L304-L320)、[sim/settlement.py](../sim/settlement.py#L826-L853)、[tools/per_economy.py](../tools/per_economy.py#L96-L99)、[tools/generals.py](../tools/generals.py#L99-L107)、[repair-under-fire.md](repair-under-fire.md) |
| 工地辨识：敌方施工与补种信号（受袭侧对照） | `View.visible` 的敌方未完工建筑与村民、`View.building_workers`（仅含上一拍推进施工/补种且拍首拍末均与工地同可见的句柄，不含工地对应） | 敌方工地剩余工时、工人与工地归属、`work_seen` 全表、施工与农田补种的真实区分 | 0.5.6 仅在 `opportunity` 用 `up-find-remote c: 904 c: 1` 取 1 名敌村民坐标发点巡逻，未按 `object-data-action` 过滤；`sim/per` 仅对 `building_workers` 返 `602`，不支持 `up-find-status-remote` 或防御姿态对象令；实机动作号与约 5 秒旧目击窗口**待实机核验（未知）** | 官方对手（2 条定向村民分支，1 条按 `actionid-build` 过滤，未证焦点必敌与实机接战）+ 模拟器对照：[sim/economy.py](../sim/economy.py#L587-L593)、[sim/world.py](../sim/world.py#L343-L345)、[tools/generals.py](../tools/generals.py#L110-L125)、[sim/per/targeting.py](../sim/per/targeting.py#L63-L72)、[tools/teacher_tactics.py](../tools/teacher_tactics.py#L58-L77)、[tools/site_agents.py](../tools/site_agents.py#L80-L115) |
| 转岗：跨资源切岗与持货保护 | 己方 `order`/`cargo`/`cargo_kind`/`inside` 与已知空位；`assign_sites` 保留持货返程者与田地占用者，仅重分空手/闲置工人 | 工人 `Unit.work` 未满 1 单位进度（跨目标 `_assign_gather` 立即清零）、未入库死亡损失与总工时拆解 | 0.5.6 仅在城堡时代按木/金/粮阈值改写采集百分比（受 15 秒脉冲节流），无持货保护或单人切岗；`sim/per` 自动采集直接委托 `Budget.gather`；实机改写 SN 百分比是否丢弃手中未交货物及改派延迟**待实机核验（未知）** | 公开分配模板（6 项重调工开关仅静态配置名）+ 模拟器规则：[sim/economy.py](../sim/economy.py#L151-L159)、[sim/settlement.py](../sim/settlement.py#L626-L668)、[tools/per_economy.py](../tools/per_economy.py#L41-L45)、[sim/per/controller.py](../sim/per/controller.py#L194-L202)、[teachers-audit.md](teachers-audit.md) |
| 转岗：完工复工与驻军出口让路 | 己方空闲工人坐标与可见占位；`resume()` 依赖控制器自记原资源句柄，`release_workers()` 仅按可见格让无货闲人给驻军腾门 | 阻塞计数 `blocked`、精确拥挤停滞拍数与真实物理通行层 `w.travel_grid` | 0.5.6 无完工复工记录或堵门让路规则；`sim/per` 仅由自动采集重派空闲工人；实机工人完工后是否自动回归旧林或堵死城镇中心出口**待实机核验（未知）** | 模拟器自研策略与通行对照：[sim/settlement.py](../sim/settlement.py#L776-L824)、[tools/site_agents.py](../tools/site_agents.py#L44-L49)、[sim/accounting.py](../sim/accounting.py#L1-L24)、[sim-traffic.md](sim-traffic.md)、[sim-exits.md](sim-exits.md) |

## 3. 敌方或未来信息泄露风险与保守回退

| 泄露源 | 会泄露的非法/未来信息 | 必须采用的保守回退 |
|---|---|---|
| 原生远端搜索与房主视野 | `up-find-remote` 社区称可命中约 5 秒前曾见非盟友移动单位；`up-point-explored` 已探索态≠当前可见；`xsUnsyncIsUnitVisible` 仅本地有效，禁止用 `xsGetPlayerUnitIds`/`cc-players-unit-type-count`/`shared-goal` 读未侦察敌情（[native-ai.md](native-ai.md#4-多人对局的情报承诺与记忆)） | 原生仅在 `up-point-explored == 15` 成立时作精确定位，否则退回最后目击区域搜索；5 秒窗口未校准前不把远端命中当此刻可见 |
| 裁判对象与原始拒单原因 | `World.units`/`nodes`/`events`、`contact_id`/`resource_handle`、`Session.referee_report` 与原始 `occupied`/`no_landing` 拒单理由会泄露迷雾障碍；`Seat.starts` 仅限公开出生点（[sim/session/core.py](../sim/session/core.py#L153-L222)、[sim/perspectives.py](../sim/perspectives.py#L309-L360)、[sim/per/README.md](../sim/per/README.md)） | 控制器与离线回放特征只消费单席 `View`/`SystemsView`、逐席 `sim.perspective.v1` 与遮蔽回执；未见己方工地落地时按 `retry_s` 避让原址 |
| 未来敌方意图与离线反事实收益 | `site-policy` 三动作收益含观察窗后结果；佯攻/视野外突袭与无敌情首拍观察一致；地基受击后 `hp` 不再对应剩余工时 `builders_needed`（[site-policy.md](site-policy.md)、[teacher-foundations.md](teacher-foundations.md)） | 低血工地附近见敌骑先保守留林或撤工，不把离线 `utility` 或单拍训练当预知敌动；视野外突袭改靠多拍重评与侦察 |
| 模板插值与未见开局计划编号 | `worker-clone` 给定局前计划在整本留出误差 13.87% 高于原规则 13.61%；Strategy Builder 1,227 个插值点含 496 处分数与 271 处 `U>0`，147 个 `maybe` 无适用凭据（[worker-clone.md](worker-clone.md)、[teacher-schedule.md](teacher-schedule.md)） | 调工仅用已验证 `fixed` 节点作对照，禁用插值与未见计划外推；缺适用凭据时回退到无计划基础比例规则 |
| 未校准工作档与 52 条暂缓工种指令 | `work-v1` 的 `calibrated=false`，7 文明（含 `muisca` 团队项）共 52 条工种效果未入模拟器，混入实机收益标签会引入未知方向偏差（[sim-input-scope.md](sim-input-scope.md)） | 经 `tools/sim_input_scope.py` 标记 `real_game_label=excluded` 的席位严禁充当实机收益标签，仅保留离线对比与文明分列记录 |

## 4. 现状可先做的独立离线研究与待实机项

1. **多拍工地救援与残血错位**：用 `sim/` 现有 `View` + `construction`（`finish`/`repair`/`cancel_build`/`board`）研究首拍未知敌骑、佯攻与带伤地基的多拍再决策，取代单次静态派工（[teacher-foundations.md](teacher-foundations.md)、[repair-under-fire.md](repair-under-fire.md)）。
2. **补营与风险撤离解耦**：复用 `tools/sim_camps.py`、`tools/sim_siting.py`、`tools/sim_camp_lifetime.py`，把“是否补建第 2 座营地”与“是否改采/撤离火力区”拆开研究，重点排查早期采矿营地 0 交货与回程拥挤。
3. **可控范围内的调工切换与转岗损耗**：优先在 `Slot.civ=""` 或 `sim_input_scope` 确认为无暂缓影响的文明上，离线测量跨人口/跨时代切岗、持货保护与施工后复工的净交付损耗，不外推实机强度。
4. **自研 PER 规则扩展预演**：在 `sim/per` 与 `tools/per_budget.py` 内离线检验补营与调工规则的视野隔离、15 秒脉冲时序与元素预算（0.5.6 诊断包探针已满 32/32 元素，扩字段须先拆条，[per-budget.md](per-budget.md)）。
5. **明确待实机核验（当前未知）**：
   - 原生 `sn-*-gatherer-percentage` 改写后的实际重分配延迟与是否丢弃未交货物；
   - `up-retask-gatherers`、`up-set-placement-data`、`up-pending-placement` 与 `up-find-status-remote` 的实机行为与精确点单位换算；
   - `up-find-remote` 约 5 秒旧目击窗口、动作号筛选（`actionid-build`）的真实接单率与引擎抢控频率。

## 5. 离线复核命令

本复核不依赖游戏进程、外部网络或第三方脚本。以下命令仅用 Python 3.11+ 标准库（`-E -S -B`）单进程核对视野隔离、工地信号、逐席导出、工作档范围、分配表与模仿单测及 0.5.6 预算（`tests.test_teacher_tactics` 经 [tools/per_vm.py](../tools/per_vm.py#L10) 依赖 NumPy，不含在 `-S` 标准库命令内）：

```bash
python3 -E -S -B -m unittest \
  sim.tests.test_information sim.tests.test_work_sight sim.tests.test_perspectives \
  sim.tests.test_per_visibility sim.tests.test_per_economy \
  tests.test_sim_input_scope tests.test_per_budget tests.test_teacher_schedule tests.test_worker_clone
python3 -E -S -B -m tools.per_budget --strict --check
```
