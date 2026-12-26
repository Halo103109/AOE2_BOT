# 任务可中断底座第二阶段：PER/XS 宿主观测与只读旁路契约（离线）

[只读宿主适配与旁路引擎](../tools/task_host_adapter.py) · [公开短替身旁路验收](../tools/task_shadow_surrogate.py) · [纯标准库单测](../tests/test_task_host_adapter.py) · [公开短替身测试](../tests/test_task_shadow_surrogate.py) · [第一阶段参考状态机](task-model.md) · [既有控制层](command-control.md) · [交接边界复核](control-swap-boundaries.md)

**仅交付离线可验证的只读旁路/影子模式适配契约（Schema `aoe2.task_host_shadow.v1`）。** 本阶段严格复用未修改的 `tools/task_model.py` 与 `tools/command_control.py`：仅收集本席可见观测、维护单位与控制组槽代际、提取可观测事件、核对命令-回读严格关联、记录未执行的候选任务与拟议订单。**绝不把新模型指令送入任何生产执行路径**，关闭状态下原底座完全不变；不接入未经训练的 $\pi/V/Q$ 权重，不读全局裁判或其他席位隐藏信息，不改动原训练代码、冻结研究、`sim` gitlink 或既有 PER/XS 生产包，不启动实机，也不宣称实机完成。

---

## 1. 现有公开 PER/XS 宿主、控制层与候选接线核对

按 #141 要求，先逐层核对当前仓库公开代码已具备的观测/回读能力与实际缺口：

| 现有公开层 | 涉及代码 | 当前公开代码已可用 | 实际缺口（需未来获用户许可的实际宿主验证） |
|---|---|---|---|
| **固定 `sim` 公开模拟器 + `CommandControl`** | `sim` (`472b7a8`), `tools/command_control.py`, `tools/task_surrogate.py` | 本席 `World.observe(seat) -> View(own, visible, memory, stock, pop)`；步后 `View.own` 可见单位 `order`/`queue`；`CommandControl` 提供离线同步单写者锁与 `Receipt` | `CommandControl` 同步回执是**离线替身**，原生 AoE2 DE PER/XS 不存在逐单同步回执协议；固定 `472b7a8` 缺少原生威胁/来袭/活动通道与 PER `0..19` 控制组槽 |
| **旧版 `sim/per` 子集与静态普查** | `sim/per/controller.py` (`472b7a8`), `tools/per_xs_host.py`, `docs/teacher-control.md` | 单席 `View` 读取与局部 `blocked` 拦截计数；`per_xs_host.py` 提供只读词法扫描 | 相对真实脚本缺 `103..231` 项操作，无 XS、无 `up-get-object-data`、无 `up-create-group` / `up-set-group` |
| **新版 `AOE2_sim` 离线 PER/XS 宿主（可选）** | `tools/host_*_check.py`, `tools/host_order_audit.py` 指向的 `sim/per/host_*.py` (`HostController`, `ScriptMatch`, `host_objects.py`, `host_search.py`) | 本席对象句柄表 `handles`、控制组槽 `0..19`（每组上限 40）、`up-get-object-data` 子集、`ScriptMatch.scan_summary`/`scan_probe`、`frame(seat).receipts` | 仍为离线模拟器且大量字段（35/36/50..53/63/22/79 等）带显式近似标记；`scan_summary` 仅见扫描末寄存器终值，无法拆解同扫多次改写；不能证明实机 DE 异步生效时延或静默丢单 |
| **既有候选 PER/XS 接线与只读线缆** | `tools/net_*_wire.py`, `tools/net_fork_shadow.py`, `tools/net_contact_per.py`, `tools/xs_bridge.py`, `tools/xs_probe.py`, `tools/host_k_check.py` | 顺序线缆帧解码（`net_wire`/`net_raid_wire`/`net_early_wire`/`net_fork_wire`/`net_arc_wire`/`net_contact_wire`）、XS 同步回调 `ack=2` 校验；已核对已占 Goal 段 `12000..12173`、`12300..12701`、`12800..13081`、`15855..15863` 及 AB-NetK 规则数 `9,254 / 10,000` | `host_k_check.py` 明确标示**只能识别发出的请求，无法证明引擎受理或完工**；`net_arc_wire.py` 明确标示仅记录候选集结点而非已执行移动；XS `ack=2` 仅证明同步回调写入 Goal，不构成游戏命令执行回执 |
| **真实 AoE2 DE PER/XS 宿主（未实测）** | 无（严禁未经许可接入或启动实机） | 仅静态 AIREF 接口文档与本阶段只读检测契约 | 1) 真实扫描时序、`game-time`/`timeMilli` 漂移与存档读档时钟行为；2) 对象 `unique-id` 跨进驻/升级/读档稳定性与 `0..19` 组槽复用/争抢；3) 发令到 `object_data-action/order/target/train-count` 可观测生效的异步时延、引擎自动接敌/寻路覆盖与静默丢单；4) 2..8 人多 AI Goal/XS 隔离与实机零干扰加载；5) 真实 DE 的 XS 块作用域、内层重声明、`const` 遮蔽与运行期报错语义均未实测，**绝不宣称实机安全** |

> [!IMPORTANT]
> 本阶段不虚构任何实机回读接口。`tools/task_host_adapter.py` 内置 5 份能力与缺口报告（`build_host_capability_report`），全部强制 `live_verified=False`、`can_prove_real_execution=False`，并提供词法与跨函数静态只读片段检测契约 `inspect_readonly_per_xs_fragment`（单遍解析引号/注释/嵌套/常量与变量别名、按与文本定义顺序无关的全局/静态变量不动点分析跨函数 Goal 读写、按公开模拟器 `AOE2_sim` `sim/per/xs_host.py` 的函数级平铺 `local` 语义建模并保守拒绝内层重声明/嵌套块遮蔽全局/越块引用/常量改写等作用域歧义、无法证明目标唯一安全时保守拒绝、严格白名单拦截未知操作与不支持语法、识别所有 Goal 写/读及多槽位跨度与间接参数、核查 0 写操作/0 已占 Goal 冲突/10,000 规则预算余量，绝不执行或改写任何生产包，亦不宣称实机安全）。
>
> **XS 作用域语义边界（公开模拟器 vs 真实游戏未验）：**
> - **公开模拟器解释器**：`AOE2_sim` `sim/per/xs_host.py`（以及测试中的公开短 XS 解释器）在单次函数调用内共享一个平铺 `local` 字典，进入 `{ ... }` / `if` / `else` / `while` 不创建新词法帧；因此在内层块重新声明同名变量（包括遮蔽外层局部或 `const` 局部）会直接改写函数 `local` 并延续到块外。仓内 `tools/xs_eval.py` 运行期亦为函数平铺 `env`，且解析期直接拒绝内层重声明。静态审计按函数平铺语义追踪可达 Goal，同时对所有与块词法作用域可能分歧的情形（内层重声明、嵌套块遮蔽全局、越块引用块内局部、`const` 改写）保守拒绝，而保留函数顶层局部遮蔽全局、正常不可变 `const` 及不冲突/不越块的块内局部正例。
> - **真实 AoE2 DE 游戏（未实测）**：真实 DE 引擎对块作用域、同名重声明、`const` 遮蔽与编译/运行期错误的行为未做实机验证（`live_verified=False`），本静态审计输出显式附带 `xs_scope_semantics.live_game_aoe2de = "unverified"`，不宣称实机安全。

---

## 2. 只读旁路适配契约（`tools/task_host_adapter.py`）

`tools/task_host_adapter.py` 为纯 Python 标准库模块（AST 测试校验零 `sim` / `command_control` / `training` 依赖、零跨对象私有属性旁路），围绕未修改的 `TaskStateMachine` 建立五层清晰契约：

1. **稳定本席身份、组槽代际与单调时钟（`IdentityTracker`）**：
   - 每个存活本席单位绑定 `(match_id, match_generation, seat, unit_id, unit_generation)`；单位死亡/消失立即退役旧代际；同编号重现或种类/生产者类型突变强制递增 `unit_generation`，旧代际任务与迟到回读绝不串用到新单位。
   - 原生 PER 控制组槽 `0..19` 绑定 `(group_slot, group_generation)`；组槽清空复用、显式 `slot_reset=True`（对应 `up-create-group` / `up-reset-group`）或成员列表/代际变化均强制递增 `group_generation`。
   - 同步维护 `tick` 与 `time_ms` 双单调高水位；任一回拨立即置 `clock_fault=True` 失败关闭；`match_id` 变化递增 `match_generation` 并隔离清空旧局追踪与挂起回读。
2. **显式观测来源与未知字段标记（`PerXsObservationAdapter`）**：
   - 统一区分 `ObservationSource`：`direct_host_readback`、`derived_seat_local`、`approximated_host_service`、`offline_simulator_surrogate`、`unavailable_unknown`。离线 `sim.View` 快照（`snapshot_from_view`）明确标为 `offline_simulator_surrogate` 且在 `unknown_fields` 中标出 `real_per_xs_execution_receipt`，绝不提升为实机直读。
   - 缺失的单位订单/目标/队列、未暴露的敌方驻军/科技（`enemy_garrison`、`enemy_techs`）、未见攻击者（`attacker_id`、`attacker_kind`）、不可见目标实位（`target_live_pos`、`target_hp`、`target_alive`）以及离线缺失的宿主通道均显式落入 `unknown_fields`。
   - 威胁判定按受影响单位精确隔离（`route_hazard:defense:unit:<uid>`），避免某一路遇塔误伤地图另一侧无关编队。
3. **本席可观测事件提取（`HostEventExtractor`）**：
   - 仅从本席观测差分与本席宿主信号提取：`UNDER_ATTACK`（掉血或本席威胁信号）、`HAZARD_DETECTED`/`HAZARD_CLEARED`、`ROUTE_BLOCKED`/`ROUTE_CLEARED`（显式阻挡标志或连续零位移阻塞）、`TARGET_NOT_VISIBLE`/`TARGET_SPOTTED`、`PROGRESS_STALLED`、`UNIT_INVALID` 与组槽复用事件。
   - **事件只送入 `TaskStateMachine` 触发可插拔评估器重评估，绝不写死“受击就撤”**。
4. **严格命令-回读相关性与可信边界（`ReadbackCorrelator`）**：
   - 明确区分 `ReadbackSourceKind`：`real_host_readback` vs `command_issued_only`、`rule_fired_only`、`xs_ack_only`、`sync_surrogate_reply`、`offline_simulator_observation`、`derived_seat_observation`、`unknown_source`、`missing`。
   - **来源不可提升、离线不可伪造实机证明**：离线模拟/近似服务/本地派生/未知来源或 `unknown_fields` 含真实回执缺口的观测帧，以及 `capability_report.live_verified=False` / `can_prove_real_execution=False` 的离线旁路会话，最多记录 `offline_simulator_observation` / `unknown`，绝不提升为 `real_host_readback` / `proven_effective` / `ACCEPTED`，也绝不把 T0 任务推入 `EXECUTING`。
   - **九重门禁全部通过才允许记录 `proven_effective`**（仅适用于具备真实宿主证明能力的独立回读契约验证）：
     1. 必须为真实已派发宿主命令（`dispatched_to_host=True`；未执行的 `shadow_candidate` 永不得标为生效，直接记 `unknown:shadow_candidate_not_executed_on_host`）。
     2. 回读来源必须为 `real_host_readback`；凡仅来自下令调用、PER 规则命中、XS `ack=2`、同步替身或离线模拟观测一律记 `unknown:unproven_source:<kind>`。
     3. **先扫描冲突重复组与同局长期吊销**：同批相同 `readback_id` 携带矛盾状态（如 `move`/`idle`）、同批或跨批由同一或不同命令复用同 `readback_id` 携带不同载荷、或同批多条不同回读指向同一命令/租约时，先整体识别冲突组并做闭包传导，绝不让首条抢先确认；相关旧确认命令一律撤销转 `unknown` 并触发 `REVOKED`，新冲突命令亦转 `unknown`。清除 `proven_readback_id` 前会完整保存该命令曾被撤销的原有效证明编号（`revoked_proven_readback_ids`）与全部关联吊销编号（`revoked_readback_ids`），并将冲突编号与全部被撤销命令的原有效证明编号（例如 A 曾由 `shared` 确认、B 曾由 `other` 确认、后 B 复用 `shared` 撤销 A/B 时，同时永久吊销 `shared` 与 `other`）写入独立于 `max_seen_readback_ids` 有限缓存的同局长期吊销集合 `revoked_readback_ids` 及双向可审查关联表 `revoked_readback_links`（仅在切换新局 `reset_for_new_match` 时随对局生命周期清空）；后续无论经过多少次合法回读淘汰缓存或连续保存恢复，再次复用已吊销编号均持续拒绝且绝不复活为 `proven_effective` / `ACCEPTED`；反序列化逐项交叉核对具体命令与撤销 ID、原证明关联、缓存及日志的完整一致性，明确拒绝删减任一撤销成员的不完整快照或缺失关联字段而无法验证完整性的历史快照（即使重算外层摘要亦拒绝）。
     4. 宿主必须具备真实执行证明能力（`host_can_prove_real_execution=True`）且 `unknown_fields` 不含真实执行回执缺口；被动帧关联绝不从待确认命令自填 `lease_id`/`lease_grant_seq`/`command_seq`/`action_id`。
     5. **全量身份字段精确匹配**：命令已绑定的 `unit_id`/`unit_generation`、`group_slot`/`group_generation`、`lease_id`、`lease_grant_seq`、`command_seq`、`action_id` 缺一不可（缺失即 `missing_required_field:*` 判 `unknown`），且须与当前存活追踪一致。
     6. **严格业务时序、接收时间与授权窗口**：必须满足严格步后 `cmd.sent_tick < ev.tick <= obs_tick`（同拍回显 `ev.tick == sent_tick` 判 `same_tick_command_echo_not_proof`）、接收时间 `obs_tick` 单调不回拨、业务时间与接收时间均早于租约到期拍（`ev.tick < expires_tick` 且 `obs_tick < expires_tick`）且在最大延迟窗内（`obs_tick - sent_tick <= max_readback_delay_ticks`），既拦截过期旧回读，也保留合法迟到回读窗口。
     7. 必需回读字段（如编队 `order_verb`/`order_target`/`order_point`、生产 `queue`）不得处于 `unknown_fields`。
     8. 严格状态证明：编队须观测到确切命令匹配（期望 `attack` 却看到 `idle` 判 `unknown`）；生产 `cancel` 无退款证明区分自然完工时判 `unknown`。
     9. 同单位存在多笔重叠未决命令导致归因歧义时一律判 `unknown`（`ambiguous_multi_command_match`）。
5. **只读旁路会话、日志分离与完整保存恢复（`ShadowBypassSession` & `ShadowJournal`）**：
   - `ShadowBypassSession` 不持有 `World`、`CommandControl` 或底座控制器引用，输出 `ShadowStepReport(host_control_modified=False)`；记录底座订单与提案时严格校验当前会话的 `match_id`、`match_generation`、`seat`、当前观测帧与存活本席单位及组槽身份，拒收跨席位帧或其他席位单位。
   - `ShadowJournal` 将 5 条日志流严格分离：`observations`、`events`、`base_actual_orders`、`shadow_candidates`（每条强制 `executed_on_host=False`、`execution_stage="shadow_candidate_only"`、`control_authority="base_only"`）、`readback_correlations`，并提供关联检索与 `verify_separation_invariants()` 不变量校验。
   - `to_dict`/`from_dict` 与 `to_json`/`from_json` 完整保存并恢复当前观测帧 `last_frame`、显式时钟恢复后待观测下一帧的中间状态 `awaiting_post_recovery_frame` 及全部追踪/事件/相关器/状态机/日志状态，正常读写及 `recover_clock` 后立即保存恢复严格幂等；反序列化不以自封 SHA-256 摘要作为语义可信依据，逐项跨组件核查宿主能力、未派发候选、来源、回执、T0 授权/任务/订单内容、组槽及关联身份、具体命令与吊销编号双向可审查关联（拒绝仅剩部分撤销成员或缺失关联字段的历史快照）、时钟与 `last_frame` 合法性，以及日志保留窗口（`max_entries`）与计数/序号一致性：
     - `readback_correlations` 严格区分正常回执编号 `corr-{seat}-{seq}`（正十进制 ASCII 整数 `seq >= 1`，跨局单调递增不随 `reset_for_new_match` 归零）与时钟回拨特殊编号 `corr-rb-{seat}-{tick}-{readback_id}`（不推进 `corr_seq`，仅允许携带 `reason="clock_rollback"` / `status="unknown"` / 无回执与无 `command_origin`，并须具备观测历史；在未淘汰 `observations` 窗口内须有对应 `clock_rollback=True` 拍观测），绝不将特殊编号盲目并入正常序列。
     - 当 `len(readback_correlations) < max_entries`（未触发容量淘汰）时，正常记录数必须严格等于 `correlator.corr_seq` 且精确连续覆盖 `1..corr_seq`；当 `len(readback_correlations) == max_entries`（满窗/合法 FIFO 淘汰）时，保留的 `m` 条正常记录必须满足 `m <= corr_seq` 且精确连续构成尾部后缀 `(corr_seq - m + 1)..corr_seq`（允许合法 FIFO 淘汰头部旧记录或由回拨特殊记录挤出正常记录）；同步核查 `shadow_candidates`（`scand-{seat}-{seq}` vs `cand_seq`）与 `base_actual_orders`（`border-{seat}-{seq}` vs `base_order_seq`）保留窗口及当前局完备性（含精确满窗零淘汰与跨局保留前局记录情形），任何头/中/尾缺失、重复、乱序、计数不符、伪造特殊编号、非法/歧义序号或非法扩容迁移均据可得证据拒绝。
     - **缺失检测边界（不虚称任意防篡改）**：上述校验面向可检测的表示不一致与日志截断缺失（例如保留 `corr_seq=6` 却删去头部两条日志仅留 `3..6`，或删去中间/末尾/撤销关联成员后重算外层摘要），不抵抗外部持有完全写权限时将全部关联状态与序号整体重造为另一份自洽合法历史快照的情形，也不构成实机运行安全证明。

---

## 3. 公开短替身验收矩阵（关闭 vs 旁路逐拍零干扰 + 只读未知）

在公开固定 `sim`（`reference.json`）与未修改 `CommandControl` 上完成 9 组短场景（多随机种子 `seed ∈ {1, 11, 42}`，共 27 组配对），每组均以**相同初始规则、地图、单位、底座控制器和种子**配对运行“旁路关闭（Off）”与“只读旁路开启（Shadow）”，核验终态世界、逐拍底座订单、复式经济账本（`sim.economy.audit` + 玩家库存/累计账）与逐拍轨迹校验和完全一致；同时如实保持离线替身**只读未知**（`proven_base_readbacks == 0`、`live_verified == False`，绝不借离线 `sim` 帧伪造 `real_host_readback` / `ACCEPTED` 或将 T0 置 `EXECUTING`）：

| 短替身场景 | 覆盖正负例 | 关闭 vs 旁路一致性与只读边界 |
|---|---|---|
| `visible_threat_and_no_hardcoded_retreat` | 孤立村民反击提取 `UNDER_ATTACK`（无箭塔误伤，底座骑士击杀目标存活）；另一路遇可见箭塔仅对受影响单位提取 `HAZARD_DETECTED`；离线观测记为 `offline_simulator_observation/unknown`，零实机回执伪造 | `world/orders/ledger/trajectory` 全一致，`proven=0` |
| `task_blocked_and_progress_stalled` | 物理 `#` 障碍墙阻断路线 -> 自动提取 `ROUTE_BLOCKED` 与 `PROGRESS_STALLED`；未执行影子候选记为 `executed_on_host=False` 与 `shadow_candidate_not_executed_on_host`，底座观察任务离线失败关闭至 `out_of_control` | 全一致，`proven=0` |
| `target_not_visible` | 敌高速轻骑逃出视野 -> 自动提取 `TARGET_NOT_VISIBLE` 并标记 `target_live_pos/hp/alive` 未知，不偷看隐藏坐标，离线任务不伪造 `executing` | 全一致，`proven=0` |
| `unit_death_and_group_slot_reuse` | 组槽 `6`（第 1 代）单位 A 阵亡 -> 退役并使任务 A `INVALIDATED`；单位 B 复用同一组槽 `6` -> 晋升第 2 代；迟到回读引用旧单位/旧组代际被判 `unknown` 拒收；日志按组槽与代际精确隔离关联且任务 B 不伪造 `executing` | 全一致，`proven=0` |
| `contention_and_non_preemption` | 同拍编队竞争（`lease_denied:unit_already_owned`）与生产队列 `UNKNOWN_HOLD` 竞争（`lease_denied:unknown_hold`）；离线未验证释放回读亦被拒收保持 `unknown_hold` 不抢占；真实 `CommandControl` 底座控制权完全未变 | 全一致，`proven=0` |
| `readback_anomalies_delayed_missing_duplicate_unproven` | 离线延迟帧同样不提升为实机证明（`delayed_status=unknown`）；缺失回读超时、同拍重复冲突回读以及 4 类伪回执来源（`command_issued_only`/`rule_fired_only`/`xs_ack_only`/`sync_surrogate_reply`）全部判 `unknown`（可证真实正例与合法迟到窗口在纯标准库 `ReadbackCorrelator` 单测独立覆盖） | 全一致，`proven=0` |
| `clock_rollback_and_cross_match_reset` | 影子观测时钟回拨（`3 -> 1`）触发失败关闭并拒收新提案；切入新局 `matchB` 自动递增 `match_generation=2`、清空旧状态并拒收旧局回读（`stale_match_readback`），新局离线任务同样不伪造 `executing` | 全一致，`proven=0` |
| `save_and_restore_equivalence` | 局中序列化恢复 `ShadowBypassSession` 后 `state_digest`、`journal.digest()` 与 `last_frame` 与不中断实例完全一致；摘要篡改与重封伪造 `proven_effective` 均失败关闭拒收 | 全一致，`proven=0` |
| `hidden_enemy_invariance` | 对比迷雾空 TC vs 迷雾 8 驻军 TC + 隐藏兵营/弓兵/训练 + 盟友单方视野：本席逐拍帧摘要、日志摘要与最终 `state_digest` 逐字节一致（盟友侧可见敌数由 0 增至 3） | 全一致，`proven=0` |

此外，`run_optional_per_host_shadow_check()` 在当前固定 `sim`（`472b7a8`）上如实报告 `sim.per.host_match` 缺失并输出 `sim_per_legacy_subset` 缺口报告；在包含 `sim.per.host_match` 的新版 `AOE2_sim` 上额外验证极简合成 PER 脚本的 `ScriptMatch` 开关零差（`report_identical=True`、`session_digest_identical=True`、`live_verified=False`、`proven_base_readbacks=0`）。

---

## 4. 离线复现命令

```bash
# 1. 第二阶段纯标准库单测（零 sim 依赖）
python3 -m unittest discover -s tests -p "test_task_host_adapter.py" -v

# 2. 第二阶段公开模拟器短替身测试与 CLI（需 PYTHONPATH 指向已钉住的 AOE2_sim）
python3 -m unittest discover -s tests -p "test_task_shadow_surrogate.py" -v
python3 -m tools.task_shadow_surrogate --json
python3 -m tools.task_shadow_surrogate --capabilities

# 3. 第一阶段与既有控制层/宿主普查回归（均未改动）
python3 -m unittest discover -s tests -p "test_task_model.py" -v
python3 -m unittest discover -s tests -p "test_task_surrogate.py" -v
python3 -m unittest discover -s tests -p "test_command_control.py" -v
python3 -m unittest discover -s tests -p "test_per_xs_host.py" -v
```
