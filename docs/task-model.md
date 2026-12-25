# 任务可中断底座第一版：纯参考状态机契约（离线）

[纯参考状态机](../tools/task_model.py) · [公开短替身适配器](../tools/task_surrogate.py) · [独立状态机测试](../tests/test_task_model.py) · [短替身集成测试](../tests/test_task_surrogate.py) · [既有控制层](../tools/command_control.py) · [既有控制层说明](command-control.md) · [既有交接边界复核](control-swap-boundaries.md)

**仅交付独立可测试的纯参考任务状态机与契约（Schema `aoe2.task_model.v1`）。** 本工作不改动冻结的 `training/loop` 指纹与旧行为，不修改 `tools/command_control.py`，不触碰冻结的 K0/K1 与现有候选，不改动 Q 标签要求或模拟器数据，不接入真实 `command runner`，不生成/加载实机 PER/XS 脚本，也不宣称已完成实机接管或对局强度提升。

---

## 1. 设计分层：纯参考意图 vs 真实宿主执行

为避免“把模型建议误当成游戏已执行”与“隐式越权抢控”，本模型严格拆分两层：

1. **纯参考状态机（`tools/task_model.py`，零 `sim` / 第三方依赖）**：
   - 仅接收单席位公开可见观测 `SeatObservation`、本席历史、本席事件 `TaskEvent` 与外部宿主的真实回执 `HostReceipt`。
   - 只产出纯参考意图：`OrderProposal`（显式标记 `execution_stage="reference_proposal_only"`、`requires_host_receipt=True`）、`LeaseDirective`（`execution_stage="reference_directive_only"`）与 `BaseYield`（显式归还原底座）。
   - **提出意图本身不代表宿主已执行。** 任务仅在收到匹配的真实 `HostReceipt(status="accepted")` 后才进入 `executing`（且 `accepted` 仅表示宿主接单，不代表目标完成）。
2. **外部宿主适配器（离线替身：`tools/task_surrogate.py`）**：
   - 位于状态机外部，复用未修改的 `tools/command_control.py`，把参考 `LeaseDirective` / `OrderProposal` 翻译为 `CommandControl.grant` / `revoke` / `send`，再把 `CommandControl.step()` 返回的 `Receipt` 翻译为 `HostReceipt` 回灌状态机。
   - 状态机不接触 `World` 或 `CommandControl`（由单测 AST 校验固化）。

---

## 2. 四类分离概念

| 概念 | 数据模型 | 职责与隔离边界 |
|---|---|---|
| **目标（Goal）** | `Goal` | 描述本席希望达成的目的（`goal_id`、`kind`、可见目标接触句柄/点位/训练项、可选 `deadline_tick`、`GoalState`），与具体执行方案和单位锁解耦。 |
| **任务实例（TaskInstance）** | `TaskInstance` | 面向某个 `Goal` 的可中断承诺：承载生命周期状态、方案签名（`plan_id` / `plan_signature` / `route_tag`）、有限承诺窗（`commitment_until_tick`）、期限（`deadline_tick`）、进度状态（`ProgressState`）、中断原因（`InterruptCause`）与暂停时挂起方案摘要。 |
| **单位授权（UnitLease）** | `UnitLease` + `AuthorityRecord` | 面向一组席位内唯一单位的排他指挥权（`squad` 或单生产者 `queue`）：携带可核实单调递增的授予序号 `grant_seq` 与撤销序号 `revoke_seq`、TTL 到期拍 `expires_tick`、命令序号 `last_command_seq`、在途批次追踪与预期订单/队列快照。每个单位任一时刻**最多一个拥有者**。 |
| **当前动作（ActionIntent / OrderProposal）** | `ActionIntent`、`UnitOrderSpec`、`OrderProposal` | 描述当前任务所提议或已确认的具体单位命令（`proposed` / `confirmed` / `rejected` / `cancelled` / `unknown` / `completed` / `superseded`），用于幂等比对（继续不重发）与在途回执核对。 |

---

## 3. 显式生命周期状态与转换

模型显式定义 10 个任务状态：**提议（`proposed`）、执行（`executing`）、调整（`adjusting`）、中断（`interrupted`）、暂停（`paused`）、恢复（`resuming`）、完成（`completed`）、放弃（`abandoned`）、失控（`out_of_control`）、失效（`invalidated`）**，并配套显式 `BaseYield`（无合适候选、放弃、失控或失效时归还原底座，而非强制继续同一动作）。

```mermaid
stateDiagram-v2
    [*] --> proposed: propose_task (grant_seq)
    proposed --> executing: HostReceipt accepted
    proposed --> out_of_control: rejected / unknown / receipt_timeout
    proposed --> invalidated: unit_invalid / lease_expired / rollback / new_match
    proposed --> abandoned: deadline_expired / explicit_revoke

    executing --> executing: CONTINUE (no duplicate order)
    executing --> adjusting: ADJUST (new command_seq)
    adjusting --> executing: HostReceipt accepted
    adjusting --> out_of_control: rejected / unknown / receipt_timeout
    adjusting --> invalidated: unit_invalid / lease_expired / rollback / new_match

    executing --> interrupted: INTERRUPT_PAUSE (event re-eval)
    interrupted --> paused: PAUSE (revoke lease & record InterruptCause)
    interrupted --> abandoned: max_paused_tasks exceeded

    paused --> paused: remain paused / RESUME_BLOCKED
    paused --> resuming: RESUME (fresh re-compare + safe plan + new grant_seq)
    resuming --> executing: HostReceipt accepted
    resuming --> out_of_control: rejected / unknown / receipt_timeout
    resuming --> invalidated: unit_invalid / lease_expired / rollback / new_match

    executing --> completed: COMPLETE
    paused --> completed: COMPLETE
    executing --> abandoned: ABANDON / YIELD_TO_BASE / deadline_expired
    paused --> abandoned: ABANDON / YIELD_TO_BASE / deadline_expired
    executing --> out_of_control: control_lost / host_revoked / unknown
    executing --> invalidated: unit_invalid / lease_expired / time_rollback / new_match
    paused --> invalidated: unit_invalid on resume / time_rollback / new_match

    completed --> [*]
    abandoned --> [*]
    out_of_control --> [*]
    invalidated --> [*]
```

### 关键不变量

1. **事件只触发重评估，不硬编码“受击就撤”。**
   `UNDER_ATTACK`、`HAZARD_DETECTED`、`ROUTE_BLOCKED`、`TARGET_NOT_VISIBLE`、`PROGRESS_STALLED` 等事件只进入去重与防抖管线，并触发可插拔评估器 `TaskEvaluator.evaluate(ctx)`。状态机本身不写死任何战术反应或权重：例如面对孤立村民反击产生的 `UNDER_ATTACK`，评估器可直接返回 `CONTINUE` 且不撤退、不重发命令；面对防御火力威胁时才返回 `INTERRUPT_PAUSE` 或 `ADJUST`。
2. **继续原方案不重复发令。**
   - 承诺窗内无新事件且动作正常执行时，不重复评估、不发任何 `OrderProposal`。
   - 评估器返回 `CONTINUE` 时零发令，`command_seq` 不增长。
   - 即使评估器返回 `ADJUST`，若新命令签名与已确认且仍在执行的当前动作完全一致，幂等保护将其降级为 `CONTINUE`（`continue_identical_action_no_reissue`），同样零发令。
3. **恢复必须重新比较与规划，严禁直接重播未消除阻塞的旧命令。**
   从 `paused` 恢复（`RESUME`）前必须通过 `_validate_resume_legality` 全部检查：
   - 任务必须处于 `paused`、目标仍 `active`、未超 `deadline_tick`、未超 `max_resumes_per_task`。
   - 必须提供非空 `compared_plan_ids`（证明已重新比较候选，而非盲目重放）且候选 `route_safe=True`。
   - 若中断原因 `interrupt_cause` 尚未消除（`cause_cleared=False` 或 `cause_key` 仍在 `active_hazards`），**禁止**复用暂停前的 `suspended_plan_signature`、`suspended_action_signature` 或 `suspended_route_tag`（拦截并记为 `resume_blocked:cause_not_cleared_old_plan_forbidden`）；仅允许规划真正不同的安全替代路线，或在阻塞未解除时转入 `abandoned` 并归还原底座。
   - 恢复必须重新获取新的有效授权（`new_lease_id > old_lease_id`、`new_grant_seq > old_revoke_seq`），且若旧授权仍在 `revoking` 或 `unknown_hold`，拒绝恢复并保持等待。
4. **单位唯一身份、单拥有者、精确归还与非抢占语义。**
   - 授权状态在 `{active, revoking, unknown_hold}` 期间均持有 `_unit_owners` 独占锁；仅当任务与授权满足精确绑定（`task.active_lease_id == lease.lease_id` 且 `task.active_lease_grant_seq == lease.grant_seq`）且授权未关闭时，授权事件或 `request_revoke` 才作用于当前活动任务。已关闭旧授权（`released`/`expired`/`invalidated`）的迟到/重复回执（含迟到 `REVOKED`）、旧授权生命周期事件及重复/错代/过时 `request_revoke` 均被隔离拒收或空操作，绝不覆盖或撤销恢复后的新授权与宿主控制权。
   - 竞争授权一律原子拒绝（`lease_denied:unit_already_owned`），绝不静默抢占。
   - 回执返回 `unknown`（`missing_reply` / `reply_timeout` / `duplicate_reply` / `inconsistent_reply`）或超出 `receipt_timeout_ticks` 时，授权进入 `unknown_hold`、任务转入 `out_of_control`、发出 `BaseYield(unit_ids=(), pending_handover_unit_ids=..., ownership_settled=False)`；在宿主明确回执 `released` 之前，**禁止重播已付款/未知命令，也禁止任何竞争任务抢占该单位**。
   - **`BaseYield` 仅归还实际已释放且可归还的单位，并在同拍全授权结算后规范化**：`step()` 在所有回执、对账、触发器与任务评估（含同拍合法恢复/转授）结算完毕后，再按最终 `_unit_owners` 与授权状态规范化本拍全部 `BaseYield`。`unit_ids` 严格只包含拍末无任何授权持有且在观测中有效的单位；其余单位按互斥分区分别记录在 `pending_handover_unit_ids`（本授权未完成交接）、`contended_unit_ids`（由其他活跃授权合法持有）与 `invalid_unit_ids`（消失/死亡/进驻/未完工/种类不符）。凡存在未完成交接或竞争归属单位时，`ownership_settled` 必为 `False`；若同一任务旧授权在本拍 `RELEASED` 后于同拍合法恢复并重新取得全部原单位的新授权，已取消的旧释放归还信号会被移除，绝不出现同拍既宣称 `BaseYield(unit_ids=[u], ownership_settled=True)` 又同时 `grant` 新授权的矛盾输出，且不阻碍合法新授权。
5. **回执相关性与旧格式保守边界。**
   - 确认 `ACCEPTED`（`command_seq > 0`）必须同时通过本席/本局、确切 `(lease_id, lease_grant_seq)`、非关闭授权、确切 `command_seq == in_flight_seq`、合法时间窗（`granted_tick <= in_flight_sent_tick <= rc.tick <= observation.tick` 且 `rc.tick < expires_tick`）、明确 `unit_id ∈ in_flight_orders` 及非空 `order_verb`（或显式匹配的 `action_id`）相关性核对；兼容 `CommandControl` 既有逐单回执格式与合法延迟/乱序送达（如多单位分拍确认）。
   - 无法证明执行关联的旧格式或残缺回执（例如缺少 `unit_id`、同时缺少非空 `order_verb` 与 `action_id`、早于发令拍或 `verb`/`action_id` 不符）一律保守拒收并记入 `rejected_receipts`，**绝不虚报 `executing`/`confirmed`**，也不释放当前单位归属或允许竞争抢占；若超时仍无合法证明则按 `receipt_timeout_ticks` 失败关闭转入 `unknown_hold` / `out_of_control`。
   - **异步取消与交接中间态**：宿主在命令执行前撤销授权时可能异步送达 `REVOKED`、`CANCELLED`、`RELEASED`（编队另含 `command_seq=0` 的 `guard` 回退回执）。当合法 `CANCELLED` 先于 `REVOKED`/`RELEASED` 抵达 `active` 授权时，状态机立即将授权转入 `revoking`、将任务转入 `out_of_control`（超时/单位失效等原因转 `invalidated`）、将当前动作标记为 `cancelled` 并发出未结清的 `BaseYield(ownership_settled=False, pending_handover_unit_ids=...)`。在 `RELEASED` 完成交接前仍持有独占归属，禁止抢占、重发命令或虚报执行/完成；每条真实回执处理后快照均可直接保存恢复；后续到达的 `REVOKED` 在 `revoking` 态平滑吸收，已关闭旧授权后的迟到回执、重复逐单位 `CANCELLED` 及错任务/错席位回执继续严格隔离拒收。
6. **有限承诺、期限、进度、防抖与容量边界。**
   全部由 `TaskConfig` 显式校验并封顶：
   - 有限承诺：`default_commitment_ticks` / `max_commitment_ticks`
   - 期限：`default_lease_ttl_ticks` / `max_lease_ttl_ticks`、`default_task_deadline_ticks` / `max_task_duration_ticks`、`max_pause_duration_ticks`
   - 进度与停滞：`default_stall_limit_ticks`、`progress_epsilon`
   - 事件去重与防抖：按 `event_id` 精确去重（有界 FIFO `max_seen_event_ids`），按语义键在 `event_debounce_ticks` 内防抖（完整性/清除事件豁免防抖但仍精确去重），并拒收未来拍、超滞后 `max_event_lag_ticks` 或过时旧授权生命周期事件
   - 容量边界：`max_goals_per_seat`、`max_active_tasks_per_seat`、`max_paused_tasks_per_seat`、`max_units_per_task`（`queue` 固定为 1）、`max_events_per_tick`（超限时优先保留完整性事件并记录 `capacity_exceeded`）、`max_resumes_per_task`、`max_history_entries`
7. **同席隔离与可见信息边界。**
   每个 `TaskStateMachine(match_id, seat)` 绑定单一席位，跨席位目标、观测、事件、回执与快照日志一律抛 `ValueError` 拒绝。输入 `SeatObservation` 仅包含本席单位、本席视野接触与记忆、库存/人口及本席可见危害标记；隐藏对手驻军、迷雾兵力/生产或未共享视野的盟友所见均不改变本席输出。

---

## 4. 边界条件覆盖矩阵

| 边界条件 | 状态机行为（失败关闭） | 覆盖测试 |
|---|---|---|
| **时间回拨** | `obs.tick < last_tick` 时不回拨时钟，置 `clock_fault=True`，活跃任务转 `invalidated`，在途授权转 `unknown_hold`，在 `authority_journal` 同窗口记录自包含的 `AuthorityRecord(action="time_rollback", reason="clock_rollback:<from>-><to>")`（与授权日志共用 `max_history_entries` 容量边界，不依赖可能先被淘汰的 `transitions` 中 `TIME_ROLLBACK`），发出 `BaseYield`，拒收后续提案直至显式 `recover_clock` 或 `reset_for_new_match` | `test_task_model.py` / `test_task_surrogate.py` |
| **新局** | `obs.match_id != self.match_id` 或显式 `reset_for_new_match` 立即失效旧局任务与授权、清空归属与事件窗口、递增 `match_generation`，旧局回执与事件一律拒收 | `test_task_model.py` |
| **单位失效** | 单位缺失、`hp <= 0`、`inside=True`、`finished=False` 或种类不符时整组原子失效（`invalidated`）并撤权归还原底座 | `test_task_model.py` |
| **目标消失与不可见** | 目标离开 `visible_contacts` 自动触发 `TARGET_NOT_VISIBLE` 重评估（绝不偷看隐藏坐标）；确认消失事件 `TARGET_VANISHED` 将目标置为 `vanished` 并交评估器判定完成或放弃 | `test_task_model.py` / `test_task_surrogate.py` |
| **重复事件、旧授权迟到与异常回执** | 重复 `event_id` / `receipt_id` 忽略记账；同因高频事件防抖合并；已关闭旧授权迟到回执（含迟到 `REVOKED`）与旧授权事件/重复 `request_revoke` 隔离拒收，不影响新授权活动任务；错 `grant_seq`、早于发令拍/晚于到期拍、错 `verb`/`action_id`、缺 `unit_id` 或无法证明的空 `verb` 旧格式回执保守拒收而不虚报 `confirmed`；重复单位 `accepted` 或错序 `accepted` 触发 `unknown_hold` | `test_task_model.py` / `test_task_surrogate.py` |
| **冲突与抢占** | 同拍/跨拍竞争、`revoking` 期间、`unknown_hold` 期间均拒绝抢占，记入可核实 `AuthorityRecord(action="deny")` | `test_task_model.py` / `test_task_surrogate.py` |
| **授权过期** | 达 `expires_tick` 时空闲授权转 `expired`/`invalidated` 并归还原底座；若仍有在途未回执命令则转 `unknown_hold` + `out_of_control` | `test_task_model.py` |
| **恢复合法性** | 检查状态、目标、期限、恢复次数上限、重比较清单、路线安全、中断原因是否消除、单位可用性与无冲突归属；部分单位失效且另有单位已被竞争任务接手时，仅归还实际已释放且有效的单位，绝不归还竞争持有单位 | `test_task_model.py` / `test_task_surrogate.py` |
| **序列化恢复与语义契约** | `to_dict`/`from_dict`、`to_json`/`from_json` 附带 `schema` 与 canonical `sha256` 字节摘要（**注意：`sha256` 仅校验规范字节完整性，不构成密码学来源认证；纯参考模型不包含密钥或签名认证，跨信任边界的快照来源认证由外部宿主/存储层负责**）。所有公开操作（`register_goal`、`propose_task`/`propose_batch` 含竞争拒绝/单位失效/`candidate=None`/目标过期、`request_revoke`、`step` 含异步 `CANCELLED`/`REVOKED`/`RELEASED` 交接中间态、回拨与 `clock_fault` 续拍、`recover_clock`、`reset_for_new_match`）统一维护单调时钟水位 `last_tick` 与记录时序边界，任意合法公开操作及每条真实回执后立刻保存再恢复均可复原且后续确定性等价；有限历史淘汰 `transitions` 中的 `TIME_ROLLBACK` 后，`authority_journal` 仍凭同窗口 `time_rollback` 记录完成自包含校验；历史普通单调快照（以及 `authority_journal` 自身已保持单调的快照）继续完全兼容并可长期续用恢复，而未合并候选版（如 PR #131）生成、在 `authority_journal` 中含回拨逆序记录却缺少自包含 `action="time_rollback"` 标记的旧回拨快照在首次 `from_dict`/`from_json` 载入时直接失败关闭拒收（给出清晰错误且不修改输入），绝不先接受运行后再于历史淘汰时失败。`from_dict` 在返回实例前独立核验完整语义（不放宽/跳过任何检验）：所有引用、任务↔授权双向关系、1-to-1 持有映射、单拥有者、授权代数单调性、同席/同局约束（含 `transitions` 与 `authority_journal`）、高水位时间单调与真实回拨一致性、合法状态枚举与历史/事件/时序关联；即使重算 `sha256` 的非法邻接、假回拨、非法时序或跨席快照也会在产生任何指令前直接拒收 | `test_task_model.py` / `test_task_surrogate.py` |
| **无合适候选/回执未知归还原底座** | `candidate=None`、评估器 `YIELD_TO_BASE`、拒单、失控、回执未知或放弃均显式产出 `BaseYield`，严格区分 `unit_ids`（已释放可归还）、`pending_handover_unit_ids`（未完成交接）、`contended_unit_ids`（竞争归属）与 `invalid_unit_ids`（失效），并标明 `ownership_settled` 防止与底座双控 | `test_task_model.py` / `test_task_surrogate.py` |

---

## 5. 与 `tools/command_control.py` 及后续 V/Q/π 的衔接契约

- **对 `tools/command_control.py` 的复用**：本单未修改 `tools/command_control.py` 任何字节。`tools/task_surrogate.py` 中的 `CommandControlHostBridge` 直接复用其单写者锁、`squad`/`queue` 分类、递增 `sequence`、`guard` 守卫回退与 `preserve_queue` 防重复扣费语义，并显式兼容其已知边界（例如撤销后 1 拍 `guard` 交接间隙、`dispatch_failed` 延迟 1 拍释放、`unknown` 回执阻塞转授）。
- **后续战术权重与 V/Q/π 接入点**：策略网络 $\pi$、局面价值 $V$ 与行动价值 $Q$ 后续通过实现 `TaskEvaluator` 协议接入，消费 `EvaluationContext`（仅含本席可见信息与自身历史）并输出 `EvaluationDecision` 与带可选 `metadata` 的 `PlanCandidate`。本单不在状态机内部定死任何战术评分权重或阈值。

---

## 6. 公开游戏内短替身场景验收（离线）

在公开 `sim` 合成规则（`reference.json`）+ 原封未动的 `CommandControl` 上完成五组短场景验收，全部通过 `sim.economy.audit(world)` 复式账本与多种子（`seed ∈ {1, 11, 42}`）检查：

| 验收场景 | 验证目标 | 离线实测结论 |
|---|---|---|
| `continue_without_reissue`（继续原方案不重发） | 骑士攻击孤立守卫村民并真实掉血触发 3 次 `UNDER_ATTACK` | 触发 3 次重评估，评估器均选择 `CONTINUE`；全过程仅发出 1 笔命令（`total_proposals=1`），无撤退硬编码、无重复发令，击杀目标并 `completed` |
| `pause_and_resume_after_change`（中途暂停且条件变化后恢复） | 途中遇到可见敌方箭塔危害 -> 暂停 -> 未清除时探测旧令重播 -> 箭塔清除后重规划恢复 | 暂停后安全撤权（`knight_hp=100`）；危害未除时重播旧方案被 `resume_blocked` 拦截；清除后重新比较候选并以新授权（`grant_seq=4 > revoke_seq=2 > grant_seq=1`）恢复并击杀目标 |
| `abandon_when_blocked`（受阻未解除则放弃） | 敌方满驻军城镇中心持续封锁路线 | 暂停后零失血；阻塞未除时拦截旧令重播；阻塞持续后转入 `abandoned` 并归还原底座（`owner_after_abandon=None`），仅发 1 笔历史命令 |
| `no_preemption_contention_and_unknown`（竞争授权、结果未知均不抢占） | 编队同拍竞争 + 城镇中心训练遭遇 `commit-then-TimeoutError` | 竞争编队被拒（`lease_denied:unit_already_owned`）；未知回执期间转 `unknown_hold`，竞争生产被拒（`lease_denied:unknown_hold`）；宿主 `preserve_queue` 释放后才以新 `grant_seq` 接管，无重复扣费（2 次合法入队恰耗 100 食物） |
| `hidden_opponent_invariance`（隐藏对手状态变化不改变本席决定） | 对比空 TC vs 迷雾内满驻军 TC + 迷雾军营/弓兵/训练 + 盟友单方视野 | 全部 19 拍 `SeatObservation` 摘要与最终 `state_digest` 逐字节一致（盟友侧观测从 0 增至 3 个敌方单位，本席零变化） |

---

## 7. 必须等待真实 PER/XS 宿主与实机日志后才能验证的边界

以下项目**无法**仅靠纯状态机单测或离线模拟器证明，必须等待真实 PER/XS 宿主实现与受控实机日志后逐项验证：

| 待实机验证项 | 离线替代不能证明的原因 | 实机验证所需证据 |
|---|---|---|
| **真实 PER/XS 扫描时序与时钟漂移** | 离线模拟器为同步定频 tick；实机 PER 规则扫描、XS 调用与游戏内 `game-time` 分辨率（秒级/帧级）存在非同步延迟与抖动 | 实机帧/秒级时间戳日志，核对 `event_debounce_ticks`、`commitment_until_tick` 与 `time_rollback` 触发阈值 |
| **原生引擎无逐单同步回执协议** | `CommandControl` 能在同拍返回精确 `accepted`/`rejected`/`unknown`/`released`；原生 AoE2 DE PER 只有下令动作与后续扫描观测，存在命令被引擎静默丢弃、延迟生效或寻路卡住 | 实机下令日志 + 后续多轮对象状态回读，标定“发令 -> 可观测生效”时延与真实 `unknown` 判定窗口 |
| **抽象 `UnitLease` 到原生组/对象搜索的映射** | 离线使用精确单位 ID；实机依赖 `up-find-local` / `up-create-group` / `up-set-group`、有限组槽位与战略编号，且不能与底座脚本（如 AB-Core / Immortal）争抢同一组槽或触发 10,000 条规则上限 | 真实 PER/XS 静态包构建检查、规则条数与 Goal/SN 冲突审计、实机分组不串组日志 |
| **“归还原底座”的真实交接安全性** | 离线 `BaseYield` 仅向驱动发信号并由 `CommandControl` 执行 `guard` / `preserve_queue`；实机需验证释放组权后底座脚本能平稳接管且不出现原地永久发呆、同扫描轮双发令或误撤退 | 同底座开关对照实机日志，核对交接前后 10 秒单位动作、闲置与战损 |
| **实机视野、驻军、弹道与读档持久化** | 离线 `sim.View` 是近似模型；实机对象搜索半径、驻军标志、在途箭矢在 `stop`/`guard` 后的命中，以及存档/读档后 Goal/SN 与单位 ID 的稳定性尚未实测 | 实机受控存档/读档试验、视野边缘与防御火力日志、以及真实游戏内序列化恢复核对 |
| **真实 K0/K1 私有包、V/Q/π 接入与对局强度** | 本单不含私有 K0/K1 授权、未接入 V/Q/π 权重、未修改 `training/loop`、未跑长局或实机对战 | 获授权后的独立冻结版本实机对照与配对验证卡（另单验收） |

---

## 8. 离线复现命令

```bash
# 1. 纯标准库状态机与边界单测（不依赖 sim）
python3 -m unittest discover -s tests -p "test_task_model.py" -v

# 2. 公开模拟器短替身场景与 CommandControl 集成测试（需已初始化 sim 或 PYTHONPATH 指向已钉住的 AOE2_sim）
python3 -m unittest discover -s tests -p "test_task_surrogate.py" -v
python3 -m tools.task_surrogate --json

# 3. 既有控制层回归核对（未改动）
python3 -m unittest discover -s tests -p "test_command_control.py" -v
python3 -m unittest discover -s tests -p "test_sim_control_swap.py" -v
python3 -m unittest discover -s tests -p "test_control_swap_boundaries.py" -v
```
