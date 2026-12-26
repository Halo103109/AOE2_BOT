# T5 训练侧任务决策准备：独立编组候选、事件触发与实际执行证据（离线）

[核心契约](../training/tasks/__init__.py) · [决策时刻与特征 Schema](../training/tasks/schema.py) · [编组候选菜单](../training/tasks/menu.py) · [可替换评分器与安全回退](../training/tasks/scorers.py) · [五层证据账本](../training/tasks/evidence.py) · [单席任务决策控制器](../training/tasks/controller.py) · [本席可见进展](../training/tasks/progress.py) · [公开短替身与同父比较](../training/tasks/surrogate.py) · [纯标准库单测](../tests/test_training_tasks.py) · [契约负例回归](../tests/test_training_tasks_contract.py) · [回执权威回归](../tests/test_training_tasks_receipts.py) · [回执批次回归](../tests/test_training_tasks_batches.py) · [多单位结算回归](../tests/test_training_tasks_settlement.py) · [短替身验收测试](../tests/test_training_tasks_surrogate.py) · [第一阶段参考状态机](task-model.md) · [第二阶段只读宿主旁路](task-host-shadow.md)

**仅交付独立、离线可验、不改冻结 Runner、不接管实机的训练侧任务决策与证据准备接口（`aoe2.training.tasks.v1`）。**

- `USES_TRAINED_WEIGHTS = False`：仅提供确定性公开测试评分器与简单基线对照，**不使用真实 $\pi/V/Q$ 权重，不宣称 AI 已训练或对局强度提升**。
- `LIVE_HOST_VERIFIED = False`：不接入实机游戏、不改 K0/K1/PER/XS 生产包、不宣称实机安全或已接管。
- `FORMAL_TACTICAL_Q_LABELS = False`：纯战术动作不一定付款，**不改旧生产 Q 付款门槛，不生成正式战术 Q 标签，不把短局掉血或位移当整局胜负，不改奖励**。
- 严格未触碰 `training/loop/**`、现有冻结研究/数据、`tools/task_model.py`、`tools/task_host_adapter.py`、`tools/command_control.py`、`sim` gitlink、#158 跨机接口或 #159 分支调度。

---

## 1. 对既有模块的直接复用（不写平行状态机）

| 已有模块（未修改） | 本模块复用方式 | 隔离保证 |
|---|---|---|
| `tools/task_model.py` (`aoe2.task_model.v1`) | 直接通过公开 API 封装 `TaskStateMachine`、`TaskEvaluator` / `EvaluationContext` / `EvaluationDecision`、`PlanCandidate`、`SeatObservation`、`TaskEvent`、`HostReceipt`、`Goal`、`TaskConfig`。所有 10 态生命周期、单写者租约、幂等继续、恢复合法性校验、防抖与时间回拨均由 `TaskStateMachine` 权威驱动 | AST 单测核验零私有属性旁路、零平行状态机 |
| `tools/task_host_adapter.py` (`aoe2.task_host_shadow.v1`) | 直接复用 `PerXsObservationAdapter`（含 `IdentityTracker`：单位/控制组槽代际、`match_generation`、双时钟 `tick`/`time_ms` 单调检测、按单位隔离的可见防御危害检测）与 `HostEventExtractor`（本席可见事件提取） | 仅调公开 API；保持 `ObservationSource` 与 `unknown_fields` 显式标注 |
| `tools/command_control.py`、`tools/task_surrogate.py`、`tools/task_shadow_surrogate.py` | 仅在独立的公开短替身模块 `training/tasks/surrogate.py` 中复用 `CommandControl`、`CommandControlHostBridge` 与 `snapshot_from_view` | 核心 `training/tasks/{__init__,schema,menu,scorers,evidence,progress,controller}.py` 经 AST 单测确认**零 `sim` / `command_control` / `training.loop` / `numpy` / `torch` 依赖** |

---

## 2. 独立 Schema、决策时刻与固定候选菜单

`training/tasks/` 使用完全独立的版本与来源身份，与冻结 `training/loop` 解耦：

- 包版本：`aoe2.training.tasks.v1`
- 决策时刻：`aoe2.training.tasks.moment.v2`（`OBSERVATION_SCHEMA_ID`：54 维有界本席可见特征；`CANDIDATE_SCHEMA_ID`：22 维有界候选特征；`CANDIDATE_CATALOG_ID`：13 槽稳定候选目录）
- 证据账本：`aoe2.training.tasks.evidence.v6`
- 控制器快照：`aoe2.training.tasks.controller.v6`
- 公开短替身：`aoe2.training.tasks.surrogate.v2`

#167 返修改变了身份摘要、回执字段和快照键，因此后四项由 `v1` 升为 `v2`。`v1` 快照会被拒绝，不做静默迁移；`v1` 从未接入 Runner，也没有正式数据。

#169 为动作请求增加了提交拍 `submitted_tick`，证据账本和控制器快照升为 `v3`。`v2` 快照没有这项事实，无法判断回执是否早于提交，因此同样明确拒绝，不猜测、不迁移。决策时刻和短替身仍为 `v2`。

#173 为动作请求增加了提交前回执的记录（`early_receipt_tick`、`early_receipt_record_id`），证据账本和控制器快照升为 `v4`。`v3` 快照可能已经丢失这项先后事实，同样明确拒绝，不猜测、不迁移。

#175 没有增减字段，仍为 `v4`。

#177 把一条请求的全部已知疑点移到请求记录上（`false_dates`、`false_dates_from`、`receipts_conflict`、`conflicting_ids`、`accepted_units`、`host_closure`、`declared_unsent`），证据账本和控制器快照升为 `v5`。`v4` 快照可能已随回执淘汰丢失这些事实，按同一原则明确拒绝，不猜测、不迁移。

### 决策时刻（`TaskDecisionMoment`）与触发分层

1. **严格区分三类触发（`TriggerKind`）**：
   - `initial_proposal`：按编组/目标开启新任务实例前的首次候选比较。
   - `event_recompare`：由本席真实可观测事件（`UNDER_ATTACK`、`HAZARD_DETECTED`、`HAZARD_CLEARED`、`ROUTE_BLOCKED`、`TARGET_NOT_VISIBLE`、`PROGRESS_STALLED`、`RESUME_CHECK` 等）触发的重新比较。
   - `periodic_review`：承诺窗到期（`commitment_expired`）、动作自然结束（`action_completed`）或暂停超期（`pause_duration_exceeded`）触发的常规低频复查。
2. **稳定身份与持续意图**：
   - `moment_id` 是决策时刻**全部序列化字段**（除自身外）规范 JSON 的 SHA-256，包括 `time_ms`、观测来源、`unknown_fields`、候选正文、合法掩码与选项、Schema 身份。
   - `candidate_digest` 总由候选的实际正文重新计算。保存和恢复都会重算并比对，正文与身份不符、摘要缺失或留空、候选/时刻/记录编号重复、JSON 键重复、字段缺失或多余、类型被强制转换，一律拒绝。真实快照保存再恢复逐字段、逐字节一致。
   - 这些摘要没有密钥。它们能发现损坏和不自洽的改动，**不能防止有人把整份快照连同所有摘要一起自洽重造**。
   - 同一局不同席位、不同对局（或 `reset_for_new_match` 后的新 `match_generation`）、不同编组或不同观测必然产生不同 `moment_id`；改变不可见对手状态时 `moment_id`、特征、掩码和决定逐字节一致。
   - `TaskIntentSummary` 完整携带持续任务意图（`task_id`、`goal_id`、`plan_signature`、`route_tag`、`commitment_until_tick`、`deadline_tick`、`progress`、`interrupt_cause`、`cause_cleared`、`suspended_*`、活跃授权与本席历史摘要）。
   - **严禁向数值特征传入原始 ID 或裁判信息**：`uses_referee_state` 强制 `False`，全部数值特征经有界归一化落入 `[-1, 1]` 且严格有限（拒绝 `NaN`/`±Inf`）。
3. **13 槽稳定编组候选目录（`CANDIDATE_SLOTS`）**：
   - `0: yield_to_base`（始终存在的安全退回原底座槽位）
   - `1: continue_current`（保持当前已确认意图，**零重复下令**；暂停态表示继续安全等待）
   - `2..6`: `adjust_engage_primary`、`adjust_detour_north`、`adjust_detour_south`、`adjust_disengage_safe`、`adjust_guard_hold`
   - `7: interrupt_pause`（中断并暂停、有序撤权并记录精确 `InterruptCause`）
   - `8..10`: `resume_primary_cleared`、`resume_detour_north`、`resume_detour_south`（恢复前严格检验：原因未清除时原危险路线/方案强制掩码 `legal=False` 禁止重播；仅允许安全且不同的绕行路线，或在原因清除后重新比较并获取新 `grant_seq` 租约）
   - `11: complete_task`（仅当本席可见完成证据成立时合法）
   - `12: abandon_task`（显式放弃并归还原底座）
   - `LeaseKind.QUEUE` 生产任务自动将编队专属机动槽位掩码为 `squad_only_candidate`，避免越权。

---

## 3. 可替换评分接口、失败关闭守卫与确定性测试评分器

- **统一协议 `CandidateScorer`**：暴露 `scorer_id`、`scorer_version`、`uses_trained_weights` 与 `score(moment) -> ScorerOutput`，可在编组粒度按 `squad_id` 独立替换。
- **失败关闭守卫 `select_with_guards`**：在任何下列异常下无条件退回 `DecisionKind.YIELD_TO_BASE`（原底座），零非法接管、零重复发令：
  1. `allow_trained_weights=False`（T5 准备默认）下任何宣称 `uses_trained_weights=True` 的评分器；
  2. 无法证明控制权或任务失效：`clock_fault`（含 `tick` 与 `time_ms` 双时钟回拨）、目标非 `ACTIVE` 或过期、任务到期/终态、活跃租约缺失/过期/绑定不符、单位不可用或已被竞争占用；
  3. 空合法掩码（`no_legal_candidates`）或仅剩原底座槽位；
  4. 评分器抛出异常、返回类型错误、分值含 `NaN`/`±Inf`/`bool`/非数值/溢出整数、长度或合法键缺失、未知键、非法或超过 T0 上限的 `commitment_ticks`、非法 `reason`/`metadata`/评分器身份、改动传入的决策时刻、或显式选中被掩码禁用的非法候选（如原因未除时强选 `resume_primary_cleared`）。
- **整个评分过程都在失败边界内**：读取评分器身份、调用、校验全部输出字段、构造决定，任一步出错都退回原底座，并给出明确原因（如 `invalid_reason`、`invalid_metadata`、`invalid_commitment_ticks`、`scorer_mutated_moment`、`scorer_exception:<类型>`）。评分器拿到的是副本，改不到真实时刻。只捕获 `Exception`，`KeyboardInterrupt`/`SystemExit` 照常向上传播。
- **同一事件编号、不同内容**：批内或跨步出现时，该编号的所有副本都丢弃，并列入 `conflicting_event_ids`，不让先到者获胜。正序和逆序结果一致；此后该编号在本局内不再可用（受 `max_seen_event_ids` 上限约束）。内容完全相同的重复仍幂等忽略。
- **重复与乱序事件抗抖动**：`canonicalize_events` 对同拍事件做席位核验、批内 `event_id` 去重及确定性字典序规范化，再交 `TaskStateMachine` 做持久去重、防抖与滞后过滤——正序/逆序与重复提交产出逐字节一致的 `moment_id`、决定与 `state_digest`。
- **内置公开测试评分器与基线（全部 `uses_trained_weights = False`）**：
  - `BaseYieldBaselineScorer`：纯原底座对照；
  - `ContinueHoldBaselineScorer`：坚持原方案不重发对照（遇受击不写死撤退）；
  - `DeterministicFeatureScorer(profile=...)`：支持 `balanced`、`cautious`、`aggressive`、`flank_first` 及自定义槽位偏置，证明系统不把单一战术写死给所有任务/编组；
  - `ForcedCandidateScorer`：供离线同父反事实比较在目标时刻精确注入单个合法备选。

---

## 4. 严格五层证据分离（绝不混为一谈）

`TaskEvidenceLedger` 将每次任务决策拆为五条独立、按 `(match_id, match_generation, seat, task_id, squad_id, moment_id)` 关联审计的证据流，并提供 `verify_layer_separation()` 不变量核验：

| 层次 | 数据结构 | 语义边界与反混同约束 |
|---|---|---|
| **1. 静态建议** | `SuggestionRecord` | 评分器在决策时刻的分数与建议，`is_static_suggestion_only=True`；**建议本身绝不等于已发令、已接单或已生效** |
| **2. 动作请求** | `ActionRequestRecord` | `TaskStateMachine` 实际产出的参考意图：`order_proposal`（`emits_new_order=True`）、`no_order_continue`（明确记录**零新订单**）、`lease_directive`、`base_yield` 或 `blocked_no_request`；通过 `submitted_to_host` 显式区分是否交由外部宿主派发 |
| **3. 宿主接单/回执** | `AcceptanceRecord` | 宿主原话（`host_status`）与权威裁定（`authority_verdict`、`authority_reason`）分开保存，见下节。`status="accepted"` 只用于裁定为 `verified` 的回执；非 `real_host_readback` 强制 `can_prove_real_live_execution=False` |
| **4. 实际状态转移** | `StateTransitionEvidence` | 直接镜像 `TaskStateMachine` 的真实状态转移（如仅在匹配 `ACCEPTED` 后 `proposed -> executing`，拒单/超时转 `out_of_control`，回拨转 `invalidated`），并标明归属：`decision`、`confirmed_command` 或 `unattributed`。到期、失控等环境转移不归给任何建议 |
| **5. 观察到的实际效果与因果边界** | `ObservedEffectRecord` + `CausalBoundary` | 独立审计事实：起止真实位置与平均位移、总血量起止与 `hp_delta`、阵亡数与受击拍数、任务终态（完成/放弃/暂停/失控/失效）、敌我可见变化与 `visible_hazards_seen`；显式记录 `payment_occurred`（纯战术动作通常为 `False`）、`attribution_status`（区分 `executed_and_observed`、`accepted_effect_unobserved`、`pending_host_outcome`、`no_host_action_required`、`continue_no_new_order_observed`、`not_executed_on_host`、`rejected_by_host`、`unknown_host_outcome`、`blocked_before_dispatch`、`control_lost_or_invalidated`、`clock_fault_invalidated`），强制 `is_formal_q_label=False`、`not_full_match_outcome=True`、`live_verified=False` |

---

### 回执裁定与执行归因

T0 状态机未改动，仍是回执的唯一权威。T0 提出命令时就视其为在途，并不知道外部适配器是否真的发送过，所以控制器先看完整批回执，再扣下三类：编号有歧义的、命令尚未提交的，以及与提交先后不明的。其余先交 T0 裁定，再写第 3 层：

| 裁定 | 含义 |
|---|---|
| `verified` | T0 接受，且对局、席位、任务、租约代际、`command_seq`、动作、单位、动词与唯一一条请求完全对应 |
| `rejected` | T0 拒绝，原因照抄 T0（如 `future_tick_receipt`、`unexpected_accepted_seq`、`receipt_tick_after_lease_expiry`、`stale_match_receipt`） |
| `duplicate_ignored` | 编号和内容都相同的重复 |
| `conflicting` | 同一编号内容不同，或同一批内对同一条在途命令给出互相矛盾的结果（不带单位的回执视为针对整条命令）；这些回执都不转交 T0，与到达顺序无关，之后重放也不转交 |
| `unproven` | 来源不可信，找不到唯一对应的请求，请求未提交（`request_not_submitted`、`request_recorded_as_not_submitted`），回执早于提交（`receipt_before_submission`），或与提交的先后无法区分（`receipt_order_ambiguous`） |
| `not_submitted` | 本方记录为从未提交 |

除 `verified` 外，状态一律是 `not_authoritative`（`not_submitted` 保持原名），且不绑定决策时刻。席位不符的回执在改动任何状态前直接报错。

`prove_execution(moment_id)` 只在三项俱全时返回 `proven`：请求确已提交，命令覆盖的每个单位都有 `verified` 接单，T0 有对应这条命令的 `confirmed_seq` 转移。暂停等撤权决定要求指令已提交且租约确认释放。其余情况分别报告 `pending`、`unknown`、`rejected`、`cancelled`、`not_submitted`、`unproven` 等。`executed_and_observed` 还要再加上本席观察到的效果；只有接单时记为 `accepted_effect_unobserved`。

三条跨编组和先后顺序规则（#169、#173）：

- **回执编号在整席、整局内只能指一个结果。** 任何编组再次用同一编号带来不同内容，所有依赖该编号的证明都降为 `unproven`（`conflicting_receipts`），包括另一编组早已 `proven` 的命令、拒单和撤权。没有使用该编号的编组不受影响。已写入第 5 层的“建议已执行”或“已接单未见效果”同时撤回为 `unknown_host_outcome`，位移、血量等观察事实保留。T0 已发生的状态转移不回滚。
- **顺序必须是：提交、回执、T0 转移、可见效果。** `submitted_tick` 取登记提交时本席已见过的最晚一拍，重复登记保留第一次。提交前收到的回执不会进入 T0；之后再提交，同一回执重放或改编号但日期仍早于提交，都不算数，只有宿主对真实提交的新回执有效。撤权指令未提交时收到的释放回执仍按宿主自行关闭交给 T0，但不算对该指令的答复。
- **见过提交前回执的命令，只认更晚一拍的回执。** 同一拍内可以先到回执、再登记提交，拍数分不出先后，宿主还可能换新编号重报同一事实。因此请求自身记下最晚的提交前回执日期和对应的第 3 层记录编号：
  - 提交前收到的、日期早于提交的，以及命令生成之前就收到的回执都算，不论当时的裁定。来源不可信的副本不算。
  - 之后的回执日期必须同时晚于提交拍和这个日期，否则裁定为 `receipt_order_ambiguous`，不进入 T0。换编号、换结果、换到后续拍投递都一样；多单位命令整条适用。
  - 有歧义的命令若收到过日期超前于当时拍数的回执，该日期也作废，到了那一拍重报仍不算数。两者谁先到都一样；其他真实日期不受影响。
  - 早期日期和作废日期都随请求保存，第 3 层回执被淘汰后仍有效。恢复时与仍在账本内的回执逐条核对，删改或缺失即拒绝。
  - 若先按提交当拍或已作废日期的回执得到 `proven`，之后才收到日期早于提交的回执，证明和第 5 层执行归因一并撤回。T0 不回滚。
  - 没有这类记录的命令不受影响，提交当拍的回执照常有效；其他编组也不受影响。撤权指令按同样规则判断答复，释放回执仍交给 T0。

**同一次调用的回执按一个整体裁定（#175）。** 批内到达顺序不影响任务状态、证明和归因，任意排列得到逐字节相同的 `state_digest`。唯一的例外是多条回执只有编号不同：编号不含先后信息，由先到的那条算数，因此记录的编号会随到达顺序变化，状态和证明不变。

1. 先按回执内容排成固定顺序：依次看日期、租约、类别。同拍内，对命令的答复在前，撤权和释放在后；接单排在拒单、取消、未知之前，免得一个单位的拒单盖住另一单位已接单的事实。账本按这个顺序记录，`TaskStepReport.acceptances` 仍与传入顺序逐项对应。
2. 再汇总整批事实：编号重用、各命令的提交前回执日期和作废日期、互相矛盾的结果。
3. 然后逐条裁定，最后才把有效回执交给 T0。早期回执和同拍回执放在同一批，与先收到早期回执的效果相同。

- 只有可能生效的回执才参与矛盾判断。日期早于提交、先后不明、超前或已处理过的回执不会使合法的晚回执失效。
- 歧义只作用于对应命令。同批的其他编组照常裁定。
- 明确的撤权、释放或错误序号仍会让 T0 收回控制，但不算有歧义的命令已执行。
- 分批到达时，后到的事实不能改变已发生的 T0 转移，只能撤回证明。例如同拍回执先单独到达并执行，早期回执下一次才到：T0 仍为执行中，证明降为 `unproven`。两条矛盾结果分两次到达时，先到的那条已由 T0 结算，后到的由 T0 自行拒绝。

### 多单位命令的结算与有限账本（#177）

一条命令的各单位可以先后答复。结算以 T0 的租约为准（`in_flight_seq`、`pending_ack_units`），证据侧据此给出结论：

| 各单位的答复 | T0 | 证明 |
|---|---|---|
| 都未答复 | 在途，全部待确认 | `pending`（`awaiting_host_receipt`） |
| 部分接单，其余未答复 | 仍在途，只剩未答复的单位待确认；已接单的保留 | `pending`（`partial_batch_pending`） |
| 全部接单 | 执行一次，命令结束 | `proven` |
| 有拒单、取消或未知，没有单位接单 | 失控或失效，收回租约，其后的答复不再推进命令 | `rejected`、`cancelled` 或 `unknown`。前两者只表示整条命令没有完整执行，是否“从未执行”见下节 |
| 有拒单、取消或未知，也有单位接单 | 同上 | `unproven`（`partial_batch_*`），绝不写成“未执行” |
| 回执超时、释放或撤权时仍有单位未答复 | 失控或释放，不执行 | 不会是 `proven` |

**保留规则只有一条：第 3 层回执按先进先出淘汰，请求自己记住所有会扣下回执或否定证明的事实，直到请求记录本身离开账本。** 它不看命令是否已部分或全部确认，因此没有“误判已答复而清掉疑点”的余地。淘汰一条回执只会让证明失去依据，不会改变 T0 的行为，也不会让结论变强。

| 请求记住的事实 | 作用 |
|---|---|
| 提交前回执的最晚日期、作废日期 | 换编号重报仍被扣下 |
| 曾有矛盾，以及相关回执编号 | 命令不可证；这些编号重放仍不进入 T0 |
| 宿主报告已接单的单位 | 其他单位后来拒单时，不会写成“从未执行”。租约收回后才报告的接单也算 |
| 拒单不可信的单位（`contested_units`） | 宿主说过该单位已接单或结果未知，或其拒单编号后来被重用。该单位不能再算“已证实未执行” |
| 宿主自行关闭租约的原因 | 之后的释放不算对撤权指令的答复 |
| 已记录为从未提交 | 之后不能再登记提交 |

- 事实只在入账时写入：回执入账时，各请求先学完整批再淘汰旧记录；请求入账时，补学仍在账本内的旧回执。裁定同批回执时用同一套日期规则。
- 占用有上限。每条请求最多记 256 个作废日期，超出后，从被挤掉的最早日期起全部视为作废；最多记 256 个矛盾编号，记满后该命令不再接受任何回执。两者都偏向扣下。
- 回执本身照常淘汰。已接单单位的回执若在命令结束前被淘汰，T0 仍正常推进，证明因依据不全停在 `pending`。
- 快照恢复时，仍在账本内的回执所说的事实必须都在请求上；没有发生过淘汰时，请求上也不能有多余的事实。

### “从未执行”与“已执行”用同一把尺（#180）

T0 收到一个单位的拒单就结束整条命令，这是控制上的保守处理，不能说明其他单位有没有执行。执行证据因此分三种情况，只看 `ExecutionProof` 的两个性质，不看结论名称：

| 情况 | 判断 | 第 5 层 | 可作训练标签 |
|---|---|---|---|
| 全部单位证实执行 | `proven` | 见到效果为 `executed_and_observed`（`suggested_plan_executed=True`），否则为 `accepted_effect_unobserved` | 见到效果时可作正例 |
| 全部单位证实从未执行 | `never_executed` | `rejected_by_host`、`not_executed_on_host` 或 `blocked_before_dispatch`，`unexecuted_proposal=True` | 可作负例 |
| 其他：部分答复、沉默、未知、矛盾、依据已淘汰 | 两者都为 `False` | `unknown_host_outcome` 或 `pending_host_outcome`，两个布尔值都为 `False` | 不可用 |

`never_executed` 只有以下依据：

- 请求从未提交，或在派发前已被拦下。
- 命令的每个单位都有可信拒单或取消，或有一条不带单位、针对整条命令的拒单或取消。来源、对局、租约代际、序号、动作、单位、动词须全部吻合，日期须能确定晚于提交。首个拒单之后，T0 会因命令已结算而拒绝其余单位的拒单，这些拒单仍算宿主对该单位的明确答复。

`rejected`、`cancelled` 若还有单位说不清，`ExecutionProof.undetermined_units` 会列出这些单位，第 5 层记为 `unknown_host_outcome`。宿主只要说过某单位已接单或结果未知，不论 T0 如何裁定，该单位都算说不清，之后再拒单也不恢复。日期不晚于已知提交前回执的说法除外，它可能只是重报旧事。

**已写入的第 5 层归因随证据重新核验，正负两个方向规则相同。** 第 1 至 4 层每次变化（建议、请求、登记提交、回执、转移，以及它们的淘汰）后，账本都用 `attribute_effect()` 重算：

- 迟到的接单、矛盾、编号重用，或依据被淘汰，都会撤回原来的“已执行”或“从未执行”。以前仅被淘汰时保留“已执行”，现在也撤回。
- “未提交”的请求后来真的提交了，“从未执行”随即撤回。
- 原先说不清、后来每个单位都明确拒单的，改记为“从未执行”。
- 证明成立之前看到的效果不归功于该命令，只记 `accepted_effect_unobserved`。
- 控制权丢失或时钟故障的记录保留原状态名，`unexecuted_proposal` 同样重新核验。
- 位移、血量、`effect_observed`、时间和身份等观察事实一律不改。

写入和恢复用同一检查：没有依据的“已执行”或“从未执行”不能加入账本，快照中含有这种归因即拒绝恢复。训练只应读取当前账本中的归因，不要另存旧标签。

### 进展只看本席可见效果

`continue_current` 不产生新订单，也不算进展。旧实现把当前拍数当作进展值，被墙挡住的编组因此永远不会停滞。现在的进展值只在动作已确认并执行时，因下列事实增长：

- 编组到命令目的地的平均距离比历史最好值再近至少 0.1 格，来回踱步不计；
- 正在攻击的可见目标掉血；
- 生产队列队首完成并移出。

T0 的停滞计时、到期和恢复规则不变。看不到可衡量的效果时，时刻的 `unknown_fields` 会带 `task_progress`，内置评分器不把这种未知当成被堵。

---

## 5. 公开短替身验收与反例矩阵（离线 `sim` + 未修改 `CommandControl`）

在公开固定规则 `sim/reference.json` 与原封未动的 `CommandControl` 上完成 8 组多随机种子（`seed ∈ {1, 11, 42}`）短场景验收，全部通过 `sim.economy.audit(world)` 复式账本与五层不变量核查：

| 场景 | 验证核心与反例覆盖 | 实测关键指标（`seed=11`） |
|---|---|---|
| `independent_squads_same_goal_type` | 同席同目标类型 `"raid"` 下双编组独立选择：`squad_alpha` 遇可见箭塔选 `adjust_detour_north`（无伤）；`squad_beta` 遇孤立村民受击选 `continue_current` 零重发击杀完成 | `alpha_hp=100`, `beta_order_proposals=1`, `beta_continue_noops=6`, `beta_target_killed=True` |
| `continue_no_reissue_and_event_resilience` | 正序 vs 逆序乱序 + 重复 `event_id` 对比：逐拍 `moment_id`、建议、`state_digest` 与终态 `world.checksum()` 逐字节一致，全程仅 1 笔发令 | `order_proposals=1`, `continue_noops=8`, `dup_ignored=2`, `order_invariance_exact=True` |
| `observation_change_and_safe_resume` | `t=0` 箭塔在迷雾中不可见 -> 侦察发现触发 `HAZARD_DETECTED` 暂停 -> 未清除时旧路线被掩码禁用且强选被失败关闭拦截 -> 箭塔摧毁清除后重比较以新租约恢复完成 | `tower_visible_at_t0=False`, `paused_tick=9`, `masked_old_resume_seen=True`, `forced_illegal_caught=True`, `resumed_grant_seq=4 > first_revoke_seq=2 > first_grant_seq=1`, `knight_hp=100` |
| `same_parent_counterfactual_audit` | 同一父状态可逆分叉 4 臂（母态零改动）：`continue_into_fire`（`hp_delta=-30.0`）、`pause_executed`（`hp_delta=0.0`）、`disengage_executed`（`mean_displacement=6.5, hp_delta=0.0`）、**反例 `disengage_unexecuted_counterexample`**（`execute_on_host=False`：建议相同但未执行，实测 `hp_delta=-30.0` 与继续臂相同，`attribution="not_executed_on_host"`）；全部战术臂 `payment_occurred=False` | `parent_unchanged=True`, 4 臂五层审计全通过 |
| `counterexamples_audit` | 竞争控制权拒绝（`units_already_owned`）、外部覆盖（`control_lost -> out_of_control`）、`NaN` 评分失败关闭、时钟回拨失效、局中 `to_json`/`from_json` 保存恢复等价、同局不同席（席 2 vs 席 7）隔离、不同局（`matchA` vs `matchB`、`match_generation=2`）身份隔离 | 8/8 反例核验全 `True` |
| `hidden_opponent_invariance` | 对比迷雾空 TC vs 迷雾 8 驻军 TC + 隐藏兵营/弓兵/生产队列 + 盟友单方视野（盟友可见敌数 `1 -> 4`）：本席观测、事件、6 个 `TaskDecisionMoment`、建议与最终 `state_digest` 逐字节完全一致 | `obs/events/moments/suggestions/state_digest` 全一致 |
| `blocked_vs_real_progress` | 同一持续下令方案，一次隔着不可通行的墙，一次在空地。只有空地产生进展 | 墙：位移 `0`、进展 `0`、第 `12` 拍起停滞；空地：位移 `3.42`、进展 `5.04`、从未停滞；两者都只有 1 笔发令 |
| `receipt_authority_audit` | 对真实 `CommandControl` 回执逐项注错：未来拍、错误序号/动作/动词/授权代际、缺失、编号重用冲突、结果矛盾；第二条命令只收到第一条的迟到回执 | 原样回执 `proven`；8 种注错均非 `proven`；第二条命令收到自己的回执为 `proven`，收到迟到旧回执为 `unknown` 且不绑定 |

---

## 6. 未来 T5 实接 Runner 的新版本与指纹边界

当前冻结研究（`training/loop/**`）依赖以下已封存指纹，**本单未作任何修改**，未来正式将 `training/tasks/` 接入 `Runner` 时亦**严禁就地改写旧版本**：

| 既有冻结组件 | 当前冻结身份 | 未来 T5 实接 Runner 时的必须变更边界 |
|---|---|---|
| `training/loop/identity.py` / `runner.py` | `ab.loop.runner.v4` | 必须升版为新版本（如 `ab.loop.runner.v5`），在 `Runner._header()` 中显式纳入 `task_moment_schema`（`aoe2.training.tasks.moment.v2`）、`task_catalog_id`（`CANDIDATE_CATALOG_ID`）与 `task_config` 摘要，保证新旧对局 `identity.match()` 永不碰撞；历史 v4 录像继续按 v4 原样重放 |
| `training/loop/actions.py` | `ACTIONS_ID`（40 固定生产×姿态槽位） | 保持现有生产菜单不变；编组级任务决策以独立任务决策流挂接，不污染原有 40 槽 `ACTIONS_ID` |
| `training/loop/observation.py` / `representation.py` | `ab.loop.view.v1`、`ab.loop.seat.v3` / `SCHEMA_ID` | 保持既有席位级表示不变；编组任务网络消费 `TaskDecisionMoment`（`OBSERVATION_SCHEMA_ID` + `CANDIDATE_SCHEMA_ID`）并与席位编码显式标注联合版本 |
| `training/loop/study.py` & `experiments/learning/*.json` | `ab.loop.study.v1` | 新研究须在独立 study schema / 新计划文件中声明任务决策开关、编组上限、回退阈值与独立对照（同底座 `BaseYieldBaselineScorer` vs 任务网络），不混入既有冻结 study 目录 |
| 下一阶段可集成契约 | `CandidateScorer` + `SeatTaskDecisionController` | 未来神经网络适配器仅需实现 `CandidateScorer`（消费 `TaskDecisionMoment` 的 `observation_features`、`candidates[i].features` 与 `legal_mask`，输出合法有限分数），在通过离线配对评估后再显式解锁 `allow_trained_weights=True` |

---

## 7. T7 战术 Q 研究的前置依赖与非混同边界

1. **绝不复用或修改生产 Q 付款门槛**：`training/loop/comparison.py`（`ab.loop.q-comparison.v2`）与 `ab.loop.q-execution.v3` 要求首个分叉拍存在可证明的资源扣款（`queued`/`foundation`/`reseeding`）差异。纯战术动作（`attack`/`move`/`guard`/`interrupt_pause`/`disengage`）通常不扣资源（`payment_occurred=False`），因此不得降低旧生产 Q 的付款门槛，而需为 T7 单独设计战术执行差异核验器（基于宿主接单 + 真实状态转移 + 可观测物理轨迹分叉，而非资源扣款）。
2. **短局事实不等于整局 Q 标签**：本单 Layer 5 `ObservedEffectRecord` 仅记录有界短窗内的独立客观事实（位移、掉血、完成/暂停/放弃/失控、可见敌情与因果边界），显式锁定 `is_formal_q_label=False` 与 `not_full_match_outcome=True`。短局少掉血不能代表整局胜利（例如盲目避战可能丢失地图控制与经济）。
3. **启动 T7 前的必备前置条件**：
   - T5 完成新版本 Runner（`v5`）接入，支持同父状态下的整局继续策略（full-match continuation）与自然终局归因（`NATURAL` endings，保留未决占比上限核查）；
   - 建立独立的战术分叉执行证据 schema（区分“未执行/被拒/失控/回拨”与“真实执行差异”），避免把未执行建议或状态机回退计入分叉支持；
   - 按 [奖励复盘](reward-cycle.md) 完成短局反例与整局续打的联合检验（防消极避战、防无脑冲塔、防重复发令抖动）；
   - 任何实机接管结论仍须等待获授权后的真实 PER/XS 宿主回读标定（见 [第二阶段只读宿主旁路](task-host-shadow.md)）。

---

## 8. 离线验证命令、跳过项与限制

### 复现命令

```bash
# 1. 纯标准库单测（零 sim 依赖）
python3 -m unittest tests.test_training_tasks tests.test_training_tasks_contract \
  tests.test_training_tasks_receipts tests.test_training_tasks_batches \
  tests.test_training_tasks_settlement tests.test_training_tasks_attribution

# 2. 公开模拟器测试与 CLI（子模块已初始化时）
python3 -m unittest tests.test_training_tasks_surrogate
python3 -m training.tasks.surrogate --seed 11 --json

# 3. 既有任务底座与控制层回归（均未改动）
python3 -m unittest tests.test_task_model tests.test_task_host_adapter \
  tests.test_task_surrogate tests.test_task_shadow_surrogate tests.test_command_control
```

工作树未初始化 `sim/` 时，可从本机已有的子模块对象导出钉住版本，不必克隆。AOE2_sim 的仓库根目录就是 `sim` 包本身，`PYTHONPATH` 要指向它的上级目录：

```bash
mkdir -p "$TMPDIR/simpath/sim"
git --git-dir=<已有的 sim 模块 git 目录> archive 472b7a85 | tar -x -C "$TMPDIR/simpath/sim"
PYTHONPATH="$TMPDIR/simpath" python3 -m unittest tests.test_training_tasks_surrogate
```

### 跳过项与当前限制

- **未执行项**：未在 VPS 运行长局、未执行 GPU/CPU 模型训练、未启动真实 AoE2 DE 游戏、未接入冻结 `Runner` 或现有研究、未修改任何 PER/XS 生产包。
- **离线模拟器边界**：`training/tasks/surrogate.py` 使用公开合成规则 `sim/reference.json` 与同步 `CommandControl` 替身；原生 AoE2 DE 的异步扫描时延、对象句柄跨读档稳定性与真实回读证明缺口仍需按 [task-host-shadow.md](task-host-shadow.md) 待用户授权后实机标定。
- **未覆盖或只能报未知的情况**：
  - 生产队列任务的效果归因没有模拟器场景；队列未移出队首时进展为未知。
  - 原地驻守没有可衡量的进展，按未知处理。
  - 只有本席可见目标才计掉血；目标进入迷雾后，进展为未知。
  - `submitted_to_host` 由调用方登记，本模块无法独立证明外部适配器真的发送过。调用方若延迟登记，在登记之前到达的真回执也会被扣下，任务随后按 T0 超时规则失控，不会误记为成功。
  - 宿主若把提交前的结果换新编号，并在真实到达的后续拍标上那一拍的日期，内容上与真回执没有区别，本模块无法识别。回执目前不带宿主侧的提交序号。
  - 见过提交前回执的命令，提交当拍的真回执也会被扣下。宿主若不在后续拍给出新回执，任务按 T0 超时规则失控，不会误记为成功。
  - 命令生成之前收到的回执若已被账本淘汰（默认保留 2048 条），生成时就看不到它。恢复到收到该回执之前的旧快照也一样。
  - 请求记录本身也按先进先出淘汰。命令仍在途而请求已被淘汰时，它的回执一律扣下（`no_unique_matching_request`），任务按 T0 超时规则失控。
  - 多单位命令只收到一个单位的拒单或取消、其余单位始终没有答复时，结论仍是 `rejected` 或 `cancelled`，但不算“从未执行”，也不产生正负标签。
  - 宿主明确拒单、单位却显示正在执行同一命令时，“从未执行”与 `effect_observed=True` 会同时出现。单位可能本来就在做同一件事，本模块不推测原因，两项事实都保留。
  - 命令已由 T0 确认执行后才到的拒单由 T0 拒绝，不撤回“已执行”。
  - 账本写满后，较早的正负标签会随依据淘汰而撤回。需要长期保留时应调大 `max_ledger_entries`。
  - 同一批内的到达顺序不作为先后证据。宿主若在同一拍既接单又撤权，按先接单、后撤权处理。
  - 未提交命令的租约若收到序号不符的接单或释放/撤权回执，仍按 T0 原规则失控或释放，不会进入 `executing`，也不产生证明。
  - 编号去重受 `max_seen_receipt_ids` 约束。超出窗口的重用可能再次进入 T0，但只要重用发生时先前的记录仍在账本内，双方都不能 `proven`，之后记录被淘汰也一样。
- **未初始化子模块时的优雅跳过**：若工作树未初始化 `sim/` 且未设置 `PYTHONPATH`，`tests/test_training_tasks_surrogate.py` 会按仓内约定跳过，纯标准库的 `tests/test_training_tasks.py`、`tests/test_training_tasks_contract.py`、`tests/test_training_tasks_receipts.py`、`tests/test_training_tasks_batches.py`、`tests/test_training_tasks_settlement.py` 与 `tests/test_training_tasks_attribution.py` 始终完整执行。跳过不算通过。
