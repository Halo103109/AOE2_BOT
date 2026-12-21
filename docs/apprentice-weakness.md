# 技能弱项筛选、策略冻结与候选变更核验

[模块实现](../training/apprentice/weakness.py) · [合成单测](../tests/test_apprentice_weakness.py) · [模仿技能清单](imitation-skills.md) · [骑士预登记](knight-search.md)

**仅作离线实验治理，不自动开训，不自动部署，也不把未校准仿真结果宣称为实机强度。** 该模块只使用 Python 3.11+ 标准库，不引入新配置文件或训练器，所有门槛由调用者在本地声明中显式传入。

## 解决什么问题

多技能组合策略里，常见四类误操作：

1. 把离线模仿命中率当作实战表现，对缺少实际执行证据的技能直接开强化学习。
2. 动作本身被拒单、执行出错、镜像不对称或回放存在未解释差异，却试图靠强化学习掩盖执行层缺陷。
3. 未校准模拟器的排序结果被直接当成实机弱项，或用最终集结果反向挑选下一轮训练指标。
4. 改动单一技能后静默修改了已冻结的技能、对照或执行器，或新候选在一项技能上得分上升却拖垮其他技能、抬高拒单率或造成安全退化。

## 调用输入

调用者按技能提供两类本地输入：

1. **本地声明（`declaration`）**：包含 `skill`（技能编号）、`target`（待优化项）、`subject`（当前被评估执行器角色）、`executors`（必须显式列出 `rule`、`student`、`teacher` 摘要，缺失教师可为 `None`）、`controls`（对照/基线/对手摘要及指纹）、`scope`（环境类型、数据划分、主指标与所有保护指标方向、参考对照列表、可选预期布局与校准/面板指纹）和 `thresholds`（外部传入的事先门槛）。
2. **按布局成组配对的验证证据（`rows`）**：每条记录必须标明 `layout`、`case`、`reverse`、`policy`、`split`、`environment`、`evidence_kind`、数值 `metrics` 与执行统计 `execution`（`orders_issued`、`orders_rejected`、`execution_errors`、`executable`、`unexplained_diff`）。

统计口径与 [paired_metrics](../training/tactical_clone/paired_metrics.py) 保持一致：先在同一 `(layout, case)` 内配对并合并正反镜像方向，再对每个布局族等权平均，并以布局族为单位做确定性百分位自助抽样（`layout_cluster_percentile_bootstrap`）。同一布局下的多变体、正反镜像或重复记录不会被算作独立布局样本。

## 四类判定与分级准入

`assess_skill(declaration, rows, *, final_exposures=())` 按固定优先级给出四种判定之一：

| 判定 | 含义 | 是否可进训练 | 对应训练级别 |
|---|---|---|---|
| `missing_evidence` | 证据为空、非 `execution`（例如仅模仿命中）、教师未断开、环境混杂、缺少校准摘要、请求级别越界、使用 `final`/`train` 划分、命中已曝光最终集指标、配对缺项、缺镜像、布局数或单布局用例不足、布局不均衡、重复行充数、布局别名复用、策略指纹不符 | 否（`blocked`） | `none` |
| `fix_execution` | 存在不可执行动作（`executable=False`）、拒单率或执行错误率超限、同键冲突重复（非确定性）、镜像不对称超限或回放存在未解释差异 | 否（`blocked`） | `none` |
| `optimize` | 证据完整且执行健康，在 `validation` 实际执行结果上相对至少一个声明对照明确偏弱（弱项差距、偏弱布局占比及自助区间均满足事先门槛） | 是（仅实验候选） | 见下表 |
| `keep` | 证据完整且执行健康，未出现超过门槛的明确弱项 | 否（`frozen`） | `none` |

环境与训练级别严格隔离，禁止跨级升级：

- `uncalibrated_sim` → 仅允许 `offline_sim_research`（离线未校准仿真研究），`calibrated=False`、`certified_real_game=False`。
- `calibrated_sim` → 须提供非空 `calibration_digest`，允许 `calibrated_sim_training`，仍不宣称实机强度。
- `real_game` → 允许 `real_game_training`，仍仅输出治理结论，不自动启动训练或替换在线策略。

**最终集防反向选择**：

- 直接将 `split="final"` 传入 `assess_skill` / `select_candidates` 会触发 `final_split_forbidden_for_selection`。
- `verify_candidate(..., split="final")` 执行一次性最终核验时会产出 `final_exposures` 回执；将该回执传入后续 `select_candidates(..., final_exposures=...)` 后，同一 `(skill, metric)` 在同一面板（或未声明新面板指纹）上不能再用于反向选择训练，触发 `final_metric_retroactive_selection`。

## 可组合冻结与候选变更核验

- `select_candidates(declarations, evidence_by_skill, *, final_exposures=())` 逐技能判定并生成带完整 SHA-256 指纹的冻结计划（`plan_digest`），将技能分为 `frozen_skills`、`blocked_skills` 与 `trainable_targets`，同时冻结全部 `frozen_controls`。
- `compose_plans(plans)` 可将多个并行方向（例如经济、骑兵、攻城、海军）的冻结计划安全合并，校验原计划指纹未被篡改、技能无重叠、共享执行器或对照 `id` 的摘要一致。
- `verify_candidate(freeze_plan, proposal, evidence_by_skill, *, split="validation", verify_thresholds=None, no_threat_evidence=None)` 独立核验六项条件，不把保护条件折进单一标量，也不因主指标暴涨而掩盖退化：
  1. `freeze_integrity`：核对 `plan_digest`、目标技能与待优化项授权、训练级别匹配，拒绝碰触任何 `frozen_skills` 或 `blocked_skills`，检测静默修改冻结技能、非目标执行器或冻结对照的**冻结漂移**。
  2. `evidence_integrity`：复核执行证据类型、配对、镜像、平衡性、重复行、镜像不对称与未解释回放差异。
  3. `target_improvement`：核对目标技能主指标提升与置信区间。
  4. `cross_skill_regression`：独立复核其他已冻结技能是否因本次改动出现退化（或缺失复测证据）。
  5. `order_rejection`：独立复核候选拒单率、拒单增量、执行错误率与可执行性。
  6. `safety_degradation`：独立复核常规场景与无威胁对照场景（`no_threat`）的各项安全指标退化。

任一项未通过均返回 `approved=False`、`rollback.required=True`，并在 `rollback.triggers`、`rollback.conditions` 与 `rollback.restore_to` 中独立保留触发原因和全部冻结基线摘要。

## 离线验证命令

```bash
python3 -m unittest tests/test_apprentice_weakness.py -v
```

全部测试仅使用仓库内合成记录与 Python 标准库，不读取游戏、私人文件或未发布目录，也不调用训练器、模拟器外部服务或 Colab。
