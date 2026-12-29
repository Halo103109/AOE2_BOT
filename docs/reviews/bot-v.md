# 独立审查：V 局面价值网络分层校准

- 工单：[#15](https://github.com/Halo103109/AOE2_BOT/issues/15)
- 基线：`e85e187ffc9cbac90e5fad2ccaf9091443dc3a85`
- 范围：`training/loop/evaluation.py`、`networks.py`、`learner.py`、`tests/test_loop_value_strata.py`。为追踪数据流另读了 `value_strata.py`、`metrics.py`、`data.py`、`shards.py`、`predict.py`、`experiment.py`、`games.py`、`study.py`、`registry.py`。
- 性质：只读审查。没有修改功能代码，没有训练，没有启动对局，没有读取私有资源。

## 结论

**有保留，不给整体 PASS。** 未发现高严重度问题，发现 2 项中等、4 项低严重度问题。终局标签、归属核验和诊断隔离在已测边界内 PASS。

最需要人工判断的是 V-1：逐决策权重按对局长度稀释，使 V 在开局状态学到的不是真实胜率，而现有评估用同一套权重，看不出这一点。

以上都来自合成夹具和代码阅读，不说明正式 V 的实际偏差有多大。诊断通过也不等于训练有效。

## 发现

### V-1 中：短局在早期状态上被放大，V 的早期概率偏离真实胜率

**位置：** `training/loop/data.py:104-113`（权重）、`training/loop/networks.py:71-73,108-110`（拟合）、`training/loop/evaluation.py:141-147`（`by_phase`）。

每局总权重相等，再均分给局内各决策，所以单个决策的权重是 1/本局决策数。整局汇总时这是合理的，但在同一时刻或同一状态上比较时，短局的权重更大。加权交叉熵在该状态的最优解随之偏向短局结果。

**复现：** 8 个开局族，每族一局 35 分钟胜（14 个决策）、一局 120 分钟负（48 个决策），两局首个观测完全相同，V 恒报胜负各半。

| 量 | 结果 |
|---|---|
| 首个观测处的真实胜率 | 0.5 |
| 首个观测处的加权最优胜率 | 0.7742 |
| 总体 `win_ece` | 0 |
| `by_phase` early / mid / late 的 `win_ece` | 0.274 / 0.274 / 0.340 |
| 对照：两局都是 30 个决策 | 首个观测 0.5，各阶段 ECE 均为 0 |

把长局的负换成未决，数值相同：超时局通常最长，因此早期状态的未决概率会被系统性低估。

**影响：** 若胜负与时长相关（快攻胜、拖久负或超时），V 的早期读数不能当作“此刻的胜率”。`by_phase` 的偏差里混有时长效应，不能直接读成模型失真。V 与两个基线使用同一权重，相对增益的比较仍然公平。

**建议：** 先明确 V 的目标是“按局均分的决策平均”还是“给定状态的胜率”。若是后者，评估时增加每局每阶段一票的口径，并另行论证拟合权重。改动权重属于新版本，不应回改已有结论。

### V-2 中：对手与换边的交互被全部分组抵消

**位置：** `training/loop/value_strata.py:25,47-60,252-264`。

分组只有对手、场景、场景/对手、换边和开局，没有对手×换边。

**复现：** 8 个开局族，对 A 原位胜、换边负，对 B 相反，V 恒报胜负各半。总体 `win_ece` 为 0，`beats_both` 为真，`by_opponent`、`by_case`、`by_matchup`、`by_side`、`by_opening` 的胜率 ECE 全部为 0。实际四个“对手×换边”格的 ECE 都是 0.5。

**影响：** 这正是分层诊断要揭示的“总体掩盖分组”，但在这一交互上报告全绿。

**建议：** 增加 `matchup×side` 表，沿用现有开局族数下限，并补上这个反例作测试。

### V-3 低：组队轮岗的席位没有分组

**位置：** `training/loop/value_strata.py:59-60`、`training/loop/games.py:41`。

`by_side` 只反映 `reverse`。`layouts` 会让被测方与队友轮换席位，公开配置 `experiments/learning/structured-v2.json` 的 `open-team` 就有席位 1 和 2。`_names` 核对了席位，却没有把它放进分组名，两席的偏差会并入同一组。单挑不受影响。

**建议：** 增加被测席位分组，或在文档中写明未覆盖。

### V-4 低：稀疏分组的 ECE 没有支持度标记，总体门槛也受抽样噪声影响

**位置：** `training/loop/value_strata.py:214-228`、`training/loop/metrics.py:55-77`、`training/loop/experiment.py:359`、`training/loop/registry.py:31`。

`insufficient-families` 只作用于 `comparison`，`reliability` 的 ECE 照常给出。对完全校准的胜负各半 V 抽样（每档 1500 次，每族一局）：

| 开局族 | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| 平均胜率 ECE | 0.500 | 0.239 | 0.188 | 0.134 | 0.096 | 0.074 | 0.050 |

`by_opening` 每组恒为 1 族，其 ECE 基本没有校准含义。文档已提示小样本偏高，但机器可读报告里没有标记。

晋级门槛 `max_ece=0.05` 用的是总体点估计。按公开配置的 32 个评估族，对完全校准的同一 V 抽样 1000 次，超过门槛的比例为：

| 配置 | 各局独立 | 同一开局结果全同 |
|---|---|---|
| `structured-v2`（每族 12 局） | 4.4% | 61.5% |
| `screen-pilot-v3`（每族 4 局） | 26.3% | 61.5% |

两列是相关性的两个极端，实际值未知。这个方向是误拒，不会放宽晋级。

**建议：** 给分组 ECE 加支持度状态，并报告按开局族重抽样的区间。门槛若要调整，应在下一版协议中预先冻结。

### V-5 低：温度校准不提示触界，极端概率与部署不一致

**位置：** `training/loop/evaluation.py:82-109`。

- 网格为 0.125 到 8。过度自信和信心不足的两个合成例子分别选中 8 和 0.125，返回记录没有触界标记，读者无法直接看出最优值可能在网格外。
- `_scale` 用下限 1e-40 的概率反推 logit，部署时直接用 logit 除以温度。logit 差 200、温度 8 时，前者给 1.0e-5，后者给 1.4e-11。差 90 时仍一致，差 95 时开始不同。正常幅度的输出不受影响。

**建议：** 记录触界状态，校准时直接使用原始 logit。

### V-6 低：未初始化的 `sim` 让测试报错而不是跳过

**位置：** `tests/loop_cases.py:8`、`tests/test_loop_value_strata.py:535-536`。

空的 `sim/` 目录会被 `find_spec('sim')` 识别为命名空间包，`skipUnless` 因此失效，用例以 `No module named 'sim.rules'` 报错。

**建议：** 改为探测 `sim.rules`。

## 核验通过的部分

- **自然终局与截断。** `outcome` 把 `draw` 记为平、`timeout` 记为未决。带赢家的超时、带赢家的平局、无赢家的胜局和错误状态都被拒绝。A 全平、B 全未决的夹具在两组中分开计数，`win_bounds` 分别为 [0, 0] 和 [0, 1]。
- **开局族权重。** 汇总、分箱和配对区间都以开局族为单位，换边不增加独立样本。
- **样本权重。** 拟合使用全局平均为 1 的权重，不在小批内重新归一。V-1 针对的是权重含义，不是实现错误。
- **归属。** 名称在预测后才接入。改动汇总、逐局摘要、录制或赛程都退为未知。其他数据集的归属被整体拒绝，得到 `different-attribution-dataset`。
- **命名。** `name_ok` 禁止 `/`，`by_matchup` 的键不会相撞。
- **梯度隔离（仅静态阅读）。** V 只更新 `reference`，恢复时核对其他头未变，新拟合的 V 温度归 1。
- **诊断边界。** 晋级门槛不读取 `strata`，与文档一致。这也意味着分组失真不会阻止晋级。只有一个开局族时 `beats_both` 仍可为真，最终晋级另由 `readiness` 的族数下限拦截。

## 测试

环境为 Python 3.12.3，没有 torch，`sim` 子模块未初始化。项目离线检查的目标版本是 Python 3.11 与 PyTorch 2.8.0。各模块以 `PYTHONPATH=.:tests python3 -m unittest <模块>` 分别运行。

目标模块 `test_loop_value_strata`：**26 项，25 通过，0 跳过，0 断言失败，1 报错**（见 V-6）。

| 相关模块 | 运行 | 跳过 | 报错 |
|---|---|---|---|
| `test_loop_strata` | 16 | 0 | 0 |
| `test_loop_support` | 19 | 0 | 0 |
| `test_loop_q_coverage` | 29 | 0 | 0 |
| `test_loop_policy_diagnosis` | 30 | 0 | 0 |
| `test_loop_credit` | 7 | 4 | 0 |
| `test_loop_learning` | 7 | 4 | 0 |
| `test_loop_heads` | 3 | 3 | 0 |
| `test_loop_handoff` | 13 | 0 | 1 |
| `test_loop_study` | 10 | 2 | 6 |
| `test_loop_guards` | 8 | 0 | 7 |
| `test_loop_representation` | 12 | 7 | 5 |
| `test_loop_inputs` | 8 | 2 | 5 |
| `test_loop_pilot` | 4 | 1 | 4 |
| `test_loop_stages` | 0 | 0 | 1（类初始化） |
| `test_loop_policy_handoff` | 0 | 0 | 1（初始化） |

相关模块没有断言失败，全部报错都是缺少 `sim.rules` 或 `sim.session`。

## 未验证

- `networks.py`、`learner.py` 和 `baselines` 依赖 torch，**只做了静态阅读**。梯度、优化器恢复、结构化网络推理都没有执行。逻辑回归基线最多迭代 100 步且不记录是否收敛，未能检验。
- 真实模拟器产生的 `timeout` 与 `draw` 状态，以及依赖模拟器的端到端归档用例。本工单不允许启动对局。
- 正式模型、正式数据、CUDA、实机表现和训练效果。V-1 到 V-4 在真实数据上的幅度未知。

## 复现要点

夹具取自 `tests/test_loop_value_strata.py`：

```python
import test_loop_value_strata as T

# V-2：总体与所有现有分组的胜率 ECE 均为 0
ds, games = T.batch(lambda i, foe, rev: 'win' if (foe == 'A') != rev else 'loss',
                    mirrors=(False, True))
print(T.report(ds, games)['strata'])
```

V-1 用 `test_loop_credit.played` 生成 14 与 48 个决策的两种对局，决策间隔 150 秒，并把末帧 `minutes` 设为该决策时刻，再调用 `value_report`，比较首个观测处各标签的权重占比。

建议人工先决定 V-1 的目标口径，再决定是否为 V-2 至 V-6 另开修复工单。
