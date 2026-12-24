# 独立复查：Q 行动价值网络分叉证据

对应工单 #14。只审查，未改功能代码，结论等待人工审核。

- **基线**：`e85e187ffc9cbac90e5fad2ccaf9091443dc3a85`，审查时与 `origin/main` 相同
- **范围**：`training/loop/branches.py`、`training/loop/evaluation.py`、`training/loop/learner.py`、`tests/test_loop_q_coverage.py`。为追踪证据来源，另读了 `data.py`、`shards.py`、`runner.py`、`games.py`、`trace.py`、`experiment.py` 和 `tools/loop_support.py`
- **环境**：Linux，Python 3.12.3（项目目标 3.11），无 `torch`，`sim` 子模块未初始化

## 结论

**有条件通过。** 现有正式流程中没有找到会误造 Q 标签的路径。未决、截尾和同一完整录制的矛盾均被整组拒绝，覆盖率分母包含全部已续打的尝试。

发现 1 个中等问题、3 个低等问题。中等问题是数据校验的缺口，正式分片流程目前走不到，建议在合并多份 Q 数据之前修复。

| 编号 | 严重度 | 问题 | 位置 |
| --- | --- | --- | --- |
| Q-1 | 中 | 同一分支编号出现相反终局时不报矛盾，还会重复计数 | `branches.py:153-186`、`evaluation.py:236-239` |
| Q-2 | 低 | 内存数据集把只有截尾组的开局族算作独立训练开局 | `learner.py:168`、`data.py:248` |
| Q-3 | 低 | 尝试记录不含回执和付款，时钟触发的分叉不检查付款差异 | `branches.py:12`、`branches.py:65-72`、`games.py:206-209` |
| Q-4 | 低 | 两处保护没有测试约束 | `evaluation.py:245-246`、`evaluation.py:368` |

## 发现

### Q-1 同一分支编号可以有两种终局（中）

分支编号 `match` 由父局、时刻、席位和行动算出，父局编号又绑定了规则、种子和控制器。流程以确定性重放为前提，所以同一编号只应有一个终局。

`conflicts()` 只按终局摘要 `final` 分组。两条记录的 `match` 相同、`final` 不同、结果相反时，不会被放在一起比较。`q_coverage` 与 `validate` 只按 `(start, seat)` 去重，换一个 `start` 就成了新起点。

实测结果（复现代码见下）：

- 两份数据对同一分支分别记为胜和负，`compatible()` 接受。
- 同一数据集内换 `start`，截尾组直接接受，起点数和尝试数翻倍，一致性仍报 `consistent`。
- 有标签的组在决策编号相同时会被“duplicate samples”拦下。决策编号也不同时，相反的标签全部进入数据。

**可达性**：正式流程按局建分片，`shards.py:102` 要求父局唯一，训练和开发的开局族也不重叠，因此目前走不到。`loop_support` 还会核对 probe 的起点。风险在于以后合并重跑数据，或控制器出现不确定行为时，矛盾不会暴露。

**建议**：在 `conflicts()` 中增加按 `match` 和席位的检查，要求 `final`、`stop`、`target` 唯一。另外要求同一 `(父局, 时刻, 席位)` 只对应一个 `start`。

### Q-2 截尾开局计入最少开局数（低）

`prepare` 用 `counts['families']` 判断独立开局数。内存数据集的这个值来自全部审计，包含没有标签的开局。分片数据的同名字段只数有标签的开局。

同一份证据是一个开局的 9 组标签，加另一个开局的 1 组截尾，`min_families=2`：

- 内存数据集：接受，`families=2`
- 分片数据集：拒绝，“too few independent openings”

正式拟合使用分片数据，不受影响。直接调用 `fit()` 或 `prepare()` 会受影响。建议 Q 与 PPO 在两种容器中都只数有标签的开局。

### Q-3 尝试不等于执行或付款（低）

`order_digest` 摘要的是提交的命令和授权，不是引擎回执。`ATTEMPT` 也不保存回执或付款。`production_effect` 只在换兵接敌触发时调用，按时钟触发的分叉不检查。

用替身对局验证：命令被引擎拒绝、没有付款、两个分支终局摘要相同时，付款差异为 1 种，仍生成 2 个标签。

这些标签的终局属实，组内相对分为 0，不是误造标签。但覆盖率中的“已尝试”应理解为“已选择并续打”，不能当作“已执行”或“已付款”。建议在尝试记录中加入已接受命令和付款的摘要，并在覆盖报告中单列无执行差异的组。

### Q-4 两处保护缺少测试（低）

在临时副本中逐项删除保护后运行测试，以下两处删除后测试仍全部通过：

- `evaluation.py:245-246`：同一种子或父局对应多个开局族时，判为身份冲突。直接探针确认现有代码行为正确（2 组均为 `conflicting-opening-identity`，标签 0，独立族未知）。
- `evaluation.py:368`：`q_report` 核对标签数与审计数。前面的 `validate` 已有同类检查，这里是第二道保护。

运行的测试是 `test_loop_q_coverage`、`test_loop_support`、`test_loop_contrast` 和 `test_loop_policy_handoff`。建议各补一个用例。

## 重点验收

| 项目 | 结果 | 依据 |
| --- | --- | --- |
| 同父分叉起点一致 | 通过 | `intervene` 核对观察、状态、合法菜单和行动，并确认父局未变。替身对局复验 |
| 实际执行与付款 | 部分通过 | 接敌触发有付款检查，见 Q-3 |
| 行动结果与终局依据 | 通过 | 有限时长和超时均为未决，整组不出标签 |
| 同局同席矛盾 | 部分通过 | 同一 `final` 的矛盾被拒绝，同一 `match` 的矛盾未检查，见 Q-1 |
| 缺失与未决 | 通过 | 审计缺失或损坏时占比为空，不推算 |
| 覆盖率分母 | 通过 | 手算 3 个起点：合法 10、尝试 7、自然 6、未决 1、标签 4，与输出一致 |
| 独立族计数 | 部分通过 | 冒认开局时族数未知，见 Q-2 |
| 误造 Q 标签 | 未发现 | 正式流程范围内 |

无付款差异、未到达等没有续打的机会不在 `q_coverage` 分母内，由 `loop_support` 的 `probes` 单列。

另有一处无法判定：审计不含队伍信息，同一录制中两个席位都胜或都负会被接受。这在同队时合法，在单挑时矛盾。

## 测试

命令为 `PYTHONPATH=tests:. python3 -m unittest tests.<模块>`。

| 模块 | 运行 | 跳过 | 错误 |
| --- | ---: | ---: | ---: |
| `test_loop_q_coverage` | 29 | 0 | 0 |
| `test_loop_support` | 19 | 0 | 0 |
| `test_loop_contrast` | 13 | 0 | 0 |
| `test_loop_policy_diagnosis` | 30 | 0 | 0 |
| `test_loop_credit` | 7 | 4 | 0 |
| `test_loop_learning` | 7 | 4 | 0 |
| `test_loop_runtime` | 4 | 1 | 0 |
| `test_loop_environment` | 10 | 0 | 10 |
| `test_loop_inputs` | 8 | 2 | 5 |
| `test_loop_study` | 10 | 2 | 6 |
| `test_loop_cached_fit` | 5 | 1 | 1 |
| `test_loop_handoff` | 13 | 0 | 1 |

没有断言失败。23 个错误都是 `ModuleNotFoundError`，原因是缺少 `sim.session` 或 `sim.rules`。

`test_loop_credit` 跳过的 4 项另用只供导入的 `torch` 替身运行，7 项全部通过。它们只检查拟合前的准入条件，不代表网络计算已验证。

变异检验共 12 处，`test_loop_q_coverage` 发现 10 处，剩余 2 处见 Q-4。

## 复现

在仓库根目录以 `PYTHONPATH=tests:.` 运行，不需要 `torch` 或 `sim`。

```python
import test_loop_q_coverage as t
from training.loop import data, evaluation
from training.loop.protocol import digest

# Q-1：同一分支编号，两份数据结果相反
a, b = t.group(('win', 'loss')), t.group(('loss', 'win'))
assert [r['match'] for r in a] == [r['match'] for r in b]
print(data.compatible(t.dataset(a), t.dataset(b)))

# Q-1：换一个 start，同一批分支被计为两个起点
a, b = t.group(('win', 'unresolved')), t.group(('loss', 'unresolved'))
for r in b:
    r['start'] = digest('another start')
c = evaluation.q_coverage(t.dataset(a, b)['audits'], 'dev', salt=t.SALT)
print(c['total']['starts'], c['total']['attempted'], c['consistency']['status'])

# Q-2：families 包含只有截尾组的开局
groups = [t.group(('win', 'loss'), start=i, split='train') for i in range(9)]
groups.append(t.group(('win', 'unresolved'), opening=1, split='train'))
ds = t.dataset(*groups, split='train')
print(data.validate(ds)['families'], len({r['family'] for r in ds['rows']}))
```

实际输出：

```text
{'families': 1, 'matches': 1, 'rows': {'dev': 2}}
2 4 consistent
2 1
```

## 未验证范围

- 真实模拟器中的分叉、付款、快照恢复和终局摘要。`intervene` 与 `production_effect` 只用替身对局运行过。
- 网络前向、Q 损失、梯度、优化器恢复和真实模型的 `q_report`，只做了代码阅读。
- 真实训练数据、分片归档、Colab 和实机对局。
- 其余 `test_loop_*` 模块和全量测试未运行。
