# 独立复查：π 策略网络合法菜单基线

- 工单：[#16](https://github.com/Halo103109/AOE2_BOT/issues/16)
- 基线：`e85e187ffc9cbac90e5fad2ccaf9091443dc3a85`，即复查时的 `origin/main`
- 日期：2026-12-24，复查方：Claude
- 性质：只审查。没有修改功能代码，没有训练，没有开局。等待人工审核。

## 结论

**菜单基线的实现 PASS，用它下结论的方式有两处中等缺陷。** 没有发现高严重度问题。

- 四类重点都没有发现实现错误：训练与开发分区没有串用，菜单键是完整合法集合，不可行动作和空菜单会被拒绝，概率遮罩有效。
- F1：模仿门禁看不到菜单基线。逐项照抄菜单基线的策略也能得到空的 `hold`。
- F2：`model-menu > 0` 不能证明策略读懂局势。只看合法集合的策略也能稳定得到正差值。
- 另有四项低严重度问题。

以下数字全部来自仓库测试夹具的**合成菜单**，只说明代码行为，不是真实策略或真实对局的证据。

## 缺陷

| 编号 | 严重度 | 位置 | 问题 |
|---|---|---|---|
| F1 | 中 | `training/loop/evaluation.py:151-193`，后果在 `training/loop/guards.py:11-24` | 策略报告和门禁没有菜单对照 |
| F2 | 中 | `tools/loop_policy_diagnosis.py:238-253`（`learn_menus`）、`:345`（`_paired`）、`:361`（`_beyond`），解读见 `docs/rl-screen-pilot.md:61` | 菜单基线不是“只看菜单”所能达到的上限 |
| F3 | 低 | `tools/loop_policy_diagnosis.py:238`（`learn_menus`）、`:256`（`guess_menu`） | 菜单只要训练里出现过一次就算 `seen_menu` |
| F4 | 低 | `tools/loop_policy_diagnosis.py:345`（`_paired`） | 只有一个开局时，区间宽度为零 |
| F5 | 低 | `training/loop/evaluation.py:157-164`（`policy_report`） | 不检查概率是否有限、总和是否为 1 |
| F6 | 低 | `tools/loop_policy_diagnosis.py:470`（`diagnose` 调用 `_reproduced`） | 损坏的已发布命中率不会标明是哪份证据 |

### F1 门禁看不到菜单基线

`policy_report` 只给出固定委托的命中率。`guards.imitation` 只要求超过固定委托，并且 `override`、`screen_switch` 命中率高于 0.5。门禁通过后，`experiment.py` 的 `_imitation_policy` 会把该模型用作 PPO 起点。

复现 C：两种合法集合各对应一个教师动作，策略逐项照抄菜单基线。

| 指标 | 结果 |
|---|---|
| 诊断工具 `model-menu` | 0，区间 [0, 0] |
| `policy_report` 的 `nontrivial_accuracy` | 1.0 |
| `screen_switch.top_accuracy` | 1.0 |
| `guards.imitation(..., screen=True)` | `[]`，不拦截 |

诊断工具能识别这种策略，但它声明自己不是门禁，结果也没有进入门禁。文档规定该诊断不改变当轮阈值，所以这可能是有意保留的状态。

建议：下一版协议在看结果前，把 `model-menu` 或等价指标写入策略报告和门禁。不要追改本轮规则。

### F2 正的 `model-menu` 不足以证明读懂局势

菜单基线在每个合法集合内部让各开局、各局等权，再取最多的动作。评分则在整个分组内让各局等权。一局里某集合出现得越多，它在评分中越重，在选动作时却不会更重。因此菜单基线并不最大化报告所用的指标。

复现 A：训练和开发使用相同脚本，策略是合法集合的固定函数，不读其他输入。

| 对照 | 差值 | 区间 |
|---|---|---|
| `menu-prior` | +0.200 | [0.200, 0.200] |
| `model-menu` | **+0.175** | [0.175, 0.175] |
| `beyond_menu.model_hits_there` | **1.0** | 不适用 |

两个开局的差值都是正数。按现有文档，这会被读作“读懂了局势”。

复现 B：合法集合和 `x` 完全相同，只有选项表的 `waiting_for_site` 不同。只读这个标志的策略得到 `model-menu = +0.5`。结构化网络确实会读取选项表。该标志反映己方生产设施是否占用，所以不算错误，但也不能说明策略看到了对手。

建议：

1. 把文档改为：`model-menu` 不大于 0 可以否定，大于 0 只是必要条件。
2. 增加一个按评分权重拟合的“仅合法集合”对照，仍只用训练集。
3. 另加一个只读选项表的对照，或在固定菜单与选项内容后比较局势变化。

### F3 至 F6

- **F3**：训练里某集合只出现一次，教师选了 7，其余七个开局都选 6。`guess_menu` 对该集合返回 `(7, 'seen_menu')`，总频率给出的是 6。稀疏菜单会削弱基线，从而抬高 `model-menu`。`menus` 列出了支持数，但开发集对照没有按支持数分层。建议增加支持数分层。
- **F4**：一个开局、三局全中时，`_paired` 返回 `delta = low = high = 1.0`。`openings: 1` 有显示，但区间容易被当成确定结论。两个开局的区间同样很弱，包括上面的复现。建议开局过少时把区间记为未知。
- **F5**：合法动作概率为 5.0 时，报告被接受，`log_loss = -1.609`，`sampled_disagreement = -4.0`。含 `NaN` 或全零的概率也被接受。现有两种冻结评分器都输出 softmax，正常路径走不到这里。诊断工具的 `_choice` 会拒绝这些输入。建议复用同样的检查。
- **F6**：`nontrivial_accuracy` 为字符串时，`diagnose` 抛出原始 `TypeError`，而不是 `Evidence`。异常类型在命令行的捕获范围内，因此不会误报成功，只是缺少证据名称。

## 重点验收

| 项目 | 结果 | 依据 |
|---|---|---|
| 菜单覆盖 | PASS | 400 组随机合成数据与独立暴力实现比对，菜单表 0 处不符。9,000 个有选择的开发决策都有来源标记，`seen_menu` 判断 0 处不符 |
| 条件基线 | 实现 PASS，解读见 F2、F3 | 上述比对，`_paired` 差值与命中率之差一致 |
| 训练与开发分区 | PASS | `learn_menus` 拒绝非训练行。把菜单改为在开发集拟合后，现有测试能发现 |
| 不可行动作 | PASS | 随机数据中 0 次非法猜测。非法概率、非法教师标签被拒绝 |
| 空菜单与坏菜单 | PASS | 空集合、缺少动作 0、重复、越界、与遮罩不一致都被拒绝 |
| 概率遮罩 | PASS | 300 个随机遮罩的非法概率和为 0。非法动作的 logit 梯度为 0。纯 Python 与 torch 最大相差约 2e-8 |
| 真实结构化评分器 | PASS | 随机权重在合成档案上走完 `--model` 路径，非法概率为 0，命中率可复现 |

`Networks.objective` 会把 0.5 这样的非布尔遮罩当作合法。`data._features` 已在上游要求布尔值，因此只作提示，不列为缺陷。

现有测试的变异检查共 6 项，全部被发现：菜单键退化为集合大小、去掉训练集限制、用开发集拟合菜单、把未见菜单标为已见、放行非法概率、去掉菜单与遮罩的核对。

## 测试结果

环境为 Linux、Python 3.12.3。仓库环境没有 torch，涉及 torch 的检查使用仓库外的临时目录，版本为 2.16.0+cpu。文档约定的 Python 3.11 没有测试。

| 测试 | 通过 | 跳过 | 失败或错误 |
|---|---|---|---|
| `test_loop_policy_diagnosis` | 30 | 0 | 0 |
| `test_loop_q_coverage`、`test_loop_contrast` | 42 | 0 | 0 |
| `test_loop_value_strata`、`test_loop_strata` | 41 | 0 | 1 |
| `test_loop_response` | 0 | 0 | 3 |
| `test_loop_heads`、`inputs`、`learning`、`representation`、`guards`，有 torch | 8 | 0 | 24 |

28 个错误都是缺少 `sim.rules` 或 `sim.session`。本工作区没有初始化 `sim` 子模块，本工单也不涉及其他项目。这些错误是环境缺失，不能算通过，也不能算功能回归。其中一个是测试类初始化错误，它使 `StructuredTests` 的 7 个测试没有运行。

## 未验证范围

- 依赖模拟器的测试，包括直接覆盖 `policy_report` 的 `test_v_policy_and_q_heldout_reports`。本次用合成档案另行调用了该函数。
- 真实菜单的分布、稀疏程度，以及 F2、F3 在真实数据中的影响大小。
- 真实冻结权重是否超过菜单对照。文档中的 BLOCKED 状态不变。
- CUDA、正式训练、实机对局、实际付款和终局收益。
- 菜单生成器 `actions.Menu` 是否正确判定合法性。这里只检查菜单生成之后的使用。

## 复现

在仓库根目录运行，不需要 torch 或模拟器。本机测试约 1 分钟，脚本约 20 秒。脚本只写系统临时目录。

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest tests.test_loop_policy_diagnosis
sed -n '/^# repro-begin/,/^# repro-end/p' docs/reviews/bot-pi.md | PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -
```

```python
# repro-begin
import unittest
from unittest.mock import patch
import tests.test_loop_policy_diagnosis as T
from training.loop import evaluation, guards

B, S, X, FLAG = T.BOWS, T.SCREENS, T.BOTH, T.COLUMNS.index('waiting_for_site')
M1, M3, M4 = (0, B, S), (0, B, S, X), (0, B, X)
RULE = {M1: B, M3: X, M4: B}


def step(k, menu, **kw):
    return T.step(k, list(menu), screens=4, **kw)


def uneven(job):
    if job['opponent'] == T.FOES[0] and not job['reverse']:
        return [step(B, M1)]*10
    return [step(S, M1)]+[step(X, M3)]*5+[step(B, M4)]*4


def by_menu(r):
    return RULE[tuple(k for k, ok in enumerate(r['mask']) if ok)]


def by_flag(r):
    return B if any(o[0][FLAG] for o in r['state']['tables']['options']) else S


CASES = dict(A=(uneven, by_menu),
             B=(lambda j: [step(B, M1, waiting=True), step(S, M1)], by_flag),
             C=(lambda j: [step(B, M1), step(X, M3)], by_menu))


class Repro(T.DiagnosisTest):
    def runTest(self):
        script, choose = CASES[self.case]
        train, dev = self.fill(script, script)
        self.heads(train, dev, .5)
        group = self.run_model(choose)[0]['dev']['controllable']['all']
        with patch.object(evaluation, 'Frozen', lambda spec: T.Scorer(choose)):
            report = evaluation.policy_report(dict(phases=['clone'], reference=T.FROZEN['reference']), dev)
        print(self.case, 'menu-prior', group['paired']['menu-prior']['delta'],
              'model-menu', [group['paired']['model-menu'][k] for k in ('delta', 'low', 'high')],
              'beyond_menu', group['beyond_menu']['model_hits_there'],
              'accuracy', report['nontrivial_accuracy'], 'hold', guards.imitation(report, screen=True))


suite = unittest.TestSuite()
for name in CASES:
    test = Repro()
    test.case = name
    suite.addTest(test)
unittest.TextTestRunner().run(suite)
# repro-end
```
