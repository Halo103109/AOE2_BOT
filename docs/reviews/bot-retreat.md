# 编组撤退路线塔风险：独立复查

2026-12-24 · [issue #17](https://github.com/Halo103109/AOE2_BOT/issues/17) · 基线 `e85e187ffc9cbac90e5fad2ccaf9091443dc3a85` · 等待人工审核

范围为 [生成器](../../tools/net_contact_per.py)、[测试](../../tests/test_net_route_recheck.py)和[候选说明](../net-route-recheck.md)。仅审查，未改功能代码、测试或原说明。

## 结论

- **冻结 K0/K1：PASS。** 默认输出未变，候选没有进入打包入口。
- **`recheck=True` 候选：不建议按现状打包或实机。** 有一项中等缺陷（F1）须先修，一项中等风险（F2）须先决定取舍。两者都与雾中的塔有关，都只影响显式启用的候选。
- 所有塔始终可见时，未发现错误改令、几何违规或跨组写入。

## 发现

### F1 · 中 · 已记录的塔进雾后，提前改令可能把编组送进它的射程

位置：`tools/net_contact_per.py:340-369`（`recheck_route`）与 `:142`（可见性过滤）。

改令链在 `KNOWN` 中保存已考虑过的塔编号，但只用来判断“是否为新塔”。复查时没有确认这些塔仍在本次扫描中，新路线也只与 `TOWER`、`OTHER_ID` 两座当前可见塔比较。已知塔一旦进雾就不再约束新目的地，而原命令可能本来就是为了避开它。

- 最小复现：先后出现两座塔，第二次扫描时第一座在雾中。新目的地 `(2200, 3000)` 位于第一座塔射程内 7 格。第一座塔保持可见时，候选正确地拒绝改令。
- 随机布局（种子 17，1,500 组）：已知塔进雾后共提前改令 278 次，78 次的新目的地在该塔射程内，而这 78 次的旧目的地都在其射程外 0.5 格以上。同样 78 例若塔仍可见，58 次拒绝改令，20 次另选安全路线。这是合成布局的比例，不是实机发生率。
- 测试缺口：`test_successive_threats_do_not_bounce`（`tests/test_net_route_recheck.py:266`）恰好走到这一情形，但只断言发出了一条命令，没有检查它对第一座塔的余量。`test_dropped_or_unverifiable_tower_does_not_authorize_recheck`（`:171`）只覆盖扫描之后才失去可见性的塔。

建议：`KNOWN` 中任何有效编号未出现在本次扫描时，保留旧令。在仓库外的临时副本中加入 4 条规则试验，上述 278 次改令全部停止，默认指纹不变。代价是 22 项测试中有 2 项失败（上述连续威胁测试和 `test_history_capacity_never_forgets_a_previously_seen_tower`），因为它们预期旧塔缺席时仍可改令。该做法也会使改令链最多容纳两座塔，且塔被摧毁后同样拒绝改令。若要保留更长的链，需另存塔的位置和射程。

### F2 · 中 · 普通撤退不再避开雾中记忆塔，相对 K1 退步

位置：`tools/net_contact_per.py:142`，影响冷却之外的所有接战判断。

说明第 16 行写明了普通扫描会过滤记忆塔，但没有写出后果，对照表也只列了过滤带来的好处。

| 情形（受测编组在 `(3000, 3000)`） | K1 | 候选 |
| --- | --- | --- |
| 受击，回家路上有一座雾中塔 `(1900, 3000)`，射程 10 | 移到塔射程外 3.5 格 | 移到塔射程内 5 格 |
| 未受击，已在雾中塔 `(3900, 3000)` 射程内 1 格 | 撤离 | 交还原逻辑，不下令 |

塔的射程可以大于编组视野，所以被雾中的塔攻击值得作为实机场景核实。现有 600 组随机对照只含可见塔，不会暴露这项差异。

建议：把两种用途分开。记忆塔不授权提前改令，但仍参与普通撤退的避让。若坚持现有取舍，应在说明中写出上表并增加对应测试。

### F3 · 低 · 冻结读取器只拒收含提前改令的记录

位置：`docs/net-route-recheck.md:47`，`tests/test_net_route_recheck.py:313`。

原因码 10 会被拒收，但没有触发提前改令的候选日志可以通过 K1 读取器，仍可能与 K1 数据混用。候选在射程无效的塔上还会写出 `TOWER=0`，同样被接受。建议打包时使用独立的记录头或包名校验，并收窄说明中的措辞。

### F4 · 低 · 连续改令会推迟其他战术判断

位置：`tools/net_contact_per.py:495`。

每次改令都重计 1,400 毫秒，期间不检查反击、避矛和掷矛压制。四座塔依次在截止前 1 毫秒出现时，普通判断推迟到首次撤退后 6,996 毫秒，K1 为 1,400 毫秒。次数有上限，也符合说明中的重计规则，属于极端合成情形。建议在说明中写明上限，实机记录改令链长度。

## 重点验收

| 项目 | 结果 | 依据 |
| --- | --- | --- |
| 只因新塔威胁提前改令 | PASS | 独立种子 9917，编组沿旧路线移动后复查。2,406 次冷却内扫描、356 次改令，无理由不足者，端点和整段直线余量均无违规 |
| 多塔排列 | PASS | 可见塔 0–4 座的 1,200 组普通扫描，命令和原因与 K1 全部一致。第三座可见塔使提前改令停止 |
| 雾中记忆 | **不通过** | F1、F2。未知的雾中塔不会触发改令，这部分正确 |
| 冷却 | PASS，附 F4 | 1,399 毫秒按候选改令，1,400 和 1,401 毫秒走普通判断 |
| 组隔离 | PASS | 近战、远程各 6 组逐一改令，12 组均只写自己的冷却和路线字段 |
| 容量溢出 | PASS | 历史已满时拒绝改令且不写回。已有 3 座时，一座威胁塔加一座无害新塔也会拒绝，偏保守但安全 |
| 冻结指纹 | PASS | 默认 PER 和标签与合入前 `1a14524^` 逐字相同，129 条规则，摘要 `04cf1a02…0f31`。K0/K1 日志器摘要测试通过 |
| 规模声明 | PASS | 候选 221 条规则，多 92 条，单条最多 28 个元素，Goal 上限 13080 |

## 复现 F1、F2

在项目根目录用 `python -B` 执行：

```python
from tests.contact_stub import Field
from tests.test_net_route_recheck import BLOCK, clearance, retreat, scan

# F1: BLOCK is recorded in the chain, then fogged when the second tower appears.
for visible in (True, False):
    f = retreat()
    (_, dest, _), = scan(f, 100, BLOCK)
    second = dict(x=dest[0]+300, y=dest[1], uid=89)
    orders = scan(f, 200, dict(BLOCK, visible=visible), second)
    print('F1', visible, orders, [clearance(o[1], BLOCK) for o in orders])

# F2: a remembered tower covers the way home.
ghost = dict(x=1900, y=3000, uid=81, visible=False)
for recheck in (False, True):
    orders = scan(Field(recheck=recheck), 0, ghost)
    print('F2', recheck, orders, [clearance(o[1], ghost) for o in orders])
```

输出（余量单位为 1/100 格，负数表示在射程内）：

```text
F1 True [] []
F1 False [('action-move', (2200, 3000), 12)] [-700.0]
F2 False [('action-move', (3250, 3000), 12)] [350.0]
F2 True [('action-move', (2400, 3000), 12)] [-500.0]
```

## 测试

环境为 Linux、Python 3.12.3。项目目标版本是 3.11，本机没有，未在 3.11 上验证。

| 范围 | 运行 | 通过 | 跳过 | 失败 |
| --- | ---: | ---: | ---: | ---: |
| 候选说明列出的 7 个模块 | 59 | 56 | 3 | 0 |
| 相邻候选 `test_net_scout_identity`、`test_net_infantry_commit` | 51 | 51 | 0 | 0 |

跳过的 3 项需要冻结的 K 包或私有归档与模型：`test_build_pair_against_frozen_k`、`test_archer_geometry_in_isolation_without_path_obstacles`、`test_two_independent_starts_with_inserted_notices`。

## 未验证

- 未运行全量测试。本工作树未初始化 `sim` 子模块。
- 未读取私有包，未核实 Goal 13000–13080 在基包中空闲，也未重建 K0/K1 包。
- 所有行为结论来自[简化指令环境](../../tests/contact_stub.py)，只涉及发令。它把寻路距离默认为可达，不模拟移动、伤害和编队宽度。
- 原生扫描是否返回雾中记忆塔、返回频率及可见格判断未在实机核实，F1、F2 的实际影响取决于此。F1 在已知塔完全不被返回时同样成立。
- 候选与 K1 一样只识别塔类别，不计算城堡和城镇中心的射程。
