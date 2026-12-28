# 固定 Q 权重的训练分区诊断

[只读入口](../qdiagnose/__main__.py) · [检查点核对](../qdiagnose/reader.py) · [损失与排序](../qdiagnose/measure.py) · [菜单覆盖](../qdiagnose/coverage.py) · [公开测试](../tests/test_qdiagnose.py) · [原研究流程](rl-q-prefix.md)

`python3 -B -m qdiagnose` 回答三个问题。最终模型的训练损失由哪些项组成？在同一父局、时刻和座位上，它给自然结局更好的动作多高的分？完整菜单中又有多少首选没有可比标签？所有新前向只使用 train，结果只供探索。入口独立于四网络验收，放在原代码树外以保持已有审计摘要。

## 输入和读取边界

以下命令仅供已获准的 Linux 私有环境使用。要求 Python 3.11 以上、与训练协议相同的 Torch 完整版本以及现有 rolling 目录。即使拟合使用 CUDA，复算也只用 CPU 单线程。沿用 rolling 目录锁、内存和磁盘余量检查。保留原归档，在目录外读取原先留存的完整封印报告。输出可能含训练局标识和逐动作分数，按原研究数据权限保管。

| 参数 | 独立留存的 SHA-256 |
|---|---|
| `--snapshot` | 原 train + dev 两区快照的 `body.snapshot` |
| `--audit` | 已获接受的 `ab.qprefix.audit.v2` 封印摘要 |
| `--report` | 完成版 `ab.qprefix.result.v2` 的顶层 `sha256`，该封印 JSON 同时从标准输入提供 |
| `--model` | 已核对的最终 `body.fit.model`，区别于轮次收据和整个状态的摘要 |

```bash
python3 -B -m qdiagnose --store "$QSTORE" --snapshot "$SNAPSHOT" \
  --audit "$AUDIT" --report "$REPORT" --model "$MODEL" < "$FIT_JSON"
```

1. 外部摘要必须先独立保留。读取时校验报告封印及四项绑定。复用 `qprefix.evidence.inspect`，先拒绝含其他分区的清单，再重建原 v2 full 登记、规则与引擎、前缀验收、分叉证明、父局与分席、续战、完整菜单和执行凭据。只核对公开预留清单，不读校准、测试或封存对局。要求原审计通过所有门槛。
2. 用 `research.result` 复核原报告、拟合预算、更新步数及原 dev 分数的统计一致性。dev 仅用于原证据和回执校验，不重新预测，不选权重、阈值或超参数。校验能证明与外部留存内容一致，不能单凭摘要证明历史执行过程。
3. [qprefix 恢复代码](../qprefix/recovery.py)每轮替换 `qprefix/checkpoint.json.gz`。[rolling 收据](../rolling/fit.py)的 `epoch-N.json.gz` 只有轮次、步数、绑定摘要、状态摘要和完成标志。核对每张收据、先前收据链和最终状态，检查训练集摘要与计数、计划、版本、训练词表、模型身份和矩张量。缺少收据、未完成或不一致时停止。没有补写、恢复、生成参数或重训入口。
4. 现有格式只能报告 `weights=final-only` 和单元素 `available_epochs`。报告中的 `checkpoint` 指末轮收据摘要，`state` 指最终状态摘要，`epoch_receipts` 仅为摘要列表。不会用收据或日志推造历轮权重，也不扫描其他文件寻找权重。
5. 成功退出 0，标准输出为封印的 `ab.qdiagnose.v1`，`new_updates=0`、`exploratory=true`、`formal_admission=false`、`deployment=false`。参数解析错误退出 2，证据或依赖错误退出 3，锁忙或资源暂停退出 75。归档始终只读。关闭自动晋级，不发布模型或优化器。

## 分开解读优化日志、固定损失和排序

`pre_update_batch_log` 原样保留 [learner.fit](../training/loop/learner.py) 曲线。第 e 轮的 loss 是各批**更新前**损失按批大小加权的均值，轮内模型可能已经变化。最后一批更新后的固定模型只有一次测量。二者不要求相等，日志下降也不足以说明同父排序改善。

`starts` 按原训练记录列出父局、起点、时刻、座位、族和裁决。仅 `labels` 中的原生合格臂进入损失，保留每臂权重、自然结局、分数、胜平负概率、相对量及各项损失。取胜平负为 1、0.5、0，Q 为胜率加一半平率。对该起点有标签的兄弟取均值，按 [Networks.objective](../training/loop/networks.py) 复算以下三项。

| 字段 | 每臂的未加权值 |
|---|---|
| `absolute_mse` | (Q − 自然分数)² |
| `relative_mse` | ((Q − 兄弟平均 Q) − (自然分数 − 兄弟平均分数))² |
| `wdl_ce` | 原三分类 logits 对自然胜平负结局的交叉熵 |

`total` 是三项之和。沿用 [data._weights](../training/loop/data.py) 的族、起点、臂三级等权，逐行乘权再除以全体标签数。按起点和总体与原生 `native_objective` 对账。CPU 批形状可引入舍入差异，对账用相对及绝对容差 2e-6，不改变排序或准入规则。`tied_loss` 把同组每个动作的胜平负分布替换为该组平均预测分布，保留组均值并抹去组内区分。始终使用原标签。该对照的排序分为 0.5，前提是存在分数不同的动作对。

- `ranking.pairs` 按动作编号排列两臂，`score_gap` 和 `q_gap` 均为前减后。`margin` 是自然分数较高者的 Q 减较低者的 Q，负值代表逆序方向。`mean_abs_gap` 是差异对的平均绝对置信差。Q 分差不代表统计置信区间。
- `diagnostics.raw` 分列正确、错误、预测平手和自然同分对数。同分对不投票。差异对按原 `contrast.TIE=1e-6` 判平手，平手计半分。先在起点内平均，再在族内平均，最后有效族等权得到 `family_weighted.accuracy`。例如一族四对全对，另一族一对全错，原始计数为 4 对 1 错，族等权为 0.5。
- `per_family` 分列标签权重占比、各损失项对总值的贡献和排序贡献。`fixed_without_family` 只从汇总中删除一族再对其余族等权，所有预测保持不变。没有对任何族重训或估计样本外泛化。`pair_accuracy_sensitivity` 与原 scoring 的差异族口径一致。无有效差异时给出 `INDETERMINATE` 和空值，少于两个有效族时无法判断逐族排序敏感性。零标签输入在入口被拒绝。
- `labelled_regret` 仅在已标注动作中计算最佳自然分数减预测并列首选的平均自然分数。`tied_regret` 对所有有标签的动作均分选择概率。两者都不能推断未试动作的结果。

## 完整菜单与证据覆盖

从绑定的 train 记录取回包括整组拒绝、未决在内的原始菜单，再由 `data.dataset` 重建并核对训练集。只用完整合法掩码前向。`menu.full_first` 保留全菜单并列首选，`labelled_first` 从同一次预测中只比较已接受标签的动作。没有标签时后者为空。未尝试、已拒绝、整组未决的动作没有训练分数，均不算败局。未触发起点的父局计入 `untriggered_parents`。

`coverage.total`、`by_category` 和 `by_family` 分别按总体、生产线与姿态组合、开局族汇总。`arms` 数的是起点、座位和动作的组合，`families` 在每阶段对开局族去重。并列第一保留全部成员，另用 `full_first_label_coverage` 按起点统计全部、部分或完全没有首选标签。

| 阶段或比例 | 口径 |
|---|---|
| `legal`、`attempted`、`untried_per_legal` | 原始合法菜单、实际尝试、未试数除以合法数 |
| `accepted_order`、`paid_train_research`、`charged` | 窗口内至少一笔接受订单、训练或研究付款、包括建筑与续费的扣款。窗口不完整另标 `incomplete_window`，只计已观察事实 |
| `clean_divergent_debit` | 首个订单分歧回合有非空扣款且无拒单、未知价格或退款标记。两臂仍可能支付相同，原生 comparison 独立裁决去重 |
| `labelled`、`refused_per_attempt` | 原生比较接受的臂、明确拒绝臂占全部尝试之比。按 `refusals` 查看拒绝原因 |
| `unresolved`、`undecided_per_attempt` | 臂自身未决、因组内未决而整组无标签的尝试占比。原审计按组计算的未决门槛保持不变 |
| `first_labelled`、`first_untried`、`first_refused`、`first_undecided` | 全菜单首选按证据状态拆分。分母为空的比例为 null |

`menu.collisions` 仅比较同菜单内的候选，分列完整描述重复、float32 数值与词表编号重复、实际选项投影向量完全相同。另列描述与固定动作槽不一致、未知槽和各选项的未知字段。空词映射到 0，训练词表外映射到 1，不补词、不合并、不重标。投影碰撞和近似同分要分别查看，二者也不能替代付款凭据。

## 后续可证伪解释与预登记建议

- 若模型只抓住组间结局差异，抹去组内差异后绝对项和交叉熵应接近原值，且排序接近半分。若真实排序持续优于同分对照、相对项更低且去掉任何单族后方向仍一致，这个解释就受到反驳。只有末轮权重时，无法归因历轮损失变化。
- 若未试首选集中源于描述混淆，应在这些菜单里看到更多同编码或未知字段。若未试首选均有独立、已知的编码，这一具体解释就不成立。候选分支是否更好仍未知。
- 建议下一项单变量观察研究预先固定归档、最终权重、自然标签、容差和统计顺序，只切换原预测与组内平均分布。主量预登记为按族配对的相对平方误差差值，方向假设为原预测更低。差值非负即不支持。列出所有族、无差异组及逐族删除结果，训练内探索和后续独立验证分开报告。不得据此回改本轮奖励、预算、门槛或在 dev 上选方案。

## 本次公开验证

Linux x86_64，Python 3.12.3，Torch 2.8.0+cpu，基于 `f2920a6`。复用本机缓存 wheel 的临时解包目录，没有安装依赖或新建虚拟环境。下例的 `TMPDIR` 为工单隔离目录，`wheel` 为该目录下已解包的 CPU 模块。在已有同版本 Torch 的环境中直接使用现有导入路径即可。

```bash
export PYTHONPATH="${TMPDIR}/wheel:tests:." CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v tests.test_qdiagnose tests.test_qprefix.EvidenceTests tests.test_loop_contrast.ContrastTests
python3 -B -m qdiagnose --help
python3 -B -m qdiagnose --store /unused --snapshot x --audit x --report x --model x </dev/null
```

- 上述测试 27 项全部通过，退出 0，耗时 49.858 秒。帮助命令退出 0，空标准输入按预期退出 3。另在无 Torch 导入路径下运行 `python3 -B -m unittest -v tests.test_qdiagnose.Statistics`，4 项通过，退出 0。
- 额外运行的旧用例 `python3 -B -m unittest -v tests.test_qprefix.Commands.test_extra_partitions_rejected_before_opening_any_game` 随组和单独重试均退出 1。旧 CLI 期望返回 3，实际先返回 75。同机原生 Store 检查确认 `low-memory`，可用约 1.2 至 1.5 GiB，低于原入口启动所需 3 GiB。上述 27 项中的新用例直接提交带 calibration 或 test 的合成清单，确认只读取清单就拒绝，未进入对局或权重读取。没有修改旧用例或生产资源门槛。
- 端到端夹具沿用 `tests.test_rolling.tiny` 的临时 Store，使用手写零参数、零矩和虚构日志，覆盖 8 份收据与唯一末轮状态。检查训练和归档写入方法均未调用，正常和异常路径下输入文件集合、内容摘要和文件状态不变。小模型另测非恒定前向及原生损失。未读取私有或封存数据、研究权重，未训练、跑对局、使用 GPU 或部署。测试结果不提供真实模型增益证据。
