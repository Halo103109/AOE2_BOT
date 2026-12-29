# 多域策略的一批更新和精确恢复

[网络与梯度](campaign-network.md) · [普通局登记](campaign-ordinary.md) · [训练封存](campaign-archive.md) · [优化器](../opening_policy/optimizer.py) · [检查点](../opening_policy/snapshots.py)

**当前证据仅限人工记录。** 前馈和 GRU 两种策略都实际更新了参数。交换奖惩能改变同一菜单的选择概率。没有用真实对局拟合，没有胜率、泛化、GPU 或实机结果。更新器只消费已经封存的一个训练分区，不派发对局，不批准上游版本，不替换正在采样的模型。

## 行为模型 B 和候选 C

1. 采样期间固定 B。训练封存绑定真实局号、代际、开局族、席位、对手、方向、随机流、版本、权限、时钟和原行为模型。开发局与历史曝光按开局族及具体父局双重排除。`Contract.fixtures` 只适合人工测试，其检查点不能转入正式开发。
2. 正式入口 `Contract.ordinary` 比对预存计划摘要与 12 个训练槽位，按注册键确定复算顺序。要求至少 11 局自然结束，每个对手至少 2 局自然结束，至少一个对手内有不同自然标签。自然胜、平、负的回报为 +1、0、−1。未决仍验原件，训练权重为零。故障、缺件、混入开发、权限冲突、无实际多选或优势恒定则不更新。结果全靠换对手制造的差异不合格。
3. 外部按原调度器规则核准资源和证据。每次调用 `verifier(registration, seal)` 都必须重新验证对应局号、父局、文件摘要、资源限制与最终验收结论，返回逐局不同且稳定的 64 位十六进制摘要，失败时抛错。重复、撤回或中途变化会阻止继续。现有 [#259](https://github.com/Halo103109/AOE2_BOT/pull/259) 的四件文件不能单独证明资源检查通过。此回调由独立可信的协调层实现，人工测试返回的摘要不能充当凭据。
4. `start` 保留只读 B，另建不共享可写内存的 C 和两组零矩。每步按原轨迹分别重建 B 与 C 的本席历史，核对 B 的参数、动作联合概率、动作前价值和支付回执。C 对相同历史和已采前缀重新打分。逐局读取，按开局族等权、族内按局等权、局内按唤醒等权。一次唤醒的各条件选择共用一个联合概率比率。单选强制项没有策略梯度，仍可提供标量价值目标。
5. 默认两遍完整训练分区，每遍一步 Adam。`γ=1`，λ 用 900 游戏秒半衰期，GRU 每 64 次唤醒截断反向传播。损失含 PPO 裁剪 0.2、熵系数 0.01、标量价值系数 0.5。先把全局梯度范数限制为 1，再计算偏差校正的一阶、二阶矩。默认学习率 0.0003，β₁ 为 0.9，β₂ 为 0.999，ε 为 10⁻⁸。这些是首版研究参数，未经胜率选优。
6. 更新后再读原件。对 B 实际访问过的多选前缀，逐项计算完整条件分布的 `KL(B‖C)`，同一次唤醒内求和，再按上述权重对有真实选择的唤醒重新归一化。此统计量没有穷举未访问的动作树。超过 0.02、非有限、任一主输出头未动或实际概率全未变化时拒收该步。报告同时列出损失、梯度范数、裁剪比例、三组参数变化、最大条件概率改变量和联合比率越界占比。参数变化不能证明实际执行或胜率提高。

## 调用和恢复

以下为上游修复通过后的接线示例。`records`、`checkpoints` 是事先建好的独立目录。调用方从外部可信账本取得计划、冻结模型、资源验真函数和有序提交凭据。优化器本身不决定哪些进程或历史版本可信。

```python
from opening_policy import optimizer as opt, snapshots as ck

contract = opt.Contract.ordinary(batch, sealed_training_pairs,
                                 expected=saved_plan_digest, verifier=verify_resource)
state = opt.start(contract, behavior, verifier=verify_resource)
# 先在外部账本登记 ck.stamp(state)，再提交同一份内容并核对返回值。
pin = ck.publish(checkpoints, state, verifier=verify_resource)
while not state.complete:
    proposed = opt.advance(records, state, verifier=verify_resource)
    # 这里先记录拟提交的 ck.stamp(proposed)，供中断后核实。
    saved = ck.publish(checkpoints, proposed, prior=pin, verifier=verify_resource)
    state, pin = proposed, saved
# 只有最后一步的独立凭据核实后才可发往开发侧。
candidate, manifest = ck.development(checkpoints, contract, expected=pin,
                                    records=records, verifier=verify_resource, plan=batch)
```

中断后用 `state = ck.resume(checkpoints, contract, expected=pin, records=records, verifier=verify_resource)` 代替初始化，再进入同一循环。先核对已登记的拟提交摘要及对应文件，写入完整就按该步恢复，文件不存在才回到前一步。缺件、冲突或无法判明提交结果时停下保留原件，不能从文件名推断已完成，也不自动重开对局。

- `campaign-step-1` 的规范 JSON 包含 `campaign-adam-1`、Python 主次版本、NumPy 版本、float64、训练合同、模型种类及两份权重、两组 Adam 矩、历史、前一摘要和游标。合同还绑定特征、奖励、归档格式、参数、封存摘要和资格。每步写同目录临时文件、刷盘、硬链接无覆盖发布并回读，在支持目录同步的本地环境刷目录。只允许完全相同内容重复提交。没有可变的 `latest` 指针。正式使用前应核实运行盘支持这一语义。
- 恢复必须给出外部保存的原戳，检查原件、紧邻的父文件、无更晚步骤、数值形状与编码。不能用文件自身重造凭据。该设计针对同一环境同一批次的进程中断。跨 CPU、BLAS、GPU、旧生产模型或旧历史检查点的精确恢复尚无证据。下一批若获准使用 C，重新登记为新的 B，重建该批的矩，不读取历史 π、独立 V、Q、G 或现有生产优化器。
- `development` 复验完整正式计划和最终步，返回只读候选与原计划的开发配对清单。独立开发只比较同底座同权限的 B 与 C。任何一步都不自动晋级，不把开发结果回填本批训练。

## 可复现实验

按[固定导入方式](campaign-control.md#离线复核命令)放置 SIM 与候选宿主，SIM 导入目录只暴露 `sim` 包。人工样例不启动 `Session`，跨进程检查先结束第一个解释器再启动第二个。只在临时目录写测试记录。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python3 -B -c 'import os,sys,unittest; sys.path.insert(0,os.environ["SIM_ROOT"]); sys.path.append(os.environ["WHOLE_ROOT"]); unittest.main(module=None,argv=["check","tests.test_campaign_optimizer","tests.optimizer_recovery_cpu","tests.whole_optimizer_host"])'
```

| 检查 | 已观察到的结果 |
|---|---|
| [人工更新](../tests/test_campaign_optimizer.py) | 各给前馈与循环模型三份六次唤醒的记录，分别标胜、负、未决。每步计 12 次有效唤醒。删去未决后候选字节不变。首步与整批解析梯度、手算 Adam 偏差校正一致。 |
| [同一菜单，反转奖惩](../tests/test_campaign_optimizer.py) | 固定一个村民和唯一可采木材，禁止熵奖励。采木初始概率 49.658%，赋采木胜、停止负后为 49.681%，标签反转后为 49.635%。标签由测试指定。 |
| [连续与跨进程恢复](../tests/optimizer_recovery_cpu.py) | SIM `4628b3e` 定义，Python 3.12，NumPy 2.3.5，单线程数值库。GRU 第二步策略、标量价值和记忆参数的 L2 变化约为 0.000598、0.000670、0.006504。分别用哈希种子 1、41 启动新进程，重算的整份检查点和候选权重摘要相同。 |
| [拒收与资源检查](../tests/whole_optimizer_host.py) | 仅用 12 个槽位的人工元数据。缺失、撤销或共用资格，同对手无区分，错分区、错版和未完成游标均不能交给开发。另测错矩、断写、父戳错配和过高 KL 后原状态保持。 |

实际对局要等 [#261](https://github.com/Halo103109/AOE2_BOT/pull/261) 的可见性、等待与占用反例修复并通过独立验收，接入[真实镜像、唯一时钟及经验证的资源回执](campaign-integration.md)。人工成功不能替这些条件签字。
