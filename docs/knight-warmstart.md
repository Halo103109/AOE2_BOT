# 多步骑士战术的冻结对照入口

**LAB-02 尚未启动正式训练。** 本入口只读取[骑士模仿实验](tactical-clone.md)封存的学生和乱序对照树，并提供保守手写、盲冲、纯撤退三条规则基线，给后续多步搜索当初始化和对照。它不训练、不拟合、不改写任何旧训练代码、冻结清单或原始结果。

代码在 [`training/tactical_clone/frozen_policy.py`](../training/tactical_clone/frozen_policy.py)，测试在 [`tests/test_frozen_knight_policy.py`](../tests/test_frozen_knight_policy.py)。

## 校验了什么

1. **计划与清单。** `study()` 读取 [study-plan-v1.json](../experiments/tactical-clone/study-plan-v1.json)，要求它的规范摘要同时等于代码内常量、[study-v1.json](../experiments/tactical-clone/study-v1.json) 和 [verification-v1.json](../experiments/tactical-clone/verification-v1.json) 中记录的值。学生、乱序树、锁文件、训练样本、环境、规则和模拟器版本的摘要也逐项交叉核对，只改代码或只改清单都会被拒绝。随后复用 `archive.validate`，要求动作顺序为 `front, raid, withdraw`。
2. **本机权重。** `load(run)` 只读四个文件。每个文件须是普通文件（不接受符号链接），不超过 1 MiB，字节摘要先与固定值比对，通过后才按 JSON 解析。不读 pickle，不执行保存的源码。

   | 文件 | SHA-256 前 12 位 |
   |---|---|
   | `fit/model.json`（学生） | `6b494deeb603` |
   | `fit/shuffled.json`（乱序对照） | `ca7c7801eb52` |
   | `fit/lock.json` | `f9b74f5f2bd1` |
   | `environment.json` | `1d9014859a26` |

   锁文件须同时绑定这两棵树、训练样本摘要和环境摘要。环境须是 `study` 阶段，且来自模拟器 052711b。树的特征顺序、动作顺序须与计划一致，最大深度不超过 5，叶节点样本不少于 5，节点计数与预测须自洽。
3. **不冒充。** 缺少任一文件时抛出 `Unavailable`，规则基线照常输出，学生和乱序树列在 `unavailable` 下，不会改用其他权重。测试只用合成的极小树，并通过显式传入的测试摘要加载。这类结果标记为 `official: false`，用封存摘要或命令行加载都会失败。查询前还会重新计算内存中树的摘要，加载后改动会被发现。

## 输入与输出

输入是单个席位的 11 项公开特征，与 `tactics.vector` 的输出一致：本席骑士数，可见村民和枪兵，距离，已知城镇中心，血量，最近损血。键必须恰好是这 11 个。计数和距离须为整数，所有值有限且非负。值之间须自洽，例如长枪兵不多于枪兵，看不见的目标距离为 512。出现 `crew`、`seed`、`layout` 等额外键直接拒绝。也可以用 `view_features(view, seat, plan, previous_hp)` 从本席 `View` 计算。`View` 的 `owner` 与 `allies` 必须对应声明的席位，否则报席位不符。不接触世界对象、训练示范、教师分支、留出对局或裁判日志。

`query(x, plan, bundle, policies, layout)` 按固定动作顺序 `front, raid, withdraw` 输出：

- `legal`：本席还有骑士时三项都合法。没有骑士时为空，各策略的 `action` 为 `null`。
- `policies.<名称>.scores`：规则为独热向量。学生和乱序树为所落叶节点中各教师标签的训练占比，同时给出 `leaf` 路径和样本数 `support`。**这个占比不是价值估计或胜率。** 每次都核对它与 `learner.predict`、`tactics.decide` 的结论一致。
- `coverage`：传入布局时返回 `train`、`holdout` 或 `unregistered`。布局编号、种子或几何参数只要有一项与留出布局重合，就判为 `holdout`。`trainable(layout, plan)` 只放行已登记的训练布局，留出布局和未登记布局都不能加入训练。

## 本机复测

在仓库根目录运行，只需 Python 3.11+ 标准库：

```powershell
py -3.11 -E -S -B -m unittest discover -s tests -p test_frozen_knight_policy.py
py -3.11 -E -S -B -m training.tactical_clone.frozen_policy --run build/study-inputs/tactical-clone-study-01
```

查询单个观测时传入 `--features` 和可选的 `--layout`。下面是 POSIX shell 写法；在 PowerShell 中需按所用版本处理 JSON 引号：

```sh
python3 -E -S -B -m training.tactical_clone.frozen_policy --layout q1 --features '{"riders":2,"workers":1,"spears":4,"pikes":4,"spears_per_rider":2.0,"worker_range":12,"worker_hp":25,"spear_range":7,"tc_range":512,"mean_hp":100.0,"recent_loss":0}'
```

命令行退出码：0 表示权重已核实；3 表示本机没有封存权重，只输出规则基线；1 表示权重或输入不合格。`--run` 默认指向 `build/study-inputs/tactical-clone-study-01`，也可以指向逐字节相同的 `tactical-clone-notebook-01`。

## 已知限制

- Linux 工作树没有封存权重，验证了缺失文件和合成模型。Windows 本机用 Python 3.11 分别加载了 `tactical-clone-study-01` 与 `tactical-clone-notebook-01`，两份模型及训练样本逐字一致。核对 531 个已封存训练观测，五套策略的 2,655 个动作与原决策函数全部一致。该检查只验证读取和推理，未用留出集调参或更新权重。
- `archive.prepare` 会把 `training/tactical_clone/` 下的所有 `.py` 复制进新快照。新增本文件后，从当前检出重新准备的 `environment.json` 摘要会和封存值不同，锁文件和汇总也会随之变化。模型树本身不受影响。要逐字节复算原实验，请在封存提交 `edd95ee` 的检出中运行，并使用原记录的 Python 3.11.5。
- `view_features` 使用当前导入的 `sim`。原实验的特征来自模拟器 052711b。测试只在一个合成布局上确认当前模拟器的镜像席位和驻军隐藏特征一致，没有证明两版模拟器在所有局面上都一致。
- 没有可见接触时，`front` 和 `raid` 都执行同一个前进命令。`coverage` 只按布局判断，不检查特征范围。训练只见过 1 或 3 名骑士，2、4 名骑士和其他兵数仍属于外推。
- 原实验的预登记检查有 4 项未通过，见[实验记录](tactical-clone.md)。这里的分数只用于搜索内比较，不代表实机强度。
