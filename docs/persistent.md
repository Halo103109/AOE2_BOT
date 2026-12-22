# Persistent 模式下的训练与进度跟踪

先读[项目方向](ai-direction.md)和[当前实验方案](net-080-plan.md)。当前先在模拟器跑[经济训练与换边对照](net-080-economy.md)，再验证连续转兵的可执行性与整局收益。每轮先写明要决定什么、对照、停止条件和会改变下一步的证据。重复实验应能排除一种具体解释。优先复用已完成的结果，已归档的专项仅在影响当前结论时重开。

按 [PER + XS 流程](per-xs-cycle.md)并行推进专项与综合对抗，按[冻结验证方案](net-validation.md)安排实机。对局中只验证包和行为，局后核查模拟误差。实机结果和操作序列不参与拟合、选型或奖励。在同一个 Colab 会话里并行训练，保留数据、各种子进度、评估、权重与检查点。对局和模拟器校准同步推进。三次连续启动失败后，记录启动方式、阶段、错误和恢复条件。本轮不再重复启动，继续离线训练、模型接线和校准，不能把跳过的实机验收打勾。审批未回复时保留待办，立即转其他已授权工作。

本流程在用户开启持续开发后执行。目标是由开发代理自主判断训练需求、准备环境、操作用户提供的 Google Colab GPU、跟踪训练并交付可复查的结果。用户无需逐项指派模型或手动抄录训练进度。静态模组运行时不使用 Colab。

[首轮正式训练](batch-report.md)已完成七项 GPU 任务，全部种子均已核验并导出。复训前先查看[运行索引](../experiments/colab-runs.json)和各项失败条件。已有结果不必因会话结束而重训。

## 每轮强化学习必须复盘奖励

遵循[奖励复盘流程](reward-cycle.md)。开跑前确定奖励版本、未决处理、固定战术、旧版和独立指标。结束后分场景检查短期高分有没有带来长期损失，尤其检查一直不造兵、一直退、冲火力区和无风险地反复得分。把合理避战与放任经济被破坏分开。只为实际执行过的行动给出效果判断。记录反例、保留或回退理由、下一版的具体修改和新验证种子。分数提高而后续效果未改善时不能提升下令权限。

本项目由 Orca 并行准备和测试代码，本机验收后只用一个 Colab GPU 会话执行。2026-12-22 核查本地和项目远端的 Orca MCP 清单都为空，对应 Claude 和 Antigravity 工单也没有 Colab 工具。若改用本机代理，先核对 [Colab MCP 的客户端要求](https://github.com/googlecolab/colab-mcp#supported-clients)，确认能在本机连接浏览器并刷新工具列表。已有单卡任务运行时不得并行分配另一会话。

## 每轮先梳理需要训练的决策

1. 阅读[路线图](../ROADMAP.md)、最新代码、实验报告和 [训练清单](../training/jobs.json)。检查是否已有相同版本、种子、数据、配置的有效结果或正在运行的任务。避免重复消耗算力。 运行 `python -m tools.roadmap next --mode local` 获取前置已满足的本地任务。按 `game` 或 `gpu` 列出需另行安排的任务，列出任务不会启动游戏或训练。
2. 根据失败局找出可观察输入、可执行动作、希望改善的指标、现有基线与回归风险。判断能否导出到原生脚本。新增任务或更新清单，记录为什么需要训练。每个任务归类为先做对照评测、适合 GPU 训练或保留规则。
3. 动作非法、阵营识别、生产结算、记忆隔离、人格底线由程序和测试保证。小规模表格及线性模型优先本地验证。面临长期取舍的转兵、袭扰、回防、协防和多目标选择，先验证动作与环境，再做并行自博弈或价值估计。按队伍结构分别打分，避免把人数优势误算为策略提升。
4. 每轮处理最有价值的可运行任务。新模型需补齐训练入口、短试跑、基线、留出场景、恢复和评估。现有 GPU 入口覆盖多步生产、混战、兵种升级、一对二防守和战术回防。CPU 版用 NumPy 做轨迹对照和评估，正式 GPU 版用 PyTorch 与 CUDA。
5. 接手、受阻、待验证、验收或重开时，按[进度维护说明](../roadmap/README.md)追加记录，附上版本、结论与证据。提交前运行 `python -m tools.roadmap check`。训练步数和实机胜负记录留在各自实验中。

## 在用户的 Colab 上执行

- 查看用户提供的项目笔记本或可用会话，确认对应的任务和运行状态。只使用用户提供的资源，保留其他运行中的工作。需要登录、额外购买算力或新的外部授权时说明具体阻碍，继续其他离线任务。
- 先生成并检查笔记本，再在用户的 Colab 上打开对应笔记本、确认参数、执行单元格。检查 GPU 型号、可用显存、CUDA、框架版本、代码版本、数据来源和种子。依赖按任务准备。GPU 不可用时记录等待原因，不能把 CPU 运行写成 GPU 训练。
- 先用短试跑验证样本、显存、吞吐、损失、指标和断点恢复。成功后继续有目标步数的正式训练。出现显存不足可降低批量，记录新配置并按兼容性决定是否另开实验。出现非有限数或持续退步时保存证据、定位原因后再训。
- 使用当前 Colab 页面的单元输出跟踪运行。可读运行目录时读取最新状态与日志。每次汇报给出任务、阶段、最新步数与目标、验证指标、基线、预计剩余时间、最后更新时间和异常。长任务按预计耗时安排下一次检查，完成、停滞、失败或需要操作时主动报告。没有新证据时不虚报进度。
- 收到断线或过期状态，先检查原任务能否恢复，避免另起重复任务。核对断点版本、种子和批量。只恢复自己的训练包。运行时被回收且没有外部备份时报告丢失范围。长任务分段导出到本地，训练包和账号信息不进 Git。
- 验证最终步数、最优模型重载结果、常规与压力测试，保存报告。达标后再做静态脚本蒸馏与回归。训练跑完和模型值得采用分别判断。同步代码与汇总后，更新下一轮优先级。

## 已有工具

在同一个 GPU 会话中打开[复训笔记本](https://colab.research.google.com/github/Halo103109/AOE2_BOT/blob/main/training/selfplay.ipynb)。选择一组任务，按顺序执行。每次只跑这一组，五个种子串行。预检或恢复失败时停止，确认报错和摘要后再继续。切换任务时重跑第一格和准备格。无需连接云盘或本机游戏。

| 任务 | 每种子预算 | 预检和后续评估 |
|---|---:|---|
| raid-confirm | 3,000 × 8,192 个局面 | 200 步试跑、断点恢复，[独立随机流](raid-protocol.md) |
| raid-duration | 3,000 × 8,192 个局面 | 同上，[改变迟到惩罚时长](raid-robustness.md) |
| ppo-production | 320 × 2,048 局 | 轨迹对照、恢复一致，[通用生产](production-results.md) |
| ppo-crowd | 320 × 2,048 局 | 另加三种选敌条件，[多人混战](crowd-results.md) |
| ppo-lines | 360 × 2,048 局 | 七种兵、可见建筑状态与整线升级，[双基线比较](lines-protocol.md) |
| ppo-waves | 320 × 2,048 局 | 分批到场、伤势保留、120,960 个席位步对照，[一对二和三方误触](waves-results.md) |
| field-stop | 两个模型各 1,600 × 2,048 次抽样 | [联动回防](stopping-protocol.md)，包括 100 次教师热启动更新。共用 49,152 个训练开局 |

每次运行从[清单](../training/studies.json)指定的 Git 版本读取所需文件，逐文件校验 SHA-256，保留独立临时目录。只有在同一个内核和任务目录还在时，才能直接续跑有效断点。笔记本不会开新窗口，不同时启动多组训练，也不会替用户开启付费。GPU 型号、PyTorch 和 NumPy 版本会影响数值复现。固定了代码、输入和种子，不保证不同设备的浮点结果逐位相等。

在仓库根目录可生成预选某组的笔记本、检查训练包或监视可访问的运行目录。多种子状态会汇总计数、进度、最近指标和活动种子的剩余时间。训练包还会打印归档摘要。核对版本、来源指纹、种子、步数、训练端重载标记和目录项。仍需通过对应评估程序复核权重及独立表现。

优先用 `--overview` 核对七项任务。可指定一个父目录，下面按任务编号放置同名 ZIP 或运行文件夹，每份运行文件夹下再按种子编号分目录。默认查看 `build/colab`。历史记录、手头实际匹配的归档和可访问的运行中种子分开统计。新克隆的仓库可以有 35 条历史记录和 0 份本地训练包。结果中的 `observed_running` 只描述可见目录，不能证明云端 GPU 是否仍在使用。

若出现 `inspect_overlap`，先核对重复的心跳与实际会话。遇到 `inspect_runtime` 或 `review_archive`，核对已有任务和新归档，不重复启动。若为 `evaluate_before_retraining`，先看[下一步评估任务](../training/jobs.json)，确认需要新数据或新决策。总览命令本身不会启动训练、购买算力或写入文件。

```powershell
python -m training.colab_jobs
python -m training.colab_jobs --overview
python -m training.colab_jobs --overview <包含各任务目录或归档的父目录>
python -m training.colab_jobs --job ppo-crowd --prepare
python -m training.colab_jobs --job ppo-crowd --status build/colab/ppo-crowd.zip
python -m training.colab_jobs --job ppo-crowd --status <运行目录> --watch 30
python -m tools.check_studies       # 使用本地 Git 历史复核依赖清单
python -m tools.check_studies --cpu # 另需 NumPy 和 PyTorch，在全新目录中测试依赖与恢复
python -m training.studies          # 修改清单后重新生成仓库内的复训笔记本
python -m tools.training_report --check  # 校验已发布的看板，不覆盖文件
python -m tools.training_report          # 在 data/training/ 下新建本地看板
```

## 早期单种子复验

早期探索样本不计入上面的正式比较。以下命令保留用于重现单种子实验。

```powershell
python -m training.colab_jobs --job raid-replication --prepare
```

生成文件为 `build/colab/raid-replication.ipynb`。首个任务换种子验证回防模型的稳定性，先跑 200 步，恢复后累计到 3,000 步。另见[实验说明](../training/raid.md)。恢复时保持原任务的 seed 和 batch。

状态读取工具可以在能访问运行目录的机器上使用。示例中的目录取自当前任务输出。

```powershell
python -m training.colab_jobs --job raid-replication --status <运行目录> --watch 30
python -m training.colab_jobs --job raid-replication --status <已下载的训练包.zip>
```

| 状态 | 处理 |
| --- | --- |
| running | 检查步数、损失、验证收益、显存峰值、吞吐和 ETA |
| pilot_complete | 仅完成试跑，确认恢复条件后继续 |
| stale / unavailable | 默认超过 300 秒没有新状态，或无法读取。检查 Colab 会话，不据此断言任务终止 |
| interrupted / failed | 保存异常与最后可用断点，修复后再恢复 |
| wrong_job / wrong_target / unverified | 核对任务配置、目标、产物和训练端校验结果 |
| completed | 核对评估指标和是否超过基线。工具检查文件存在及训练端校验标记，不加载权重 |

本地命令没有直连远端运行时的权限。下载的 ZIP 只能确认一次快照，持续看远程进度需要可访问的 Colab 会话或正在同步的状态目录。没有启用后台服务、账户凭据或自动付费。
