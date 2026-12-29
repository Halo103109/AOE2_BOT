# 标准陆图 G 的独立数据入口

[适配器](../four_net/g_standard.py) · [公开手写夹具](../tests/test_four_net_g_standard.py) · [标准域原件](rl-standard-land.md) · [检查点和校准](rl-four-net-g.md)

本入口接续 PR246 的 `d3f5d6d` 和 PR245 的 `87fa4cc`。只接标准陆图 1v1 的 official 研究。1 号席为实际网络，2 号席为独验的 SIM 官方脚本。换出生方向仍以 1 号席为胜平负视角。G 只做事后裁判，保留全部研究限制和原晋级门槛。没有把 G 接到四网共同入口、策略、奖励或晋级。旧城堡模型、历史 π 样本、旧校准和原有的 832 局均不能提供此域的 G 覆盖。

## 已验证范围和缺口

公开测试使用手写的原生格式账本和帧，替代真正开局。它从无全局帧的标准原件进入生产者，经归档、恢复、消费者和训练词表检查，覆盖错误控制器、权重、原序 profile、分区、时钟、终局、趋势和掩码。另有一次微型 CPU AdamW 更新，仅用带合成标记的手写数据，复核非零梯度、权重及优化器往返、预算耗尽、冻结与独立温度校准。合成包不可加载为正式 G。

**尚未与 #248 联验。** 当前的独立约定为同一份完整标准清单摘要，加每个原作业的独验 summary 摘要和对应的 PR245 原件。#248 的逐局复验证明本身不能补出缺失的全局帧，也不能替代本入口的测量索引。上游交付后应在同版 BOT、SIM、原序规则、真实双方控制器及参数下逐项核对。若版本改变，停止复用，不能只改版本字段。未使用私有数据、实际脚本或真实 SIM 局验证，也未证明实际校准质量或训练增益。

## 登记和预算

独立入口 `python3 -B -m four_net.g_standard --config "$CFG"` 只输出封印的计划。以下字段由另获授权的宿主事先准备。保留原始配置和输出的 `body.registration`。独立批准的摘要必须来自外部验收方。

| 配置键 | 核验对象 |
| --- | --- |
| land | PR245 的完整 official 标准配置，含黑暗时代、200 人口、原序 profile、study、reference、行为版 π、宿主及校准摘要 |
| manifest | 同一干净 BOT 下 `standard-bind` 的完整清单 SHA-256，绑定 SIM、BOT、参数和预检 |
| binding | 实际 official 宿主的 binding，包含双方席位程序及难度信息 |
| candidate | 已核准的该标准域 PPO 候选模型全文摘要，不接受松散张量 |
| parents | JSON 对象，以原始 `digest(job)` 为键，原始 `digest(summary)` 为值。包括标准 train 8 局和 dev 8 局，均须先独验 |
| families | 仅含 calibration、test，各 2–40 族，按标准预留清单取前缀，每族两个方向 |
| fit | 仅含 epochs、batch、seed，沿用独立 G 的 CPU 预算规则 |

缺口详见计划的 `gaps` 和 `jobs`。下表是尚无 G 测量时的上限计算，C、T 分别为登记的校准族、测试族。上游 PPO 的采集和验收另计。

| 分区 | 确定性复验 | 独立新增 | 原因 |
| --- | ---: | ---: | --- |
| train | 8 | 8 | 原采样网络回放。另在原训练族反方向交替采集贪心行为版、候选版各 4 局，支持两个实际版本 |
| dev | 8 | 0 | 原行为版及更新版各两族双方向回放 |
| calibration | 0 | 2C | 冻结参数后仅用此分区拟合温度。宿主验收探针不能代替 G 帧 |
| test | 0 | 2T | 仅冻结并复核后，以候选版采集独立测试帧 |

原 train/dev 的 `global_frames` 必须为空。原席位、朝向、族、seed、分区、采样流和作业身份不变。采样版和贪心版控制器版本不同。原生 `collect.play` 在回放时逐拍检查 tape，使用其被动 Tap 读取世界。去掉新增的被动帧并还原原生封印后，整份 summary 必须还原独验摘要，包括决策、真实双方回执、库存、脚本跟踪、终局和原 PPO 记录。缺失原件时阻断，禁止补跑 π 局。新增位置没有 π 学习任务。

保存真实开局和终局前整分钟的双席数值、网格和原始 tick。按原始 tape 边界复算 60、300、600 秒的变化和相对量。历史不足的列保持零值和零 mask，不插值。仅自然胜平负入损失，超时、积分和时间平保留为未决。独立测试先做无标签前向。标准席位使用下述 `Study.test`，共同课程的城堡专用 `Referee.score` 仍保留原限制。

## 授权后宿主调用顺序

1. 以 `host = g_standard.bind(cfg, registration, paths, candidate, input_roots=roots)` 绑定。paths 是 PR245 六项输入的 Path 映射。candidate 为上游冻结候选模型对象。roots 传入其余全部输入根，包括上游归档和权重。device、batch、workers 与已核准的标准绑定参数相同。G 自身只在 CPU 上研究。
2. 调用 `host.collect_open(open_dir, source=ppo_root)` 先盘点。两个预算默认都为零。已有同根兼容测量先验摘要、归属、实际策略和帧，再列出缺失作业。任一预算不足返回 BLOCKED 和 missing、needed，既不开局也不创建目录。预算另获授权后显式传入 `max_replay_games` 和 `max_new_games`，分别约束本次调用。先验全部原件，再按复验、新增顺序执行。单进程按局发布，失败保留回执并阻断，恢复不能替换失败局。完成时记录 used、remaining 和 evidence。中断时须结合外部执行账本核对已消耗的预算。
3. 独验开放索引后构造 `run = g_standard.Study(host, open_dir, open_pin)`。用 `run.check()` 留存首个 tip。step、resume、freeze 和 load 沿用独立 G 的同根检查点 API。训练词表和尺度只取自然训练帧。开发、校准、测试互不借用。样本不足、支持不足或校准失败仍保留阻断或 hold。
4. 独验冻结摘要后调用 `run.collect_test(run_dir, frozen, test_dir, max_new_games=N)`。测试使用另一目录和单独预算。独验索引后调用 `run.test(run_dir, frozen, test_dir, test_pin)`。仅返回诊断分数、支持和拒答限制。没有自动进入下一阶段的路径。

归档均用项目及输入之外的独占目录。四种 G 标记在祖先路径上禁止嵌套新输出。同根恢复仍检查原始标记、摘要、索引或 tip。仅接受合法的临时文件和同目录中断发布留下的临时名与成品硬链接对，保留原文件。摘要不能自行证明签发方或实际开局数量。
