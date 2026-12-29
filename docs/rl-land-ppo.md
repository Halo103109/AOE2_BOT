# 普通陆图黑暗时代 1v1 持续 PPO

[登记和赛程](../land_ppo/plan.py) · [初始化](../land_ppo/domain.py) · [采集](../land_ppo/collect.py) · [证据](../land_ppo/evidence.py) · [接续](../land_ppo/cycle.py) · [归档](../land_ppo/store.py) · [命令](../land_ppo/__main__.py) · [公开测试](../tests/test_land_ppo.py)

`ab.land-ppo.v1` 只研究可见生产菜单的 π 和独立标量 critic。命令输出为带摘要的 JSON，`body` 中固定 `research_only=true`、`formal_admission=false`、`champion_registration=false` 和 `original_game=false`。没有正式准入、封存测试、晋级或部署。成绩按 SIM 内置模拟代理报告。

| 入口 | 适用范围 |
| --- | --- |
| [pi_ppo](rl-pi-ppo.md) 与 [pi_ppo_4628](rl-pi-ppo-4628.md) | #211、#220 的城堡专项，各自绑定原版模拟器、开局书、模型与研究档 |
| pi_ppo_resume | #256 对既有城堡档的跨 GPU 复验，本入口不调用 |
| [four_net standard-*](rl-standard-land.md) | 标准陆图的已验收官方脚本宿主、独立校准和单次更新 |
| land_ppo | SIM 4628b3e 原生标准陆图，对手只能是两个公开内置控制器，独立多批次 |

## 先看公开计划

在 BOT 仓库根目录运行。计划和手写夹具不需要 Torch、模拟器、权重或游戏文件。

```bash
python3 -B -m land_ppo plan --rounds 2 --opponents rule pressure
PYTHONPATH=tests python3 -B -m unittest tests.test_land_ppo
```

- 地形 open，间距 36，双方黑暗时代、人口上限 200，食木金石为 [200, 200, 100, 150]。2 Hz，Governor 每 3 秒行动，策略每 15 秒决定一次生产，最长 5400 秒。沿用 period 权限和预留保护，关闭战术与扩展菜单。
- 默认 `rule` 为可见规则，`pressure` 为 rush 模拟代理。可换为 `economy`、`range-pressure`、`stable-pressure`、`screen-pressure`。固定顺序，两者各占 1/2，绑定 family、origin、strategy、controller 和实际 policy 摘要。更换组合须独立登记并使用新目录。
- `--rounds N` 为累计尝试上限，默认 1，范围 1 到 1024。每轮预留 14 个族、最多 20 局。总预算为训练 12N 局、开发最多 8N 局、最多 108000N 模拟秒。每轮满 12 局即判断更新，失败也消耗一轮。无候选时不使用该轮开发族。
- 以 `ab-land-ppo-258-v1` 为盐，按原生开局族分区函数从 [2580000, 2690000) 依次取 train 和 dev 各自的前缀，避开既有登记。每轮每对手训练 6 个独立族，正反出生方向各 3。开发每对手 1 个全新族，每个方向下开局与菜单相同的本轮初始策略和候选各打一次，均取贪心动作。镜像不增加独立族数。各配置使用同一固定分区，不允许拼档、追加单局或更换种子。
- `--batch` 为优化器小批大小，默认 128，范围 1 到 256。`--workers` 为 CPU 采集上限，默认 4，范围 1 到 4。原生协调器按可用 CPU、内存、磁盘和 inode 限流，使用 spawn，每个 worker 一线程、2 GiB 上限、单局 180 分钟，保留 1 GiB 内存和 5 GiB 磁盘余量。资源暂停不计入胜负。默认 `--device cuda`，无 CUDA 则阻止运行。只有显式选择 `cpu` 才使用 CPU 拟合。

## 独立云环境中的绑定与接续

以下命令供后续获准的云端运行，在已有 Linux 环境中使用同一个干净 BOT 提交和 Torch 构建。将 `SIM` 指向独立干净 Git 检出根 `4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb`，`RESULT` 指向已验收的原始 88+32 适配 JSON。使用模拟器内置规则及默认开局书，校验提交、Git 树、文件、运行内核、构建、规则、书与原序。无需外置 profile 或脚本包。

`OUT` 须为独占的新目录，放在所有输入、源码检出和历史档之外，不得用其父子目录或链接。文件系统需支持目录锁、硬链接和 fsync。绑定回报保存在输出目录外，复核后留存其摘要。归档、权重、路径表和原始回报均留在授权环境。

```bash
common=(--engine "$SIM" --result "$RESULT" --opponents rule pressure --device cuda --batch 128 --workers 4)
python3 -B -m land_ppo bind "${common[@]}" > "$BIND_REPORT"
PIN=$(python3 -B -c 'import json,sys; from training.loop.protocol import unseal; print(unseal(json.load(sys.stdin))["protocol"])' < "$BIND_REPORT")
run=("${common[@]}" --out "$OUT" --protocol "$PIN")
python3 -B -m land_ppo run "${run[@]}" --rounds 1
python3 -B -m land_ppo verify "${run[@]}" --rounds 1
python3 -B -m land_ppo run "${run[@]}" --rounds 2
python3 -B -m land_ppo verify "${run[@]}" --rounds 2
```

每次检查退出码和回报。可直接以目标总轮数开始。中断后在相同环境恢复上述变量，原样重发相同轮数的 `run`。扩展只允许提高上限，完整前缀保持不变。复核用最新已登记的总轮数。不得在原档调整温度、λ、设备、worker、优化器参数或对手，跨设备数值迁移不在此协议内。

| 退出码 | 含义与处理 |
| --- | --- |
| 0 | 已计划、已绑定或末轮通过。检查逐轮结果和留存检查点 |
| 3 | 输入、资源、来源、收据或数值异常，或被中断。查明原因后按原参数恢复，损坏的证据不自动修复 |
| 4 | 预算用尽且末轮 held。保留上次通过的行为与优化器，若还有预定预算可扩展整轮 |
| 5 | 连续两轮均无同对手有效结局差异，停止该配置，拒绝继续扩展 |

## 更新与复核

原始 JSON 经 [contract.accepted](../pi_match/contract.py) 核验完整字节和独验来源。仅移植 actor 与词表，确认初始标量 critic 为零，重建未用模块，导出新 reference，不续历史优化器。每批仅使用本批新采的当前行为数据。终局奖励固定为胜 +1、自然平 0、负 −1，γ 为 1，GAE λ 为 0.95，策略温度为 1。时限、比分裁决均未决，保留轨迹和分母，不产生 PPO 行。没有 G 补标、Q 分叉、V/G 拟合或奖励回写。

至少 8 个独立有标签族，未决最多 10%。1/12 仍有 11 族，2/12 已超限。各对手至少两个有标签族，至少一个对手内部出现不同自然结局。仅对手之间结果不同无效。核对原生逐拍决策、全概率、实际抽样、命令、接单、付款、取消和完工。双方经济须有真实交付和产出，每批至少一局有标签训练局须有策略生产实付，策略线拒单整批保留。非法、陈旧或缺失证据直接阻止更新。原生 PPO 检查优势、梯度、AdamW、KL ≤ 0.02 和可控菜单概率变化。开发复用配对回归、经济、未决、停产和奖励反例审计，并检查候选实际付款。未通过的候选与试算状态只留证，不成为下一轮输入。

先看 `body.rounds` 的 `hold`、`outcomes.strata`、`contrast_misses`、`efficiency` 和 `next_checkpoint`。效率按该批训练局在 worker 内采集消耗的进程 CPU 秒计算，分别给出每 CPU 小时有标签族数和其中策略真实付费的族数，排除等待、开发和拟合。停配时检查分对手胜负、未决原因、菜单可选率、实付和首次交战。可另行预登记对手组合，温度或 λ 对照须另立新研究。

## 归档结构

- 根目录沿用共享保护标记 `pi-ppo.json.gz`，完整内容必须匹配独立协议。先原子发布 `registration/NNNNNN.json.gz` 的全套逐轮赛程链和 `ceilings/NNNNNN.json.gz` 的累计预算，再允许首个 worker 启动。
- `round-NNNNNN/` 和其 `dev/` 保存 schedule、results 和 games。每局按顺序发布 evidence、recording、summary 和 receipt。保留原生 snapshot、可见决策和动作、双席账本、伤害事件、终局、行为版本、开局族与分区，以及同局开局和终局前每个整分钟的裁判帧。全局数据只用于旁路。分时代统计按发出决策时的可见时代归属，首次交战按双方之间首次正伤害计，未触发留空。
- 每轮 sample 和 datasets/ppo 绑定原始分片，support 记录付款、分层、效率与各局诊断。fit 目录保留逐 epoch 状态、保存回执与 final，fit.json.gz 记录检查结果。review 和根下 receipts 串联开发结论、上一轮、候选及真正延续的检查点。留存命令回报用于独立对照。
- `verify` 只读重查整段历史，包括模型重评分、原始录制与分片一致性、优化器和开发复盘。正常复核不重打整局。中断留下逐局证据且缺最终收据时，按同一任务逐拍复验已有 tape，核对已有字节后仅补缺件。尚无首份完整证据的任务从同一开局重试。已完成 epoch 不重复更新，未落盘的进度从最后一次持久检查点恢复。
