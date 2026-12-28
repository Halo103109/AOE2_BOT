# 小批 on-policy PPO 独立研究

[命令入口](../pi_ppo/__main__.py) · [采样与回执](../pi_ppo/parents.py) · [训练与恢复](../pi_ppo/update.py) · [开发复盘](../pi_ppo/cycle.py) · [π 原始验收](rl-pi-match.md) · [正式门禁](rl-open-study.md)

供 Dot 在已授权的 Linux Colab 会话运行。每批 8 个新模拟父局，证据合格立即更新。无需等 832 局，亦不读取其训练、开发或封存对局。所有阶段均为 `research_only=true`、`formal_admission=false`、`champion_registration=false`。研究输出不能充当正式模仿门、完整训练留出、联赛或实机晋级许可。

## 1　软件验收

从仓库根目录使用现有 Python 环境。第一组只检查调度、证据和恢复逻辑，无需 Torch 或模拟器。

```bash
python3 -B -m pi_ppo plan --rounds 2 --workers 2 --device cuda --batch 128
python3 -B -m unittest discover -s tests -p test_pi_ppo.py -v
PYTHONPATH=tests python3 -B -m unittest -v test_pi_match test_loop_credit.TerminalCreditTests
```

下一组由 Dot 独立执行，**会跑公开短场景和优化器步骤**。令 `SIM` 指向已有的干净 AOE2_sim `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc` 检出根，内含 `sim/`。复用已有的 [Torch 依赖](../training/loop/requirements.txt)。

```bash
python3 -B -m tests.pi_ppo_smoke --engine "$SIM" --device cpu
python3 -B -m tests.pi_ppo_smoke --engine "$SIM" --device cuda
```

[短测](../tests/pi_ppo_smoke.py)只在临时目录使用宽度 8 的未训练结构化夹具和独立种子。用公开骑士场景交换强弱双方，底座只对可见敌军下达攻击命令。策略从真实生产菜单采样。每局最多 12 秒模拟时间，胜负由引擎判定，另测超时零样本。保留测试专用的场景装配，走原生 `games.play`、回执、分片、PPO 和开发评测。无真实迁移权重，无长局。合格条件如下。

- 原策略在相同样本上通过 `_ppo_check(origin=True)`。篡改采样概率、未选项概率或 critic 均须拒绝。给比较层末端加共同偏置并改动 critic，模拟非零总梯度，必须得到 `no-policy-update`。超时整批 hold，无优化器步骤。
- 在首个 epoch 落盘后、回执前中断。恢复到两个 epoch，步数等于 `2 × ceil(样本数 / 3)`，含尾批。检查设备、非零梯度、AdamW 计数、策略比较层与 critic 参数摘要变化。重复审计及续跑不再采集或更新。
- 至少一个多选局面的合法概率变化超过 `1e-6`。在原 CPU 采集环境分别从训练、开发归档取一局，调用 `archive.restore_at` 重放每帧并核对封印与外层决策。只有这两次完整重放才计入短测的 `exact_cpu_replays`。
- CPU 恢复结果应与同分片连续 CPU 拟合的完整检查点摘要相同。CUDA 版记录实际设备名并逐步断言参数和梯度在 CUDA 上。另对照同分片 CPU 的更新数、更新后 logits、概率和 critic，绝对和相对容差均为 `1e-4`。这是两次拟合的数值对照。短测只验证软件路径，不能推断实战增益。

## 2　Dot 运行首批与续跑

- `RESULT` 指向已独立验收的 `continuity adapt clone` 原始 JSON 文件。沿用[现有合同](../pi_match/contract.py)校验文件字节、封印、旧 88 局预训练与新 32 局适配证据、开发验收、模型摘要和版本。仅取 `adapted.model`，warm π 为 `454984aae8172d612a23dce9f4065a098fa0a764f878ec2d8d75d87de1451c11`。拒绝散装权重、重排或重新签封的报告、旧版模型及不兼容编码或温度。监督阶段的优化器不会进入 PPO。
- `PROFILE` 指向[原序公开配置](rl-open-migration.md)，含 `match.rules.json` 和 `combined.json`。校验目标研究、规则、开局书顺序、模拟器源码及参考策略身份。保留原 `training/loop`、`pi_match`、滚动监督、Q 和 G 的代码及指纹。
- `OUT` 用源码、输入和正式研究目录之外的专用目录。文件系统须支持 Linux 目录锁与硬链接。Colab 本地盘在实例销毁后可能丢失。跨实例恢复前应在停写时保存完整目录，恢复至支持上述语义的磁盘。此入口不上传文件。不要把报告、权重或轨迹加入 Git。

```bash
args=(--engine "$SIM" --profile "$PROFILE" --result "$RESULT" --out "$OUT"
      --workers 2 --device cuda --batch 128)
python3 -B -m pi_ppo run "${args[@]}" --rounds 1
python3 -B -m pi_ppo run "${args[@]}" --rounds 3
```

`--rounds` 是累计尝试上限，默认 1。第二条复核首批，在预算内自动执行余下的 sample → fit → audit。可以直接指定多批。中断后用相同命令重入，增大上限时已有种子前缀保持不变。单独验收第 1 批可按以下顺序运行，已完成阶段只复核。单阶段的 `--rounds N` 指定第 N 批，需要前序复盘齐全。

```bash
python3 -B -m pi_ppo sample "${args[@]}" --rounds 1
python3 -B -m pi_ppo fit    "${args[@]}" --rounds 1
python3 -B -m pi_ppo audit  "${args[@]}" --rounds 1
python3 -B -m pi_ppo verify "${args[@]}" --rounds 1
```

`fit` 不启动对局。`audit` 只做前后模型的开发配对与复盘，不执行梯度更新。标准输出为带摘要的 JSON。退出 0 表示阶段完成，4 表示 hold，3 表示 blocked。校验失败、资源不足或 CUDA 不可用时不会自动降级。CPU 对照显式改用 `--device cpu` 和独立输出。配置、代码、输入或 Torch 版本漂移会拒绝续跑。

### 复核现有材料

`verify` 只读复算截至指定轮的完整证据，不补局、不更新、不写归档。对 #214 的 `d65c409a7b330eead2c4bb816fc74f3cdf72b29f` 产物，令上面的 `OUT` 指向原归档的完整副本，保留原始设备、Torch 版本、批量与 worker 数。已有完整首轮时先执行下面第一条。后续确需续跑或补齐未完成阶段时才使用第二条。

```bash
python3 -B -m pi_ppo verify --reuse-214 "${args[@]}" --rounds 1
python3 -B -m pi_ppo run    --reuse-214 "${args[@]}" --rounds 1
```

`--reuse-214` 固定原适配器源码指纹并复核原协议。旧样本继续绑定原 epoch 回执，已完成的原生检查点和开发局直接复核。保留旧版判断用于核对原回执，是否接续取决于本版复算。续跑另写 `pi-ppo-217.json.gz`、`fit-217.json.gz` 和 `dev/review-217.json.gz`，新采样回执为 `sample-217.json.gz`。此目录后续仍须带该参数。复核失败时保留现场，不能用新采集掩盖漂移。

## 3　固定采样、训练与复盘规则

| 环节 | 固定行为 |
|---|---|
| 开局隔离 | 独立盐从 3211000 起按开局族分 train 与 dev。排除两版登记的 1848 个预留种子、π 诊断及短测种子和原生禁用种子。训练每批 8 个独立族各 1 局。pressure 和 range-pressure 各 4 局，方向均衡。两者均为模拟对手。 |
| 运行资源 | CPU 采样及贪心评测，单进程单线程，`--workers` 上限 1–4。复用 `pi_parallel.Budget` 的亲和性、cgroup、内存、磁盘及 inode 检查。每个新进程预算 2 GiB，保留 1 GiB 可用内存、5 GiB 磁盘。多进程使用 spawn，监控子进程峰值与时限。单 worker 在协调进程中运行，局间检查。训练使用显式设备，batch 范围 1–256。 |
| 策略与奖励 | 同一 balanced 底座、攻城预留及生产权限，每 15 秒决策，限时 5400 秒。首批采样前核对完整 warm π 摘要及独立标量 `actor.baseline` 的零权重和零偏置，随后与 π 一起更新。参考 V 输出四分类，和标量 critic 不兼容，明确标为 `warm_v=false`。V、Q 不参与动作选择、优势或奖励。玩家输入只有可见态和合法菜单。仅使用 `terminal-signed-v1`，自然胜、平、负为 +1、0、−1，时钟、计分截断保留为未决审计，无 PPO 行。原生 GAE 取 γ=1、λ=0.95。 |
| 校验与拟合 | 逐决策复核抽样流、合法动作、完整分布、critic、可见态、引擎回执和分片。委托与等待不等于已付款。只计已接收命令。策略覆盖的生产线拒单整批 hold。沿用 `strata.report`、`learner.prepare/fit` 与 `_ppo_check`，原门限为至少 8 个有标签族、未决不超过 10%，因此 8 局中 1 局未决也会 hold。结局无区分、无自主动作或恒定优势同样 hold。预算内保留原策略与优化器，换新种子，不合并旧轨迹。 |
| 独立开发评测 | 成功拟合后用两个新 dev 族，每个对手一个族，前后模型各打正反两向，共 8 局、4 对。校验初始观察与菜单，按族计算胜负、自然平局、未决上下界、命令与付款差异、经济、产兵和战损。复盘进攻、防守、合理撤退、再接战、消极不出兵和滥产。记录缺失场景和可疑退步，奖励保持冻结。KL 越界、无策略更新、终局覆盖不足、可能退步、明显经济退步、无生产机会或停产会停止接续。两个族只能用于开发反馈。 |

每次保留 `pi-ppo.json.gz` 和完整的 `round-NNNNNN/`。其中 `schedule`、`games/`、`results`、`datasets/ppo/` 和 `sample` 绑定模型、开局、输入、真实回执及上次复盘。`fit/` 保存每个 epoch 的模型、优化器两个矩和步数、曲线、摘要回执与最终检查点。`fit.json.gz` 记录更新前后参数摘要，`dev/review.json.gz` 绑定开发结果及决策。随机性由模拟器种子、席位、决策计数和尝试编号确定，训练洗牌由原生 learner 的每轮种子、任务与 epoch 重建。

原生归档逐文件原子发布。局内中断只需重跑未提交局，已有原生 summary 而缺回执时从录像重放核对。epoch 内中断从上个完整 epoch 恢复，已完成最后一轮则只补发布。摘要校验用于识别漂移，不能替代独立验收。未经完整留出和[实机验证](net-validation.md)，不据此晋级。

## 4　验收证据与边界

- **原始决策**。无论是否已有完整回执，按原生 tape 的累计 tick 对齐外层全部席位决策。每帧按原顺序计算摘要，空帧核对空列表，拒绝剩余记录。再按执行记录核对席位、计数器、ID、动作和菜单。
- **模型复算**。从绑定权重对已记录的 `x`、结构化可见态和合法菜单重新推理。全分布和标量 critic 要满足 `|复算值 − 记录值| ≤ 1e-5 + 1e-5 × |记录值|`。开发局的实际动作须同时等于两份合法分布的 argmax，训练局重建原抽样流。此证据标记为 `sealed_replay=false`，不重新模拟整局。
- **更新量**。完成拟合或读取缓存时，在同一设备、同一顺序和同一分批上对原模型、候选各执行一次原生 `_ppo_check`。原模型还须复现整分布、critic 及已选动作的对数概率（误差上限 `1e-4`）。`policy_change` 的 `origin_kl`、`decision_kl` 分别是记录分布到原模型、候选的原生加权 KL，排除单选行。候选 KL 与最后 epoch 的记录须在绝对 `1e-6`、相对 `1e-5` 的 `isclose` 容差内，停训判定必须一致。
- **放行条件**。每个至少有两合法选项的局面取合法动作概率绝对差的最大值。报告局面数 `positions`、超过固定阈值 `1e-6` 的局面数 `changed`、上述差值的最大值 `max_abs` 和算术平均 `mean_abs`。同设备比较可避开 CPU 采样与 GPU 批量推理的舍入差异。零个有效变化或无非零梯度均 hold。无需 top1 改变或立即获胜，其余保护门照常执行。

**模拟器范围**。沿用冻结的 SIM `4f4f113`。新 SIM `4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb` 尚未接入。研究的 reference 本身包含引擎身份，原模型和分片均绑定该 reference。后续需要单独登记新版源码树、内核、规则和有序开局书，核对可见输入与合法动作，建立独立研究身份、迁移证据及不重叠种子后再采样。此入口拒绝将升级版用作旧实验的引擎。
