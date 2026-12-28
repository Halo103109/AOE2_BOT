# 小批 on-policy PPO 独立研究

[命令入口](../pi_ppo/__main__.py) · [采样与回执](../pi_ppo/parents.py) · [训练与恢复](../pi_ppo/update.py) · [开发复盘](../pi_ppo/cycle.py) · [π 原始验收](rl-pi-match.md) · [正式门禁](rl-open-study.md)

供 Dot 在已授权的 Linux Colab 会话运行。每批 8 个新模拟父局，证据合格立即更新。无需等 832 局，亦不读取其训练、开发或封存对局。所有阶段均为 `research_only=true`、`formal_admission=false`、`champion_registration=false`。研究输出不能充当正式模仿门、完整训练留出、联赛或实机晋级许可。

## 1　软件验收

从仓库根目录使用现有 Python 环境。第一组只检查调度、证据和恢复逻辑，无需 Torch 或模拟器。

```bash
python3 -B -m pi_ppo plan --rounds 2 --workers 2 --device cuda --batch 128
python3 -B -m unittest discover -s tests -p 'test_pi_ppo*.py' -v
PYTHONPATH=tests python3 -B -m unittest -v test_pi_match test_loop_credit.TerminalCreditTests
```

### Dot 在 A100 独立运行的公开短测

令 `SIM` 指向已有的干净 AOE2_sim `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc` 检出根，内含 `sim/`。复用已有的 [Torch 依赖](../training/loop/requirements.txt)。[短测](../tests/pi_ppo_smoke.py)使用临时目录、宽度 8 的未训练模型、独立种子和公开骑士场景，每局最多 12 秒模拟时间。每条命令使用各自的临时数据，均不接收研究归档、正式开局或已验收权重。CUDA 不可用时直接失败。分别保留每条命令的完整输出及退出码。

```bash
python3 -B -m tests.pi_ppo_smoke --engine "$SIM" --device cuda --check forward
python3 -B -m tests.pi_ppo_smoke --engine "$SIM" --device cuda --check update
```

1. **同权重前向**。`forward` 不调用优化器。走原生采样、逐帧重放、证据和分片校验，原行动按抽样流精确复核。CPU、CUDA 各自恢复同一模型，核对参数摘要和 FP32 设备。在原生 `_ppo_check(origin=True)` 内记录两端实际批次，逐行核对输入摘要、合法菜单、未选择项、单选行和补齐槽。非法 logits 必须为负无穷，非法概率必须为零。合法 logits、完整概率和 critic 对 CPU 的误差上限为 `1e-5 × (1 + |CPU|)`。对原记录的分布、critic 和已选动作对数概率仍执行第 4 节原生检查。报告两端 KL 与各项最大绝对误差。篡改概率、未选项或 critic 的负例须被拒绝。
2. **CUDA 更新**。`update` 只在 CUDA 拟合，首个 epoch 落盘后、回执前中断。两次 `3,3,2` 共六步。逐步核对参数、梯度、AdamW 的一阶和二阶矩所在设备，允许标量步数在 CPU。每步起点的权重和优化器摘要须接上上一步，含恢复边界。检查非零策略梯度、最终检查点和步数。至少一个多选局面的合法概率变化须超过 `1e-6`，报告位置数、变化量和 KL，候选 KL 须与曲线相符且不越界。仅共同偏置和 critic 变化须 hold，超时整批零样本且不更新。把同一份 CUDA 产出的候选分别恢复到两端再对拍，此时 `origin=False`。训练、开发各一局原生 CPU 逐帧重放，重复审计及续跑不再采集或更新。不要求立即获胜或改变首选动作。

### 独立拟合与原失败记录

```bash
python3 -B -m tests.pi_ppo_smoke --engine "$SIM" --device cpu
python3 -B -m tests.pi_ppo_smoke --engine "$SIM" --device cuda --check diagnose
python3 -B -m tests.pi_ppo_smoke --engine "$SIM" --device cuda
```

CPU 默认要求中断恢复与连续拟合的完整检查点摘要相同。CUDA 默认保留 #218 原独立拟合断言。两端独立优化后在 **CPU** 恢复两份不同权重，依次检查 `critic`、`logits`、`pi`，原 `torch.testing.assert_close(atol=1e-4, rtol=1e-4)` 失败仍非零退出。`diagnose` 在该断言前额外输出[逐步诊断](../tests/pi_ppo_checks.py)。两项硬门分别报告，均不能把此失败改记为通过。

**#218 原实测摘要，来自 #219**。提交 `f1239c06b18c830d51351fa963433db0986ed9bc`，A100，Torch `2.14.1+cu130`，Python `3.13.18`，单线程，`CUBLAS_WORKSPACE_CONFIG=:4096:8`。

| 原命令 | 结果 |
|---|---|
| CPU | 2/2，通过 6 步 AdamW，4/4 多选局面变化，max_abs 0.000186920166015625，origin KL 0，decision KL 2.244123606942594e-7，2 次 CPU 重放 |
| CUDA | **FAIL**，原 `tests/pi_ppo_smoke.py:200`，32/320 不匹配，最大绝对误差 0.00016971677541732788，最大相对误差 0.0076016150414943695 |

**公开反例**。[离线测试](../tests/test_pi_ppo_checks.py)取七项均匀策略、单位优势、概率比 1。末层 `actor.compare.2.bias` 给所有合法 logit 加同一个数，理论梯度为零。将相同的六个 1/7 和一个 −6/7 以不同顺序做 FP32 加法，梯度分别为 ±2.9802322387695312e-8。零初值下 AdamW 首步为 `−1e-4 × g / (|g| + 1e-8)`，两次更新相差约 0.000149752。构造 8 行、每行 40 槽、四行七选和四行单选时，32/320 个 logit 超过旧限，完整概率逐项相同。该构造说明共同偏置可造成误判，不能据此认定原 A100 失败原因。

**失配张量的推断**。原日志未记录张量名，但失配数指向 `logits`。标量 critic 共 8 项。[场景](../tests/loop_cases.py)交换双方，弱方四行只有基础动作。强方有两个靶场、无马厩，未开放战术。[菜单](../training/loop/actions.py)中单设施 mix 与首个同令选项合并，最多留下 base、bank、archer、skirmisher 和三项 full。非法概率恒为零，单选概率恒为一，所以最多 4 × 7 = 28 个概率能改变。合法 logits 包括四个单选槽，恰可达 32 个。该推断依赖原公开夹具，复验以实测菜单和张量名为准。

- 看 `legal_per_row`、`mutable_pi`、`legacy` 的各张量形状、有限元素数、失配数、最大绝对与相对误差和 `failed_tensors`。保留原始比较，任何概率或 critic 异常须独立排查。
- 检查运行时 TF32 开关、确定性设置、设备、同一初始参数和各步归一化批次摘要。首步从相同权重开始，后续梯度已经包含先前更新的影响。比较裁剪前后梯度、单步参数增量与累计增量的最大误差、所在张量及 L2 误差。`same_grads_adamw` 把捕获的同一串 CUDA 梯度送进 CPU AdamW，与实际 CUDA 权重逐步比较，用于隔离优化器算术。
- 对末层共同偏置比较上游导数的 FP64 求和、原生归约残差、裁剪后梯度和实际参数差。只在一次性副本中换成 CPU 的该偏置，再测 logits 和 pi。只有在批次一致、同梯度回放误差很小、共同偏置差解释了 logit 偏移且替换后失配消失时，才有证据把越界归因于该偏置。若残差仍大，保留未解释部分继续调查。该副本不参与原断言或归档。

## 2　Dot 运行首批与续跑

- `RESULT` 指向已独立验收的 `continuity adapt clone` 原始 JSON 文件。沿用[现有合同](../pi_match/contract.py)校验文件字节、封印、旧 88 局预训练与新 32 局适配证据、开发验收、模型摘要和版本。仅取 `adapted.model`，warm π 为 `454984aae8172d612a23dce9f4065a098fa0a764f878ec2d8d75d87de1451c11`。拒绝散装权重、重排或重新签封的报告、旧版模型及不兼容编码或温度。监督阶段的优化器不会进入 PPO。
- `PROFILE` 指向[原序公开配置](rl-open-migration.md)，含 `match.rules.json` 和 `combined.json`。校验目标研究、规则、开局书顺序、模拟器源码及参考策略身份。保留原 `training/loop`、`pi_match`、滚动监督、Q 和 G 的代码及指纹。
- `OUT` 用源码、输入和正式研究目录之外的专用目录。文件系统须支持 Linux 目录锁与硬链接。Colab 本地盘在实例销毁后可能丢失。跨实例恢复前应在停写时保存完整目录，恢复至支持上述语义的磁盘。此入口不上传文件。不要把报告、权重或轨迹加入 Git。

### #218 已完成首批采样，直接续 fit

保留原目录，待采样停写且有 `round-000001/sample.json.gz` 后，将 **完整独立副本** 作为 `OUT`，包括根协议、原生回执、轨迹、结果和所有分片。不要在该目录重采，不调用 `run`，不带 `--reuse-214`。#219 只改公开测试和说明，原 `pi_ppo/` 文件与 #218 逐字节一致。原 `adapter` 为 `04feb1c8dffc5ebc9184b002e5115254eede8dc39055cdf8006ee5250a29df44`，按当前源码重新计算。下例的设备、batch 和 workers 须与原 `pi-ppo.json.gz` 内 `learner.device`、`learner.batch`、`workers` 完全相同，沿用采样时的 Torch 版本及原始输入。

```bash
python3 -B -m pi_ppo fit --engine "$SIM" --profile "$PROFILE" --result "$RESULT" --out "$OUT" \
  --device cuda --batch 128 --workers 2 --rounds 1
```

`fit` 先按原协议只读复核采样阶段，逐项核对原始输入、源码指纹、计划、动作与完整概率、证据和分片，失败即停，不补局、不重签。随后只在副本发布拟合结果或 hold。未决不产标签，8 局出现 1 局未决仍 hold。已有完整开发复盘后才用同参数的 `verify` 只读检查整轮。仅有 sample 时 `verify` 会因缺少后续阶段而无法完成。Q、G 和 832 局计划均非本入口前置条件。

### 从空目录另开研究时的流程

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
