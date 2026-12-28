# 小批 on-policy PPO 独立研究

[命令入口](../pi_ppo/__main__.py) · [采样与回执](../pi_ppo/parents.py) · [训练与恢复](../pi_ppo/update.py) · [开发复盘](../pi_ppo/cycle.py) · [π 原始验收](rl-pi-match.md) · [正式门禁](rl-open-study.md)

供 Dot 在已授权的 Linux Colab 会话运行。每批 8 个新模拟父局，证据合格立即更新。无需等 832 局，亦不读取其训练、开发或封存对局。所有阶段均为 `research_only=true`、`formal_admission=false`、`champion_registration=false`。研究输出不能充当正式模仿门、完整训练留出、联赛或实机晋级许可。

## 1　软件验收

从仓库根目录使用现有 Python 环境。第一组只检查调度、证据和恢复逻辑，无需 Torch 或模拟器。

```bash
python3 -B -m pi_ppo plan --rounds 2 --workers 2 --device cuda --batch 128
python3 -B -m unittest discover -s tests -p test_pi_ppo.py -v
```

下一组由 Dot 独立执行，**会跑公开短场景和优化器步骤**。令 `SIM` 指向已有的干净 AOE2_sim `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc` 检出根，内含 `sim/`。复用已有的 [Torch 依赖](../training/loop/requirements.txt)。

```bash
python3 -B -m tests.pi_ppo_smoke --engine "$SIM" --device cpu
python3 -B -m tests.pi_ppo_smoke --engine "$SIM" --device cuda
```

[短测](../tests/pi_ppo_smoke.py)只在临时目录使用宽度 8 的未训练结构化夹具和独立种子。用公开骑士场景交换强弱双方，底座只对可见敌军下达攻击命令。策略从真实生产菜单采样。每局最多 12 秒模拟时间，胜负由引擎判定，另测超时零样本。保留测试专用的场景装配，走原生 `games.play`、回执、分片、PPO 和开发评测。无真实迁移权重，无长局。合格条件如下。

- 原策略在相同样本上通过 `_ppo_check(origin=True)`，错误概率被拒绝。超时整批 hold，无优化器步骤。
- 在首个 epoch 落盘后、回执前中断。恢复到两个 epoch，步数等于 `2 × ceil(样本数 / 3)`，含尾批。检查设备、非零梯度、AdamW 计数、策略比较层与 critic 参数摘要变化。重复审计及续跑不再采集或更新。
- CPU 恢复结果应与同分片连续 CPU 拟合的完整检查点摘要相同。CUDA 另对照同分片 CPU 的更新数、更新后 logits 和 critic，绝对和相对容差均为 `1e-4`。GPU 无需逐字节相同。短测只验证软件路径，不能推断实战增益。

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
```

`fit` 不启动对局。`audit` 只做前后模型的开发配对与复盘，不执行梯度更新。标准输出为带摘要的 JSON。退出 0 表示阶段完成，4 表示 hold，3 表示 blocked。校验失败、资源不足或 CUDA 不可用时不会自动降级。CPU 对照显式改用 `--device cpu` 和独立输出。配置、代码、输入或 Torch 版本漂移会拒绝续跑。

## 3　固定采样、训练与复盘规则

| 环节 | 固定行为 |
|---|---|
| 开局隔离 | 独立盐从 3211000 起按开局族分 train 与 dev。排除两版登记的 1848 个预留种子、π 诊断及短测种子和原生禁用种子。训练每批 8 个独立族各 1 局。pressure 和 range-pressure 各 4 局，方向均衡。两者均为模拟对手。 |
| 运行资源 | CPU 采样及贪心评测，单进程单线程，`--workers` 上限 1–4。复用 `pi_parallel.Budget` 的亲和性、cgroup、内存、磁盘及 inode 检查。每个新进程预算 2 GiB，保留 1 GiB 可用内存、5 GiB 磁盘。多进程使用 spawn，监控子进程峰值与时限。单 worker 在协调进程中运行，局间检查。训练使用显式设备，batch 范围 1–256。 |
| 策略与奖励 | 同一 balanced 底座、攻城预留及生产权限，每 15 秒决策，限时 5400 秒。首批独立可见态标量 `actor.baseline` 为零，随后与 π 一起更新。固定参考 V 的四分类输出及 Q 不参与动作选择、优势或奖励，也不迁移到 critic。玩家输入只有可见态和合法菜单。仅使用 `terminal-signed-v1`，自然胜、平、负为 +1、0、−1，时钟、计分截断保留为未决审计，无 PPO 行。原生 GAE 取 γ=1、λ=0.95。 |
| 校验与拟合 | 逐决策复核抽样流、合法动作、完整分布、critic、可见态、引擎回执和分片。委托与等待不等于已付款。只计已接收命令。策略覆盖的生产线拒单整批 hold。沿用 `strata.report`、`learner.prepare/fit` 与 `_ppo_check`，原门限为至少 8 个有标签族、未决不超过 10%，因此 8 局中 1 局未决也会 hold。结局无区分、无自主动作或恒定优势同样 hold。预算内保留原策略与优化器，换新种子，不合并旧轨迹。 |
| 独立开发评测 | 成功拟合后用两个新 dev 族，每个对手一个族，前后模型各打正反两向，共 8 局、4 对。校验初始观察与菜单，按族计算胜负、自然平局、未决上下界、命令与付款差异、经济、产兵和战损。复盘进攻、防守、合理撤退、再接战、消极不出兵和滥产。记录缺失场景和可疑退步，奖励保持冻结。KL 越界、无策略更新、终局覆盖不足、可能退步、明显经济退步、无生产机会或停产会停止接续。两个族只能用于开发反馈。 |

每次保留 `pi-ppo.json.gz` 和完整的 `round-NNNNNN/`。其中 `schedule`、`games/`、`results`、`datasets/ppo/` 和 `sample` 绑定模型、开局、输入、真实回执及上次复盘。`fit/` 保存每个 epoch 的模型、优化器两个矩和步数、曲线、摘要回执与最终检查点。`fit.json.gz` 记录更新前后参数摘要，`dev/review.json.gz` 绑定开发结果及决策。随机性由模拟器种子、席位、决策计数和尝试编号确定，训练洗牌由原生 learner 的每轮种子、任务与 epoch 重建。

原生归档逐文件原子发布。局内中断只需重跑未提交局，已有原生 summary 而缺回执时从录像重放核对。epoch 内中断从上个完整 epoch 恢复，已完成最后一轮则只补发布。摘要校验用于识别漂移，不能替代独立验收。未经完整留出和[实机验证](net-validation.md)，不据此晋级。
