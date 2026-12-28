# π 合法动作探索小批对照

[登记与赛程](../pi_explore/plan.py) · [采样与比率](../pi_explore/policy.py) · [断点](../pi_explore/fit.py) · [命令和扣款](../pi_explore/evidence.py) · [对照](../pi_explore/audit.py) · [合成测试](../tests/test_pi_explore.py)

`ab.pi-explore.v1` 只做一次配对研究。#227 直接继承 #225 / PR #226 的 `3e10c07a15f47abf095795345d6da8a78cc5019a`，沿用 [#224 的 SIM 4628b3e 登记、零拍校验和克隆迁移](rl-pi-ppo-4628.md) 与 [原 PPO 的证据和资源保护](rl-pi-ppo.md)。探索逻辑在 `pi_explore`，派发统计在共享 [Budget](../pi_parallel/runner.py)。`pi_ppo/` 保留 #218 源码指纹。新研究单独绑定自己的源码、阶段门和两组任务，拒绝用旧目录续跑。不读旧 rollout 或断点，不创建正式研究，不使用封存对局，不登记冠军或部署。

## 为什么只改 actor 的训练温度

[Runner](../training/loop/runner.py) 的训练决策已经按 `outputs.pi` 随机抽样。当克隆在多选局面给首选接近 1 的概率时，小批内可能几乎采不到替代方案。单选、等待、授权底座执行都可能使菜单上的多样性高于实际生产的多样性。只有终局标签时，缺少动作和结局对照会限制 PPO 能学到的内容。这里用合成反例检查机制，未测量私有克隆的置信度。

- [predict.Frozen](../training/loop/predict.py) 和 [rich.StructuredScorer](../training/loop/rich.py) 中模型自带的 `temperature` 用于校准四分类参考 V。标量 `actor.baseline` 是 GAE 的 critic，初始为零，无温度缩放。二者和 Q 都不参与选动作。
- `control` 固定 actor 温度 T=1，`explore` 固定 T=2。两组都从完全相同的迁移权重开始。唯一干预是对结构化 actor 已掩码的 logits 用 `softmax(z / T)`。非法位保持负无穷和零概率。合法动作的对数几率差减半。任意正 T 保持贪心排序和并列关系，极端差距下次选概率仍可能很小。直接对已经下溢的概率开方无法找回信息。
- 局部前向钩子只装在采样池和本组学习网络的 actor 实例上。每次恢复重新安装。原 [learner](../training/loop/learner.py) 的模型工厂会重新构造裸模型，因此独立入口为两组使用同一个单批优化循环，复用原生 [PPO 目标](../training/loop/networks.py)、分片洗牌、归一化、梯度裁剪、AdamW 状态及校验。熵、比率分子和 KL 都取本组温度。缩放也改变策略梯度的尺度，实验估计的是整套温度策略的差异。
- 每个决策旧概率取原生抽样器实际使用的分布中所选项，`ratio = π_T,new(a|s) / π_T,old(a|s)`。原生逐帧核对、抽样流复建、逐项重推、分片重建均保留。更新前核对 critic 和全分布（绝对及相对容差各 1e-5），原生 log-softmax 与实际 Categorical 两条路径的所选 log 比率绝对值都不得超过 1e-4。KL 为旧分布到当前分布的加权均值，排除单选。恢复与最终复算须和曲线一致（绝对 1e-6、相对 1e-5），越界判定须一致。导出权重未折入 T。
- 评估新建普通 CPU 推理池，三方均贪心、执行概率为 1。比较训练造成的变化。只改变推理温度不会带来新的贪心策略。

## 先登记，再运行

| 阶段 | 固定预算和控制变量 |
|---|---|
| 训练 | 各 8 个相同开局族，每族一局。pressure、range-pressure 各 4 局，每个对手正反各 2 局。两组共用 seed、席位、决策编号、随机流 1 和洗牌种子。 |
| 拟合 | 各一批，最多 3 epoch，lr 0.0001，clip 0.2，熵系数 0.01，critic 系数 0.5，max KL 0.02。两组用同一设备、batch 和线程上限。局长和提前停止可能改变实际更新步数，逐组报告。 |
| 最终开发对照 | 4 个全新 dev 族 × 两个固定模拟对手 × 正反 × 原始 warm、control 最终、explore 最终，共 48 局。三个模型共用每个方向的初始可见态和菜单。每种比较 16 对，独立单位只有 4 个族。 |

训练编号为 2810000、2810001、2810005、2810008、2810010、2810012、2810013、2810015。开发编号为 2810339、2810449、2810498、2811268。三套盐下分区必须一致，训练两组用不同盐区分比赛身份，随机流不含盐。整段位于公开预约、夹具、Study 之后和 #224、#218 流之前。两名对手沿用登记中的模拟代理和可见规则，均为已知对手，不能解释为官方原版或未见对手泛化。固定全部档位，不按候选胜负筛选，不挑中间 epoch，不追加种子。

同一 castle-push、balanced 底座、攻城预留和 40 位合法菜单，每 15 秒决策，5400 秒上限。只用 `terminal-signed-v1`，自然胜、平、负分别 +1、0、−1，γ=1，λ=0.95。计分或时钟截断保留未决，零训练行。接单、支付、经济、探索程度和复盘场景不加奖励。

### 独立验收（公开夹具）

在仓库根目录用现有 Python 环境执行以下轻量检查。

```bash
python3 -B -m pi_explore plan --device cpu --batch 128 --workers 2
python3 -B -m unittest discover -s tests -p 'test_pi_explore*.py' -v
python3 -B -m unittest discover -s tests -p 'test_pi_ppo*.py' -v
PYTHONPATH=tests python3 -B -m unittest -v \
  test_pi_parallel.Parallel.test_memory_owed_to_running_children_and_timeout \
  test_pi_parallel.Parallel.test_resource_stops_and_real_degradation \
  test_pi_parallel.Parallel.test_real_forks_full_native_receipts_report_and_cold_restart
```

本次 Linux、Python 3.12.3、缓存 Torch 2.8.0+cpu，探索 19 项、原 PPO 40 项、并行资源 3 项均通过。探索套件墙钟约 57 秒，最大 RSS 约 318 MiB。无 Torch 时跳过前向和两项梯度测试，不能据此验收数值路径。

- [合成梯度](../tests/test_pi_explore_gradient.py) 用宽度 8 的新网络、两族共四行、batch 4。只在测试中替换合成来源准入，先断言原生入口拒绝该来源。T=1、2 各有双选与单选，非法概率为零，非零 critic 一致，首步 ratio 误差 ≤ 1e-5。复用 [#219 的跟踪器](../tests/pi_ppo_checks.py) 查实际策略梯度、两步 AdamW 及两阶矩所在设备。第一轮写 epoch 后、签回执前中断，两条路径每组各两步，两组合计八步。逐字节比较断点、回执和 final，核对拟合报告。合法末轮补签和完成后只读复核均禁止追加更新，后者还禁止任何归档写入。
- 反例保留合法形状、计数和优化器，将末轮 actor 复原，曲线 KL 填 0.01。原生结构校验通过，实际策略重算须报 `KL mismatch`，目录内不得出现该轮 `saved`、`final` 或拟合报告。另测错温度、跨样本、冻结头和优化器计数失配。
- [并发](../tests/test_pi_explore_parents.py) 用真实 spawn 与合成任务的屏障、单调时钟交叉核验串行、降级、并发、拒绝和异常退出。阶段测试用手写记录检查委托、同一决策多笔扣款、等待后补单和拒单。仅提高熵或变更候选摘要均不能进入开发局。

**A100 独立短验**。只需已有 CUDA Torch 的单卡 Linux 环境和本仓库。在根目录单独执行，预期两项通过且无跳过。检查打印的设备名、FP32 设置及同设备中断恢复结果。缺 CUDA 会失败，不会降级。无需 SIM、开局、私有输入或历史权重。

```bash
python3 -B -c "import torch; assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)" &&
PI_EXPLORE_TEST_DEVICE=cuda python3 -B -m unittest discover -s tests -p 'test_pi_explore_gradient.py' -v
```

本次未跑 GPU、对局或研究训练。以上数值检查只覆盖合成数据上的同设备恢复，保留原 CUDA 独立拟合失败记录。真实吞吐和战力仍待另行授权验证。

固定两个合法槽 0、4，logits 分别为 8、0，其他 38 槽屏蔽。用原生 `_choice` 取 seed 2810000、席位 1、counter 0 到 511、stream 1。512 个合成决策只检查抽样。

| T | 次选概率 | 熵（nat） | 实际次选 | 贪心动作 |
|---|---:|---:|---:|---:|
| 1 | 0.00033535 | 0.003018 | 0/512 | 0 |
| 2 | 0.01798621 | 0.090095 | 8/512 | 0 |

### 后续获授权的独立运行

以下命令仅供后续获准使用输入和模拟器的操作者。在 Linux 使用 [#224 的同一干净 SIM、原序 profile 和已验收原始 JSON](rl-pi-ppo-4628.md)。`NEW_SIM` 指向精确提交 `4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb` 的独立 Git 根，`PROFILE` 包含原序 `match.rules.json` 与 `combined.json`，`RESULT` 是经原合同校验的适配文件。选择源码、输入和任何既有研究目录之外支持目录锁与硬链接的新 `EXPLORE_OUT`。先核对 plan，再按阶段执行，每步检查退出码。

```bash
args=(--engine "$NEW_SIM" --profile "$PROFILE" --result "$RESULT" --out "$EXPLORE_OUT"
      --device cpu --workers 2 --batch 128)
python3 -B -m pi_explore sample "${args[@]}"
```

**每次只运行一个阶段**。`run` 是 `sample` 的别名。以下保守门槛随 `plan` 的 `registration.gates` 预先登记，目的是避免单一开局、重复补单或仅概率变化触发 48 局。它们不构成战力或统计显著性判据。

| 已完成阶段 | 继续条件 | 单独发起下一步 |
|---|---|---|
| sample | `ready`。两组通过终局与拒单检查。至少两个不同开局族各有一次 explore 合法非首选决策，与 control 同族、同决策序号所选动作不同，且有非委托生产线的真实接单和正额付款。 | 核对 `sampling.json.gz` 后执行 `python3 -B -m pi_explore fit "${args[@]}"` |
| fit | `fitted`。两组均通过原生支持和策略检查。用三个未加温的 CPU actor 重看 explore 的相同多选输入，至少一行的 explore 贪心动作同时区别于 warm 和 control。 | 核对 `fitting.json.gz`，决定启用完整开发预算后才执行 `python3 -B -m pi_explore audit "${args[@]}"` |
| audit | `complete` 或 `held`。保留完整四族矩阵和复盘。 | 不追加局数、不换种子。 |

根 `pi-ppo.json.gz` 在首局前锁定协议、任务表、模型、Torch 和源码。保留完整目录，重入对应阶段时重验前缀。每轮恢复先只读检查温度、样本、冻结头和实际策略 KL，再由原生检查核对回执链、权重、步数和优化器。全部通过才可补签末轮回执并按完成状态发布 final。中断局按原生规则重放或重建缺失局。可在任一阶段后独立执行 `python3 -B -m pi_explore verify "${args[@]}"`。只读复核至最后完成的阶段或停止点，下一阶段已有残缺文件会报错，不补局、不更新、不补写。

- **退出 3 停止**。错误输入、代码或配置漂移、非法掩码、抽样或扣款证据失配、错误断点、设备不可用、资源不足或中断。保留现场，恢复原环境后重入。无自动降级或旧档迁移。
- **退出 4 保留结果并停止**。拟合前沿用原生支持规则，任意一组出现策略生产线拒单、8 局中 1 局未决、缺少同档结局差异、无自主动作或优势恒定等会 hold。每组独立记录结果，任一组 hold 或候选完全相同就不启动开发赛程。KL 超过 0.02 当轮停训，零梯度或无多选局面概率变化超过 1e-6 也会 hold。开发复盘保留原终局覆盖、潜在退步、经济、产兵保护及新增拒单检查。**退出 0** 只表示对应研究阶段完成。
- **资源估计**。sample 共 16 局，上限 24 模拟小时。fit 和 verify 均不新增对局。audit 另计 48 局，上限 72 模拟小时。每组最多约 2880 个决策，batch 128 时最多约 69 步。两 worker 理想均衡时采样、开发墙钟分别约为 8、24 倍单局耗时，另计拟合、证据复核与贪心重推。1 至 4 个 CPU worker，各一线程。两 worker 为子进程预留共 4 GiB，另留 1 GiB 可用内存及协调进程开销。磁盘保底 5 GiB、1024 个 inode，每个待启动任务另计 64 MiB 和 16 个 inode。按该预留粗估采样约 1 GiB、开发约 3 GiB，另需检查点与分片空间，实际大小可能超出。多进程监控单子进程 2 GiB 峰值与 180 分钟时限。单 worker 沿用协调进程局间检查。
- `resources.peak.active` 记录本次获准派发时占用的槽位峰值，含同步执行槽位。预检、拟合、拒绝及缓存复用不增加计数。原 PPO 父局没有回传工作起止时钟，派发后 `overlap=null` 表示真实执行重叠未知。无派发时两项均为 0。独立并行入口可凭成功区间继续计算真实重叠。

### 判读报告

1. `sampling.json.gz` 各组 `coverage` 含未决局，单选单列。`non_top_actions` 按合法动作槽计频，`support` 同时报不同决策数和覆盖族数。逐局 `policy_lines`、`delegated_lines` 分列接单、付款和完成，`non_top_lines` 只取前者的非首选子集。同一决策多笔付款另计 `non_top_extra_payments`，只贡献一个 `non_top_paid_decisions`。等待必须有已选菜单的 `waiting_for_site`、决策与执行记录共同支持，`non_top_waiting_paid` 仅计随后确有同一决策周期内非委托生产扣款的非首选等待。空指令不推定为等待。比较两组先看同起点的 `opening_top_mass` 和 `opening_draw_changes`。`coverage_delta.changed_paid_families` 排除未配齐的尾段，后续轨迹仍可能分叉，无法由此证明因果。
2. `fitting.json.gz` 报告实际更新数、KL 曲线、最大初始比率误差、最终比率范围和越出剪裁区间的数量、概率变化与首选翻转。`greedy.vs_both` 和 `changed_families` 给出三方同输入复核的差异行数和族数。停止原因见各阶段 `hold`。
3. `evaluation.json.gz` 给出原始终局状态、胜者、终止原因、时长、有效胜平负和未决、接单与扣款。按对手分列。主对比为 `explore-control`，另报两者各自相对 warm 的差值。胜平负计 1、0.5、0，未决按 [0,1] 报悲观与乐观配对差，先在族内等权平均镜像和对手，再按族重采样。各比较的 `economy.delta` 只用三方所有对手和镜像均达到同一 600 秒的完整族，报告缺失数，零完整族返回空值。收入、工人、产兵、战损和完成量均为原值差。`paired.economy` 另保留原门槛诊断，其中收入基准乘 0.95，不可混读。
4. 保留进攻、防守、合理避战、再接战、消极不出兵和滥产的覆盖与退步记录。缺场景单列，奖励冻结。仅四个开发族，无法据此认定稳定战力增益或实机提升。
