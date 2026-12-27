# v2 开放区增量快照与单头拟合

[连续学习与历史迁移](rl-continuity.md) · [正式研究](rl-open-study.md) · [采集协调器](rl-open-parallel.md) · [实现](../rolling/) · [软件验收](../tests/test_rolling.py)

`python3 -B -m rolling` 在独立目录保存已验收的目标版前缀，逐头拟合和评估。只支持 open-study-v2 表、4f4f1133 引擎和 v4 生产格式。所有结果均有 `formal_admission=false`。它没有采集、签发证明、写正式研究、解封、PPO、参赛或晋级入口。正式训练仍须由原命令重新检查整表、选格、逐头准入与授权。

## 首次需要补多少

以下按 #205 提供的进度推算。VPS 未核对 Dot 的任何私有证据。每族固定两个已知对手和两种出生位置，合计四个父局。按已登记分区的日程从头连续取，拒绝跳过缺失、失败或不利结果。增加的分叉和镜像不会增加独立族数。

| 分区 | 工单所述进度 | 首个可用前缀 | 最小追加 |
|---|---|---|---|
| 旧表 train | 88 父局，22 族 | 仅供原 `continuity` 独立历史预训练 | 0 |
| v2 train | 32 父局，8 族 | π、V 均为前 8 族 | 0 |
| v2 dev | 8 父局，2 族 | π、V 均为前 8 族 | 分区位置 9–32，共 24 个父局 |
| v2 calibration | 未提供 | 仅 V 需要前 8 族 | 若为空，位置 1–32，共 32 个父局 |

合计 π 最少新增 24 个父局，V 与 π 共用 train、dev，另需最多 32 个校准父局。已验收位置无需重打或重放。每个入选分区仍执行 `continuity.learning.support` 的 8 族下限。π 要有非平凡改动示范。V 对每个分区限制未决不超过 10%（32 局最多 3 局），训练至少两种自然结局，并检查原 `loop_support` 的有效开局和对手分层。未决保留为第四类，决不改作平局。上述数目只满足规模条件。

### 仅供 Dot 在另获采集许可后补缺

在**原登记的生产者提交**上使用原有权威协调器。先核对状态、租约、登记和已有逐局凭证。这里不重新注册、冻结、开新协调器或重跑旧档。若已有采集在运行，沿用其调度。以下为尚缺前缀的示例，`--upto` 是分区内累计父局数。协调器跳过已有完整局及对应角色的已核证明。下面的 dev 重放示例假设位置 1–8 已有全分叉凭证。若前 8 局仅有父局证明，π、V 补证可省去 `--branches`，沿用相同证明角色，Q 仍须通过原分叉证明门。若角色混合，先按已有凭证逐项核对缺口，避免对已验收位置发起不同角色的重放。已有完整前缀可直接进入快照步骤。

```bash
P=(python3 -B tools/loop_open_parallel.py)
S=(--sheet experiments/learning/open-study-v2.json --part formal --data-root "$NEW_ROOT")
R=("${S[@]}" --engine "$NEW_SIM" --profile "$PROFILE" --workers 1)
"${P[@]}" status "${S[@]}"
"${P[@]}" collect "${R[@]}" --split dev --upto 32
"${P[@]}" replay  "${R[@]}" --split dev --upto 32 --branches
# 仅 V 还需要校准分区，按实际缺口执行
"${P[@]}" collect "${R[@]}" --split calibration --upto 32
"${P[@]}" replay  "${R[@]}" --split calibration --upto 32
```

## 固定并核验快照

以下在本 PR 的干净代码上执行。事先记录所选头、各分区边界、设备和比较方案。只用获准的 Linux 私有目录。`NEW` 指权威正式研究目录，含 `protocol.json.gz`，上级有原迁移标记。`STORE` 为仓库和所有数据根之外的专用空目录，后续固定使用同一份。禁止多个副本同时续训。

```bash
python3 -B -m continuity review "$NEW" target 8
python3 -B -m continuity review "$NEW" evaluate 8
python3 -B -m continuity review "$NEW" calibrate 8   # 仅 V
```

沿用已验收的同一前缀摘要。若此前只有汇总，Dot 需逐项对照原独立验收记录再固定各角色的 `sha256` 为 `T`、`D`、`C`。当前 2 族 dev 也可先用 `evaluate 2` 和 `--dev 2 "$D2"` 存档，报告会列出缺口。`review` 只读，不能自行批准数据。不要将本次生成的摘要自动当作批准。

```bash
A=(python3 -B -m rolling --store "$STORE")
"${A[@]}" snapshot "$NEW" --train 8 "$T" --dev 8 "$D"
"${A[@]}" snapshot "$NEW" --train 8 "$T" --dev 8 "$D" --calibration 8 "$C"
"${A[@]}" verify "$SNAP"
```

仅 π 时第一条即可。取所选报告的 **`body.snapshot`** 为 `SNAP`，由 Dot 在目录外独立保留，区别于外层报告的 `sha256`。验收时核对 `body.study`、`selected`、`coverage`、`heads`。核验成功只说明输入自洽，各头仍要分别看 `ready` 和 `reasons`。Q 单列训练、开发的可比、未决、差异族和原表要求的全分叉证明数量。G 单列已知自然族缺口，仍须独立正式裁判包。两者始终不在本入口拟合。

- 从冻结表、迁移标记、登记、选格路径、顺序、分区日程重建每个任务。复用 `continuity.Prefix` 逐局核对快照、过程、双方终局、席位标签和真实父局或全分叉 proof 的全部字段。标为分叉的证明须完整匹配该角色。拒绝旧版本、PILOT、换分区、错位、重复过程和链接。只核对公开预留清单，不打开测试、资格赛、联赛、封存对局、签名缓存或密钥。
- `inputs/` 只保存本次实际读取的文件，逐文件核对原始字节长度和 SHA-256，同名已有文件仅可同字节复用。分区扩大时只复制新文件。最后原子发布 `snapshots/<SNAP>.json.gz`，内含完整前缀、逐局证据索引、文件清单和代码身份。中断留下的未发布输入没有训练资格。
- `verify` 与 `fit` 从固定清单重建全部检查。不依赖活动根、追加日志、整表统计、可变目录清单或签名缓存。后续即使补发同局的另一类证明也不会进入旧快照。入选文件在读取中变化则拒绝。若同名文件被替换或重压缩，不能覆盖私有副本。原诊断和 proof 的真实签发、时序与独立验收仍由 Dot 核实，摘要无法抵御整套证据与信任记录同时被伪造。

## Dot 单头拟合、恢复与复用

仅在已获拟合许可的环境使用。显式选择 `cpu` 或 `cuda`，不自动切换。旧域标签、预训练权重和优化器都不进入这条目标版独立基线。旧 88 局的预训练、已验证预训练产物的迁移和冷热对照沿用[原入口](rl-continuity.md#4-独立预训练与目标版验收)，无需重做。

```bash
# P_SNAP 为含 train/dev 的快照。故意在第 2 轮停下，预期退出 75
"${A[@]}" fit "$P_SNAP" clone --device cpu --max-epochs 2
# 同一命令去掉预算续跑，完整后重复执行以检查零更新
"${A[@]}" fit "$P_SNAP" clone --device cpu
"${A[@]}" fit "$P_SNAP" clone --device cpu
# V_SNAP 另含 calibration，独立读取自己的训练进度
"${A[@]}" fit "$V_SNAP" value --device cpu
```

- 同一个 `STORE` 内每个头只有一条训练历史。每个区间在 `models/<头>/<累计族数，三位>/` 下保留 `checkpoint.json.gz`、各轮小回执、`score-<快照摘要>.json.gz` 和 `receipt-<快照摘要>.json.gz`。文件均为 gzip 压缩的封印 JSON，可用 `training.loop.archive.read` 查验。评估报告含原生模型、拟合协议、曲线、校准和开发指标。V 的两条训练基线另存为同目录的 `baselines.json.gz`，由 `baselines-receipt.json.gz` 绑定训练集及基线摘要。基线身份不符时停止，不能通过重拟合修补。模型只供独立研究，不能放回正式研究。
- 原生 `learner.fit` 每完成一轮就回调。临时文件写完并同步，原子更名后同步目录。只有未完成的检查点可被下一轮替代。小回执防止误用回退版本。检查点已落盘而回执尚未落盘时，恢复会核对并补齐当前回执。损坏、跳轮、旧输入变化或未完成时换快照都停止。进程在轮内退出会从最近**完整轮**重新计算该轮，首轮前没有持久进度。不支持批内恢复。
- `INCOMPLETE` 只有未完成的检查点，不发布评估。恢复用相同输入、模型、AdamW 一二阶矩、计数、轮次和曲线，原生采样顺序由种子、头和轮次决定。设备、Torch 版本、学习参数、训练集、初始化与代码身份必须一致。不同硬件和算子仍可能有数值差异。完成后再调用会复核和复用，不进入训练更新。评估中断只重做缺失的评分。
- `interval` 是从零开始、右端不含的训练族区间。每个区间分别记录 `previous_updates`、`new_updates` 和 `updates`，后者是前两项之和。`resumed` 表示从未完成状态续训，`reused` 表示使用已完成状态。相同训练前缀增加留出数据只重新评估。训练区扩大时要先完成原快照。下一区间用原头的未校准权重和训练词表初始化，新增词按未知处理，优化器、轮次和计数重新开始。仅新增完整族参与更新且这批也必须独立满足支持门，最少 8 族。例如前 8 族已完成后，前 16 族的快照只拟合第 9–16 族。不能缩短前缀或改用其他历史。
- 已有父局追加合法全分叉证明时，即使实际分叉数为零，也按新的验收摘要另存快照。运行同一头时，程序按各区间的 `training_snapshot` 重建原数据集和检查点身份。逐局比较该头使用的分区、原始记录、旧证明角色与摘要，并核对原文件逐字节摘要。丢失或替换旧证明都会被拒绝。若只追加证明或留出族，`snapshot` 为新摘要，`training_snapshot`、`checkpoint` 保持不变，`new_updates=0`。无需重采或重新登记。
- 从 #206 升级时，保留整个私有目录。额外识别 `f75790d4` 的精确 rolling 代码指纹，按原清单完整复核已完成区间，保留旧绑定。未完成的旧区间仍须先用原版本和原快照完成。新区间用当前代码创建的快照。
- 评分通过校准、开发指标和身份检查后，先原子写入并读回评分，再发布独立完成回执。回执绑定评分摘要、评估代码、快照、头、检查点、原模型、训练集、dev 及适用的校准集和基线。复用 V 时还调用原生 `check_cached_temperature` 检查原温度和所选温度。缺少回执（包括旧版评分）、损坏或错配时，从固定检查点重新校准和评估，复用原基线。若在两次发布间中断，按同一命令恢复即可。回执和评分同时遭到一致伪造不在本地摘要的防护范围内。
- π 在 dev 上报告非平凡选择、改动示范准确率和对数损失。V 的先验和逻辑回归只用本次训练区间，温度仅由 calibration 选择，dev 报 Brier、对数损失、ECE 和相对两条基线的配对差值。重复查看 dev 属于探索，不能作为独立收益或胜率证据。无论分数如何均不产生正式准入。
- Linux 本地文件系统需支持目录 `flock`、原子更名和 `fsync`。每个私有目录同时一个命令。复用协调器的 CPU 配额、可用内存、磁盘及 inode 检查，数值库线程设为 1。默认单路 2 GiB、额外预留 1 GiB、磁盘预留 5 GiB、1024 个 inode、命令 180 分钟。可在子命令前指定 `--worker-gib`、`--reserve-gib`、`--disk-gib`、`--job-minutes`。启动、流式读取、轮次和发布边界检查，不能硬限制一次算子或 GPU 显存，也不跨机器协调采集资源。锁忙、资源不足或主动停轮退出 75，输入或协议错误退出 3。保留标准输出和错误，核实原因后用同一目录恢复。

## 公开软件验收

VPS 只运行下列手写夹具。它们使用实际快照、逐局 proof 读取、原生流式数据校验、磁盘锁、断写和回执，训练器由脚本回调替身代替。未运行模拟、GPU、拟合或真实重放。

```bash
python3 -B -m unittest tests.test_rolling tests.test_continuity tests.continuity_cpu.CPU.test_inputs \
  tests.test_open_study.SheetTests tests.test_open_study.AdmissionTests tests.test_open_proofs tests.test_open_migration.Plans
```

以下仅供 Dot 另获许可且已有 CPU PyTorch 后执行。[独验入口](../tests/rolling_cpu.py) 在临时目录创建公开单决策夹具，不读取正式档。π、V 分别检查每步梯度有限且最大绝对值非零，第 2 轮暂停后续跑，逐项对照连续拟合的模型参数和 AdamW 状态，并核对完整检查点摘要。追加首局零分叉证明后检查所有优化器都没有新增步数。V 额外重封一份错误评分，核对真实校准和评估调用次数、修复后的缓存，以及用连续拟合模型独立复算的温度和 dev 报告。保留 Torch 版本、退出码和输出。这一项、私有前缀、长局与真实模型效果均待 Dot 独立验收。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -m unittest tests.rolling_cpu.CPU.test_resume
```
