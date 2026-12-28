# G 全局裁判的开放前缀诊断和小样本实验

`plan` 核对公开设计，`audit` 读取主控已验收的开放父局和可选的旧测量缓存，`synthetic` 用手写数据验证概率计算。`measure` 只协调三个已验收前缀中缺失的全局测量。独立实验另用 `prepare`、`fit`、`verify`。在仓库根目录使用 Python 3.11+。所有实验代码单独放在 `referee_trends/`，避免改变在用的采集程序、连续性核验器、缓存和裁判模型的代码标识。

~~~sh
python -B -m referee_trends plan
python -B -m referee_trends synthetic
~~~

每次只向标准输出写一份 JSON。`PLAN_ONLY`、`DIAGNOSTIC_ONLY`、`SOFTWARE_ONLY` 表示对应的检查已运行，均不授予正式资格。证据损坏、来源或摘要不符返回 `BLOCKED` 和退出码 3，参数错误返回 2。缺少可选材料会在成功的诊断里列明，不能只看退出码。以上三种诊断均不生成权重。只有 `fit` 写入独立实验目录。只有显式 `measure --benchmark` 和 `measure --fill` 可回放已有父局。所有命令均不新采对局或发布正式包，不向席位、生产策略、0b 或奖励 C 输出特征。

## 公开设计和证据缺口

`plan` 核验 `experiments/learning/open-study-v2.json` 的登记摘要和各候选方案的开局分配，仅列开放区前 8 族的种子。每族有 pressure 和 range-pressure 两个对手，每个对手两个镜像，共 4 个父局。`castle-push` 的人口上限是 **60**。当前 100 人、回看 5 分钟分别为 60 和 160 的例子只在合成对照中使用。V4 每席位有 985 个带掩码的数值列和 16 个 12×12 网格通道。

| 分区 | G 正式要求的独立族数 | 这次可先核验的上限 | 至少还缺 |
| --- | ---: | ---: | ---: |
| train | 100 | 8 族 / 32 局 | 92 族 |
| dev | 40 | 8 族 / 32 局 | 32 族 |
| calibration | 40 | 未交接时计 0 | 40 族，若另验收 8 族则缺 32 族 |

这里按前缀全部有效估算，既未从计划推断实际验收，也未把父局、席位或帧数当作独立族。`audit` 用至少一个自然结局的族数更新上限，按全部父局报告未决及无效结局。`effective_support` 留空，实际可用的全局样本可能更少。正式门槛仍以 `training/referee_value/plan-v2.json` 为准，包括支持率至少 0.9、未决比例至多 0.1、ECE 至多 0.1，另有独立封存的 40 族预登记。诊断最多核对公开预留清单，不访问封存实局、结果或包。

## 主控只读核验

在原生 Linux 的已授权数据目录旁运行。`NEW` 指向已登记的 `open-reference-v2-<16位标识>` 研究根目录。`T`、`D` 是主控事先独立留存的 `continuity` 前 8 族 `target` 和 `evaluate` 清单 SHA-256。不要用目录名、其他任务的外层摘要或本次临时读取后自行认可的值代替。

~~~sh
python3 -B -m referee_trends audit "$NEW" --train "$T" --dev "$D"
~~~

如能提供既有 V4 测量缓存根目录，追加 `--cache "$CACHE"`。仅当另一批固定 8 族已单独通过 `calibrate` 验收并获准复用时，才追加 `--calibration "$C"`。两项可独立选用。默认不探测校准队列。命令不扫描其他数据根，不回放缺失记录。

- 原核验器复核冻结版本、登记、分区、完整族顺序、快照、决策、席位记录及已有回放证明。跨区检查种子、族、任务、比赛、会话、轨迹、记录和快照互斥。检查期间文件变化也会阻断。保留报告里的研究标识、前缀摘要、诊断代码摘要和各区的缓存文件摘要，便于复核。
- 冻结 BOT `7c6ff35` 的 `training/open_parallel/branching.py` 把父局的 `run.decisions` 全部存入证据。`clone` 和 `value` 轨迹才按指定席位筛选。`training/loop/runner.py` 的 `step` 每步只遍历活动席，每席写一条执行记录。`_proposal` 对到期的 `base`、`fixed`、`network` 生成决策。只有 `external` 和 `hold` 不生成菜单决策。已登记的两个对手 pressure 和 range-pressure 均会作决策，仍须符合原登记的控制器身份。
- `paired` 只统计实际存在的席位观察。原封印和回放证明通过后，逐步核对执行账本、排定时刻、决策 ID、分席计数、活动人数、历史和公共地形。开局须有双方执行记录，退出的席位不能再次出现。单席时刻须与活动席、控制器及当时的敌方人数一致。非决策步的执行记录可能仍引用上一决策，不能据此添加观测。缺行、重复、时间错位或证据冲突都会阻断，同一时刻的观测不能用相邻时刻代替。
- `decision_ticks` 等于 `paired_decisions` 与 `single_seat_decisions` 之和。`seat_rows` 为实际行数，`rows_by_seat` 和 `single_by_seat` 按席位分列。`asymmetric_parents` 记录分区内父局序号、单席的席号、起止 tick 及单席和双席时刻数。可见人口、工人、军队数量、时代、科技、四项库存及地图覆盖只按实有行统计。资源触及截断值时记缺失。库存变化不能代替经济流水，席位观察不能还原上帝视角。
- `windows_s` 沿用 60、300、600 秒窗口。只取至少这么早、最多多出 30 秒的最近记录，按真实时差折算。`before_window` 表示对局尚短，`missing_history` 表示没有可用历史。`paired_history` 要求窗口两端都有双方观测，任一端为单席则单列为 `single_history`。`per_minute` 只在双席历史中按席位计涨、跌、持平，缺值不补零。原始 G 的 `per_s_*` 列仍为每秒单位。
- `global_measurements` 只查与该局快照、族、版本和来源匹配的缓存文件。`missing_positions` 是分区冻结顺序中从 1 开始、未检查到全局帧的父局位置。未指定缓存时所有位置均列出，此时不能断言主控没有缓存。损坏文件直接阻断，绝不回填。检查标签、终局、控制器、双方时钟、采样位置、事件窗口、静态列、变化率、相对方向和掩码。只将开局与定时帧计入覆盖率，纯事件帧另列。
- `recomputed` 表示有精确保存的全局历史锚点。`anchor_not_saved` 表示步进存在但该帧没有保存，只核对可证实的掩码和相对方向。其中 `population_checked_from_seats` 和 `population_checked_from_one_seat` 分列能用同一时刻双席或单席观测交叉核对的次数。即使某一时刻只有一席观察，全局帧仍须有双方数值、掩码和网格，终局仍须双方标签。绝不用相邻帧或插值冒充原锚点。摘要和一致性检查不能独立证明一组共同伪造的材料为真。

`probability_scores` 在真实材料审计中始终为空。没有既有全局测量时，保留席位覆盖和缺口报告即可。

## 短软件对照

`synthetic` 需要现有 CPU PyTorch 和 NumPy。沿用公开样例分区规则，每区 8 独立族、每族两个镜像，留一族未决，每区计分 7 族 14 局。每局只计第 600 秒，其他时间点只构造历史并验证掩码。人工结果和输入之间的关系是刻意安排的，不能据此评估现实效果。

复用 V4 特征、线性裁判、温度校准和评分函数。权重固定，优化器步数为 0。只在合成 train 确定尺度、词表和先验，各组温度只用合成 calibration，最终在合成 dev 比较先验、快照、快照加人口趋势、快照加资产与军势趋势、全部上述趋势。只交换人口历史时，当前双方均为 100，5 分钟变化率分别为每分钟 +8 和 −12。只有允许读取人口趋势的组应有响应。

报告给出三分类 Brier 分数、对数损失、胜平负各自的 ECE、概率和与换边误差、同族配对差及族级重采样区间。短测只重采样 200 次。分数衡量合成概率与人工标签的差距，不代表对局胜率、真实校准或任一组优于其他组。

## 只补测已验收的开放父局

在 Dot 的独立 Linux 工作树使用。`NEW`、`T`、`D` 沿用上面的定义，`C` 必须来自同一个登记研究的 `calibrate` 前 8 族独立验收。每区 32 局，共 96 局。`CACHE` 指向主控指定的原生 V4 缓存，须位于代码、研究数据和模拟器目录外，使用本账户独占写入、支持 `flock`、硬链接和 `fsync` 的本地目录。写入时可在已存在的父目录下新建缓存目录。所有路径须直接指向目标，不能经过链接。现有缓存须由主控确认来源。

### 先列出缺口

~~~sh
python3 -B -m referee_trends measure "$NEW" --train "$T" --dev "$D" --calibration "$C" --cache "$CACHE"
~~~

默认只读，不打开模拟器。按 `audit` 完整核验三份外部摘要、开放区域、回放证明、自然终局及已有缓存。`scope` 绑定研究、验收摘要、完整顺序和导出来源。`missing_positions` 是每区从 1 开始的缺测序号。`request_sha256` 绑定当前缺测清单的相对路径、快照摘要、族、盐及 V4 版本。清单为空时此字段为 null。`first_missing`、`remaining_steps`、`remaining_game_seconds` 来自父局原始时钟。尚有缺口返回 `BLOCKED` 和退出码 3，即使核查本身已成功。核对 `holds` 和 `reason`，不要依赖退出码自动启动回放。

核对各区 `observation_coverage` 和 `missing_positions`。前者来自原席位记录，不提供任何 G 帧。若出现 `invalid-seat-evidence/<分区>/<序号>`，先核验该父局原证明、执行时钟、两席汇总和实际决策，不能丢弃该局或直接补测。只有已通过验收且缺全局缓存的父局可进入补测清单。

### 主控批准后先测一局

`ENGINE` 使用干净的独立 AOE2_sim 普通 clone，提交须为 `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc`。冻结 BOT `7c6ff35` 的 sim 子模块指针与这个版本不同。保留相同的 `training/`、`tools/`、`experiments/learning/`，在资源空窗执行。

~~~sh
python3 -B -m referee_trends measure "$NEW" --train "$T" --dev "$D" --calibration "$C" --cache "$CACHE" --engine "$ENGINE" --benchmark
~~~

首次写入时锁定原清单中最早的缺测父局。`--benchmark` 重试始终对应同一局，已经发布就不再派发。查看 `attempts[0].status`、`seconds`、`tape_steps`、`verified_ticks`、`frames` 与 `budget`。只有 `VERIFIED` 且 `replayed=1` 才能用来估算速度。单路粗估可用该局秒数除以步数再乘剩余步数，实际速度受单位数、事件、压缩和机器负载影响。`elapsed_seconds` 包括整个命令的前后核验。已有缓存重新封包时 `replayed=0`。只要仍有缺口，成功的单局基准也会返回 `BLOCKED`。

### 获准补齐剩余部分

~~~sh
python3 -B -m referee_trends measure "$NEW" --train "$T" --dev "$D" --calibration "$C" --cache "$CACHE" --engine "$ENGINE" --fill --workers 4
~~~

- 默认单路，最多 4 路。每个工作进程的数字库线程数为 1，CPU 按亲和性和容器整核配额计算，多核时保留 1 核。每路按 2 GiB 内存、512 MiB 磁盘和 32 个 inode 估算，另预留 1 GiB 内存、5 GiB 磁盘及 1024 个 inode。报告给出 `minimum_resources` 和 `peak_workers`。预留和运行中轮询不能保证硬上限。主控仍需协调其他作业。默认每局超时 7200 秒，可用 `--timeout` 指定正整数秒。
- 每次仅把对应父局已校验的原始 `snapshot` 交给 `tools/referee_export.py export --request`。请求只含这一项，显式 `version=v4`、`fixture=false`、`--batch 1`，沿用冻结盐、族及快照自身的 SHA-256。没有自选局、读取封存实局、新采、分叉或训练入口。临时包通过原生检查后，还需逐项核对缓存记录、标签、事件、帧、采样时钟、网格、历史掩码及跨局身份。最后原子发布至 `CACHE/games/` 并回读。
- 同一缓存只运行一个协调器。`CACHE/.g-open-v1/` 保存范围、逐局尝试、原生报告、错误、时间和发布回执。`new_replay_steps` 按原生成功报告统计本次实际重放的完整步数，`verified_steps` 还包括通过复核的暂存命中。中途中止的局没有完整步数证明，不能把预期的 `tape_steps` 当作完成量。
- 出错后停止新增派发。保留缓存和日志，查明原因后用相同参数续跑。已发布的有效文件会跳过，未发布但完整的本地暂存会先硬校验，再交原生导出器复用。活跃进程组、已验文件消失或损坏、分区和来源变更都会阻断。不要删除回执、替换快照或手填清单。异常退出可能留下私有临时目录，不能把它们当作正式包移交。
- 全部补齐后重新执行原生预检，只有 `EVIDENCE_READY` 才表示小样本材料就绪。独立运行下节 `prepare` 并留存当前代码对应的摘要。补测不会触发 `fit`。更换 `referee_trends/` 代码会改变预检的代码摘要，请使用同版 `prepare` 和 `fit`。

## 小样本实验

### 1. 只读预检

主控先独立认可三个前缀及已有全局测量的来源。限定同一项已登记的开放 V4 研究，按原始顺序完整使用 train、dev、calibration 各前 8 族，共 96 个父局。`C` 是 calibration **全部 32 局**单独验收后的前缀摘要，不能用 8 局、部分重放记录或 dev 子集代替。`CACHE` 是原生 V4 全局测量缓存的根目录，内部布局为 `games/<identity>.json.gz`。席位 V 的验收、重放证明和预留清单本身都不提供 G 帧。

~~~sh
python3 -B -m referee_trends prepare "$NEW" --train "$T" --dev "$D" --calibration "$C" --cache "$CACHE"
~~~

尚无校准摘要或缓存时可以省略对应参数，预检会返回 `BLOCKED`。`holds` 列出当前实验的阻断原因，`source.audit.splits.<分区>.global_measurements.missing_positions` 列出缺失的父局序号。损坏的现有缓存会直接报出分区、父局序号和错误，停止读取。`source.audit.gaps` 保留正式 G 的独立缺口，实验不能解除它们。

前缀、既有回放证明和所有缓存均由 `audit` 的原生只读链路核验。另核对全局地形、双方单位和建筑的空间合计，确保数值与网格一致。只用开局与定时帧。开局不足窗口时正常保留缺失掩码。定时帧若声称某段变化率，但其对应的全局历史锚点未保存，就阻断拟合。原席位观察只用于交叉核验，不会进入模型。

`EVIDENCE_READY` 给出 `evidence`，表示材料层通过。主控核对报告后另行留存为 `E`。它绑定源研究、前缀、各区全局缓存文件内容、代码和预算。此摘要用于复核材料未变，不能替代独立的来源验收。该阶段无需 PyTorch，不产生模型。正式准入仍为假。

### 2. 获准后在隔离目录拟合

以下命令留给主控。使用 Linux 上现有的 PyTorch 和 NumPy。`OUT` 必须是独立的新目录，父目录已存在，位于研究、缓存和代码树外，文件系统支持硬链接。拟合前再次核验材料，按固定的文件身份和内容摘要读取原始 G 帧。用原 V4 输入契约转换双席位数据，按帧中排第一的席位确定胜平负方向。

~~~sh
python3 -B -m referee_trends fit "$NEW" --train "$T" --dev "$D" --calibration "$C" --cache "$CACHE" --evidence "$E" --out "$OUT" --device cpu
~~~

省略 `--device` 仍用 CPU。`prepare` 的 `source.budget` 保留原 CPU 参考预算，同版代码和同一批证据可用于两种设备。实际设备写入 `fit` 的 `budget`、四组设置和 `runtime`，绑定独立的 `run`。两次实验要用不同的输出目录。全程只用一个 PyTorch CPU 计算线程，G 在主控安排的并行任务中占一路，四个对照组顺序执行。

每区必须有 8 个具备受支持自然终局的独立族、至少一局自然胜负，且没有无效结局。未决局留在覆盖报告中，只允许自然终局参与拟合、校准和评分。沿用原定未决上限和支持率下限。三个时间窗口都要有可用的人口、资产、残存军力变化率。类别、尺度、分层切点、先验只由 train 确定。开发和校准区只做覆盖核验，不参与训练或调参。

| 对照组 | 允许读取的趋势 |
| --- | --- |
| `snapshot` | 仅当前状态，屏蔽全部变化率及其掩码 |
| `population` | 仅人口实际占用的变化率和双席位差 |
| `economy_army` | 库存、运送、资产、流水、单位、军势、工作、建筑、队列、战损等变化率和相应差值 |
| `history` | 全部可用趋势，包括人口、时代、科技、控制范围及相对位置变化 |

四组均保留相同当前状态、空间网格和原定位置排除项。使用现有 V4 共享编码器和 AdamW，宽度 8、种子 0、8 轮、批大小 128、学习率 0.001、权重衰减 0.01、梯度范数上限 1。各组初始化、行顺序和更新次数相同。每族等权，族内每局等权，局内每个定时帧等权。每组只在 calibration 上估计一个温度。四个校准模型一并封印并回读，随后才调用 dev 评分器，不选赢家。

`EXPERIMENT_COMPLETE` 中的 `probability_scores` 包含先验与四组模型的三分类 Brier、对数损失、胜平负可靠性分箱和 ECE、换边误差、未校准分数、九项配对差及分区覆盖。按开局族做 2,000 次配对重采样，给出 95% 区间。留意自然平局缺失、温度触及边界、支持不足以及 ECE 警告。8 族单种子的结果只用于探索，不能外推成真实对战胜率，也没有发布资格。

### 3. 断点、封印和复验

若要在第一个新断点主动暂停，在上面的首次拟合命令末尾追加 `--limit-checkpoints 1`。每 4 轮发布一次断点，四组共 8 个。`PAUSED` 给出已落盘的 `tip` 摘要。保留原输入、运行版本和输出目录，用下列命令继续。进程意外中断且没有留存最新摘要时可省略 `--expect-tip "$TIP"`，此时只能校验目录内的连续摘要链。断点预算只影响暂停时刻。

~~~sh
python3 -B -m referee_trends fit "$NEW" --train "$T" --dev "$D" --calibration "$C" --cache "$CACHE" --evidence "$E" --out "$OUT" --resume --expect-tip "$TIP"
python3 -B -m referee_trends verify "$OUT" --seal "$SEAL"
~~~

`protocol.json.gz` 固定来源、实际样本、模型规格、代码和 Python、NumPy、PyTorch 版本。各断点保留权重、AdamW 状态、训练曲线和上一摘要。`models.json.gz` 封印全部校准模型，`report.json.gz` 绑定模型和评分。文件以压缩 JSON 原子发布，不覆盖损坏或不同内容。完成后请在目录外留存输出的 `seal` 作为 `SEAL`。`verify` 从该外部摘要反查模型、断点及协议，不读取任何对局。封印复验确认保存内容的完整性，不能代替数据来源复核或独立重算评分。

### 4. Dot 的 A100 验收

在已授权的 GPU 进程里运行。先按第 1 节只读预检并独立保存 `E`，用新的 `GPU_OUT`。以下 Bash 命令分步执行。先保存第一次输出的 `tip` 为 `TIP`，再保存续跑输出的 `seal` 为 `SEAL`。

~~~bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
args=("$NEW" --train "$T" --dev "$D" --calibration "$C" --cache "$CACHE" --evidence "$E" --out "$GPU_OUT" --device cuda)
python3 -B -m referee_trends fit "${args[@]}" --limit-checkpoints 1
python3 -B -m referee_trends fit "${args[@]}" --resume --expect-tip "$TIP"
python3 -B -m referee_trends verify "$GPU_OUT" --seal "$SEAL" --device cuda
python3 -B -m referee_trends verify "$GPU_OUT" --seal "$SEAL" --device cpu
~~~

1. 首次返回 `PAUSED`。核对 `runtime` 的 GPU 名称、逻辑序号、计算能力、总显存、CUDA、cuDNN、cuBLAS 工作区与 PyTorch 完整版本。使用确定性算法和 FP32，禁用 TF32 和 cuDNN 自动测速。CUDA 不可用、工作区设置不合规或确定性运算失败都会阻断。不会切换到 CPU 继续拟合。
2. 续跑使用原设备和原运行协议。输入摘要、设备、版本、证据或断点不符会阻断。首次暂停后应新增 7 个断点。检查 `progress` 各组的更新数、`weighted_rms_grad_norm` 和相邻权重摘要。该范数按原 AdamW 的 β₂ = 0.999 从二阶矩总和扣除上段衰减余量，估计本段裁剪后梯度范数的指数加权均方根。增量须超过 FP32 舍入余量，且参数摘要须改变。完成后再用相同参数加 `--resume`（不带旧 `--expect-tip`），应保持封印不变且新增断点数为零。
3. 校准、dev 原席和换席都在请求设备前向。CUDA 另用完全相同的冻结权重和编码在 CPU 复算，逐元素要求 `|CUDA − CPU| ≤ 1e-5 + 1e-4 × |CPU|`。在 `probability_scores.details` 逐组查看校准、原席、换席的最大绝对 logit 误差。CPU 单独运行时这些误差为空。分区、模型规格和输入摘要必须精确匹配，独立优化的两套权重无逐位相等要求。
4. `verify --device` 在核对封印后按指定设备重建四组最终权重和 AdamW 状态，逐项回读检查，`restored.updates` 必须为零。可跨设备做此只读复验。省略设备仍能在没有 PyTorch 的环境核对封印。实际校准损失、留出 Brier、对数损失和 ECE 只取本次完成报告。预测不得回填真实胜负或用于正式准入。

与席位维度候选可独立合并。保留候选的测量、派发、证据和输入契约，本功能只接入实验拟合、恢复和复验。若两边都改了命令行，保留候选的测量参数，仅合入这里的 `fit` 和 `verify` 选项及研究标记。合并后诊断代码摘要会变化，须用同一合并版本重新 `prepare` 核对既有缓存，禁止沿用旧版摘要续跑或重采已认证父局。

## 公开夹具回归

~~~sh
python -B -m unittest tests.test_referee_trends tests.test_referee_trends_fit tests.test_referee_value
python3 -B -m unittest tests.test_referee_trends_prefix tests.test_referee_trends_ready tests.test_referee_export
python3 -B -S -m unittest tests.test_referee_trends_measure tests.test_referee_trends_dispatch
~~~

第一行的四组算法短测用内存手写样例替代 Linux 读取边界。第二行在 Linux 运行，以临时公开归档验证原生读取器，禁止启动回放或测量。若安装了 CPU PyTorch 和 NumPy，`tests.test_referee_trends_ready` 还会通过真实命令入口串联手写归档的预检、拟合、温度校准、开发集评分和封印复验。只测软件，不接收实际研究数据。

第三行只运行补测协调短测。混合夹具每区有 32 个父局，112 个双席时刻和 16 个单席时刻，共 240 行席位观察。完整合成缓存仍须提供 128 帧、256 行全局席位数据。这些数量仅适用于夹具。跨平台夹具用手写数据替代真实模拟器，经过原生请求、批缓存和包检查。Linux 上另用临时公开归档验证真实前缀读取、锁和独立子进程传输，测试子进程只核对请求后退出。
