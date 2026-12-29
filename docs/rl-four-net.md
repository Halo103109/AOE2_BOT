# 四网络原型 V0.1

[公共配置](../four_net/prototype.json) · [清单与赛程](../four_net/plan.py) · [对手](../four_net/opponents.py) · [采样与回执](../four_net/collect.py) · [验收](../four_net/curriculum.py) · [测试](../tests/test_four_net.py)

**城堡场景仅作诊断，标准整局目前为 BLOCKED。** #237 直接接续 #236 的提交 `746e1ed3e484567200d507ef439eef9eeba531d3`。新归档协议为 `ab.four-net.v0.1/evidence-2`。旧归档缺终局证明，不能改名续跑或充当 prior。没有重采原研究。

**公开城堡配置为 PLAN_ONLY。** 默认缺少官方脚本的独立宿主验收，V、Q、G 也没有登记验收件。只有 π 有公开的模型身份，仍需原始文件。未在 VPS 上运行对局、训练、真实权重、GPU 或实机。本文运行命令供 Dot 在另获授权的 Linux 环境独验。所有分数只描述这里登记的模拟对手。

## 保持原研究边界

* 基于 BOT main `d7ffd93` 复核 #211、#217、#220、#228、#231、PR #229、#233、#234。采用 [PPO](rl-pi-ppo.md) 和 [联合验收](rl-joint-review.md) 共同的 SIM `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc`、研究 `4365ab46…`、参考 `65b7bcdb…`、原序 profile `bc715da2…`。#220 的 4628 只迁移了 actor。未把两域的检查点拼接。旧研究、探索温度、Q 的原训练与审计、SIM 及静态模组均未改动。
* `plan` 记录当前 BOT 提交、代码摘要、引擎、规则与书、可见编码、40 位菜单、各头来源、奖励、学习参数、全部种子和逐局席位。`bind` 重新验证原件，再锁 Torch 版本、行为权重和词表、脚本绑定、旁路状态与联合验收摘要。对已登记的头，权重摘要覆盖其词表、布局和温度。独立留存输出的 `body.manifest_sha256`，后续每个阶段都要求一致。不要把 plan 摘要当作已绑定身份。
* π 由 `pi_ppo.plan.load` 查验 88+32 的原始适配 JSON，首批使用 warm clone。每次仅转发本席 `state`、`mask` 到 actor 及标量 critic，训练按分布抽样，评估取最大合法概率。沿用 15 秒生产、攻城预留、原 Governor 底座。未启用探索加温、分叉、额外控制或战术菜单。
* [V/Q/G 原件](rl-joint-review.md) 先过 `joint_review.check`，包括 32 个开发父局的原序检查。随后用原读者恢复 V、Q。对新局，落盘后逐决策复核本席的菜单与历史，V 输出胜、自然平、负、未决四分类。Q 仅为合法选项给估计，非法为 null，支持标为 unmeasured。没有实际分叉标签，不改 π。两者均未在新对手上校准。PPO 使用自己的标量 critic。G 的旧开发误差只用于复核原件。新局按下文的独立帧重新评价。以上三个头及对手状态都不进入玩家策略、优势或奖励。
* `terminal-signed-v1` 自然胜、平、负为 +1、0、−1，γ=1，λ=0.95。计时、积分截断或其他非自然终因即便画面显示胜者仍为未决，PPO 保留审计且无样本行。保留完整原始轨迹、逐帧 decisions 摘要、合法抽样、同模型分布/critic 复算、动作权限和接单证明。train/research 的扣费只来自 Ledger 的 queued 事件。撤销另计，毛扣款不代表完成。被拒生产线仍会阻止本批更新。
* 外部脚本席直接发命令，原 PPO 双菜单检查不适用。新采样器复用 `games.setup`、`Runner.step`、`data.episode` 和 `parents` 的决策、执行、抽样检查。每拍只向脚本的 `acknowledge` 回送该席回执。逐局核对 VM 扫描、步数、跟踪摘要、接单和双方完整付款链。没有给脚本生成虚构菜单。恢复时也执行这个确认步骤。

## 公开验证

在仓库根目录运行。第一组不访问游戏数据、不打对局。现有环境没有 Torch 时跳过可选 CPU 前向。

```bash
python3 -B -m four_net plan
PYTHONPATH=tests CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B -m unittest tests.test_four_net tests.test_joint_review \
  tests.test_pi_ppo.Contract tests.test_pi_ppo.CompleteReceipt tests.test_pi_ppo.Evidence \
  tests.test_pi_ppo.ProbabilityGate tests.test_pi_ppo_checks.Identity218 tests.test_pi_ppo_4628.Integration
```

导入回归会在临时路径放入重名的 `tools` 模块，用真实 spawn 启动一、两个子进程，检查 `Factory` 反序列化、父子 PID 和 BOT 模块来源。它不验证 SIM 能走完一局。包初始化只把 `tools` 的搜索范围固定在当前 BOT，`sim` 仍由 `use_engine` 选定。

以下**公开短局**仅供获准运行模拟的机器执行。需要上述 SIM 的干净独立检出、已有 CPU Torch 和充足资源。分别独立运行，负例预期退出 3。

```bash
python3 -B -m four_net fixture --engine "$SIM" --workers 1
python3 -B -m four_net fixture --engine "$SIM" --workers 2
python3 -B -m four_net fixture --engine "$SIM" --negative-load
```

* 单路跑一局，双路跑同一公开开局的两个方向，每局最多 18 模拟秒。使用公开 profile、宽度 8 的未训练 actor 和手写 PER+XS。和采样共用 `collect → dispatch → _one`，每局一个 spawn 子进程，传入真实 Factory，在子进程重建脚本。双路须实际取得两个资源槽。父进程核对管道中父子 PID、作业和摘要，重新读取证据、双方接单与支付，检查 XS 调用及脚本生产扣款。结果列出 `acknowledgements` 和 `receipts`。临时归档随测试结束清理，禁止训练和晋级。
* 负例只替换预期程序摘要。子进程加载后须在第一拍之前产生 `PublicProgramMismatch`，归档有失败且没有 results。父进程返回 `BLOCKED / public-program-mismatch` 和子进程回执。缺 Torch、资源不足、导入失败等均不能作为通过负例的证据。

## 终局和新局 G

* [终局记录](../four_net/terminal.py) 从世界的 outcome、endgame、最后一帧原文、world 与 session 校验值和终止 tick 取证，与公开 turn 交叉核对。最后一个 tape 条目同时绑定终局和全局帧。剥离扩展后必须恢复原生 snapshot 的精确摘要，PPO 的 receipt 仍绑定原生 snapshot。核对自然终因、唯一胜方或自然平、双方标签和时钟规则。限时积分胜、限时平和超时都算未决，必须在规定时刻触发，且与登记的截断规则一致。
* 每个已发布位置在恢复、fit、audit、evaluate、verify 读取时都由受守卫的子进程按原作业、原序规则和原模型逐拍重放。逐帧比对 tape，重新生成终局、账本、脚本确认、全局帧和 PPO 录制，比较完整摘要。重放只读，不做另一轮抽样，不给失败换开局。父进程按子进程回执检查原子归档和旁路输出。漏局、重复局、错误标签、重封汇总、已有失败或缺失测试尾件都会阻断。全量重放有额外 CPU 开销。
* 只有独立 test 作业挂接 V4 `sampling.Tap`。取开局和达到各整分钟时的第一个实际步边界，排除终局及仅因事件选中的帧。[事后裁判](../four_net/referee.py) 在父进程校验局号、族、分区、控制器版本、时钟、双席顺序、掩码和相对量。用原 `history` 的冻结尺度、词表、温度在 CPU 前向。标签只在评分时合入。每局 `referee.json.gz` 绑定 G 模型、报告、终局、帧摘要、逐帧支持情况和 1 号席胜平负预测。自然结束另列 Brier 和对数损失，未决不算自然误差。报告中按对手和开局族汇总完整支持的自然局误差。
* 原校准集复算温度前后损失，原开发集复算 ECE，沿用原计划上限 0.1。边界温度或超限标为 BLOCKED。旧开发统计不充当新局成绩。旧词表可能完全不支持新策略或外部脚本，拒答帧保留原因和空概率，整份结果 BLOCKED。禁止替换控制器或套用旧预测。即使全部支持，旧前缀仍不证明新域通过校准。任何 G 输出均不进入玩家输入、动作或奖励。

## 对手核验

1. 在项目外准备私有路径 JSON `$INPUTS`。下列示意仅说明字段，值替换为本机直接路径。官方阶段只需一个脚本包。静态 `inspect` 只需要 engine 和 game。后两阶段另需 library、immortal、rehoboam，以及下文的历史目录。

   ```json
   {
     "engine": "/local/sim-4f4f113",
     "profile": "/local/siege-course-v4",
     "pi": "/local/accepted-clone.json",
     "game": "/local/authorized-game",
     "official": "/local/approved-official-host.json"
   }
   ```
2. 将公开配置复制到项目外的 `$CFG`。在授权环境执行 `python3 -B -m four_net inspect --config "$CFG" --inputs "$INPUTS"`。官方原件经 `teachers.packages` 核对 Build 188329 的 28 个依赖及树摘要 `81478532…`。两个相对席位分别由 `load_for_match` 派生符号，显式使用 difficulty-extreme、conquest、scenario-map、tiny-map，核对唯一难度、玩家号、活动依赖、程序摘要、规则与静态缺口。这里只能证明脚本条件及模拟宿主身份。还需要独验难度分支是否实际生效，并校准短场景与 DE 的差异。
3. 复用 [本地教师登记](../experiments/teachers/local-library.json) 和 `teacher_library.read_entry`。Immortal 限登记的 v0.10f 镜像。Rehoboam 限 1.80k 包和配套 ZIP，头声明 1.80f。两者作者身份未独验。保留这些差异，不宣称作者认证或别的版本。脚本及原游戏资产只在原授权位置读取。
4. 静态摘要本身没有训练许可。每个脚本需外部独立验收的 `{body,sha256}` 文件和从验收账本单独取得的 `hosts` 摘要，例如 `{"official":"<64 位小写十六进制摘要>"}`。不得拿输入文件自签充作审批。程序不能证明摘要签发方。缺包、缺回执、身份漂移、静态缺口、近似服务、辅助接管、XS 默认读取、异常或整局零接单均阻断，不会转用规则 AI。SIM 缺口交原仓处理。

宿主验收文件沿用 [pool.Host](../training/loop/pool.py) 的 `ab.loop.host.v1`。每份 body 需要以下字段。

| 字段 | 核对内容 |
| --- | --- |
| schema、scopes | `ab.loop.host.v1`，包含 `castle-push` |
| identity、binding | 对应 inspect 的 `body.identities.<名称>` 及 `body.bindings.<名称>` |
| engine、runtime、package、difficulty | 前两项均是此次 Python 引擎摘要，包摘要取 identity.package，难度为 `extreme` |
| per、xs、unsupported、fallbacks | `passed`，有 XS 则 `passed` 否则 `absent`，后两项均为空列表 |
| observation_audit、command_trace、real_comparison | 外部席位可见性审计、命令轨迹和原版实机对照的独立摘要。此原型不签发这些证明 |

## 小批与恢复

`profile` 目录须含原序 `match.rules.json`、`combined.json`。四网绑定须按联合检查相同顺序在 `$CFG.heads` 填入下表的摘要组，路径另放在 `$INPUTS`。缺任一头、来源或分区不符、权重或校准归档损坏均拒绝四网绑定。绑定时清单里的 `AWAITING_FRAMES` 表示尚无新局成绩。评价时还要逐局验证实际使用的 π、V、Q 和 G 身份。

**单头研究**只在 `official` 阶段显式给 bind、probe、sample、fit、audit、verify 各加 `--pi-only-research`，配置保留空 heads，不提供旁路文件。仍需真实 π 和独立通过的宿主。该模式有独立清单，不能 evaluate、接收 prior 或 history。

| heads 键 | 按顺序填写 | inputs 路径键 |
| --- | --- | --- |
| v | [归档、报告、模型] | study、v_archive |
| q | [快照、审计、报告、模型] | study、q_store、q_report |
| g | [报告、history 模型] | study、g_run、g_cache |
| calibration | V 或 G 在场时必填同一校准前缀摘要 | 与上面共用 study |

一次只做一批，8 个独立训练族，最多 3 个 epoch。每个阶段显式调用。先固定 `device` 为 cpu 或 cuda，`batch` 为 1–256，`workers` 为 1–4。只有 Dot 确认原 CUDA 数值验收后才使用 cuda。按 [既有资源守卫](../pi_parallel/runner.py) 给每个活跃子进程预留 2 GiB，另留 1 GiB，磁盘保底 5 GiB 另计作业空间，保留 CPU、inode、RSS 与 180 分钟单局限制。使用干净 BOT 提交和独立、支持锁及硬链接的 Linux 输出目录。不得放入源树、输入目录、原研究或封存档。

```bash
common=(--config "$CFG" --inputs "$INPUTS")
python3 -B -m four_net bind "${common[@]}"
# PIN 取独立留存的 body.manifest_sha256。probe 只在获准后显式跑一次。
python3 -B -m four_net probe "${common[@]}" --manifest "$PIN"
run=( "${common[@]}" --manifest "$PIN" --out "$OUT" )
python3 -B -m four_net sample "${run[@]}"
python3 -B -m four_net fit "${run[@]}"
python3 -B -m four_net audit "${run[@]}"
python3 -B -m four_net verify "${run[@]}"
# 仅在 audit 通过并另行授权独立评估后，CANDIDATE 取其 body.candidate。
python3 -B -m four_net evaluate "${run[@]}" --candidate "$CANDIDATE"
```

* `sample` 只采集。每局 sealed 证据和录制写完才发布 summary，后续复核开局、原序、权重、逐帧菜单和接单，生成可追溯分片与旁路记录。`fit` 直接调用原 `Cycle._fit`，使用原检查点、AdamW、最小 8 族、未决覆盖、梯度、有效概率变化和 KL 门。`audit` 在 2 个独立开发族对比前后版本，各换边，共 8 局。复用原复盘，检查同钟经济、产兵、战损、进攻、防守、撤退、再战、消极不出兵与滥产。保留本轮终局奖励。缺覆盖或有退步先调查，另行预登记下一轮。
* 协议位于 `$OUT/pi-ppo.json.gz`，批次在 `$OUT/round/`，避免与上层研究目录的 schedule 保护冲突。中断后原参数重发该阶段，只有未发布且无失败回执的位置可能重做。完整局重新读证据，已有结果与断点只接受一致内容。脚本执行失败单列 failure，停止派新局，保留待跑数，不替换种子。资源暂停与失败分开。退出码 0 表示对应步骤完成，2 为参数错误，3 为 BLOCKED，4 为 held。保留 `$OUT` 私有，不提交或外传。没有自动 run、下一阶段、改阈值、登记冠军或部署操作。

## 冻结城堡诊断和课程门槛

训练和开发固定本方 1 号，测试固定本方 2 号，每个测试族同一地图正反两局。每阶段有 4 个可预登记 cohort（0–3），各有独立 7000 个编号的区间，位于 2700000–2783999。地图与开局共用 seed。训练、开发和独立测试按族分区，旧研究与诊断编号排除。只能为新的独立尝试事先分配未用 cohort，跨输出目录的使用记录由外部登记，禁止看结果补族。每批最多 8+8 局，另行评估的局数为 `2 × families × 对手数`，单局最长 5400 模拟秒。

| stage | 训练对手 | 独立测试与历史来源 |
| --- | --- | --- |
| official | 官方极限脚本 | 严格 >95% |
| teachers | Immortal、Rehoboam 各 4 族 | 两者分别严格 >90%，官方仍 >95%。prior 指向官方阶段通过的独立评估 |
| self | 官方阶段留存的强版本 | 复测三种脚本原门槛，另列历史版本成绩。prior 指向 teachers，history 指向同链的 official |

这张表保留课程设计和统计门槛。城堡场景固定时代 3、人口上限 60，测试最多返回 DIAGNOSTIC_ONLY，始终带 `promotion=false` 和阻断原因。即使 32 族 64 胜也不能生成 REVIEW_ONLY。当前 teachers、self 只能规划，不接受城堡 prior 或历史版本。后续允许晋级的域还须从独立摘要重新绑定原清单，走原生 verify，核验每个训练、开发、测试作业和检查点谱系。单独的 results、汇总行、手写模型和自封总分均不能用于接收。

每个对手分别报告胜、负、自然平、timeout（含积分未决）、failure，未决留在分母，失败或不完整配对阻断。族内两方向等权，95% 区间沿用 `metrics.paired` 整族 bootstrap，种子 17，2000 次。全胜时经验区间可能退化，不能据此推断实机胜率。阈值按独立样本点估计严格比较。沿用原计划最少 32 个独立族，默认 2 族仅供流程验收。

## 黑暗时代标准陆图 1v1

[独立配置](../four_net/standard.json) 与 [登记检查](../four_net/standard.py) 只做预检，不启动对局。默认运行 `python3 -B -m four_net standard-check` 返回 BLOCKED（退出 3），列出缺项、候选脚本包、规则和独立种子。该配置采用模拟器 open 陆图、双方时代 1、人口上限 200、登记低资源、5400 秒上限。按阶段另分训练、开发、校准、测试族，测试双向。开局资源和脚本地图符号是模拟条件，仍需对照实机。

1. 另存标准配置，填入新域原序 profile、study、reference、四头各自的验收摘要、hosts 和独立 calibration 摘要。拒绝城堡底座身份。输入路径沿用 engine、profile、game、library 与各脚本名，另加 calibration。未获授权不得读取本地包。
2. 获授权后用 `python3 -B -m four_net standard-inspect --config "$LAND" --inputs "$INPUTS"` 核对已登记的包与两席编译产物。激活 random-map、arabia-map、low-resources-start、dark-age-start，分别展开 extreme 和 hardest 对照，要求唯一难度符号和无静态缺口。宿主回执的 scopes 需含 `standard-land-1v1`。
3. `standard-check --config "$LAND" --inputs "$INPUTS"` 核验独立封印的 calibration，绑定新域、案例摘要、引擎、原序 profile、研究、参考、四头摘要和 calibration 族。每个 hosts 项绑定宿主 binding，de 的摘要须等于 real_comparison，含同包、同案例、极限难度、实机记录摘要和通过结果。probes 的摘要须等于 command_trace。两席各需同开局 extreme 与 hardest 的 VM 跟踪，同一分支位置实际读取不同难度、命中与未命中相对照，扫描和确认完整，禁止辅助或近似。极限席还需采集接单、正的 delivered、训练接单及已扣费且未撤销的实际生产完成记录。仅有难度宏、余额、排队或零接单不通过。详见 `standard.behavior` 的字段检查。
4. 这些检查依赖外部独立留存的证明，不能证明签发方。标准域四头原件读者尚未登记，即使前置证明齐全仍返回 `standard-head-readers-not-registered`。本版不开放标准域训练或晋级，禁止回落到城堡场景、规则替身或宣称原版实机极限成绩。
