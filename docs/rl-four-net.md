# 四网络原型 V0.1

[公共配置](../four_net/prototype.json) · [清单与赛程](../four_net/plan.py) · [对手](../four_net/opponents.py) · [采样与回执](../four_net/collect.py) · [验收](../four_net/curriculum.py) · [测试](../tests/test_four_net.py)

**公开状态为 PLAN_ONLY。** 默认缺少官方脚本的独立宿主验收，V、Q、G 也没有登记验收件。只有 π 有公开的模型身份，仍需原始文件。未在 VPS 上运行对局、训练、真实权重、GPU 或实机。本文运行命令供 Dot 在另获授权的 Linux 环境独验。所有分数只描述这里登记的模拟对手。

## 保持原研究边界

* 基于 BOT main `d7ffd93` 复核 #211、#217、#220、#228、#231、PR #229、#233、#234。采用 [PPO](rl-pi-ppo.md) 和 [联合验收](rl-joint-review.md) 共同的 SIM `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc`、研究 `4365ab46…`、参考 `65b7bcdb…`、原序 profile `bc715da2…`。#220 的 4628 只迁移了 actor。未把两域的检查点拼接。旧研究、探索温度、Q 的原训练与审计、SIM 及静态模组均未改动。
* `plan` 记录当前 BOT 提交、代码摘要、引擎、规则与书、可见编码、40 位菜单、各头来源、奖励、学习参数、全部种子和逐局席位。`bind` 重新验证原件，再锁 Torch 版本、行为权重和词表、脚本绑定、旁路状态与联合验收摘要。对已登记的头，权重摘要覆盖其词表、布局和温度。独立留存输出的 `body.manifest_sha256`，后续每个阶段都要求一致。不要把 plan 摘要当作已绑定身份。
* π 由 `pi_ppo.plan.load` 查验 88+32 的原始适配 JSON，首批使用 warm clone。每次仅转发本席 `state`、`mask` 到 actor 及标量 critic，训练按分布抽样，评估取最大合法概率。沿用 15 秒生产、攻城预留、原 Governor 底座。未启用探索加温、分叉、额外控制或战术菜单。
* [V/Q/G 原件](rl-joint-review.md) 先过 `joint_review.check`，包括 32 个开发父局的原序检查。随后用原读者恢复 V、Q。对新局，落盘后逐决策复核本席的菜单与历史，V 输出胜、自然平、负、未决四分类。Q 仅为合法选项给估计，非法为 null，支持标为 unmeasured。没有实际分叉标签，不改 π。两者均未在新对手上校准。PPO 使用自己的标量 critic。G 仅在原开发前缀做事后核对，新局缺同版全局帧及校准链，`new_game_g=BLOCKED`。以上三个头及对手状态都不进入玩家策略、优势或奖励。
* `terminal-signed-v1` 自然胜、平、负为 +1、0、−1，γ=1，λ=0.95。计时、积分截断或其他非自然终因即便画面显示胜者仍为未决，PPO 保留审计且无样本行。保留完整原始轨迹、逐帧 decisions 摘要、合法抽样、同模型分布/critic 复算、动作权限和接单证明。train/research 的扣费只来自 Ledger 的 queued 事件。撤销另计，毛扣款不代表完成。被拒生产线仍会阻止本批更新。
* 外部脚本席直接发命令，原 PPO 双菜单检查不适用。新采样器复用 `games.setup`、`Runner.step`、`data.episode` 和 `parents` 的决策、执行、抽样检查。每拍只向脚本的 `acknowledge` 回送该席回执。逐局核对 VM 扫描、步数、跟踪摘要、接单和双方完整付款链。没有给脚本生成虚构菜单。旧 `Runner.restore` 不执行这个额外的确认步骤，`verify` 复核记录与权重，不声称已经逐拍重新模拟。

## 公开验证

在仓库根目录运行。第一组不访问游戏数据、不打对局。现有环境没有 Torch 时跳过可选 CPU 前向。

```bash
python3 -B -m four_net plan
PYTHONPATH=tests CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B -m unittest tests.test_four_net tests.test_joint_review \
  tests.test_pi_ppo.Contract tests.test_pi_ppo.CompleteReceipt tests.test_pi_ppo.Evidence \
  tests.test_pi_ppo.ProbabilityGate tests.test_pi_ppo_checks.Identity218 tests.test_pi_ppo_4628.Integration
```

另有**显式短局** `python3 -B -m four_net fixture --engine "$SIM"`，仅供有模拟权限且满足守卫的机器使用。需要上述 SIM 的干净独立检出和已有 CPU Torch。只运行 1 局、最多 18 模拟秒，使用已有公开 profile 夹具、宽度 8 的未训练 actor 和手写 PER+XS。要求看到 XS 调用、真实回执及生产付款。结果带 `untrained=true`、`accepted_opponent=false`，不写目录，也不能用于训练或晋级。此命令本次未执行。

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

`profile` 目录须含原序 `match.rules.json`、`combined.json`。如有旁路验收件，按联合检查相同顺序在 `$CFG.heads` 填入下表的摘要组，路径另放在 `$INPUTS`。未登记的头显示 BLOCKED。登记了但不匹配则拒绝整个绑定。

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
* 中断后原参数重发该阶段，只有未发布的局可能重做。完整局重新读证据，已有结果与断点只接受一致内容。脚本执行失败单列 failure，停止派新局，保留待跑数，不替换种子。资源暂停与失败分开。退出码 0 表示对应步骤完成，2 为参数错误，3 为 BLOCKED，4 为 held。保留 `$OUT` 私有，不提交或外传。没有自动 run、下一阶段、改阈值、登记冠军或部署操作。

## 独立评估与课程

训练和开发固定本方 1 号，测试固定本方 2 号，每个测试族同一地图正反两局。每阶段有 4 个可预登记 cohort（0–3），各有独立 7000 个编号的区间，位于 2700000–2783999。地图与开局共用 seed。训练、开发和独立测试按族分区，旧研究与诊断编号排除。只能为新的独立尝试事先分配未用 cohort，跨输出目录的使用记录由外部登记，禁止看结果补族。每批最多 8+8 局，另行评估的局数为 `2 × families × 对手数`，单局最长 5400 模拟秒。

| stage | 训练对手 | 独立测试与历史来源 |
| --- | --- | --- |
| official | 官方极限脚本 | 严格 >95% |
| teachers | Immortal、Rehoboam 各 4 族 | 两者分别严格 >90%，官方仍 >95%。prior 指向官方阶段通过的独立评估 |
| self | 官方阶段留存的强版本 | 复测三种脚本原门槛，另列历史版本成绩。prior 指向 teachers，history 指向同链的 official |

后两阶段在配置的 `prior`、`history` 指定对应 evaluation 的独立留存摘要，在 inputs 的同名字段给出各自原型输出根。核对原协议、独立赛程与报告、开发复盘、最终检查点、模型和谱系。继承上一阶段的 π 与标量 critic，新批不沿用优化器或轨迹。历史对手始终冻结。三脚本均需绑定，按原门槛复测退步，历史战绩没有另造胜率门。

每个对手分别报告胜、负、自然平、timeout（含积分未决）、failure，未决留在分母，失败或不完整配对阻断。族内两方向等权，95% 区间沿用 `metrics.paired` 整族 bootstrap，种子 17，2000 次。全胜时经验区间可能退化，不能据此推断实机胜率。阈值按独立样本点估计严格比较。沿用原计划最少 32 个独立族，默认 2 族仅供流程验收。完整达到条件也只返回 REVIEW_ONLY，须独立复核并手工选择下一阶段。
