# 黑暗时代标准陆图 1v1 小批 PPO

[配置](../four_net/standard.json) · [宿主与登记](../four_net/standard.py) · [研究协议](../four_net/standard_domain.py) · [双方证据](../four_net/standard_evidence.py) · [公开回归](../tests/test_standard_domain.py)

#252 合入 PR #250 与 #251。仅开放 **official 阶段的一次 π 与标量价值联合更新**。底座是 SIM 中的 Governor，策略只选本席可见的合法生产菜单。对手是 SIM 宿主执行的官方 Build 188329 PER/XS。成绩应标为模拟脚本对抗，DE 原版实机另验。缺原件、独立宿主证明或新域校准均为 BLOCKED。没有替身、自动训练、实机启动、晋级或挂载操作。

## 公开检查

在仓库根目录使用已有 Python。第一条预期退出 3，输出缺项、案例和预留种子。第二条只用公开手写帧、模拟加载接口和临时归档。它检查真实 Ledger、终局读者、PPO 目标、分片、恢复和命令分派，只用手写双席数据替换对局和优化器。Linux 下的失败与重放测试用 fork 继承手写入口，实际经过派工、子进程、管道、完整校验和发布。正式入口仍用 spawn。缺 Torch 跳过可选的只读张量检查。

```bash
python3 -B -m four_net standard-check
PYTHONPATH=tests CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B -m unittest tests.test_standard_domain tests.test_four_net
```

## 独立登记

以下操作只供 **Dot 另行授权的云环境**。先确认资料读取权限、独立验收记录及每阶段模拟、复验和学习预算。路径清单、封印、原件和输出全部留在授权位置，禁止提交。使用干净 Linux BOT 和已有的 SIM `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc` 独立检出。仅 Python 后端。无需重做已验收的城堡对局或读取旧数据集。

1. 复制标准配置到项目外的 `$LAND`。保留案例和阶段。陆图为 open，双方时代 1、人口上限 200，食木金石为 [200, 200, 100, 150]，间距、频率、间隔和 5400 秒上限取配置。准备 `$INPUTS` 路径 JSON，先放表中前 3 项。可加 pi 以派生新行为模型身份。所有路径直接指向原位置，禁止符号链接或重定向。
2. 运行下方 inspect。它校验引擎提交、源码和 Python 运行时，按原始键序读取规则与书，核对开局单位与 SIM 标准开局，拒绝原城堡书和重排冒用。经 `teachers.packages` 核对登记树和文件，按两席分别加载 extreme、hardest，核对唯一难度、席位、程序及静态缺口。启用 random-map、arabia-map、low-resources-start、dark-age-start、conquest、tiny-map。此时不扫描、不发令。
3. 独立复核 inspect 的 `body.profile`、`study`、`reference`、`heads.pi` 后，填回 `$LAND` 的同名位置。研究只填 `heads.pi`。reference 覆盖新案例、引擎、原序 profile、宿主 binding、可见接口和决策权限。study 再绑定分区、赛程、奖励和门槛。旧适配 JSON 由 `contract.accepted` 验原始字节和前缀，仅移植 actor 及其词表，初始标量 critic 必须为零。重建未使用模块，不续旧优化器。以新 reference 导出、核对权重并取新摘要。旧 study、模型、录制和断点不能续入。
4. 在独立审计方留存的摘要中取得 `hosts.official`、`calibration`，补入配置。将路径表补齐，再执行 bind。研究输入严格限于六项。inspect 不签发许可，bind 也无法验证摘要签发者。禁止用本机自封文件充作独验。

| 路径键 | 内容 |
| --- | --- |
| engine | 上述 SIM 根目录 |
| profile | 原序 `match.rules.json` 和 `combined.json` 的目录，后者取该版标准开局书，保留键序 |
| game | 合法原游戏根，含 `resources/_common` 及登记依赖 |
| pi | 独验通过的原始 88+32 warm clone 适配 JSON |
| official | 独立宿主回执 JSON |
| calibration | 独立标准域校准 JSON |

```bash
common=(--config "$LAND" --inputs "$INPUTS" --device cpu --batch 128 --workers 1)
python3 -B -m four_net standard-inspect "${common[@]}"
# 独立核对并补齐配置、路径后
python3 -B -m four_net standard-bind "${common[@]}"
```

设备、批大小和进程数取另定预算，示例为 CPU。允许范围沿用既有 PPO，CUDA 仍需独立数值验收。完整单头配置的 standard-check 与 standard-bind 相同。成功为 BOUND，独立留存 `body.manifest_sha256` 为 `$PIN`。清单绑定干净 BOT 提交、代码、Torch、运行参数、脚本、权重、分区与验收摘要。

**先固定最终组合提交，再做首次绑定与采集。** π 和 [G](rl-standard-land-g.md) 使用同一个干净 BOT 提交、SIM 检出、原序规则与开局书、研究清单及绑定参数。不要先在单独的 PR 上采集再跨提交复用。正式采集前若提交变化，须重新绑定和独验。G 的登记、测量和准入不影响 π 与标量 critic 的研究入口。

## 宿主与校准契约

两份文件都用 `training.loop.protocol.sealed` 的 `{body,sha256}` 格式。所有摘要按该模块的 `digest` 计算。宿主沿用[独立宿主字段表](rl-four-net.md#对手核验)，scopes 必须包含 `standard-land-1v1`。identity、binding 分别取 inspect 对应席位包的 `identities.official`、`bindings.official`。父进程验收后，spawn 子进程重读包并核对实际席位程序。拒绝辅助采集、近似服务、XS 默认读取及脚本身份漂移。

* calibration.body 逐项绑定 domain、case（案例摘要）、engine、profile、study、reference、heads、split、seeds、status、hosts。split 为 calibration，seeds 是预留的完整校准族清单，status 为 passed。预留清单不表示所有族已执行。hosts.official 含 binding、de 和 probes。
* de 摘要须等于宿主 real_comparison。保留 original_game=true、package、case、difficulty=extreme、原版 recording 摘要、differences 列表和独立 passed=true。差异详情留在独验文件，清单保留摘要和条数。此项不能给 G 授予支持域。
* probes 摘要须等于宿主 command_trace。键 1、2 对应两个脚本席位。每席含 seat、校准 seed、reverse、opening 摘要、extreme、hardest、极限侧的原生 execution、jobs、totals、stop 终止 tick 和 standard 原始账本。字段形状可对照测试中的 `probe` 与 `ledger`。测试数据无审批效力。
* 每种难度记录同席、同开局、同 seed 和方向，program 对应席位的 program 或 hardest_control。保存 scans、acknowledged、trace、history、空 helpers、空 approximations、零 default_reads。history 按扫描保存 tick、VM trace 和 commands（issued 与 receipts 组成的二元数组摘要）。branch 含同一 site 摘要、test=difficulty-extreme、实际 observed 难度、taken 布尔值和 tick。hardest 另含双席 execution。两侧须在同一位置实际命中与未命中，跟踪不同，且分支之后或当拍出现不同的已接单命令。比较到首次差异为止的对席命令，拒绝对席先改变的对照。对照只用于验收。
* 原生 standard 保留 players 两席的 stock 和 totals，以及 events 中 delivery、queued、trained、cancelled 原文。极限探针和实际局均查采集接单、同工人交付、实扣、取消退款、完成单位和库存平衡。逐拍历史来自脚本自己的扫描和确认。分支站点和 DE 记录由外部独验提供，程序只校验登记绑定与可观测差异，无法自行证明真实游戏等价。

## 授权后按阶段执行

每次调用分别给出新增上限 `--max-new-games` 和复验上限 `--max-replay-games`，均为非负整数，省略按 0。只有 sample、audit 接受新增上限。两种额度不能互借。**最小起步为 1 新局、0 重放**，只能检查采样链。完整训练集需要 8 新局，拟合前必须逐局独立重放。审核另需 8 新局，最终复核需覆盖 16 局。均不含外部原件验收及校准。

`$OUT` 必须是项目、输入、研究与冻结归档之外的独占目录，文件系统支持 flock 和硬链接。每个阶段另行授权。下表示例从空目录开始，假定各阶段一次完成且未触发 hold。已复验的局按[逐局证明](#逐局证明与预算回报)复用。

| 调用 | 新局上限 | 沿用已核回报时重放上限 | 不提供回报时重放上限 |
| --- | ---: | ---: | ---: |
| standard-sample | 8 | 0 | 0 |
| standard-fit | 0 | 8 | 8 |
| standard-audit | 8 | 0 | 8 |
| standard-verify | 0 | 8 | 16 |
| 合计 | 16 | 16 | 32 |

`$FIT_REPORT`、`$AUDIT_REPORT` 为输出目录外分别留存的完整命令 JSON。`$FIT_PIN`、`$AUDIT_PIN` 从独立留存的对应回报取得。下列命令按行分别执行，检查上一阶段状态并获得下一阶段预算后再继续。

```bash
run=("${common[@]}" --manifest "$PIN" --out "$OUT")
python3 -B -m four_net standard-sample "${run[@]}" --max-new-games 8 --max-replay-games 0
python3 -B -m four_net standard-fit "${run[@]}" --max-replay-games 8 > "$FIT_REPORT"
python3 -B -m four_net standard-audit "${run[@]}" --max-new-games 8 --max-replay-games 0 \
  --replay-report "$FIT_REPORT" --replay-pin "$FIT_PIN" > "$AUDIT_REPORT"
python3 -B -m four_net standard-verify "${run[@]}" --max-replay-games 8 \
  --replay-report "$AUDIT_REPORT" --replay-pin "$AUDIT_PIN"
```

* sample 使用 8 个独立训练族，每族一次，方向交替。仅本席 π 抽样，逐决策复算合法分布、抽样流、标量价值与实际发令。双方回执、原始账本、VM 跟踪、实际世界终因和录制均随局发布。终局绑定原始 snapshot 和最后一帧。自然胜、平、负给 +1、0、−1，沿用 terminal-signed-v1、γ=1、λ=0.95。积分、时间平及超时均保留在分母，PPO 零样本。缺真实交付或实产会保留该局并暂停整批更新。
* fit 只接受完整的同域分片和本轮真实行为身份。复用 `Cycle._fit` 和原生 AdamW，最多 3 个 epoch，沿用 8 个有标签族、结果对比、未决覆盖、拒单、非零梯度、合法概率变化和 KL 门。检查 fit 的 before/after.critic、policy_change、曲线与 checkpoint。只有获准且通过时才有拟合结果。标量 critic 来自 actor.baseline，独立的四分类 V、Q 和 G 均未接入。
* audit 在 2 个独立开发族、两个方向，对行为版和更新版各取贪心决策，共 8 局。复用同钟经济、产兵、战损和进攻、防守、撤退、再战、消极与滥产复盘，保留本轮奖励。verify 只读复验已完成的流程。结果为研究记录，测试与校准族不入学习。

## 发布、隔离与恢复

清单位于 `$OUT/pi-ppo.json.gz`，训练与开发批次分别位于 `$OUT/round` 和其下的 `dev`。各批使用自己的 `schedule.json.gz` 和 `games/<artifact>`。worker 先核对原作业和两席身份，逐拍核实扫描确认、发令、实扣、退款、交付、生产、双方库存，再核对终因和末帧、合法菜单、原录制与 PPO 目标。全部通过后才发布原证据、录制和最后的 `summary.json.gz`。有完整记录但经济无效的合法局仍按原规则计入分母并 hold。

通过校验后，worker 先写独立的 `publication.json.gz`，绑定原 manifest、artifact、作业摘要、seed、引擎、池、双席身份、原序 profile 和三件摘要。只有最后的 summary 发布后才可计入完成局。原有单文件发布仍遵循只创建、不替换。恢复时先核对整批赛程，逐个验封已有文件，按下表决定是否可以继续。缺少必要回执的散件、错序、冲突或损坏的文件在原位隔离，阻断派发，留给独立复核。

| 中断位置 | 再次调用同一 sample 或 audit 所需额度 |
| --- | --- |
| 仅有发布回执，无原始 tape | 每局 1 新局，使用原作业和 seed，三件摘要必须完全相同 |
| 已有 evidence，可另有 recording，尚无 summary | 每局 1 重放，按原 tape 逐拍核对，核验三件后补齐缺件 |
| 已有完整三件 | 采集和 G 先核对发布回执与当前已核准的清单及三件摘要，再按各自的复验规则处理。缺失或错配时即使有外部复验证明也阻断派发，禁止给旧原件补写回执 |

启动回报的 `interrupted_at_start` 按 artifact 列出中断回执摘要、已存文件、manifest 和额度类型。上述额度与其他已发布局需要的重放额度合计预检。只读阶段、零额度和错类额度均不能补件。恢复发布本身不签发独立复验证明。实际消耗还须计入中断前已经启动的子进程。

校验失败时，先落 `quarantine/receipt.json.gz`，再隔离原始三件，最后写 `failure.json.gz`。两份回执绑定作业、池、失败阶段、错误类型和实际摘要。隔离中断仍计失败，标记 `interrupted-quarantine` 并列出已验的隔离文件。尚未产生完整文件的开局错误只记录失败。收到失败即停止派发，盘点在途结果。原批重启同样只读盘点，保留胜、负、自然平、未决、失败及待跑数，不补局、不出 results 或新分片、不拟合。

新增额度用完仍有缺局时返回 `BLOCKED/new-game-budget-reached`，退出 3。保留原目录和回报，获准后重发同阶段。fit 在 `fit/epoch-*`、`saved-*` 和 `final.json.gz` 核对原生参数、AdamW 状态、样本链和 epoch 后恢复。held 退出 4，禁止据此续训或改本轮奖励。

## 逐局证明与预算回报

* [预算与复验](../four_net/rechecks.py)按一次调用累计。启动时合计本次所需的已发布局，包括 audit、verify 会读取的训练与开发两批。进入每批再对照原计划并逐次检查余额。未获足够重放额度时返回 `BLOCKED/replay-game-budget-reached`，启动预检不花任何局数。零预算恢复仍可核对本地证据，不能启动对局或重放。
* 查看 `body.game_budget.new` 和 `body.game_budget.replay` 的 `limit`、`used`、`remaining`。子进程成功启动即扣一次，失败或分歧不返还。重放项另列启动预检所需 `required` 和已匹配证明数 `reused`。启动前遭拒的请求不产生重放证明。重放不新增学习样本。
* 新局发布回执没有复验效力。独立子进程按原清单、原序规则和书、同一脚本和模型重建整局，对比每拍与完整摘要。父进程核对真实管道回执后，才把对应 artifact 的证明写进本次命令回报 `body.replay_proofs`。证明绑定验证版本、原清单摘要（含精确 SIM、BOT、模型、脚本和参数）、实际赛程与控制器（含开发候选）、原序 profile、逐局 summary、evidence 和 recording 摘要。复用时仍读原件并逐局校验，任何错配、损坏或多余证明均阻断。
* 回报只从标准输出交付，不向对局目录写入信任标记。用 `--replay-report` 指定含证明的上一次完整回报，同时用 `--replay-pin` 指定该回报在可信执行时独立保存的**外层** `sha256`。摘要校验依赖可信来源，不能鉴别签发人。禁止从待验文件临时取值自证。没有独立留存的摘要就省略这两个参数，按全部已发布局申请复验额度。verify 不写归档。
* 分批示例为首次 sample 给 1 新局、0 重放，第二次给 1 新局、1 重放。沿用第二次回报后，第三次只需再重放第二局。持续逐局恢复且每次带上可信回报，8 局采样需 7 次重放，fit 再重放第 8 局。开发集同理。无证明时，每次都要重放当次读取的整个已发布前缀。中断后若丢失回报，按未获证明重新计算，累计消耗可能高于表中数值。

## 后续四头接入

独立头需在新域通过各自原件读者，逐项绑定相同 domain、case、engine、原序 profile、study、reference、族分区及其独立模型和报告摘要。V/Q 只能按本席合法 view 旁路复算，G 只能在独立留存局接收原始终局与全局帧并返回支持、拒答、温度及同域误差。不得向动作或奖励回写。四头清单当前返回 BLOCKED。后续还需要独立冻结评估、完整原生核验及晋级证明。保留官方严格大于 95%、两教师分别严格大于 90%、最少 32 个独立族和未决分母。没有开放 teacher、self、prior、history 或 evaluate 命令。

供并行 G 工单对接的接口沿用 `collect.collect(..., heads=(value, q, referee))`。本轮三个位置都传 None。后续标准域专用绑定器须先复核真实归档及同域校准并独立验收，不能直接复用城堡的 `curriculum.domain`。独立 test 才可采集 `global_frames`，通过 `terminal.check_frames(doc, summary)` 后由父进程调用 `referee.score(doc, summary)`。返回值需绑定 model、report、calibration、match、split、seat、frames、terminal、target、rows、support、losses、status 和 reward=false。拒答保留空概率并阻断，未决不计自然误差。该契约不授予任何头权限。

独立的[标准 G 读者](rl-standard-land-g.md)按原清单、对局、开局族、方向、控制器与真实席位保留双席记录。每个状态都应能回溯到原始 tick、频率、双方原始状态和采样原因。缺帧或缺历史须显式标缺，禁止用重编号、插值或终局标签补作历史。标准 train/dev 原件没有全局帧，逐局复验证明不能代替 G 的输入、校准或晋级依据。
