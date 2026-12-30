# 换边、唯一时钟与首批接线

[首批执行入口](../opening_policy/rollout.py) · [资源协调器](../land_ppo/resources.py) · [单局回调](../opening_policy/native.py) · [逐拍核对](../opening_policy/ordinary.py) · [训练合同](campaign-optimizer.md) · [首轮宿主短测证据](campaign-repair-evidence.json)

**当前进度**　两个原 PR 的修复已沿独立分支接入多域候选。冻结 [SIM 4628b3e](https://github.com/Halo103109/AOE2_sim/tree/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb) 上的公开短测通过。新增[终局席位收缩](campaign-terminal.md)修复，原批次保持冻结。新版仍需独立验收和新登记。预检输出 `blockers=[]` 只表示接口和版本匹配，`approved=false` 明示尚未签发外部资格。

## 两项返修的来源

| 独立修复 | 接入方式 | 仍须保留的对照 |
|---|---|---|
| [#261 原意见](https://github.com/Halo103109/AOE2_BOT/pull/261#issuecomment-8188106279) → [5d5c0cf](https://github.com/Halo103109/AOE2_BOT/commit/5d5c0cfb1fb50a63b17537a6204e9cc5c4a0d991) | 策略席规则不再取得对手的秘密出生点。等待保留在途任务。明确打断才暂停。规则选生产者前先考虑未占用对象。正反方向同一套宿主。 | 纯规则和纯影子保留旧版。评估 B 与 C 一律同权限。两边都用[农田混合控制](campaign-farming.md)，不能把禁用盲攻造成的变化记在学习上。 |
| [#259 原意见](https://github.com/Halo103109/AOE2_BOT/pull/259#issuecomment-8187174362) → [baf9d01](https://github.com/Halo103109/AOE2_BOT/commit/baf9d01bdc63e95911eb76fe20dee3447516e35e) | 复用 `ResourceDispatch` 及 `verified`。同一父进程派发、检查材料与资源、发布最终资格。整局路径通过 [Group](../opening_policy/collection.py) 注入单局函数。 | 原生产入口仍使用 `Runner`、15 秒周期和自己的四份材料。整局路径使用 3 秒宿主间隔、独立轨迹和评估记录。两套数据与权重隔离。 |

[三方整合提交](https://github.com/Halo103109/AOE2_BOT/commit/3e9b8ae47bce148c33fdc05fe6ac8d9686652da6) 以 [104bbea](https://github.com/Halo103109/AOE2_BOT/commit/104bbeae22bb2bba74b39a9a512ba3f511b15fed) 为首父，另两父依次为上述协调器和宿主。共新增 21 个文件，保留两条提交历史。外层接线另有提交，可单独比较。

## 启动前只读核对一次

1. `inspect_host()` 检查冻结引擎和规则、宿主协议、显式 `reverse=False`、`step(beat, wake, *, ticks, faults)` 与预算接口。版本摘要覆盖宿主、多域包和调度、资源、归档所用的关键模块。
2. `lookup(installed)` 由独立验收登记提供。它按已核对的实际运行目录和提交查找 `Review(installed, bot_commit, host_commit, evidence)`。`evidence` 是已通过回归原件的摘要。找不到、判定未通过、提交来源不明或资格撤回就抛错。外层负责核验提交、依赖和证据本身。目录摘要只能检测文件差异，自己填写一个字符串或测试回调不提供可信来源。
3. `review = authorize(lookup)` 返回可登记的 `review.build`。将其作为 `first_batch(build=...)` 输入，预存计划、对手、权限、模型、曝光历史与随机流。开局和绑定 `Trial` 时均复核已保存的 build。相同版本的资格可以缓存到本轮可信登记中，无需逐局人工批准。换代码或协议要重新核对。
4. `ordinary-first-3` 逐项对齐[标准开局](../four_net/standard.json)的双方黑暗时代、人口上限 200、初始资源、2 Hz、3 秒间隔和 5,400 秒时限。独立登记间距和对手。`ordinary-campaign-4` 核对 10,800 拍上限和[终局活动席位](campaign-terminal.md)。旧模板未显式声明时使用 SIM 默认人口 100 和 3,000 秒，不能共用检查点或比较清单。

## 一局只有一个时钟

[原生布局](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/match.py#L142-L164)把横坐标 x 映射到地宽减 x。`reverse` 不交换席位号、输入视野或胜负归属。开发的同一父局在两个方向使用相同配置、世界种子、策略随机流和对手。每个方向再以同样权限比较 B 和 C。

```text
外层登记一次尝试 → open_driver → 复核实际方向、配置、权重、计时与席位
  → 第 0 拍登记实际局号 → Trial.step → Campaign.step → WholeGame.step
  → Session.step 一次同时提交全部活动席位 → 原路返回相应回执并即时核对
  → 已结束时 Trial.close 一次 → 训练封存或独立评估
```

- `open_driver` 对每个已登记尝试只调用一次构造器，传 `reverse=row.slot.fixture.reverse`。方向错误、种子错配或启动结果未知时不得重试、反向改成正向或重贴标签。入口不做进程锁和预算扣减，这两项由原协调层负责。
- 每次检查 `turn.index` 只增加 1，`turn.tick`、`Session.tick` 和宿主拍号相同，`turn.time = tick / hz`，局号、代际、席位和回执匹配原拍。正常推进至本轮间隔或最早授权到期，真实终局允许更短。每个活动席一份记录，仅在本席仍活跃时唤醒策略。双方均已淘汰且仍有投射物时按原时钟空提交。首两局回调须用[同一计数检查](campaign-terminal.md#外部首两局回调)。提交后若出现缺失、重复、时间不明或错代，立即使当前试验失效，不再调用提交和裁判。
- 外层不要调用 `run.step()`、`game.step()` 或 `Session.step()`。不能用另一套 Runner 并行读取并再推进同局。时钟核对只比较计数和已返回的记录。一次局后裁判读取负责核对支付、目标和结果，不向本席提供全局视野。模型检查点恢复仅针对局后优化器步骤，不支持用旧授权从中局继续发令。

## 一次登记，分段执行

以下仅说明同一已批准版本、同一有效登记内的运行方式。先按[首批预排](campaign-ordinary.md)核对 `batch`、外部保存的 `plan_pin` 和原始多域行为模型 `behavior`。旧版本的批次不得传给新代码。使用 Linux 私有独立目录与可写的本地文件系统。正式调用放在可导入脚本的主进程保护内。首次与重启传入相同的主目录、外部验收查询、批次摘要、冻结模型及进程数。

```python
from opening_policy.rollout import run

if __name__ == "__main__":
    report = run(primary_directory, batch, behavior, expected=plan_pin,
                 lookup=lookup, workers=2, progress=print)
```

调用默认一直执行到开发复盘。仅检查已登记的两局时传 `through="first"`。只收满原训练分区时传 `through="collect"`。再次使用默认调用会复核已完成槽位并从下一步继续。整个入口最多 12+8 局，沿用原目录锁和唯一计划绑定，不自动换种子、重开、晋级或另起下一批。

1. **首次登记。** 复算完整模板并锁定批次、控制权、曝光表、优化参数、数值版本、奖励和资源上限。父进程持久记录 PID 后才允许子进程领取位置，子进程独占目录并复读声明。创建宿主后先写入并复读真实局号和训练登记键或开发清单摘要，然后发第一拍。
2. **首两局。** 先开 `rush/26` 和 `boom/29`，都为正向。核对自然胜负、未决、终局奖励、决策数、真实多选、发令、受理、付款、完工与资源。它们就是第 1、2 个训练槽位。不同对手之间胜负相同或不同都不足以判定同一对手内是否有学习信号。
3. **其余训练。** 第 7 局起才进入镜像方向。12 局均需父端资格。只有合法时间上限导致的未决可占一个位置，梯度权重为零。第二个已核实的未决会立即停止发放未开局位置，允许正在运行的同批进程完成签收。重启前按已核实的全部位置重算，包括首两局。崩溃、超限、缺报和未受理资格均保留待核。
4. **拟合。** 至少 11 个自然标签，两个对手各至少两个自然标签，至少一个对手内有两种自然结果。通过[原合同](../opening_policy/optimizer.py)后，以同一份封存记录运行两步 Adam。终局奖励为胜 +1、自然平 0、负 −1，未决为空。经济、产兵和战损只用于复盘。保留行为权重、候选权重、优化器矩和外部逐步摘要。缺步、错版、无策略变化或 KL 超限均停止。
5. **独立开发。** 只在最终检查点完整复核后启动。两个未见开局族各做双向、前后版本对照，共 8 局。开发记录只进入 [compare](../opening_policy/comparison.py)，没有训练封存。4 对只有 2 个独立族，不足以证明泛化、官方对手胜率或实机表现。

## 哪些证据可以恢复

- 父端核对运行登记、派发与确认、同一实际 PID、清单和每局材料、单调时钟、子进程峰值 RSS、父端采样峰值和固定上限。每个子进程上限 2 GiB、180 分钟，保留内存 1 GiB、磁盘 5 GiB 以及每个新工作位置的额外空间。工作函数计时和派发至收报的全程均受约束。
- 每次重启均从原件重新验证。旧生产路径检查四份文件。整局训练复算局号登记、封存内容、字节摘要、原模型及支付统计，开发复算配对清单、席位与终局。两条路径都必须具有有效的父端资格。仅有文件、仅有 `end`、错误 PID、活动写进程或孤立轨迹都不能让该位置重新可用。
- 原始行为模型配合本机可信的父端记录复算。文件摘要用于核对一致性，单靠本地文件无法替代独立验收。公开短测证据标有 `training_eligible=false`，不得当作正式清单、开局曝光、资源授权或训练记录。

## 正式回调的独立短测

正式模板锁定 5,400 秒时限和外部验收记录。短测使用[固定诊断计划](../opening_policy/diagnostic.py)，两局分别为正向与镜像，均用公开规则对手、种子 17、间距 36 和固定初始化的循环策略。诊断入口不接收已批准计划、任意权重、用户指定种子或任意时限。它不创建 `Review`，不改变正式 12+8 的任何位置。

[短测入口](../tests/native_campaign_dispatch.py)将真实的 `Native` 和 `Audit` 传给 `Group`。子进程执行 `Native.__call__`，开局写入并复读 `registration.json.gz`，逐次调用 `Trial.step`，经 `Trial.close` 和 `records.publish` 封存。父进程核对资源、登记、终局、轨迹摘要和恢复后的决策。诊断另从原有的一次局后裁判读取中提取双席事件，逐笔核对城镇中心的命令来源、受理、扣费、完工与新增单位。策略收不到这份局后材料。

- 正反两局各 27 游戏秒，均为合法时限未决。双方出生布局镜像，策略席和规则席保持原编号。每局每席各有一笔村民付款和一次对应完工，两局共四笔，均无重复。恢复读回两份父端记录，未重新派发。新进程可只读核对原目录。
- 诊断使用专属任务标记、登记类型、`diagnostic` 分区、归档键和 `.diagnostic.jsonl.gz` 尾缀。登记标明 `training_eligible=false`。`sources`、优化器和正式登记拒绝这些材料。缺失父端记录或轨迹、重复发令、少付、重复扣费、错席、完工单位缺失均有拒绝测试。
- 正式 `rollout.run` 在预检前和持锁后均使用[共享目录检查](../land_ppo/store.py)。逐层排除自身及其他 Git 工作树，包括 SIM 的普通子目录、工作树文件和失效链接，同时拒绝嵌套的历史归档与其他批次。原批次可用相同身份恢复自己的目录。

## 首轮宿主实测结果

[首轮测量和付款摘要](campaign-repair-evidence.json)来自 [7e13918](https://github.com/Halo103109/AOE2_BOT/commit/7e13918ddd7620c57c9331891978fc4aa2a371f1)。下表保留该版的对照。首轮两向短测只覆盖 `Group`、`Campaign`、`_one_barrier`、结算器与终局判定器。上节补测使用正式单局回调和父端核验。

| 检查 | 旧候选与修复后的可观察事实 |
|---|---|
| 隐藏出生点 | 种子 17，tick 1 无可见或记忆敌人。旧版策略席斥候收到指向 (52, 30.5) 的突击命令。修复后策略席无此回执，当前命令为 idle。全关仍复现原命令。只改第二席锚点 (46, 34) 与 (56, 34)，tick 0–20 的本席输入和命令完全相同。tick 22 近局先接触敌人，tick 24 才分化。 |
| 存读档、等待和付款 | tick 2 读档，斥候横坐标 20.05。旧版 tick 4 改为 guard，修复后继续到 21.60。村民 tick 0 扣 50 食物，tick 50 完成一次，tick 52 共 4 名村民、150 食物。显式中断和恢复各有独立回执。 |
| 第二座城镇中心 | 第一座等待到 tick 10，旧版两队列为空、剩 200 食物。修复后第二座首拍受理 (1, 0)，剩 150。第一座交还首拍受理 (1, 10)，剩 100。共六次联合提交到 tick 12。 |
| 两向多域回调 | 每局 27 游戏秒，9 次提交共 54 拍。1 号席位城镇中心由 (16, 34) 镜像至 (52, 34)。两局本席首拍各一次 (1, 0) 训练命令，实付 50 食物，tick 50 完成。两局均为时限未决。重启读取两份资格，重发 0 局。 |
| 实际开销 | 正反向进程 PID 11、12，回调 0.301、0.290 秒，派发至收报 1.820、1.616 秒，父端采样峰值 59,109,376、59,142,144 字节。串行队列共 3.480 秒。短场景不能外推完整对局的资源。 |
| 原生产路径 G 旁路 | 公开规则对手各运行 63 游戏秒，采样开与关的控制和终局摘要相同。10 次决策，6 笔实付，4 次完工。关闭与开启 CPU 时间分别为 0.293、0.242 秒。一次计时不能证明加速。此测量只覆盖旧生产 Runner 的独立裁判采样。 |

## 复核命令

在整合候选根目录使用 Python 3.11 以上和 NumPy。`SIM_ROOT` 只暴露冻结版本的 `sim` 包，避免引入另一个仓库的 `tools`。`PROBE_TMP` 使用 Git 工作区与归档之外的绝对目录，保留 5 GiB 磁盘及单工作进程所需额外空间。输出隔离单元测试的临时目录也要在 Git 工作区外。只有公开短场景使用原生模拟器，没有正式开局或真实拟合。

```bash
export PYTHONPATH="$SIM_ROOT:$PWD:$PWD/tests"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -P -B -m opening_policy.integration
python3 -P -B -m unittest test_whole_game test_command_control test_training_tasks_receipts
TMPDIR=/tmp python3 -P -B -m unittest tests.test_land_ppo tests.test_land_resources
TMPDIR="$PROBE_TMP" python3 -P -B -m unittest tests.whole_campaign_collection tests.whole_integration_host tests.native_campaign_dispatch
TMPDIR="$PROBE_TMP" python3 -P -B -m tests.native_campaign_dispatch --output "$PROBE_TMP/fresh-diagnostic"
TMPDIR="$PROBE_TMP" python3 -P -B -m tests.native_campaign_dispatch --verify "$PROBE_TMP/fresh-diagnostic"
TMPDIR="$PROBE_TMP" python3 -P -B -m tests.land_ppo_smoke
python3 -P -B -m land_ppo plan --rounds 2 --opponents rule pressure
python3 -P -B -m land_ppo run --help
python3 -B -m tools.roadmap check
```

`--output` 要求全新子目录。它会复建协调器，并比较恢复前后每个文件的内容摘要、编号和修改时间。已有目录请直接用 `--verify`，只读核对存档与父端记录。保留复核所用的代码、冻结模拟器和原始目录。二次运行时不要把旧目录当作新诊断或正式数据。

此前整合回归的宿主、多域与既有测试 338 项，协调器与旧 PPO 测试 71 项，合计 409 项全部通过。上述命令给出最小复核范围。新增[终局回归](campaign-terminal.md#双向短残局)另行列示。

资源超限的精确边界由[合成故障回归](../tests/test_land_resources.py)验证，未实际消耗 2 GiB 或等待 180 分钟。崩溃、停发和恢复使用真实短进程，数值更新只使用人工小样本。原生产模型、历史 π/V/Q/G 和 DE 均未参与本轮测试。
