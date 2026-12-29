# 从普通黑暗时代对局到训练记录

[常规训练与停止条件](rl-regular-training.md) · [逐域接管](campaign-control.md) · [单局接口](../opening_policy/ordinary.py) · [首批模板](../opening_policy/small_batch.py) · [固定回归](../tests/whole_ordinary_host.py)

要判断 π 学到了什么，需要同一底座、同一权限、同一组开局，比较训练前后的策略。特性分支现在能在开局前生成配置，在第 0 拍按实际宿主登记一局，逐拍使用原仲裁入口，在局后输出一份训练样本或一条评估结果。宿主用预设观测和回执检查。另有[冻结 SIM 原生短测与独立接线](campaign-integration.md)，只覆盖换边、提交和短时未决等接口。尚未运行正式对局。[独立更新器](campaign-optimizer.md)已在人工封存样例上执行参数更新，未接入旧生产 PPO 调度器。

## 先冻结一个有上限的小批次

[首批模板](../opening_policy/small_batch.py)使用固定版本 SIM 的普通陆图、黑暗时代、两席、本席 1、规则底座 `balanced`、对手 `rush` 或 `boom`。双方均为普通模拟配置。对手以 `sim-governor/` 开头，不取得官方脚本资格。`ordinary-first-2` 已显式采用[标准开局](../four_net/standard.json)的初始资源、人口上限 200、2 Hz、3 秒间隔和 5,400 秒时限，共 10,800 拍。宿主可因授权到期或真实终局缩短推进。

| 用途 | 对手 | 正向出生间距 | 反向出生间距 | 实际局数上限 |
|---|---|---|---|---|
| 训练 | rush | 35、43、31 | 38、30、42 | 6 |
| 训练 | boom | 36、33、41 | 37、40、32 | 6 |
| 开发 | rush | 34 | 34 | 4，含 B 与 C |
| 开发 | boom | 39 | 39 | 4，含 B 与 C |

- 首两局是 35 格的 rush 与 36 格的 boom。若代码和合同不变，它们计入 12 局。两对手的训练间距均值都为 36.5。选择这些间距是为给固定明地构造不同开局，未证实难度相等。开发只有两个独立族，不能作为泛化证明。
- [明地布局](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/match.py#L142-L164)由地图类型、间距、席位和方向等决定。随机种子可以改变[资源偏移与数量](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/match.py#L232-L245)。同一普通明地只改种子，仍视为同族。精确配对时仍核对种子与其他设置。启用生成地貌时纳入地貌配置与生成种子。相同输入不保证不同种子最终呈现不同几何，较大实验应另核对地图同源性。
- 先给出经过独立核对的 BOT 与宿主版本、原模型摘要、历史曝光表及未使用的种子。按开局族和具体父局分别排除历史重叠。训练与开发使用各自的合法推理设置，开发侧 B 和 C 都按同样的贪心规则选。`before` 和 `after` 相同就拒绝登记开发。模板不能证明模型取得了合法训练谱系，换一个随机模型也不会获得该资格。
- 不会读私有旧档或猜测历史曝光表。样本族与现有登记冲突时，应复用已有证据或在看本轮结果之前登记新分区。不能只改一个种子把同一批开局重开。第二批需要新的分区和剩余预算。

```python
from opening_policy.integration import authorize
from opening_policy.small_batch import first_batch
from opening_policy.treasury import DIRECT, FARM_MIXED

batch = first_batch(
    build=authorize(lookup).build, before=behavior.version,
    seed=first_world_seed, stream=first_policy_stream, resample_seed=analysis_seed,
    exposed=prior_family_and_opening_pairs, ttl=lease_ticks, save_ticks=reservation_ticks,
    exclusive=FARM_MIXED,
    diversions=True, survey=True,
)
```

示例把六个领域和 `lifecycle` 都设为宿主的 `policy` 模式。例中独占生产、科技、侦察和战术。经济、建设保留[农田所需的混合控制](campaign-farming.md)。π 仍能调工和选择其他建设，规则层也可能补单。对照双方使用完全相同的设置。`ttl`、`save_ticks` 的单位是模拟拍。调用方独立保存 `batch.digest` 和有效配置，在启动前先登记尝试并扣预算。清单自身不负责发局、锁定计算资源或分配旧档。

## 绑定一局，发送一次，按终局分流

1. 用 `batch.train[index]` 的 `config`、`seed`、`slot.fixture.reverse` 创建已获准的普通宿主。用 `slot.fixture.stream` 给原行为模型创建独立席位控制器。使用相同模式、独占域、时长、采样温度、地图观察和临时任务开关。模式来自 `{1: {k: "policy" for k in (*DIRECT, "lifecycle")}}`。运行时从真实宿主读取规则、开局书、双方计划名、镜像、席位和有效权限。只允许一名策略席参与双人局。[单局接线](campaign-integration.md)强制核对已安装版本和外部验收，已知旧宿主在发局前被拒绝。
2. 训练用 `batch.bind_training` 将已冻结的槽位与实际局号连接。局号由原宿主产生，绑定前不能发第一拍。将返回的 `registration.key` 记入独立账本。每拍调用一次 `Trial.step()`，它只通过 `Campaign.step` 调用原仲裁入口。跳拍、换席、换控制器、设置改变或提交结果未知时停止。外部不可并行调用 `game.step`。
3. 终局封闭后只调用一次 `close()`。对训练返回带自然胜负、自然平局或未决标记的 `Episode`，随后按[原模型复算并封存](campaign-archive.md)。评估只返回 `Played`，不交给训练器。没有技术错误时，两条路径都记录原始显示结果、赢家、截止拍和终局原因。
4. 正式训练须经[资源资格、版本和最终检查点复核](campaign-optimizer.md)，使用 `snapshots.development` 在满足[小批次更新条件](rl-regular-training.md)后调用 `batch.evaluation(candidate.version, expected=saved_plan_digest)`。保存得到的 `Manifest.digest`，分别用两个版本驱动四个开发槽位。将 `Trial(driver, manifest, build=batch.build, expected=saved_manifest_digest, lookup=lookup)` 的 `close().result` 交给[配对统计](campaign-comparison.md)。少一局或有技术故障都不能晋级。失败仍计入启动总预算。

```python
from opening_policy.integration import open_driver
from opening_policy.ordinary import Trial
from opening_policy.archive import publish

# 外层已为这次尝试登记预算。只调用一个获准宿主。
driver = open_driver(batch, batch.train[index], behavior, expected=saved_plan_digest, lookup=lookup)
registration = batch.bind_training(index, driver, expected=saved_plan_digest)
# 外层先独立记录本次尝试、实际局号和 registration.key。
trial = Trial(driver, registration, build=batch.build, expected=saved_registration_key, lookup=lookup)
while not trial.step():
    pass
closed = trial.close()
seal = publish(folder, registration, behavior, closed.result)
# 外层保留 seal，恢复时按原模型检查原件，不自动重开。
```

`preview` 和 `identify` 也可以单独给其他普通局登记。训练样本须来自原始行为模型，接口会核对实际权重导出的摘要。调用方仍要保证代码版本、历史曝光、预算、标签账本和执行环境可信。固定模板和摘要不能防止外部删除尝试、伪造进程来源或另开未登记的局。

## 为什么要在局后核对

- 只在会话关闭后取一次 `referee_events()`。比对唯一的 `ended` 事件、原生 `Session.turn`、赢家、实际时钟和拍数。用既有[终局原因](../training/loop/comparison.py)与[标签函数](../training/loop/protocol.py)判定。自然征服可以刚好发生在最后一拍。时钟裁定、积分领先或未知非自然原因均不补成胜负。录制缺损、时钟矛盾和冒名回执按技术错误处理。未决可归档，不能产生拟合目标。
- [模拟器下单](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/world.py#L572-L602)会把采集和攻击目标从本席句柄转换成内部编号。不同席位的 `-1` 可以指不同资源。局后按[本席首次发现顺序](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/world.py#L422-L437)和稳定的接触编号表反向核对，攻击目标死亡后也不依赖可能被清除的当前记忆。事件中 `occupied` 与 `no_landing` 按[会话回执](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/session/core.py#L225-L230)对齐。别的目标或无法映射的编号仍拒绝。
- 局后映射依赖这版 SIM 对已知资源和接触编号只追加的语义。真实对局仍需核验。内部编号、局后原因、全局事件和另一席视野都不写回本席评分器。早期人工样例只有本席回执。新测试还单独提供了带两个席位映射的替身，覆盖内部编号不同的情况。

## 冻结 SIM 已能换边，宿主仍待修复

[候选宿主](https://github.com/Halo103109/AOE2_BOT/blob/17db99de3c380cbb05b95301c1a0b166763a8882/whole_game/host.py#L70-L82)当前创建 `Session.match` 时未传 `reverse`，默认为正向。预览可正确排出镜像，当前构造函数无法直接按表创建反向局。[早期补丁](whole-game-mirror.patch)仅作为未应用的历史差异保留。后续接入以[修复版宿主、同拍回执及独立验收](campaign-integration.md)为准，不能只套用该差异或改清单标签。

按[固定依赖说明](campaign-control.md#离线复核命令)设置两个源码目录。以下命令以预设观测替换模拟，预览检查显式禁止构造真实会话。

```bash
python3 -B -c 'import os,sys,unittest; sys.path.insert(0,os.environ["SIM_ROOT"]); sys.path.append(os.environ["WHOLE_ROOT"]); unittest.main(module=None,argv=["check","tests.whole_ordinary_host"])'
```

这些测试使用两条冷启动模型身份核对开发分流。未发起真实对局，没有新训练梯度更新、实际用时、GPU 占用或胜率证据。普通对手可用性、旧检查点恢复和正式晋级各自需要独立证据。
