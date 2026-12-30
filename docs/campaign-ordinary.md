# 从普通黑暗时代对局到训练记录

[常规训练与停止条件](rl-regular-training.md) · [逐域接管](campaign-control.md) · [单局接口](../opening_policy/ordinary.py) · [首批模板](../opening_policy/small_batch.py) · [固定回归](../tests/whole_ordinary_host.py)

要判断 π 学到了什么，需要同一底座、同一权限、同一组开局，比较训练前后的策略。[首批入口](../opening_policy/rollout.py)经外部版本核准后，可按登记的 12 个训练槽位和 8 局独立开发顺序执行。它复用原资源调度器，在第 0 拍登记实际局号，逐拍走原仲裁入口，局后将训练和开发分开。[原生短测](campaign-integration.md)核对了镜像、控制、支付、计时和资源恢复。[独立更新器](campaign-optimizer.md)只在人工封存样例上更新过。旧登记冻结。[终局处理候选](campaign-terminal.md)仍待独立验收和新登记，不能按下表重发已尝试的局。

## 冻结的首批模板

[首批模板](../opening_policy/small_batch.py)使用固定版本 SIM 的普通陆图、黑暗时代、两席、本席 1、规则底座 `balanced`、对手 `rush` 或 `boom`。双方均为普通模拟配置。对手以 `sim-governor/` 开头，不取得官方脚本资格。`ordinary-first-3` 已显式采用[标准开局](../four_net/standard.json)的初始资源、人口上限 200、2 Hz、3 秒间隔和 5,400 秒时限，共 10,800 拍。宿主可因授权到期或真实终局缩短推进。

| 用途 | 对手 | 正向出生间距 | 反向出生间距 | 实际局数上限 |
|---|---|---|---|---|
| 训练 | rush | 26、43、45 | 38、25、42 | 6 |
| 训练 | boom | 29、33、41 | 37、47、32 | 6 |
| 开发 | rush | 34 | 34 | 4，含 B 与 C |
| 开发 | boom | 39 | 39 | 4，含 B 与 C |

- 首两局是登记间距 26 的 rush 与 29 的 boom。若代码和合同不变，它们计入 12 局。两对手的训练间距均值都为 36.5。选择这些间距是为给固定明地构造不同开局，未证实难度相等。开发只有两个独立族，不能作为泛化证明。
- [旧版预排](https://github.com/Halo103109/AOE2_BOT/blob/6be63f77323d79804bda64d64a147d2cfcf91baa/opening_policy/small_batch.py#L13-L17)有三组不同参数生成相同的地图尺寸与两席出发点。35 和 36 与旧明地一致，31 和 32 在训练内部重复，40 与开发 39 重复。30 另与旧研究同族。新表只改冲突的第 1、2、5、9、10 个训练槽，保留其余 7 个训练槽、开发、双方身份、方向与全部种子偏移。旧版计划、批准摘要及轨迹不能转签给新版。
- [几何排重](../opening_policy/small_batch.py)使用冻结模拟器的原生布局函数，不创建对局。在原开局族、父局和历史曝光检查之外，逐一核对镜像前的地宽、地高和两席出生坐标。普通明地相邻间距可能因取整生成同一布局，已知同源别名也要拒绝。预留[27](../experiments/learning/screen-pilot-v3.json)、[30](../experiments/learning/open-study-v2.json) 和 [36](../four_net/standard.json) 三种历史布局。新表的 14 个布局均不同。实际城镇中心距离仍有相等的场次，两类对手的距离总和分别为 218 与 216。不同布局不能证明难度相等或泛化。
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
2. 训练用 `batch.bind_training` 将已冻结的槽位与实际局号连接。局号由原宿主产生，绑定前不能发第一拍。将返回的 `registration.key` 记入独立账本。每次提交调用一次 `Trial.step()`，它只通过 `Campaign.step` 调用原仲裁入口。[淘汰后继续结算](campaign-terminal.md)，本席退出后不再唤醒策略。跳拍、换席、换控制器、设置改变或提交结果未知时停止。外部不可并行调用 `game.step`。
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

## 镜像与同席对照

[旧候选](https://github.com/Halo103109/AOE2_BOT/blob/17db99de3c380cbb05b95301c1a0b166763a8882/whole_game/host.py#L70-L82)未透传 `reverse`，因此保留在拒绝清单中。[修复版宿主](../whole_game/host.py)已显式透传方向。[早期补丁](whole-game-mirror.patch)仅作历史差异保留。正式训练按[修复版宿主、同拍回执及独立验收](campaign-integration.md)办理，不能靠改清单标签实现换边。

按[固定依赖说明](campaign-control.md#离线复核命令)设置两个源码目录。以下命令以预设观测替换模拟，预览检查显式禁止构造真实会话。

```bash
python3 -B -c 'import os,sys,unittest; sys.path.insert(0,os.environ["SIM_ROOT"]); sys.path.append(os.environ["WHOLE_ROOT"]); unittest.main(module=None,argv=["check","tests.whole_ordinary_host"])'
```

这些测试使用两条冷启动模型身份核对开发分流。未发起真实对局，没有新训练梯度更新、实际用时、GPU 占用或胜率证据。普通对手可用性、旧检查点恢复和正式晋级各自需要独立证据。
