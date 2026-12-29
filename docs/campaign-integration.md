# 换边、唯一时钟与首批接线

[单局适配器](../opening_policy/integration.py) · [逐拍检查](../opening_policy/ordinary.py) · [首批分区](campaign-ordinary.md) · [参数更新](campaign-optimizer.md) · [固定观测测试](../tests/whole_integration_host.py) · [原生短测](../tests/native_campaign_mirror.py)

**当前不能按正式计划发局。** 冻结的 [SIM 4628b3e](https://github.com/Halo103109/AOE2_sim/tree/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb) 原生支持出生方向镜像。已知 [WHOLE-01 候选 17db99d](https://github.com/Halo103109/AOE2_BOT/blob/17db99de3c380cbb05b95301c1a0b166763a8882/whole_game/host.py#L70-L82) 未透传该参数，且仍有其他返修意见。只读预检在构造会话前返回 2，列出 `rejected-host-17db99d` 和 `need-explicit-reverse-and-step`。这条分支没有应用旧补丁、修改上游或另建调度器。

## 两个上游各自要提供什么

| 依赖 | 通过条件 | 当前接口的责任 |
|---|---|---|
| [#261 整局宿主](https://github.com/Halo103109/AOE2_BOT/pull/261) | 已修复提交通过独立回归。隐藏敌方出生点不得经规则引导、本席当前命令或回执影响策略。`wait` 保持当前任务，付费队列只执行一次，只有明确授权才能打断和恢复。占用第一座城镇中心后，空闲第二座仍能获得合法提议。原全关对照、拒绝信息脱敏、同拍唯一写入与付款核对仍须成立。 | 检查公开签名和版本，核对已安装源码与外部验收结果，透传换边参数，验证两席单一时钟。人工夹具不能签发验收。 |
| [#259 训练协调](https://github.com/Halo103109/AOE2_BOT/pull/259) | 修复超时或超内存局在重启后因文件齐全又被认作完成的问题。终局证据、资源结论、原父局和内容摘要绑定，缺失与冲突保留待核，不重发已合格原件。 | 协调层负责启动次数、资源、恢复和资格。学习器只接受 `verify_resource(registration, seal)` 返回的逐局有效凭据。开发结果同样要由外层验证后才进入比较。 |

**上游通过后还需核实两个接口。** 修复版是否保留兼容的 `WholeGame` 构造、逐席预算处理和 `_settle`，以及协调器能否注入单局回调及资源验真。若宿主改为公开预算钩子，先调整[桥接层](../opening_policy/bridge.py)并复跑固定反例，防止新旧两处重复扣减。禁止直接拷贝旧宿主绕过修复。

[旧协调器的计划](https://github.com/Halo103109/AOE2_BOT/blob/7026cb1a13ac46d0e8aa79dfcccdaed837375a9a/land_ppo/plan.py#L11-L39)使用固定间距 36、默认 `rule/pressure`、15 秒生产策略周期。其[单局入口](https://github.com/Halo103109/AOE2_BOT/blob/7026cb1a13ac46d0e8aa79dfcccdaed837375a9a/land_ppo/collect.py#L22-L59)自行创建 Runner 并调用 `run.step()`。本分支按普通 `balanced` 底座、`rush/boom` 对手、不同间距、3 秒宿主上限以及多域动作接管单独登记。旧生产经历、模型或四件文件不能改标签当作整局训练。应在原协调层选定一个单局实现，保留其资源、持久记录和恢复语义。若修复版只接受旧生产协议，整局仍等待该接点，生产路线可以独立推进。

## 启动前只读核对一次

1. `inspect_host()` 读取 SIM 引擎与规则指纹、宿主协议、已加载宿主目录和本分支 `opening_policy` 目录的 Python 源码摘要。还检查构造器必须明确接受仅限关键字的 `reverse=False`，支持 `seed/modes/book`，保留兼容的 `step(beat, wake, *, ticks, faults)`。接受任意关键字但忽略方向会被拒绝。
2. `lookup(installed)` 由独立验收登记提供。它按已核对的实际运行目录和提交查找 `Review(installed, bot_commit, host_commit, evidence)`。`evidence` 是已通过回归原件的摘要。找不到、判定未通过、提交来源不明或资格撤回就抛错。外层负责核验提交、依赖和证据本身。目录摘要只能检测文件差异，自己填写一个字符串或测试回调不提供可信来源。
3. `review = authorize(lookup)` 返回可登记的 `review.build`。将其作为 `first_batch(build=...)` 输入，预存计划、对手、权限、模型、曝光历史与随机流。开局和绑定 `Trial` 时均复核已保存的 build。相同版本的资格可以缓存到本轮可信登记中，无需逐局人工批准。换代码或协议要重新核对。
4. `ordinary-first-2` 逐项对齐[标准开局](../four_net/standard.json)的双方黑暗时代、人口上限 200、初始资源、2 Hz、3 秒间隔和 5,400 秒时限。独立登记间距和对手。`ordinary-campaign-3` 核对 10,800 拍上限。旧模板未显式声明时使用 SIM 默认人口 100 和 3,000 秒，不能共用检查点或比较清单。

## 一局只有一个时钟

[原生布局](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/match.py#L142-L164)把横坐标 x 映射到地宽减 x。`reverse` 不交换席位号、输入视野或胜负归属。开发的同一父局在两个方向使用相同配置、世界种子、策略随机流和对手。每个方向再以同样权限比较 B 和 C。

```text
外层登记一次尝试 → open_driver → 复核实际方向、配置、权重、计时与席位
  → 第 0 拍登记实际局号 → Trial.step → Campaign.step → WholeGame.step
  → Session.step 一次同时提交两席 → 原路返回两席回执并即时核对
  → 已结束时 Trial.close 一次 → 训练封存或独立评估
```

- `open_driver` 对每个已登记尝试只调用一次构造器，传 `reverse=row.slot.fixture.reverse`。方向错误、种子错配或启动结果未知时不得重试、反向改成正向或重贴标签。入口不做进程锁和预算扣减，这两项由原协调层负责。
- 每次检查 `turn.index` 只增加 1，`turn.tick`、`Session.tick` 和宿主拍号相同，`turn.time = tick / hz`，局号、代际、席位和两边回执匹配原拍。正常推进至本轮间隔或最早授权到期，真实终局允许更短。活动两席各一份记录，只有本席策略唤醒。提交后若出现缺失、重复、时间不明或错代，立即使当前试验失效，不再调用提交和裁判。
- 外层不要调用 `run.step()`、`game.step()` 或 `Session.step()`。不能用另一套 Runner 并行读取并再推进同局。时钟核对只比较计数和已返回的记录。一次局后裁判读取负责核对支付、目标和结果，不向本席提供全局视野。模型检查点恢复仅针对局后优化器步骤，不支持用旧授权从中局继续发令。

## 修复通过后从哪一步开始

下面的输入来自外层已保存的计划、发布后的原始模型和可信资源账本。调用前登记尝试，构造成功后再登记实际局号。示例只描述一个训练槽位的交接。

```python
from opening_policy.integration import open_driver
from opening_policy.ordinary import Trial
from opening_policy.archive import publish

row = batch.train[index]
driver = open_driver(batch, row, behavior, expected=plan_pin, lookup=lookup)
reg = batch.bind_training(index, driver, expected=plan_pin)
# 协调层独立写入并复读 reg.key，得到 registration_pin。
trial = Trial(driver, reg, build=batch.build, expected=registration_pin, lookup=lookup)
while not trial.step():
    pass
closed = trial.close()
seal = publish(records, reg, behavior, closed.result)
# 外层核对资源、receipt 与 seal，只有通过后才给优化器。
```

先运行预排的第 1、2 局，各一个普通对手，合同不变就计入 12 局。无技术错误再继续原计划。12 个独立训练族中至少 11 个自然终局、两对手各至少两个自然终局、存在同对手内差异及有效选择时，走[两步更新与恢复](campaign-optimizer.md)。达不到条件按[无信号处理](rl-regular-training.md)停下该组合或在剩余预算内更改一个因素。没有合格候选就不运行 8 局重复开发。

开发时使用 `snapshots.development` 复原最终候选和配对清单。将 `row` 换成 `batch.dev[index]`，传 B 或 C，另传 `manifest=manifest, manifest_digest=manifest_pin`。登记后用 `Trial(driver, manifest, build=batch.build, expected=manifest_pin, lookup=lookup)`。只收 `close().result` 作为开发侧 `Played`，不生成训练封存。两族各两方向、两版模型共 8 局，只评估可执行变化及退步，不足以证明泛化或晋级。

## 可复核的边界

按[固定版本导入说明](campaign-control.md#离线复核命令)设置 `SIM_ROOT`、`WHOLE_ROOT`。以下三条依次检查已安装版本、人工回执、可选短时原生 SIM。第一条在已知旧版退出码为 2。修复后退出 0 只表示接口形状和指纹检查通过，输出 `approved=false`，没有自行授予权限。

```bash
python3 -B -c 'import os,sys,runpy; sys.path.insert(0,os.environ["SIM_ROOT"]); sys.path.append(os.environ["WHOLE_ROOT"]); runpy.run_module("opening_policy.integration",run_name="__main__")'
python3 -B -c 'import os,sys,unittest; sys.path.insert(0,os.environ["SIM_ROOT"]); sys.path.append(os.environ["WHOLE_ROOT"]); unittest.main(module=None,argv=["check","tests.whole_integration_host","tests.whole_ordinary_host"])'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B -c 'import os,sys,unittest; sys.path.insert(0,os.environ["SIM_ROOT"]); unittest.main(module=None,argv=["check","tests.native_campaign_mirror"])'
```

- 人工构造器与回执测试覆盖两个训练方向、全部开发槽位、换边时保持父局与随机流、忽略方向、构造未知、漏席、重复提交、跳号、零推进、错代和回执异常。12 种注入故障都在同次调用中报错，后续重试或结算被拒绝。`fixture=True` 不能驱动原生 Session。
- 单进程原生验证只用 4 游戏秒、间距 36、种子 17，两个方向均由人工指令同时给两席各排一名村民，下一次为空提交。地图宽 68，1 号城镇中心从 (16, 34) 到 (52, 34)，2 号相反。逐席可见初始单位、资源位置镜像，资源数量相同。两次提交推进至第 6、8 拍，食物均从 200 降到 150 后不再扣费，训练队列保留，`timeout` 标为未决。空提交的证据不能替代宿主 `wait` 的回归。
- 两个短场景都没有调用未通过的宿主来跑真实局，没有模型控制、真实对局学习或胜率测量。官方对手与 DE 实机另需独立证据。
