# 跨拍预算、任务恢复和统一仲裁

2026-12-29 · [原开局菜单](opening-policy.md) · [整局学习](rl-whole-game.md) · [控制器](../opening_policy/campaign.py) · [桥接层](../opening_policy/bridge.py) · [验收进度](../ROADMAP.md)

[独立策略头和梯度复核](campaign-network.md)已接入这一接口。覆盖 7 拍固定局面回放，尚无真实学习结论。

**本版让 π 能选择为某项研究预留资源，并在后续唤醒中改变主意。** 侦察、守卫、进攻和任务续期、暂停、恢复、交还也进入同一套条件采样。仅在云端固定输入上核对了决策、仲裁和回执。没有运行对局、训练模型或开始实机验证。

## 哪些变化已经有证据

| 问题 | 测试输入 | 实际观察 |
| --- | --- | --- |
| 第一次没有 500 食物，底座能否抢先消费 | 两座空闲城镇中心，按拍提供 450、490、550 食物。π 先选预留，下一拍保持，第三拍研究封建 | 两次等待都未发出生产令。第三拍研究一次并给第二座保留 50 食物，后者可造村民。没有支付事件时，研究仍记为支付未知 |
| 主动放弃或条件失效后是否锁死 | 在下一拍取消、授权变更、排队、队列消失、前置建筑消失、已到截止时刻 | 释放尚未支付的额度。取消时同一拍可改选造村民，不增加库存。过期不会自动续约 |
| 跨席位污染 | 两席用相同对象编号，只有一席预留 | 另一席的生产通过。两个席位的命令一次交付，未逐席推进时钟 |
| 工作被打断 | 先下采集令，再暂停、恢复、保持、交还 | 实际命令依次为采集、停工、重新采集、无重复令、底座重新取得发令权。每次暂停和恢复带新授权序号 |
| 重复扣建造费 | 村民先建房，下一拍本席状态显示该村民正在建指定的未完工地基 | 命令为 `build → idle → finish`。恢复绑定原地基编号，没有再次发出 `build` |
| 目标过期、敌人阻路 | 采集节点失效后同编号重现。斥候路线一度被已知弓兵覆盖 | 旧采集任务不可复活。斥候暂停出明确的守卫令，威胁存在时不提供原路线恢复，安全条件恢复后可重选 |
| 规则使用了未知出生点 | 同一固定本席局面，底座的对方出生点分别为 (29, 30) 与 (43, 42) | 原 Governor 给出 (29, 26.5) 与 (43, 38.5) 两个不同的突击坐标。受控接口未批准这些命令，两份策略轨迹与批准命令相同。城镇中心 1 等待时，原提议器在调整过顺序的本席视图中找到城镇中心 2 |
| 已提交但未取得证据 | 故意让证据读取失败 | 包装器失效，不再允许重提。若错误发生在评分期间，根本没有提交 |

以上库存、位置、敌情和宿主回执都是测试夹具提供的输入。测试用项目真实的 `WholeGame.step`、`Authority`、`Proposal`、命令编译、授权和回执关联代码。底层会话由按预设时间返回观测的 `ReceiptTape` 替换。它没有移动、经济或作战模型。只有隐藏出生点对照专门调用了实际 Governor。验证未覆盖原生引擎的扣款、回款、地基完工、寻路、战斗结果或胜率。

## 宿主如何接入

```python
from opening_policy.bridge import Campaign
from opening_policy.campaign import CampaignPolicy
from opening_policy.field import Terrain

player = CampaignPolicy(
    rules, match=game.beat.match_id, generation=game.beat.generation,
    seat=seat, version=policy_version, seed=seed, ttl=lease_ticks,
    save_ticks=reservation_ticks, score=score, critic=critic,
)
driver = Campaign(game, {seat: player})
observed = Terrain(buildable=frozenset(visible_land), explore=known_waypoints,
                   rally=own_rally_points)
records, decisions = driver.step(game.beat, terrain={seat: observed})
```

示例假设调用方已经持有经审核的宿主、合法策略、可见地格和逐席配置。注册为 `policy` 的域才提供相应候选。预留要求生产、建设、科技三个域都受策略控制，任务变更还需要 `lifecycle`。主机每拍都要从同一个 `driver` 进入。没有主动命令时仍需保护余额。不要混用原始 `game.step`。同一拍有多席时只调用一次。可在交付后通过 `evidence(beat)` 接收本席索引的 [Window](../opening_policy/audit.py) 事件供裁判核对。原始回执、事件窗口和其他席位数据不能交给评分函数。

[预算模块](../opening_policy/treasury.py)以当拍实际可见库存为准。每席最多一个未支付的研究目标，可以涵盖升时代和其他科技。每种资源的可支配量为扣除本拍已选成本后的余额再减目标成本，下界为零。目标自身可以使用完整余额。选择目标提交时从预留转为支付申请。宿主拒绝支付需从新观测重新决定。已花成本的返还必须有模拟器事件，不能由释放额度推断。

[任务模块](../opening_policy/field.py)只接受本接口发出的、仍与本席代际和授权一致的任务。授权到期的仲裁拍不立刻重抢同一对象，之后按新观测再选。授权过半后可以显式续期。保持和续期不重复执行。暂停仅对可移动或可复工对象开放，已付生产队列不伪装为可暂停。恢复采集和续建需要现存目标。初始建造至少要先确认执行者正在完成同类型、同位置地基。侦察可选本席提供的探路点或撤回点，战术可守卫或选择近期接触点。恢复追击要求当前仍见到目标位置。

## 仍需解决的边界

- 每席同时只预留一个研究项目。自主建设选址仍依赖可信的本席地格输入。没有地格就不生成新建候选。撤回点要由本席观察器事先提供，尚无战略编组、集结路径优化或跨席谈判。
- 路线风险使用线段与已知射程的保守检查，不能保证真实寻路安全。已消失并被重用的对象若在两次观测间完全不可区分，需更强的宿主对象代际证据。
- 当前 [WHOLE-01 候选](https://github.com/Halo103109/AOE2_BOT/tree/17db99de3c380cbb05b95301c1a0b166763a8882/whole_game) 未提供公开的预算回调。桥接层仅在一次提交中临时包装己方规则提议器，复用其提交、时钟与恢复逻辑，然后复原。它依赖该候选的内部接口，不修改其源文件或其他分支。更换版本需重做兼容复核。此适配不能代表 [PR #261](https://github.com/Halo103109/AOE2_BOT/pull/261) 自身的缺陷已关闭。
- 本版在接管席位上禁止旧规则的盲目突击、未批准移动和未知支付命令。这会改变可执行动作集合。比较策略学习效果时基线和候选都必须使用相同包装、权限和原型版本。只比较受控接口与旧规则的结果无法归因于学习。
- 提交后遇到故障时，禁止以旧驱动重试。重新加载必须换代际，不能跨代继承旧授权。当前未实现连同策略记忆一起恢复中断训练，也未让普通 PPO 自动消费这些轨迹。

## 离线复核命令

在仓库根目录，使用 Python 3.11 以上。`SIM_ROOT` 指向已具备的 [SIM 4628b3e](https://github.com/Halo103109/AOE2_sim/tree/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb) 仓库，`WHOLE_ROOT` 指向上述候选 BOT 仓库。测试不安装文件、启动游戏或训练。

```bash
python3 -B -m unittest tests.test_campaign_policy
python3 -B -c 'import os,sys,unittest; sys.path.insert(0,os.environ["SIM_ROOT"]); sys.path.append(os.environ["WHOLE_ROOT"]); unittest.main(module=None,argv=["check","tests.test_campaign_policy","tests.whole_campaign_host"])'
```

[预算与公开视野测试](../tests/test_campaign_policy.py)及[跨拍仲裁测试](../tests/whole_campaign_host.py)提供可复查的输入和具体断言。
