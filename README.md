# AOE2_BOT

为《帝国时代 II：决定版》设计一组可以同场竞技的历史名将 AI。目标是在单挑、组队和自由混战中，即使关掉聊天，玩家也能从出兵、结盟和履约的选择里认出对手。

**[ROADMAP · 各版本目标与验收进度](ROADMAP.md)**　[独立模拟器](https://github.com/Halo103109/AOE2_sim) · [运行对局与保存数据](docs/project-data.md) · [本机教师库](docs/teacher-library.md) · [模仿训练技能清单](docs/imitation-skills.md) · [进度维护说明](roadmap/README.md) · [模拟器功能验收](docs/sim-completeness.md) · [早期架构与家庭海战案例](docs/simulator-plan.md)。

**[项目方向](docs/ai-direction.md)**　无人格通用版从黑暗时代开始学习整局。π 负责经济、建设、时代与科技、生产、侦察、战略战术、任务中断和恢复。底座承担执行和微操。这是接管目标，当前常规 PPO 的策略权限仍以生产为主。新[黑暗时代开局菜单](docs/opening-policy.md)已在固定局面核对调工、建造、生产与科技的共同预算和命令仲裁，[跨拍控制](docs/campaign-control.md)新增可选逐域接管、研究预留、侦察、编组、逐人回执和任务打断恢复。[临时任务](docs/campaign-diversions.md)已经能在固定局面中改采、撤回或回防，再复核原目标。[地格观察器](docs/campaign-survey.md)已能按己方视野生成建造、探索和撤回候选。[农田原生短场景](docs/campaign-farming.md)已验证建造、续种、交货和转工，当前由规则层负责农田，首批保留建设与经济混合控制。[独立策略头与持续记忆](docs/campaign-network.md)已通过梯度与固定输入复核。[独立优化器](docs/campaign-optimizer.md)已用人工记录验证非零更新与跨进程恢复。[普通对局入口](docs/campaign-ordinary.md)可预排 12 训与 8 开发、核对实际权限并自动判定终局。[换边与唯一时钟](docs/campaign-integration.md)已在原生短测和人工回执上分别核对，正式入口等待宿主返修与资源资格接入。尚未用真实对局开展多域训练。

**[整局 π 与关键技术](docs/rl-whole-game.md)**　[常规对局训练、独立评估与停止条件](docs/rl-regular-training.md) · [历史生产实验](docs/rl-loop.md) · [输入与复现](docs/rl-loop-runtime.md)。先证明同底座同权限的学习增益。π 有自己的标量 critic。独立局面价值 V、行动比较 Q、全局裁判 G 先旁路，隐藏信息不能进入实战。

**[单机实时回传](docs/llm-live-probe.md)**　[云端与 Windows 文件测试](docs/live-probe-results.md)已覆盖动态整数、非法回复、答复器退出和[非阻塞建议](live_probe/advisor.py)。固定局面下切换建议开关，提交的命令保持一致。Windows 上的两个 Python 进程已交换文件。窗口服务超时，尚未在游戏中验证动态回传，未接入真实模型。该实验独立于常规训练。保留[价值研究](docs/ab-value.md)、[教师兼容边界](docs/per-xs-compatibility.md)与暂停的[旧经济验证赛](docs/net-080-league.md)。

**[AB-NetK1 战斗候选与 K0 对照](docs/net-075a.md)**　两版都将运行诊断移到日志。K1 增加弓兵避塔、骑兵等攻城掩护、受击反应和安全骚扰。原版和选址保持不变，尚待实机核对。

**[AB-Net 0.8.0 经济专项](docs/net-080-economy.md)**　已比较调工对交付、村民、卡人口和出兵的影响。[后续军费实验](docs/net-080-plan.md)将检验面对掷矛压力能否连续调整兵种、军费和升城节奏，再用[同底座四组对照](docs/net-validation.md#四组配对比较)区分固定规则、模仿和强化学习的贡献。已有[逐版实测](docs/per-xs-cycle.md)和[0.7.5 留出结果](docs/net-075-results.md)保留原结论。

**离线对照 · AB-Core-XS 0.6.2**　[三套 PPO 迁移与复现](docs/xs-core.md) · [五个神经网络的独立 XS 实验](docs/xs-neural-study.md)。生产评分迁入 XS，PER 从 8,953 条降至 8,867 条，余 1,133 条。新旧版在 13,403 组离线输入上决策一致。未安装、未跑实机。五个完整的模仿网络仅用于研究。

**纯 PER 对照 · AB-Core-Learn 0.6.1**　[训练成果接入与验收](docs/learned-core.md) · [规则统计和两份独立评审](docs/ab-core-rules.md) · [原模型对反骑兵的反应](docs/learned-production-risks.md)。三套 PPO 给底座已有的候选兵种排序。骑兵模仿模型在受限情形下请求原生撤退。8,953 条规则，剩余 1,047 条。已验证本机构建及临时目录并存，未安装到真实游戏或验证实战。

**固定对照 · 无人格版 AB-Core 0.6.0**　先把成熟的经济和战斗执行层用进真实对局。基于 [AI Strategy Builder](https://github.com/TMB-2197/aoe2-ai-strategy-builder) 的 Immortal 衍生框架，改了三套开局和七个防守参数。[阿拉伯首场实测](docs/native-core-060-results.md)用时 45:31，拜占庭镜像战胜官方极限。此局未启用训练模型，未换边。[默认底座对照](docs/native-core.md#和作者默认配置对照)中，8,715 条规则有 8,633 条同编号正文相同。[构建、安装和实机检查](docs/native-core.md) · [策略差异](experiments/teachers/ab-core-060.json) · [哪些训练成果已进游戏](docs/learning-transfer.md)。游戏内只用静态脚本。作者对 Alpha 生成物有暂缓分发的说明，本仓库提供配方和构建工具，成品只留在本机。

**通用 AI 训练**　[五项模仿的留出表现](docs/apprentice-results.md) · [骑兵追击和冲车让路的独立复测](docs/apprentice-followup.md)。原实验只评估离线策略。后续候选版使用了其中一项骑兵判断。

**独立模拟器 0.6.10**　[精细战斗配置与实测边界](docs/sim-improvements.md)覆盖时序、移动命中、范围伤害、齐射和光环。旧训练使用原先固定的子模块。新功能在独立仓库运行，实机校准另排。

**首次运行模拟对局**　使用 Git 下载主仓库和已验证的模拟器版本。已克隆主仓库的用户在项目目录运行 `git submodule update --init -- sim` 即可。下载静态模组无需安装模拟器。

```powershell
git clone --recurse-submodules https://github.com/Halo103109/AOE2_BOT.git
cd AOE2_BOT
python -m tools.sim_source
python -m tools.play arena --left knight:4,archer:2 --right pikeman:6 --seconds 45 --seed 17 --trace
```

这局会写入 `data/simulations/` 下的新目录。加 `--output data/exports/arena.json` 保存到指定文件，或用 `--data-dir D:/matches` 更换数据目录。[配置示例](.env.example)无需密钥。

**模拟与校准**　[独立模拟器](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/README.md)已能运行普通对局和自选编成。[工种数据说明](docs/sim-work.md)列出本机游戏数值、交付测试和暂缓的文明加成。[观察室](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/viewer.md)可以回看地图、资源与军队变化。模拟器功能、实机校准、训练收益和游戏中实际部署分别验收。旧版模拟结果见[岛屿对局](docs/sim-islands.md)、[调工](docs/worker-clone.md)、[骑兵](docs/tactical-clone.md)和[工地增援](docs/site-policy.md)。

**首轮正式训练**　[看结果与取舍](docs/batch-report.md) · [下载离线看板](https://github.com/Halo103109/AOE2_BOT/raw/refs/heads/main/docs/training-dashboard.html)。七组 GPU 任务、35 份种子记录全部核验。保存 HTML 后打开，可按种子查看训练曲线、在 128 种局势中对照七个脚本的军令，或切换九种防守对照。

**早期人物实验**　[0.5.6 静态离线候选](docs/sentry-results.md)提供成吉思汗、萨拉丁、理查、孙武、松迪亚塔、帕查库特克和无人格对照。每人独立记录承诺、信任、侦察和仇怨。下载[普通包](candidates/AOE2_BOT-Commanders-056.zip)或[单机诊断包](candidates/AOE2_BOT-Commanders-056-Probe.zip)。[六人玩法与求援说明](docs/commanders-053.md)仍适用。

**0.5.6 首次单机实测**　[0.5.6 对照在阿拉伯战胜官方标准 AI](docs/native-056-results.md)。七个入口可见，只有 `AB-Control` 打完一局。两次存档之间我方击杀 17 个单位、被对方击杀 33 个，没新增村民击杀。优先验证避开城镇中心火力、骑兵避枪、攻城与经济扩张。该版当时尚未挑战官方极限（Extreme）或验证联机。详见[实际训练范围与部署情况](docs/training-scope-056.md)。

在[三版本配对复验](docs/receipt-results.md)中，0.5.6 记住了两轮生产之间的短警报。相对 [0.5.5](docs/pending-results.md)，一对二无人防守的波次从 63.65% 降至 57.46%，每局多阵亡 2.53 人。两敌持续同时到场时首位得分仍为零。0.5.7 消除了三方整分钟集火时的退步，但短警报的防守损失超过预定上限，保留为实验。

[从两份 ZIP 实际读取生产指令](docs/zip-battle-results.md)，在新开局上复现了防守收益和持续警报时的退步。另做的[生产频率试验](docs/tempo-results.md)表明，增加补单次数无法单独解决两路持续施压的问题。

本次更新在离线环境验证了[开局和升城后动员](docs/muster-results.md)、[一对二受袭应对](docs/waves-results.md)和[盟友求援时延](docs/relay-results.md)。九种模拟房间覆盖 2 至 8 个席位，包括两个真人组队挑战一个 AI 的配置。游戏兼容性、到场率和胜负须按[实测清单](docs/playtest.md)确认。

在[六人行动辨识与履约代价试验](docs/roster-results.md)里，观察 12 个指定场景能区分六位将领，去掉盟友后辨识率降至 53.29%。在 3,072 个新开局中，一份承诺让萨拉丁 1,149 次改派援军，其中 1,021 次放弃了个人收益。理查没有承诺也会优先救援。[改派长枪兵的试验](docs/escort-results.md)未达到预设标准。

[随机片段补测](docs/ambient-results.md)发现 0.5.3 成吉思汗和萨拉丁在单挑时军令类别完全相同。[0.5.4 集结对照包](docs/marshal-results.md)只改萨拉丁的单独出击时机，提高了行动辨识率，也削弱了对敌方采木的压制。[0.5.5 按训练队列等待](docs/pending-results.md)在 69,120 个开局学习出发时机。对照原版，单挑 24 段军令与局势辨识率由 82.85% 升至 92.19%。

训练记录包括[通用生产策略 v3](docs/production-results.md)、[自由混战专项](docs/crowd-results.md)、[七兵种生产与升级](docs/lines-results.md)、[多时长回防](docs/raid-robustness.md)。[强制补兵](docs/guard-results.md)未通过，保留负向结果。[长时压力复验](docs/lines-validation.md)记录了为什么暂不在三方启用七兵种。

[0.4 联动经济和双战场](docs/field-raid.md)复现了旧回防模型迁移失败。[重新训练的两种回防策略](docs/stopping-results.md)通过离线对照，保留一次决策。回防模型还未接管实机指令。

[前期实验与原始验收计划](docs/roadmap.md)保留至 0.5.6 的研究历程，当前目标和依赖以[根目录路线图](ROADMAP.md)为准。

[Persistent 训练流程](docs/persistent.md)说明如何判断训练需求、使用用户提供的 Colab GPU 和跟踪训练进度。

[实机日志与极限评测](docs/native-benchmark.md)区分脚本请求、游戏接单和完成。陆地评测工具默认选择 Extreme。极难 Hardest 只作单独对照。

```powershell
python -m tools.roadmap next --mode local    # 查看目前可以离线推进的小目标
python -m tools.roadmap check                # 检查进度、证据和路线图是否同步
python -m unittest discover -s tests -v
python -m tools.training_report   # 从已提交的索引、曲线和普通包再生离线看板
python -m tools.package_sentry    # 重建 0.5.6 静态包和 ABP7 诊断包
python -m training.sentry_check   # 复查实际军令与外交变化
python -m tools.package_pending   # 重建 0.5.5 静态和诊断包
python -m tools.package_roster    # 生成 0.5.3 六人和对照组的普通包与诊断包
python -m training.roster_eval    # 人格辨识和履约代价
python -m training.roster_check   # 多人房间与生产回归
python -m training.general_check  # 生成普通包和诊断包，校验随机局面
python -m training.rescue_eval    # 运行援救实验
python -m training.field_eval   # 生成并验证 0.3.1 按布局切换的候选
python -m tools.export_per       # 生成 0.3 候选，需 NumPy
python -m training.per_eval     # 读取并验证生成文件
python tools/league.py --repeats 10
python -m training.report_campaign  # 读取 v2 离线结果，需 NumPy
```

## 设计共识

- **世界各国名将同场。** 每位将领有擅长的文明，也能使用其他文明。文明决定可用的兵种和科技，将领决定如何利用它们。
- **人格有代价。** AI 追求胜利，也可能为了履行盟约、维护荣誉或复仇，主动放弃胜算更高的行动。
- **独立判断。** 每个 AI 分别记录侦察结果、承诺和恩怨。它只能依据自己按游戏规则获得的信息作出决策。
- **实力有基准。** 用纯静态包展示可见的微操，在陆地、海战和水陆混合地图中分别检验能否超过官方极限（Extreme）。单挑实力、反封锁表现和多人局人格代价分别评估。

## 如何运行

计划通过游戏内模组平台分发静态文件。核心玩法无需额外游戏账号、独立电脑、外部程序或模型服务。由项目自己的算法选择战略，基础操作尽量复用游戏原生 AI 能力。

可选伴侣可用于聊天和谈判，另在单机隔离环境研究低频策略建议。静态包不依赖模型服务、Python 或开发机。正式实力验证使用冻结的静态包，单独报告原版、模拟脚本和代理对手。

详见[人物设计与验证计划](docs/design.md)和[原生 AI 引擎能力研究](docs/native-ai.md)。后者包含 `.per` 与 XS 的分工、算法选型、官方 AI 脚本统计和联机验证步骤。

[自博弈训练环境方案](docs/training-environment.md)说明如何用 AI 互打生成样本，复用战术微操，在真实引擎中验证策略并导出静态模组。训练和验收均不依赖真人录像。

## 许可

[MIT](LICENSE)
