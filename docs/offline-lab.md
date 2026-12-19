# 离线兵种选择实验 v1

本实验只研究城堡时代四个兵种的增援选择。无需游戏录像。只离线读取了本机官方脚本，未启动决定版、改动安装目录、安装控制器或采集真实比赛日志。所有“局”均指简化实验，不能解释成击败官方极难 AI 的场数。

## 现成环境如何选

| 项目 | 本次核实结果 | 采用方式 |
|---|---|---|
| [Chombat](https://github.com/Crazybus/chombat/tree/5a4a29534a190aa95f01a4bd237712d6c5b03e48) | 本机编译并直接调用 `CombatSim.run()`，数据标注为 188329。两支单兵种部队按生命值池交战，有护甲、加成、攻击间隔和接战比例 | 用于下文 192 个交战配置。无完整寻路、射程走位、混编和经济。不能拿来训练绕后或回援路线 |
| [Build Order Workbench](https://github.com/wraitii/build-order-workbench/tree/d6da5f85a3be0cf9a38b0eb37d3d7ff3389eef86) | 本机通过独立 CLI 运行 8 份开局方案，能输出升级时间、城镇中心闲置、欠账和指令告警 | 先做经济可行性检查。无敌方军队和原生 PER。不能把计划指令当成成功执行 |
| [aoe2-battlesim](https://github.com/TheCodeArtist/aoe2-battlesim) | 有基于 Chombat 的 HTTP 接口和文明版本 | 本次使用本地内核，避免对外上传和重复联网。文明加成可作为下次验证项 |
| [AoE2Control](https://aoe2control.github.io/agent-bridge/) + [会话控制](https://aoe2control.github.io/session-control/) | 第三方单机接口可读取脚本 Goal，Lua 可开局和重开。[aoe2_rl](https://github.com/SiliconAlchemist/aoe2_rl) 有 PPO 原型，项目仍将训练和自动重开整合列作未验证 | 真游戏闭环候选，未安装。官方脚本可以作为固定对手，不必在线控制它。第三方工具不进入家庭联机 |
| [pyage2](https://github.com/kachayev/pyage2) / [AlphaScripter](https://github.com/mboop127/AlphaScripter) | 前者明确不支持 DE，后者训练说明针对旧版 UserPatch | 参考接口，不能当成 DE 兼容环境 |
| [librematch/genie](https://github.com/librematch/genie#use-cases) | 原生 PER、并行无界面训练列在路线图中 | 暂不依赖。没有找到已验证能无界面完整运行现版官方极难脚本的独立模拟器 |
| [AgentsOfEmpires](https://github.com/MaxRobinsonTheGreat/AgentsOfEmpires) / [AutoDE](https://github.com/mboop127/AutoDE) | 通过操作前台跑真实游戏。前者说明会替换 AI 入口、解析录像 | 与本次离线约束冲突，未运行 |

**社区教师。** [Immortal](https://aoeaidatabase.pythonanywhere.com/ai?name=Immortal) 有 Davis Cup 成绩记录，先在支持的地图与文明上作为固定对手。[Rehoboam](https://aoeaidatabase.pythonanywhere.com/ai?name=Rehoboam) 可作为不同风格的第二个对照。能下载脚本不能证明存在可重用的开源训练工程，未核实再分发许可前不将它们的源码纳入仓库。当前未使用这些 AI 的对局数据。

## 哪些数据来自老师

1. 本机 `Promisory/units.per` 的静态分析。排除含否定逻辑的规则和多个正向训练意图的规则，统计敌方威胁阈值与四种生产标记同时出现的情况。87 条候选规则给出 100 个阈值信号。方向同号且同一规则的证据只算一票。正负票差经带符号的 `log(1+|差|)` 变成初始策略分数。并列按固定兵种顺序选择。
2. 这是弱监督，未展开预处理分支、排除其他难度或求解全部条件，忽略了文明、资源、布尔组合和分支跳转。不能把一条阈值当成一次官方极难决策。威胁类别和兵种线比实验中的 4 个具体兵种宽，映射只供初始化。原始提取结果留在本机 `build/teacher.json`。
3. 交战回报来自 Chombat。每方按相同总资源预算向下取整买单一兵种，食物、木材、黄金等价，未用余额忽略。无文明、科技、额外走位或生产延迟。回报为双方末态生命值占各自初始生命值的比例之差，范围 −1 至 1。检查交换两方后回报反号。12 个预算 × 4 × 4 共 192 个有序配置，含镜像及同兵种对照。8 个训练预算，另 4 个用于评估。
4. 真实极难 AI 的动态意图目前为 **0 条**。生成器已经预留采集和导入接口。未采集玩家录像、姓名或聊天。对局结束只有胜负时，最多得到策略评估信号，不能推断老师每次如何选择。

## 训练与反证

外层是一个 8 步重复博弈。双方只看对方上一批兵种，同时选下一批，每步各有 50% 概率保留自己上一次选择，用于模拟换兵不自由。每轮重新调用预计算收益表，**不会继承上一轮伤亡、资金或科技**。这条简化假设需要实机检验。

学习器使用表格策略梯度 REINFORCE，折扣 0.8，按观测维护移动平均基线。每 250 局固定一次贪心策略，普通自博弈等概率选择最新快照或从历史池抽取。混合训练再以 35% 概率用随机一种固定兵种对手替代。只更新学习方。另有全零初始化的混合训练和不训练、直接求训练预算均值最大响应的对照。

| 初始化与对手池 | 250 局 | 10,000 局 |
|---|---:|---:|
| 官方规则弱监督，只对历史策略 | 0/10 | 0/10 |
| 官方规则弱监督，混入固定对手 | 2/10 | 10/10 |
| 零初始化，混入固定对手 | 1/10 | 10/10 |

分子为四个回答**全部匹配单步查表**的随机种子数。种子 103109–103118。两个训练长度独立运行，各自衰减学习率。这是行为一致性检查，不代表胜率或多步最优性。全零初始对手遇到同分时按固定顺序选骑士，改变初值也改变了早期对手。

| 观察到的兵 | 弱监督初值 | 只对历史策略 | 混合训练、冷启动混合训练和直接查表 |
|---|---|---|---|
| 骑士 | 长枪兵 | 长枪兵 | 长枪兵 |
| 长枪兵 | 长枪兵 | 长枪兵 | 弩兵 |
| 弩兵 | 精锐掷矛手 | 精锐掷矛手 | 精锐掷矛手 |
| 精锐掷矛手 | 精锐掷矛手 | 骑士 | 骑士 |

表中为首个种子训练 10,000 局的贪心策略。每个评估对手在留出预算上跑 4 × 250 个配对实验。面对固定长枪兵，混合训练的平均生命值比例差为 +0.325，纯自博弈为 +0.035。面对弱监督初始策略，分别为 −0.006 和 −0.002。这里没有一致优势。对照是在观察第一版表现后补入，留出预算仍是同一套兵种与计算公式，不能用来推断游戏内泛化。**四兵种版先保留直接查表，等加入真实转兵成本和延迟收益后，再检验多步学习的价值。**

经济端另外运行了 8 套开局，严格模式下都有警告，共 32 条。经典直城在模型时间 12:35 点击升城，有 1 条警告。侦察骑兵方案在 11:01 完成 3 名侦骑，有 4 条警告，未达到点击升城目标。空目标记录为 null。这些结果只做诊断，没有当作成功示范灌入兵种模型。

- [训练输入](../experiments/counters-v1/training.json)含聚合初值与交战矩阵。
- [策略和对照数据](../experiments/counters-v1/policy.json)含分数、留出预算收益与多种子统计。
- [开局模拟输出](../experiments/counters-v1/openings.json)保留目标和警告类别。

## 离线复现及导出

项目根目录运行。仅复训使用 Python 标准库，已在 Python 3.8.5 上验证。无游戏也可跑测试与复训。脚本默认把输出放入已忽略的 `build/`。

```powershell
python -m unittest discover -s tests -v
python tools/league.py --repeats 10
$game = 'D:\Steam\steamapps\common\AoE2DE'
python tools/generate.py --game $game
```

最后一步需要本机 DE。只生成 `build/AoeBotLab/resources/_common/ai/` 下的 3 对 `.ai`、`.per`，不会改动游戏安装。空的 `.ai` 是选择列表入口。生成器读取当前安装的加载清单，引用原有模块，在正常分支的生产逻辑之后加一段实验规则。依赖本地脚本版本，生成结果留在本机，不作为独立 AI 发布。

| 名称 | 城堡时代的额外行为 |
|---|---|
| ABTeacher | 每 15 游戏秒记录一次目标编号、敌情分类和 4 个生产意图变量，不额外训练单位 |
| ABPrior | 按初始化策略尝试额外训练一个单位 |
| ABStudent | 按混合训练的贪心策略尝试额外训练一个单位 |

本机中英文语言资源的编号 10786 和 11216 把“极难”对应到 Hardest，11365 把“极限”对应到 Extreme。早期生成器曾固定使用后者。现在默认生成 `DIFFICULTY-HARDEST` 附加规则。另测极限时显式指定 `--difficulty extreme`，使用独立实验目录。读取旧日志时不能推断难度，缺省记为 unknown。此变化只涉及本机研究入口，六人静态候选无需这两个条件。尚未采集任何实机教师决策。

附加规则以游戏原生事实查询目标敌人。四种精确单位中恰好一种已知数量至少 4 个才给出分类，其他情况标为 0。若无法 `can-train` 则放弃这次追加。它们没有自主研究升级或接管经济，不能保证原生脚本预留了资源。这与模拟器每轮购买一支完整部队存在差异。不能据此断言有完整玩家水平。

**待单机验证。** 先核对脚本加载、Goal 15841–15843、相对跳转、按兵种计数与实际下单。当前只检查入口引用、直接依赖中这些编号的字面冲突和基本格式。还应测试官方模块间接引用、条件展开后规则数量、原生可见性和训练命令竞争。训练时仅用一名 ABTeacher，单局日志分开保存。按 [AIREF 的 up-log-data 说明](https://airef.github.io/commands/commands-details.html#up-log-data)检查单机启动参数 `LOGSYSTEMS=AIScript VERBOSELOGGING`，退出游戏后读取日志。未改动本机启动参数。

日志转换只提取顺序完整、玩家和目标编号合法的 ABT1 数值记录。单一敌情且仅一项意图为真才用于学习，按出现次数对初始分加入 `log(1+次数)`。连续快照可能重复表达同一意图，不能当作独立下单。使用独立输出目录保存该轮，避免把动态实验和静态基线混在一起。

```powershell
python tools/generate.py --log $deLog --out build/native
python tools/league.py --intents build/native/native-intents.json --out build/native
python tools/generate.py --game $game --out build/native
```

### 从上游重建数据

下列为可选步骤，需 Git、Node 和 npm。使用新目录，固定两个上游版本。Chombat 只编译计算模块，不跑网站。经济端复用已有 Bun 1.3.5 和解析器依赖。没有 Bun 时也可跳过经济端，不影响兵种实验。

```powershell
git clone https://github.com/Crazybus/chombat.git build/chombat
git -C build/chombat checkout --detach 5a4a29534a190aa95f01a4bd237712d6c5b03e48
npm install --prefix build/compiler typescript@5.8.3 --ignore-scripts --no-audit --no-fund
node build/compiler/node_modules/typescript/bin/tsc --target es2020 --module commonjs --outDir build/kernel build/chombat/src/sim/CombatSim.ts build/chombat/src/data/units.ts build/chombat/src/data/patch_info.ts
python tools/league.py --game $game --kernel build/kernel --repeats 10

git clone https://github.com/wraitii/build-order-workbench.git build/workbench
git -C build/workbench checkout --detach d6da5f85a3be0cf9a38b0eb37d3d7ff3389eef86
npm install --prefix build/parser chevrotain@11.1.1 --ignore-scripts --no-audit --no-fund
Copy-Item -Recurse -LiteralPath build/parser/node_modules -Destination build/workbench/node_modules
python tools/openings.py build/workbench
```

`--kernel` 和 Workbench 路径仅指向自己审查过的本地代码。上游下载和编译与复训分开。商业游戏数据和第三方工程均不随本仓库分发。
