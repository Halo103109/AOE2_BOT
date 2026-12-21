# 《帝国时代 II：决定版》原生 AI 能力边界

研究对象是 Windows 决定版的普通随机地图和私人联机。目标覆盖单挑、组队、不对称对战与自由混战。核心只安装静态模组，不依赖第三台电脑、Python、外部模型或定制地图。本文区分官方说明、社区观察、本机静态证据和待测设计。没有启动游戏，没有验证实际帧率、联机稳定性或对极难 AI 的胜率。

**项目内离线验证**　[生产 PPO](xs-core.md) 已通过 PER 与 XS 对照，[模仿网络](xs-neural-study.md) 有独立的数值验证。两者的静态检查都不能证明当前游戏的加载、调用时序或联机表现。

**建议把决策放在游戏里。** 用 `.per` 读取事实、调度任务和下令，用少量 XS 对当前 AI 的数据做评分、关系更新和几何计算。先用原生经济和军事控制，局部任务再用 DUC（Direct Unit Control，直接单位控制）。服务器训练和模型聊天独立于对局。先验证单个 AI 能应对多个敌人，再验证多个 AI 的决策和执行相互独立。

## 1. 官方 AI 实际怎样分工

在本机安装中，`resources/_common/drs/gamedata_x2/PromiDE.per2` 是可读的加载入口。它按模式、难度等条件加载 `ai/Promisory` 下的脚本，并引用 `xs/ailib/Geometry.xs`、`xs/ailib/GoalArrayOps.xs`。本机可执行文件版本为 `101.103.57257.0`，Steam BuildID 为 `26272505`。这两项与官网补丁编号是不同标识。

| 本机静态统计 | 数量 | 对项目的意义 |
|---|---:|---|
| 可达的不同 `.per` 依赖文件 | 25 | 可按经济、侦察、军事、外交分模块 |
| `defrule` / `up-jump-rule` | 7,766 / 1,888 | 需要能跳过当前无关的规则段 |
| `build` / `train` / `research` | 127 / 170 / 604 | 原生指令可承担大部分生产操作 |
| `up-find-local` / `up-find-remote` | 893 / 559 | 可以选择己方单位和其他玩家的目标 |
| `up-target-point` / `up-target-objects` | 448 / 180 | 有按地点、按对象两种下令方式 |
| `up-allied-goal` / `taunt-detected` | 71 / 450 | 队友脚本协作与数字口令有现成用例 |
| `xs-script-call` | 24 | 包括 16 处角度旋转、2 处数组排序调用 |

可复查 `init.per` 的排序、`scoutcontrol.per` 的方向计算、`resign.per` 的聊天文本匹配。统计由 [audit_ai.py](../tools/audit_ai.py) 生成，仅读取本地文件、输出计数。命令示例适用于 Windows，传入自己的安装目录。

```powershell
python tools/audit_ai.py "D:\Steam\steamapps\common\AoE2DE"
```

计数合并条件分支，每个文件只计一次，去掉行注释和字符串内的伪命令。不能据此推算单局装载规则数、每轮执行次数、剩余容量或耗时。脚本只追踪该入口的字面量 `load` 与直接 `include`，不分发游戏脚本。

**复用边界。** 自定义 AI 可以使用引擎的采集分配、选址、寻路、训练队列、攻击编组等能力。未找到让自定义脚本直接接管官方极难 AI 全部运营再按需覆写的公开接口。开局顺序、何时补房、资源预算、出兵比例、升时代、目标选择、遇袭恢复仍要由项目实现。官方文件中有对应的专门模块。不要把“能下达训练命令”当成“已获得极难水平的经济运营”。

## 2. 引擎能力和约束

### 2.1 规则、状态与调度

`.ai` 负责让角色出现在选择列表，使用同名 `.per` 作为入口，多个角色可以加载同一套规则。每个角色入口只需选择人格配置。[AI 文件说明](https://aoeaidatabase.pythonanywhere.com/how_to)及[规则命令介绍](https://airef.github.io/resources/articles/intro-to-commands.html)。

| 能力 | 已知范围与出处 | 写脚本时的后果 |
|---|---|---|
| 普通 Goal | [官方 125283](https://www.ageofempires.com/news/age-of-empires-ii-definitive-edition-update-preview-125283/)把 512 扩到 16,000。社区给出编号 1–16,000、值为有符号 32 位整数 | 社区旧正文仍有 512 的说法。高编号与 XS 互通需单测，先用低编号联调 |
| 规则 | [社区限制表](https://airef.github.io/resources/articles/data-limits.html)列 10,000 条，每条 DE 至多 32 个元素，包括逻辑操作 | 生成器要按实际启用的分支计算。不可直接将六套完整策略复制进一个入口 |
| 字面量和文件 | 同一限制表给出数字 `defconst` 范围 −32,768 至 32,767，行长 255 字符，嵌套 `load` 深度 10 | 避免大整数常量和深层嵌套。中文编码、截断按目标版本测 |
| 战略参数 SN | 社区列编号 0–511。许多编号直接改变引擎行为 | 使用有名称的参数调节经济、侦察和攻击。普通变量放 Goal，不占用保留编号 |
| 定时器 | 1–100，[按游戏秒运行](https://airef.github.io/commands/commands-details.html#enable-timer)，[触发后须重设或禁用](https://airef.github.io/commands/commands-details.html#timer-triggered) | 规则扫描频率、游戏秒和现实秒是三件事。不承诺 0.2 秒稳定微操 |
| 多字段操作 | 点占连续 2 个 Goal，[搜索状态](https://airef.github.io/commands/commands-details.html#up-get-search-state)占 4 个，部分扩展命令不能用前 40 个 | 为点、搜索结果预留独立连续区间，从 41 以后开始，避免覆盖人格变量 |
| 控制流 | [相对跳转](https://airef.github.io/commands/commands-details.html#up-jump-rule)、规则 ID、间接 Goal、整数运算 | 条件加载会改变偏移。先展开分支再生成跳转，所有循环设置步数上限 |

除官方明确项外，数值来自社区参考，按设计预算使用，不能视作每次更新都验证过的引擎保证。尤其不要把规则容量当成每轮可执行的预算。

### 2.2 具备哪些感知和操作能力

| 子系统 | 可用的原生命令 | 能做到什么，哪里要补逻辑 |
|---|---|---|
| 经济 | [采集比例](https://airef.github.io/strategic-numbers/sn-details.html#sn-food-gatherer-percentage)、`up-retask-gatherers`、`set-escrow-percentage`、`release-escrow` | 调工种、预留资源。比例是期望值，需追踪缺口、闲置、资源枯竭和建造抢占 |
| 建造 | `can-build`、`build`、[选址参数](https://airef.github.io/commands/commands-details.html#up-set-placement-data)、`up-pending-placement` | 设置选址偏好和发起建造。检查地基、完工、超时和换址。下一任务开始前恢复临时选址参数 |
| 文明适配 | `civ-selected`、[unit-available](https://airef.github.io/commands/commands-details.html#unit-available)、[can-train](https://airef.github.io/commands/commands-details.html#can-train)、`research-available`、`can-research` | 静态科技树判断长期潜力，运行时核查当前时代与前置条件，最后检查钱、人口和队列。缺粮不能推断该文明没有骑兵 |
| 情报 | [基于已见信息的计数](https://airef.github.io/commands/commands-details.html#players-unit-type-count)、[最近一次威胁](https://airef.github.io/commands/commands-details.html#up-get-threat-data)、`up-projectile-detected` | 可以估计敌人兵种构成、响应来袭。最近一次威胁不能还原整场战斗，不应据此断定某位玩家从未援助 |
| 地图 | `up-point-explored`、`up-get-point-terrain`、`up-get-point-zone`、[路径距离](https://airef.github.io/commands/commands-details.html#up-get-path-distance) | 可对候选据点做可达性检查。路径距离 65535 表示不可达，不能当作有限距离。只对已探索位置取地形 |
| 军事 | [attack-now](https://airef.github.io/commands/commands-details.html#attack-now)、`up-set-offense-priority`、DUC、[排除兵种](https://airef.github.io/commands/commands-details.html#fe-exclude-from-attack-group) | 让引擎组织主力，少数小队手控。按兵种排除会影响同类单位，不能独占某一支小队 |
| 外交 | `stance-toward`、`players-stance`、[set-stance](https://airef.github.io/commands/commands-details.html#set-stance)、`tribute-to-player`、`players-tribute-memory`、`up-find-player-flare` | 可实现提议、进贡、求援、停战。检查锁队和双向外交状态。承诺、欠款及违约由脚本记账，不能强迫对方履约 |

### 2.3 DUC 能微操到什么程度

一个可行的侦察骑兵袭矿流程如下。参见 [DUC 教程](https://airef.github.io/resources/articles/enmipho-intro-to-duc.html)和[命令库](https://airef.github.io/commands/commands-index.html)。

1. 用 `up-full-reset-search` 清理前一任务的过滤和结果。查找本方闲置骑兵，保留少量 ID 或用 `up-create-group` 建组。
2. 设定 `sn-focus-player-number`，限定矿区距离，搜索该玩家的村民。读取目标坐标、生命值等，按距离和威胁筛选。
3. 用 [up-target-objects](https://airef.github.io/commands/commands-details.html#up-target-objects) 指定目标，或用 [up-target-point](https://airef.github.io/commands/commands-details.html#up-target-point) 撤至集合点。前者的默认动作相当于右键，后者的默认动作按移动处理。
4. 下一轮复核目标、单位归属和伤亡。目标失效时清空任务或重选。社区记录 [按 ID 选目标失败时可能保留原目标](https://airef.github.io/commands/commands-details.html#up-set-target-by-id)，[官方 185872](https://www.ageofempires.com/news/age-of-empires-ii-definitive-edition-update-185872/) 也修复过相关错误，故必须检查成功条件。

**工作集限制。** 社区记录本方搜索列表最多 240 个对象，远端 40 个，[单个搜索组](https://airef.github.io/commands/commands-details.html#up-create-group)最多 40 个。它们限制一次操作的集合，不限整局能管理的单位数。列表满时记录“至少找到这么多”，按区域、玩家和兵种分批，去重后再估算兵力。不要在满表后把第 41 个未返回目标记成不存在。

**争抢控制。** 原生防御系统、攻击组和 DUC 可能同时给单位下令。设“归属任务、截止时间、撤退条件”，优先处理本土生存，其次履约小队，再分配普通进攻。脚本内部的归属标记无法阻止引擎抢回单位，需要用“下令后是否靠近目标”验证。优先测试斥候、残血撤退和小队绕后，最后才做全军逐单位集火。

## 3. XS 的角色与边界

[官方 87863](https://www.ageofempires.com/news/age-of-empires-ii-definitive-edition-update-87863/)明确支持 AI 从 `.per` 通过 `include` 加载 XS，调用 `xs-script-call`，读写 Goal、SN 和文件。[XS 语言指南](https://ugc.aoe2.rocks/general/xs/programmer/)列出函数、循环、数组和向量。用这些可以实现自定义评分、固定大小的历史表和小规模搜索。没有找到可据以保证某规模 XS 数组、递归深度或每轮指令数的官方性能上限。

| 上下文 | 本项目的使用方式 |
|---|---|
| AI 内嵌 XS | 按 [AIREF](https://airef.github.io/commands/commands-details.html#xs-script-call) 用无参函数作为入口。通过 `xsGetGoal`、`xsSetGoal` 传整数。拼写错误可能静默无效，使用版本和回执检测 |
| XS 自主规则 | [社区 AI 实践](https://airef.github.io/resources/articles/xs-for-tournaments.html)提示 XS 全局变量按 AI 分开，而独立 XS 规则可能不按 AI 分开调度。统一由每位 AI 的 `.per` 调用，数组初始化一次并循环复用 |
| 地图和剧情 XS | [官方 XS 参考](https://www.forgottenempires.net/age-of-empires-ii-definitive-edition/xs-scripting-in-age-of-empires-ii-definitive-edition)针对随机地图与触发器。即便存在 `xsTaskUnits`、`xsBuildUnit` 等函数，也需单独验证 AI 上下文、成本、归属和同步。核心走 `.per` 标准命令 |
| 外部程序 | 未找到静态 AI 脚本直接发 HTTP 请求、加载 Python 或调用大模型的公开接口。可选伴侣单独研究，不纳入核心启动流程 |

注意 [XS 函数表](https://ugc.aoe2.rocks/general/xs/functions/functions/)里 `xsGetAiScriptGoal` 返回布尔值，和这里使用的整数 `xsGetGoal` 不可互换。

### 最小接口实验

以下是待实机验证的探针，供独立测试 AI 使用。它只验证传值与回执，不加载官方 AI 或改变单位。将这一对文件分别放到测试模组的 `resources/_common/ai/Probe.per` 和 `resources/_common/xs/Aoe2BotProbe.xs`，并在前者旁放同名空文件 `Probe.ai`。固定输入 73 应得到 74，第二个角色换用 31 应得到 32。通过 AI 调试器检查本 AI 的 Goal 101。

```lisp
(include "Aoe2BotProbe.xs")
(defrule
    (true)
=>
    (set-goal 100 73)
    (set-goal 101 -1)
    (xs-script-call "botProbe")
    (disable-self)
)
```

```cpp
void botProbe() {
    xsSetGoal(101, xsGetGoal(100) + 1);
}
```

故意把调用名拼错作为对照，观察是否停在 −1。然后再测试 512、513、15999 和 16000 处的单个 Goal，记录是否能双向传值。高编号实验与基础探针分开装载。正式实现让每个请求携带递增序号，先清回执，XS 写完结果后再写同序号。无回执走纯规则策略。若缺少文件导致脚本加载直接失败，运行时回退无效，需要构建单独不含 `include` 的纯 `.per` 版本。

## 4. 多人对局的情报、承诺与记忆

### 公平视野

- [up-find-remote](https://airef.github.io/commands/commands-details.html#up-find-remote) 的社区描述允许查到已见建筑、最近约 5 秒见过的非盟友单位，以及己方和盟友对象。**搜索命中不等于此刻可见。** “已探索”同样不能证明有当前视野。以本机版本校准这个窗口。
- [官方 185872](https://www.ageofempires.com/news/age-of-empires-ii-definitive-edition-update-185872/)说明 `xsUnsyncIsUnitVisible` 仅对本地玩家有效。不能用房主视野代替任意 AI 的视野。也不应从 `xsGetPlayerUnitIds` 遍历敌方全部单位，或读敌方库存、使用 `cc-players-unit-type-count` 获取未侦察情报。
- 建立输入白名单。己方状态、已收到的外交事件和可验证的侦察记录分别标记来源。失去视野后仅保留最后获准观测的坐标、时间和可信度，禁止通过旧 ID 刷新位置。无法证明可见时仅做区域搜索决策，不精确追击。未开共享视野时不读取盟友对象作为侦察来源。
- 实测时让敌方移动单位先处于黑区，再进入视野，再消失并转弯。在 0、2、5、10 游戏秒比较搜索命中和坐标，同时让房主能看到、部分 AI 看不到。若返回了不该知道的转弯位置，该字段退出精确定位。若无法建立可靠的当前视野判定，严格等同真人视野的微操仍是未解决项。

### 信息隔离和聊天

| 机制 | 可以使用 | 必须防止 |
|---|---|---|
| 普通 Goal 与 XS 状态 | 每名 AI 维护自己对其他在场玩家的信任、威胁、交情、承诺和时间戳 | [up-allied-goal](https://airef.github.io/commands/commands-details.html#up-allied-goal) 可检查盟友 AI 的普通 Goal。项目只读取约定的协作字段。逻辑隔离不提供安全保密 |
| [shared-goal](https://airef.github.io/commands/commands-details.html#shared-goal) | 另有 256 个全局共享槽 | 敌对 AI 也能读写。混战默认不使用，尤其禁止存储秘密计划、私人关系和目标位置 |
| [数字口令](https://airef.github.io/commands/commands-details.html#taunt-detected) | 可检测 1–255 的数字前缀，结合发送者、信号和方向明确的外交状态实现“求援 / 接受 / 拒绝” | 处理后 `acknowledge-taunt`，设置冷却与过期时间。重复触发、赠礼与收到援助是不同事件 |
| [up-store-player-chat](https://airef.github.io/commands/commands-details.html#up-store-player-chat) + [up-compare-text](https://airef.github.io/commands/commands-details.html#up-compare-text) | 有限关键词互动。官方脚本中能找到 `gg` 匹配 | 社区记录只保存末词，依赖房主聊天历史，缓冲区由 AI 共用。不能推断无空格中文、对象频道和连续消息能可靠解析。未经频道验证不用于私人外交 |
| `chat-to-player`、`chat-to-all` | 预设回应、主动提议，按人物和事件选择台词 | 不能从发送指令推导出已接收或对方同意。自由文本、语义理解与实际游戏内收发分别验收 |

**跨局要分三件事。** 局内状态、读档恢复、下一局重识别玩家需要分别测试。[官方 87863](https://www.ageofempires.com/news/age-of-empires-ii-definitive-edition-update-87863/)提到跨局存储，以及文件打开前要用 `xsSetContextPlayer` 设置玩家、关闭前重置为 −1。[185872](https://www.ageofempires.com/news/age-of-empires-ii-definitive-edition-update-185872/)修过读档重置 XS 全局状态的问题。社区[函数表的文件章节](https://ugc.aoe2.rocks/general/xs/functions/functions/)警告，地图或剧情 XS 多人读入不同内容有失步风险。AI 专属上下文的命名、覆盖和隔离不能据此推断。没有稳定身份时宁可重置关系，不以槽位、颜色或同名作为同一个人的证据。

**原生联机与扩展。** [UGC 指南](https://ugc.aoe2.rocks/general/xs/programmer/)描述 AI 的 XS 在房主端分别执行。核心不自行广播每条单位指令。[188329](https://www.ageofempires.com/news/age-of-empires-ii-definitive-edition-update-188329/)新增的 `xsSendNetData` 面向玩家间同步，单次 256 字节、每位玩家每秒最多 4 次。它不直接连接外部模型，也不能假定每个 AI 各有独立发送额度或可用同一回调。将外部动态文件、联机同步和录像重放作为独立试验。

## 5. 算法选型

下表是基于前述接口的工程判断。规模为首轮实验起点，尚无实机性能数据。

| 算法 | 纯 `.per` | 加入 XS | 推荐部署和取舍 |
|---|---|---|---|
| 有限状态机、优先级规则 | 强。Goal 存状态，定时器、条件控制迁移 | 可集中复杂判断 | 首版执行层。每个任务有成功、失败、超时和中断出口 |
| 多目标效用 AI | 整数加权、阈值、有限候选取最大 | 数组遍历、归一化、非线性惩罚和解释分 | 首版决策层。由人格改变权重和约束 |
| 行为树 | 离线展开顺序、选择、条件和当前节点 | 用数组保存节点状态 | 适合战术执行。只展开固定子树，避免每轮从头执行所有动作 |
| 分层任务网络 HTN | 把常用计划预编译成阶段表 | 运行时在少数候选方法间选择，限制展开深度 | 首版只做固定计划模板与失败分支，不同时维护通用行为树和 HTN 两套解释器 |
| 资源预算、开局和兵种克制 | 预留资源、配比、直接查表 | 计算未来支出缺口、对敌方已见兵种加权 | 优先。经济空转会掩盖高层策略的差异 |
| 关系、情绪和对手建模 | 计数、阈值、分段衰减 | 每位对手一行，按时间更新信任和威胁 | 优先。缺失情报标作未知，先验和实测分开，不能凭空知道对手意图 |
| 影响力地图 | 少数地点和距离比较 | 稀疏据点表或粗格网，按事件局部更新 | 从基地、金矿、路口、集结点做起。热度只能来自合法观测 |
| 路线搜索 | 比较候选点路径距离 | 在已知据点图上做有界 Dijkstra 或 A* | 宏观选路线，实际寻路交给引擎。避开逐兵逐格重算 |
| 局部微操 | DUC 过滤、排序、集火、撤退 | 计算方向、威胁、伤害分配 | 先控制少量小队，验证防守系统抢控、寻路和重复下令 |
| 短期预测、GOAP、蒙特卡洛树搜索 | 少量预设分支比较 | 可做限定步数的简化状态推演 | 未找到复制整局状态、快进、回滚的 AI 脚本接口。不能依赖真实引擎在线推演大量分支 |
| 进化算法、强化学习 | 可以执行离线生成的规则、查表策略 | 可试小型线性策略或浅层决策树 | 训练与对局分离。离线搜索参数，冻结人格底线和公平约束，静态发布后重新测 |
| 自由聊天、大模型 | 台词、数字命令、有限关键词 | 可构造上下文摘要 | 仅作可选伴侣。即便模型可调用，完整收发、身份和频道仍是独立问题 |

可参考 [AgeScript](https://github.com/01010100b/AgeScript) 的多阶段编译思路，将角色配置、能力表和计划模板编译为脚本。[AlphaScripter](https://github.com/mboop127/AlphaScripter) 展示了进化 `.per` 的思路，但其 README 描述的训练环境是 AoC UserPatch 1.5，不能据此承诺 DE 已有成熟的无人值守训练平台。

### 5.1 让人格确实改变选择

假设敌方金矿已侦察、盟友请求救援、只能分配一支机动队。先过滤违反人物硬约束、无法到达或没有可用兵力的方案。以下只演示**可权衡的承诺**，数值为假设的相对效用，不能解释成胜率。

| 方案 | 预估战局收益 B | 对已接受承诺的贡献 C | 机动战偏好 M |
|---|---:|---:|---:|
| 正面解围 | 40 | 100 | 10 |
| 袭矿牵制 | 70 | 20 | 100 |

用整数公式 `U = 10 × B + 履约权重 × C + 机动权重 × M`。当袭矿无法实际牵制敌军时，C 应降为 0。

| 人物与权重（履约，机动） | 有承诺时，解围 / 袭矿 | 无承诺时，解围 / 袭矿 | 预期变化 |
|---|---:|---:|---|
| 萨拉丁（8，1） | 1210 / 960 | 410 / 800 | 有约时放弃更大的战局收益，亲自解围 |
| 成吉思汗（2，4） | 640 / 1140 | 440 / 1100 | 两次均选袭矿，有约时仍需检查牵制是否成功 |

无承诺时 C 归零。若盟约明确要求派兵到场且人物绝不背约，袭矿不能满足该硬条件，应在评分前排除。记录被排除的方案、各项得分、下达命令、抵达和实际战果。只在任务到期、条件显著变化或新方案明显更好时切换，以免军队在两地间反复折返。

换文明时先把“机动袭扰”映射为速度、对经济单位威胁、成本和可用数量，再从该文明合法兵种中选取。前置科技暂缺时可以等待或用替代兵种。若没有能脱离敌军的小队，改为侦察或伏击。这样同一名将的意图可辨，具体兵种随文明变。

### 5.2 不必用满 16,000 个 Goal

一种可测试的低编号分配如下。首版仅依靠 41–508 的 468 个槽，避免高编号互通成为前置依赖。每个 AI 使用相同布局，值各自维护。

| 编号 | 容量 | 示例内容 |
|---|---:|---|
| 41–80 | 40 | 观测版本、请求序号、回执、决策和理由 |
| 81–144 | 64 | 按 8 个位置预留存储，每个位置 8 字段。只更新实际参与者，跳过自身和空槽。记录态度、信任、威胁、承诺、截止、援助、违约与更新时间 |
| 145–208 | 64 | 8 个候选行动 × 8 字段 |
| 209–336 | 128 | 16 个已知据点 × 8 字段，含坐标、来源、时间和风险 |
| 337–400 | 64 | 8 个小队 × 8 字段，组号、任务、目标、期限、撤退条件等 |
| 401–508 | 108 | 临时点对、DUC 搜索状态、经济预算和调试值 |

该布局与前述独立探针分开使用。普通关系表只记录摘要，详细事件历史可采用 XS 定长环形数组。组号和对象 ID 分开，重选前检查死亡、转化和目标失效。

### 5.3 不同 AI 数量下的计算预算

以每个 AI 评估 8 个行动、每个行动 8 项特征为例，每轮共 64 × AI 数量个加权项。以六个 AI 的压力测试为例，共 384 个加权项。16 个据点与 24 条敌情朴素配对需要 2,304 次比较，若改成 64 × 64 格网逐格配对则需要 589,824 次，是前者的 256 倍。以上只比较运算规模，不能换算成毫秒。引擎查询、寻路、发令和日志的代价另测。

- 规则扫描时只检查紧急事件和到期任务。正常战术每 1–2 游戏秒处理一批，战略每 5–10 游戏秒或发生背盟、基地受袭时重新打分。按玩家编号错开批次。以上为实验起点。
- 先按区域过滤，后取详细数据。仅对评分前两名做昂贵的路径查询。相同目标、命令和编队未变时避免重复下令。没有命中时记录缺失值。
- 用 [up-get-precise-time](https://airef.github.io/commands/commands-details.html#up-get-precise-time) 测模块和整个规则轮次。计时仅用于观察，不以真实耗时决定游戏动作。计时的起止点要覆盖提前退出路径，先测空脚本和日志开销。
- [社区性能表](https://airef.github.io/resources/articles/command-performance.html)包含早期环境测量和 20 毫秒经验值。不能把它当作当前机器每位 AI 的可用额度。[官方 185872](https://www.ageofempires.com/news/age-of-empires-ii-definitive-edition-update-185872/)提到后期减少规则执行量，也说明静态规则数和实际负荷要分开看。

## 6. 按风险排序的实机验证

| 顺序 | 试验和对照 | 通过条件与失败时的处理 |
|---|---|---|
| 1. 分发与隔离 | 纯 PER、PER 加 XS 两套。先单机，再两位真人开房，比较仅房主安装和双方预装。大厅等待至少 5 分钟，再跑 30 分钟，互换房主复测 | 无掉线、失步和串值，记录构建号及模组版本。[旧版 133431 曾有传输故障报告](https://forums.ageofempires.com/t/ai-mods-in-xs-per-format-cause-player-disconnection/271414)，并不证明现在仍存在。失败先保留可运行的纯 PER 版 |
| 2. 公平与感知 | 依第 4 节做黑区、脱离视野、共享视野开关实验。安排超过 40 个目标，验证满表、分批和去重 | 不依据隐藏信息改变决策。不能确认的字段禁用，不能把截断计数当全量 |
| 3. 决策与执行 | 固定文明、兵力、地图和情报，交叉改变人物与承诺，加入目标死亡、家中受袭和路线被堵，再换文明 | 得分与预期相符，部队实际移动，任务能失败退出。记录重发次数、折返、到达时间和各方案损失 |
| 4. 交互与记忆 | 先数字口令后多词、中文、私聊、两人同时发言。分别测试读档、重开、换位置、换房主、同名玩家 | 不错认发送人、不重复承诺、不泄露私人消息。不能确认身份时仅启用局内记忆 |
| 5. 性能 | 单机 1、3、6 个自定义 AI，固定其余位置作为对照。联机两人六 AI，分别关掉 XS 评分、地图更新和 DUC，覆盖后期团战 | 记录每轮及每模块耗时中位数、P95、P99、最大值、实际游戏秒 / 现实秒、下令与超时数。先优化负载最高的模块 |
| 6. 强度 | 同一地图池、种子、资源、人口和游戏版本，镜像文明、交换出生位，分别对战官方极限（Extreme）。陆地、海战、水陆混合各自验收 | 每个组合报告胜负、超时、样本量和置信区间，同种子配对分析。另测城镇中心闲置、卡人口、升时代、首波到达。组队与混战分开评估履约率、人物盲辨和胜负 |

**优先做一个能判断架构是否成立的小局面。** 两名将、一个救援口令、两个可选目标、一支可撤回的小队。先验证纯 PER 能执行，再让 XS 接管评分，比较结果。若混合脚本分发失败，整数公式可以直接落回 PER。若行动成功但赢不了极限 AI，接下来分开评估经济和微操，不要靠降低守信权重掩盖执行缺陷。

### 资料核对说明

命令链接指向 AIREF 的命令详情，另核对了[参考库固定版本](https://github.com/airef/airef.github.io/blob/2ebcdc2cabd8a21a0abaee9f0c8960e3aa2492ac/js/commands.js)。其中包含旧版 UserPatch 行为，存在版本差异时以对应 DE 官方补丁和本机对照实验为准。未将公开测试预览中的新函数视为稳定版依赖。
