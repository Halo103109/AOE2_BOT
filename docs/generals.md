# 两位名将的静态离线候选 0.5

[下载三名指挥官的 ZIP](../candidates/AOE2_BOT-Commanders.zip) · [下载单机诊断包](../candidates/AOE2_BOT-Commanders-Probe.zip) · [援救实验](rescue-results.md) · [0.6 实测清单](playtest.md)

**当前状态为脚本候选。** 上述文件由本项目生成，包含配套的空白 `.ai` 标识和 ASCII `.per`。不需 Python、网络、外部模型、XS 或官方 AI 模块。没有安装、上传到模组平台或在游戏里启动。请先按单机测试清单检查本机是否识别脚本。不能据此认定已能打赢官方极难。

## 如何与他们相处

| AI 名称 | 在同一场景的倾向 |
|---|---|
| AB-Khan | 成吉思汗会避开有多名枪兵的对手，袭击新发现的村民。承诺和进贡都有用，但他可能为了战机明确背约 |
| AB-Saladin | 萨拉丁留出更多兵力保护盟友。信守救援承诺，对曾经主动翻脸的敌人更记仇 |
| AB-Control | 无人格对照。仍支持求援和进贡，不主动许诺，也没有复仇加分 |

选择文明和将领互相独立。普通陆地开局，先尝试可用骑士的文明。也可以换成没有骑士的文明观察编队替代。两位真人同队挑战一名 AI 时不要求补齐座位。没有盟友时省略承诺和援救。阵营和存活名单每次重新检查，不能查看敌方彼此的结盟状态。

若与 AI 互为盟友，可以通过游戏内数字消息试用以下信号。选择接收消息的盟友，数字放在消息开头。群发可能同时触发多个 AI。脚本只有短英文事件台词。游戏客户端是否能正确发送和识别这几个数字还要验证。

| 输入 | 拟定响应 |
|---|---|
| `231` | 请求对方为未来四分钟的一次求援作出承诺。收到回复才算他同意。关系刚破裂、承诺仍有效或处于冷却时不重复承诺 |
| `232` 和地图标记 | 向同一位 AI 求援并告知位置，顺序可换。请求持续 35 秒，位置记录持续 25 秒，建议紧接着发送。无约也可求援 |
| `233` | 取消本人的待处理请求和约定。已经发出的行军命令不会被召回 |
| 进贡食物 | 累计收到至少 100 食物时增加一级信任，清除该笔记录。上限两级，最后一次增长后六分钟消退 |

两个 AI 同盟时会尝试向电脑盟友发出一次 231 请求。城堡时代以后本城遇袭，可以向盟友发 232 和自己的城镇中心标记，间隔至少三分钟。背叛判断只看曾经双向结盟的对方是否直接改为敌对。仇怨保持五分钟，自己仍视其为盟友时不会向它发起攻击。脚本不会主动改外交。跨局不沿用旧关系。

## 脚本如何派兵

每 15 游戏秒更新作战决定，短效消息和标记在规则扫描时接收。[已训练的生产策略](field.md)按阵营和可用性分派。军事目标优先考虑已经看见村民、最近对我发动过攻击的敌人。记住敌方经济目标和三名以上同类型枪兵的报告 75 秒，最近攻击 90 秒，原目标获得最多 60 秒的留任加分。平分时按从自己之后开始的槽号顺序。侦察记录指向整个玩家，不等同于村民身边有守卫。

编队至少有三名同类兵，至多六名，选择后至少还留三个军事人口。优先骑士，其次弩手、长枪兵、普通枪兵、弓箭手、精锐掷矛手、掷矛手。直接命令以地图点发出巡逻，随后冷却 90 秒。本城遇袭时暂停远征。支援目标须来自同一名双向盟友，距己方城镇中心估算不超过 96 格。袭扰指向当前视野内刚搜索到的村民位置，既不保证是金矿也不保证目标停留原地。没有直接任务和待处理求援时，可委托引擎管理普通进攻。

[原生命令参考](https://github.com/airef/airef.github.io/blob/2ebcdc2cabd8a21a0abaee9f0c8960e3aa2492ac/js/commands.js)和[UP 扩展沿革](https://airef.github.io/tables/up-patch-notes.html)用于核对接口。信号依赖 [taunt-detected](https://airef.github.io/commands/commands-details.html#taunt-detected) 与 [acknowledge-taunt](https://airef.github.io/commands/commands-details.html#acknowledge-taunt)。位置按具体槽位读 [up-find-player-flare](https://airef.github.io/commands/commands-details.html#up-find-player-flare)。侦察用 [up-find-remote](https://airef.github.io/commands/commands-details.html#up-find-remote) 搜索，再检查 [up-point-explored](https://airef.github.io/commands/commands-details.html#up-point-explored) 的当前可见值。编队用 [up-find-local](https://airef.github.io/commands/commands-details.html#up-find-local)、[up-get-search-state](https://airef.github.io/commands/commands-details.html#up-get-search-state) 和 [up-target-point](https://airef.github.io/commands/commands-details.html#up-target-point)。最近的攻击记录使用 [up-get-threat-data](https://airef.github.io/commands/commands-details.html#up-get-threat-data)，经过时间按毫秒比较。

## 验证与复现

每名将领 778 条规则、206 个 Goal，单条最多 23 项条件和动作。对照为 730 条规则。每个 AI 各有独立的目标变量区，坐标连续占两个、搜索状态连续占四个。对每个原生席位单独分配外交字段，既不使用共享 XS 状态，也不通讯传递私人分数。

[随机检查](../experiments/commanders-v1/validation.json)每份脚本分别执行 4,096 组两轮输入。用另一份独立判定函数逐项检查选敌、求援优先级、人数、兵种、坐标、失约与实际发令。三份诊断副本的日志逐项与普通版本比对。它们能证明指定输入下的脚本逻辑，并未证明游戏会接受或完成命令。个别兵种可能正在驻扎、特定文明会有替代单位，攻击组也可能重新分配兵力。

```powershell
py -3.11 -m tools.generals
py -3.11 -m training.general_check
py -3.11 -m training.rescue_eval
py -3.11 -m unittest discover -s tests -q
```

训练与验证使用 Python 3.11、NumPy。生成器输出在 `build` 下。普通版 ZIP 的 SHA-256 为 `8108756ee98664ccdca65c18b421738738a833e250c0700dc8566b3b73281b0d`。诊断包仅用于单机，避免混杂多个发言方的日志。
