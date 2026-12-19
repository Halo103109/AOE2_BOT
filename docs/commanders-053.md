# 六位名将的静态候选包 0.5.3

[普通包](../candidates/AOE2_BOT-Commanders-053.zip) · [单机诊断包](../candidates/AOE2_BOT-Commanders-053-Probe.zip) · [行动辨识与承诺代价](roster-results.md) · [实机清单](playtest.md)

这两个 ZIP 都是离线实验候选。游戏尚未启动验证，能否加载、是否按预期收发信号、联机是否同步和对官方极难的实力都未知。每份包独立包含六位名将和一个无人格对照。只选需要的 AI，人数和队伍由房间决定。核心只用 ASCII `.per` 和同名空白 `.ai`。无需模型、服务器、Python、XS 或官方 AI 脚本。

## 选谁出战

| 下拉名称 | 行动线索 |
|---|---|
| AB-Khan | 成吉思汗偏爱抓住落单工人，愿意为机会背约，遇到枪兵会考虑换目标 |
| AB-Saladin | 萨拉丁为盟友留兵，遇到背叛更记仇。履约可以打断常规决策时钟 |
| AB-Richard | 理查不为落单工人拆散主力。没有求援牵制时，十名士兵便可向有驻军的敌人发起常规进攻 |
| AB-SunTzu | 孙武避开枪兵警戒的工地。没有可袭扰的薄弱处时，空旷与设防方向分别等到 18 和 23 人再请求主力出击 |
| AB-Sundiata | 松迪亚塔从最近一次本镇报警算起重整 60 秒，安全后仍可救人。食物支援的信任加分是常规值的三倍 |
| AB-Pachacuti | 帕查库特克朝远处目标推进时，先向当前能看见的中途位置派巡逻队，再考虑深入 |
| AB-Control | 与名将共用经济和生产策略。会比较求援与进攻机会，不接受承诺，没有仇怨加分 |

人物为玩法创作。共用[升城与动员](muster-results.md)、[按人数和受袭切换生产](waves-results.md)及[求援时钟](relay-results.md)。本局中每名指挥官按原生槽位独立保存关系、侦察、威胁和承诺。相同 AI 可有多个独立副本。跨局没有记忆。自由聊天未接入。当前不替玩家改外交立场。两人组队对一名 AI 时只要三个席位；没有盟友就不触发盟友救援。

## 求援约定

向互为盟友的将领发送 `231` 请求四分钟内的一次援助。遇袭时向同一人发 `232` 并标记地点。`233` 取消。双方用[同一套信号](generals.md)。只认一位盟友的近期呼叫与位置，距离上限 96 格。要能选出至少三名同类士兵并留守三人，家中受袭时不会派兵。萨拉丁、松迪亚塔和帕查库特克能提前响应有约的求援。已下达命令、抵达和救到人分开计算，指挥官只会报告发令。数字输入和英文反馈仍待实机核实。

## 帕查库特克如何推进

工地目标必须当前可见。超过 24 格时用 [up-lerp-tiles](https://airef.github.io/commands/commands-details.html#up-lerp-tiles) 向目标取 12 格，再用 [up-bound-point](https://airef.github.io/commands/commands-details.html#up-bound-point) 校正边界。仅在中间点[当前可见](https://airef.github.io/commands/commands-details.html#up-point-explored)时先巡逻到那里。否则沿用对当前可见工地的直接命令。发令后给该敌人保存 180 秒记录。冷却后如落点仍在原方向四格内，下一次可以直接向工地推进。换敌、方向变化、目标死亡或改为非敌人都不能套用旧路线。登记依据是发出命令，没有凭空假定已到达、占领或建成据点。近似测试用最近整数取整，仍待核对游戏取整、路径和原生攻击组干预。

## 离线验收

- [九类共享房间](../experiments/commanders-v1/verification-053.json)各 128 次。2 至 8 名参与者随机交换槽位，包含两名外部输入对一名 AI、人机混编、不对称三队、全员敌对和满房两队。共 36,736 次脚本扫描。所有 AI 使用独立解释器。数字消息与位置分开发送，累计 1,408 次报警、1,664 次派援，其中 640 次在常规轮次之间。一次呼救可能有多位回应者。外部输入模拟真人，未运行游戏网络。
- 另用同一批 2,048 个随机关系状态逐人核对普通与诊断版的指令、坐标和记忆，读回 14,336 份常规日志。七名指挥官各经历 4,608 步两敌来袭的生产回归检查。所有出兵、升级和等待均与按实际选敌计算的预期生产策略一致。
- [归档清单](../experiments/commanders-v1/package-053.json)与 [独立解析结果](../experiments/commanders-v1/parser-053.json)绑定两份 ZIP。使用[固定版本的外部解析器](https://github.com/joerollman/aoe2-ai-parser/tree/3dfa2583b7c2ec36b85ccb421ebd0abe9ff276ba)检查 14 个入口，零报错、零警告。每个入口有 752 至 1,020 条规则。尚未量过满房时的游戏帧率。0.5.2 的三人普通与日志脚本保持逐字节一致。
- 诊断包名称加 Log，仍按 [ABP6](playtest.md) 读出。帕查库特克的 `mission=1` 包括中途巡逻，必须结合实际位置判断。单机测试一次只开一位诊断将领。安装与回退见[实机清单](playtest.md)。不要将两个版本解压在同一个目录中。

| 归档 | SHA-256 |
|---|---|
| 普通 | `d357a01c7d98413daa5e11a2f81996a0f7e061b6c000d94a531cc5ef482cc20e` |
| 诊断 | `381180b01cf75ab0f5f34b5b0ecd775d486ffa357e3ba2df1142e2ab19fce93b` |

## 复验

```powershell
py -3.11 -m tools.package_roster
py -3.11 -m training.roster_eval
py -3.11 -m training.roster_check
py -3.11 -m unittest discover -s tests -q
```

验收会核对随仓库保存的外部解析摘要。若重新生成的脚本变化，需用项目工具 `tools.check_static` 重做 [0.5.2 所示独立解析](commanders-052.md)，将文件名改为 053，输出到 `experiments/commanders-v1/parser-053.json`。
