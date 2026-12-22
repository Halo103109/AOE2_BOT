# 官方脚本接受盟友指令后能建墙和换门吗

[回到宿主验证](host-opening.md) · [冻结结果](../experiments/teachers/host-walls.json) · [场景复查](../tools/host_wall_check.py)

**在限定的三人场景里可以。** 围墙规划仍使用近似服务。这里验证收到输入、读取资源、向工人发令、扣费、建成、换门与受阻时保留原墙。尚未评估自动围城的路线质量、Rehoboam 能否识别龟壳或某一版教师的围墙对局强度。

## 试验边界

[矩形占地 6f03900](https://github.com/Halo103109/AOE2_sim/tree/6f0390060afbdbbc24e7455321c3c3d7d7c500c4) 和[围墙版本 ebbde7e](https://github.com/Halo103109/AOE2_sim/tree/ebbde7ed35f3ac9c7645d97004438d37dba06394)。从匹配摘要的本地数据目录给工作规则补充横向石门与木门的占地、等级、成本、装甲和工期。未改游戏文件或历史工作规则。指令语义参照 [AI Scripting Reference](https://airef.github.io/) 中的 `taunt-detected`、`enable-wall-placement`、`build-wall` 与 `build-gate`。

本机官方脚本按三席、第一席电脑、另两席人工、其中第三席为盟友的配置展开。初始中心位于平地中央。预设封建时代、一个工人、两个上游寄存器与门型参数。除关闭规划的对照外，单独执行第 27 条中的外圈启用动作。然后每半秒只运行第 5342、5343 条原规则，包括全部条件。按席位构造条件编译后规则号会变化，单挑下它们在第 5306、5307 条。测试先查找指令和邻接关系，不把单挑的地址套到组队局。

敌方在第 1 tick 发出 55 号指令，盟友在第 3 tick 发出同号指令。除表中改变的条件外其余保持一致。门完工即停止，未完工样本观察 240 tick。没有真人在线，没有对外发送消息。

| 输入变化 | 成功订单 | 实际支出 | 完工情况 |
| --- | --- | --- | --- |
| 默认石门 | 4 墙、1 门 | 50 石 | 第 227 tick，113.5 秒 |
| 参数 304 选木门 | 4 墙、1 门 | 20 石、30 木 | 第 147 tick，73.5 秒 |
| 石料仅够四段墙 | 4 墙 | 20 石 | 原墙全部保留 |
| 只有敌方发令 | 无 | 0 | 无施工 |
| 无人发令 | 无 | 0 | 无施工 |
| 未启用围墙 | 无 | 0 | 无施工 |
| 全部石料已预留 | 无 | 0 | 无施工 |

成功的两组都在第 3、24、45 和 65 tick 开始四段墙，第 87 tick 发出换门令。实扣费用和完工时刻取自世界账本。工点采用两层八边形近似，每次请求派一个工人建一处。开局墙、外方墙、缺口和资源不足的情况由独立模拟器测试覆盖。另用自写规则验证盟友发送后可明确确认、敌方同号指令不会一起消失。

## 静态检查与复现

复核[早期六种配置的 15 个席位](host-opening.md#每席条件编译与静态检查)，仅允许四个墙门命令从缺口表消失。程序摘要、规则和调用统计均未变。余下的未解析符号是官方 `VerifyLoad`，不会给它伪造返回值。静态检查不加载围墙场景，不推断执行等价性。

```powershell
py -3.11 -B -E -S -X utf8 -m tools.host_wall_check --sim ../AOE2_sim --game "D:/Steam/steamapps/common/AoE2DE" --check
py -3.11 -B -E -S -X utf8 -m tools.host_preflight_check --sim ../AOE2_sim --releases build/releases --game "D:/Steam/steamapps/common/AoE2DE" --check --after-walls
```
