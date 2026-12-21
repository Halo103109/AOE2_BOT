# 第一批模仿训练前的策略复核

2026-12-21 · [技能编号](imitation-skills.md) · [训练输入分层](teacher-visibility-economy.md) · [对手登记](native-opponents.md)

**可作为训练起点的是具体动作及其适用条件。不能把整套保守规则当成最优教师。** 下表来自离线模拟，分别对照经济收益、击杀、承伤、闲置与制海时间。镜像局验证左右是否一致，不能给独立样本数翻倍。没有新增实机对战。

| 技能 | 观测结果 | 示范取舍 |
|---|---|---|
| E03 / E04 补建交付点 | 8 组地图各比较不建、立即建、延后建。立即建有 2 组持续回本、1 组短暂回本、3 组未回本、2 组用木材换矿石。 | 比较**总交付变化减建造成本**。交换木材和矿时另记估值敏感性。 |
| L02–L04 避枪与骚扰 | 8 组整局控制对照中，保护组少损失 9 名骑兵，少受防御建筑 371 点、枪兵 127 点伤害，同时少打出 433 点伤害。全都在时限结束。 | 单独衡量安全撤出、重新接敌和打击经济。 |
| L03 停追 | 6 场景 × 2 种子 × 两侧位置，共 24 组。原策略击杀 36 名工人、损失 22 名骑士。保护组击杀 16 名工人，骑士无阵亡，8 组未接敌。全撤退组击杀和死亡均为零。 | 原策略及全撤退均作对照。4 个空城镇中心场景都出现误避让。保留雾中无法确认驻军的局面。 |
| B01–B03 攻城 | 在市场和军营之间选目标时，改动使市场伤害从 1,143 降到 0，军事建筑伤害从 0 升到 1,016。另一个 480 秒整局片段中，原策略 4 辆冲车全损，改动后全部存活，但对建筑的伤害从 3,200 降到 381，累积等待从 60 升到 700 车秒。 | 目标选择可以借鉴，等待护卫需要限制。不同局面分别计算损失、到场和有效拆除。 |
| N02–N04 岸堡与封港 | 有岸堡的两种子双向对照中，盲追与集结各 4 局。平均岸堡伤害 275 对 35，平均岸堡击沉 3 艘对 0 艘。攻击方单独控制航道均值 5.125 对 139.25 秒。仍有 2 局发生封港。 | 只接管己方机动作战舰艇。保留主动出港与集结后争夺航道的检查。 |

## 两座没收到资源的矿场

先按[本机工种配置](sim-work.md)准备规则与开局文件。在 `coast_112`、种子 17、4,200 秒、每刻采样的 2 对 1 对局里，25 座完工营地中只有两座采矿场始终没有交付，都是该席第一座。启用观察前后世界状态相同，换边核对通过。

- 席位 2 的矿场附近有 53 次交付，合计 513 单位，全部到了更近的城镇中心。
- 席位 3 的矿场附近有 41 次交给城镇中心，共 408 单位，另有 1 次交给聚落，共 9 单位。实际选择的交付点每次都更近。

这只能解释该局交付去向。若要判断省下木材是否更好，需要同起点分别运行几种选择。[营地对账](sim-unused-camps.md)用的是公开标准规则，和这里的本机工种配置分开统计。[营地回本对照](sim-camp-payback.md)和[补建示范](apprentice-camp-teacher.md)使用公开合成规则，不能据此给游戏设统一距离阈值。

## 复验方式

在 BOT 根目录使用已初始化的固定模拟器。前五条命令使用公开规则。第六条使用本机工种配置。显式指定的报告文件需选新路径。

```powershell
python -m tools.sim_camp_payback
python -m tools.sim_town_guard --seed 0 13 --mirror --tactics
python -m tools.sim_safe_pursuit --mode all --seed 17 --json
python -m tools.sim_siege_orders --seed 17 --mirrored --json
python -m tools.sim_fleet_control --seeds 41,53 --variants baseline,no_fort --mirror --compact
python -m tools.sim_unused_camps --cases coast_112 --seeds 17 --seconds 4200 --sample-ticks 1 --mirror --verify-parity --include-used-camps --rules build/sim-data/work-v1/match.rules.json --openings build/sim-data/work-v1/combined.json
```

追击小场景使用命令行种子，8 组整局使用固定种子 1、2，含开放地形、海岸及非对称组队。攻城整局数字取种子 17，正向和镜像复验相同。种子 41 两组对建筑的伤害都为 0，不能从单例推算总体收益。舰队 16 局（含无堡对照）摘要为 `3f4afc8a3cc4fee52e9b024efcf028d4b2565552b959a96bcc8c4b9a722e6be8`，命令拒绝数为 0。更多条件见[停追](sim-town-guard.md)、[骑兵绕枪](sim-safe-pursuit.md)、[冲车](sim-siege-orders.md)与[海岸舰队](sim-fleet-control.md)。

## 教师来源和旧模型复现

- 本机官方脚本目录与已固定的 Build 188329 清单一致。用 [PER 兼容检查](../tools/per_readiness.py) 单条解析所有分支，7,766 条里 39 条能通过本项目解释器的语法检查。多文件依赖、XS 和未支持语句仍阻止原版在本地解释器下完整运行。自研 AB-Control 0.5.6 的 756 条规则全部通过该检查。两者都不能据此判定实际对局表现。
- [骑兵策略复查](../training/tactical_clone/replay_check.py)对 `tactical-clone-study-01` 与 `tactical-clone-notebook-01` 的同一批 531 条历史训练输入逐条比对。动作差异 0，评分差异 0。这里检验了保存与恢复的一致性，未新增训练或留出样本。
- 新样本只给学生本席能观察的[特征](sim-visible-features.md)和[合法动作](apprentice-intents.md)。[经济配额](apprentice-quota.md)只能推导弱标签。断开教师后用[配对评估](sim-policy-pair.md)检验行动效果，再根据[弱项条件](apprentice-weakness.md)决定是否适合强化。
