# 独立模拟器 0.6.10 的使用边界

[独立仓库验收记录](https://github.com/Halo103109/AOE2_sim/blob/eeb684a7a3c7be5d7b9498f06872a566036da0f7/docs/improvements.md) · [战斗参数](https://github.com/Halo103109/AOE2_sim/blob/eeb684a7a3c7be5d7b9498f06872a566036da0f7/sim/combat.md) · [实机观察](native-core-060-results.md)

0.6.10 在普通对局与指定战斗中支持可选的攻击前摇、装填、飞行、瞄准、范围伤害、齐射和动态光环。保持旧子模块和训练分区不变。旧战斗模仿数据生成计划的摘要为 `c27f636516e88a1d10ae6602a0d594a337d499ddd8e0303578818d8ffee8cbf5`，沿用当时的规则。其 420 个场景组没有掷矛手、火枪手或手推炮的专门样本。

在本机生成[游戏目录](sim-catalog.md)后，运行 `python -m tools.sim_combat_profile` 和 `python -m tools.sim_combat_profile --check`。独立仓库运行时同时指定生成的规则和系统文件。两份文件保存在本机，仓库只存[生成摘要](../experiments/catalog/combat-v1.json)。188329 版中纳入 120 个攻击者，59 个可换算出正前摇，45 个显式为零，16 个缺少时长。弹道学、扳指和攻城武器需结合具体条目检查。散射和误中参数仍是近似值。自动提取没有覆盖全部文明的光环条件。

[同次出手的方向比较](../experiments/catalog/directions-v1.json)由[检查器](../tools/sim_direction_audit.py)汇总。弓兵、掷矛手和火枪手分别向骑士射击，在三种距离和三种仿真频率下各取 32 个种子。每次发射后比较静止、前后移和左右横移。864 组中旧配置没有出现随方向变化的判定，新配置有 729 组出现差异。分叉共享发射和随机数，不能视为独立样本。这项试验只验证方向会影响结果。真实命中率、变向、海上攻城和光环边界另需实机校准。首场改进项暂存，当前优先进行 PER 与 XS 的实机联调。
