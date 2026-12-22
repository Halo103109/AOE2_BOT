# 巡逻、站位与开火的离线验证

[脚本入口](host-opening.md) · [模拟器 81078a4](https://github.com/Halo103109/AOE2_sim/tree/81078a43a7256872ecc2c2df863abb83dbd906a1) · [定向检查](../tools/host_posture_check.py) · [26 个对照](../experiments/teachers/host-posture.json) · [连续运行](../tools/host_posture_window.py)

**相同输入下，AB-Core 0.6.0 与 AB-NetK 0.7.5 都会明确禁止某些部队自动攻击。** 两包不列颠分支各有一处巡逻判断，满足条件时，原脚本在同一条规则里重复给出相同巡逻和姿态指令。邻接分支会用移动替代巡逻，仍然禁止自动攻击。这个选择在两包中都存在。不能由此认定上次实机里弩兵就是因此走进箭塔，详见[实机记录](net-075-battle.md)。

## 只换执行方式

固定一名本方弓兵和一名射程内敌方村民，局部脚本执行完继续推进 32 秒。比较同一提交上关闭与开启 `systems.posture` 的行为。准备好本地选区和指定规则的前置输入，未修改任何规则。表中序号按对应原包从 0 起算。

| 原包及规则 | 原规则动作 | 关闭模块时 | 开启模块时 |
| --- | --- | --- | --- |
| Core、K 2991 | 巡逻，禁攻 | 当作单程进攻移动，开火并造成伤害 | 走到远点再返回，未开火 |
| Core、K 2992 | 移动，禁攻 | 单程，未开火 | 单程，未开火 |
| Core、K 1871 | 防御 | 原地无动作 | 自动攻击，目标掉血 |
| Core、K 3023 | 原地，停止当前任务 | 原地无动作 | 未追击，目标掉血 |
| Core、K 3118 | 禁攻 | 不开火 | 不开火 |
| 同一 3118 后外加一次点杀 | 测试程序另给明确目标 | 命中 | 禁攻状态仍能命中 |
| 官方第二席 2442 | 重置部队并设主动 | 无姿态执行 | 从禁攻回到主动，命中 |

- 第 2991、2992 条对照仅把寄存器 411 从 4 改到 3，其他输入固定。未验证该寄存器在完整原局中的来源，不解释为附近敌人数。两条都使用百分之一格目标精度，观察远点和返程。重复下达同一目标只形成一份有效路径，编队形状仍未模拟。
- 先核实原规则实际触发，再查世界接单、己方回读、行程、武器冷却和目标掉血。外加点杀只用于验证指令优先级，不能当作原包自主选择。目标不会攻击，没有模拟箭塔、集火或救援。
- 官方脚本用第二席的加载条件和观察视角。开启模块时预先给弓兵设置禁攻。原规则重置后才允许自主射击。按兵种设置独立于本地选区。[AIREF 姿态说明](https://github.com/airef/airef.github.io/blob/master/js/commands.js#L21953)与[模拟实现和限制](https://github.com/Halo103109/AOE2_sim/blob/81078a43a7256872ecc2c2df863abb83dbd906a1/docs/script-host.md#自主攻击与两点巡逻)可对照。

## 整局执行检查

连续运行程序给两个脚本完整的每席观察。沿用七份可控畜群、独立集结、建筑驻留和原有经济辅助，脚本每秒一次，间隔执行管理器。比较姿态模块开关时两边同时切换。只收集规则命中、世界接单、按任务和姿态累计的作战单位 tick、武器冷却变化及常规经济统计。冷却变化不能单独作为击杀或伤害。记录自然终局、窗口未决和停止原因，不用来训练或估算提升。

```text
python -m tools.host_posture_check --sim <sim> --game <game> --releases build/releases --check
python -m tools.host_posture_window --sim <sim> --game <game> --releases build/releases --case k-official --seconds 4200
python -m unittest tests.test_host_posture_check
```

同地图对照在第二行增加 `--legacy`。另两种配对为 `core-immortal` 与 `rehoboam-official`。规则来源及身份差异沿用[样本清单](teacher-library.md)。不提供私有脚本，未向游戏模组写入任何改动。
