# 普通对局的农田、采集点与缺木恢复

[普通对局控制器](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/settlement.py) 只读本席 `View`、公开地形、规则和开局方案。这个示例供离线排查经济停顿。实机效率、与官方极限的胜率以及静态脚本是否具备相同行为仍需独立验证。

## 原因和处理

旧策略按时代权重分了多少人采粮，却把所有采粮者派往同一个最近的资源点。它还要等已知陆地总食物低于 170 才提议开田。因此三块各剩 175 粮的田足以阻止新田，实际却只能容纳三名农民。换成限制一人一田的核心后，重复命令会被明确拒绝。

- 每次观察用己方建筑的 `resource_id` 关联田与资源点。保留已有采集任务和携货归仓。转去避难的人原占的田，要在下一次观察确认释放后才交给别人。
- 自然矿、林、食物与鱼点按余量可供的运输趟数和每点人数上限分配，已在途的人先完成交付。采集点迁移后，按实际在采的自然资源点补营地。各点只用已知余量，迷雾中的旧记录可能过期。
- 以时代权重和现有劳动力估计还需要几个采粮位置。计算时计入在建和重种中的田。如果有缺口，先补被毁的直接前置建筑，优先重种空田，再找新田位置。已付款的工程中断后派人续建，避免再次付款。
- 缺木期间为下个经济工程留出木材，临时增加伐木人手。在途木材会影响是否预留，但下单只能花已入库的库存。造价、耗时、产量、田名和前置建筑按规则或开局方案读取。无已知可采资源且无法支付时，多余工人仍会空闲。

[开局配置](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/openings.json) 的可选 `economy` 取正整数，旧方案可省略整个对象。

| 参数 | 默认 | 影响 |
|---|---:|---|
| `workers_per_site` | 8 | 每个陆地自然资源点的新分配上限 |
| `fishers_per_site` | 3 | 每个水上食物点的新分配上限 |
| `recovery_woodcutters` | 3 | 有采粮位置缺口且缺木时，优先安排的伐木人数，仍受空余位置和可用人手约束 |

这些数值是控制器的启发式参数。单田只能一人同时采集由核心执行。高估安全性、路线堵塞、敌军切断交付或全部投放点被毁仍可能让经济停顿。

## 第三轮普通对局

[参考档](../experiments/matches/reference-03.json)和[城堡时代基础档](../experiments/matches/castle-03.json)各 8 局，已按原始日志复核。四类对局中的 8 对镜像终局相同，8 局超时均未判胜。常规开局能在采完天然食物后扩田及补种，参考档海岸的原方向两家分别新造 10、12 块田和重种 14、9 次。补种次数按完工计算，在建不计。

发现两个需要单独检查的问题。参考档有 3 对的事件和双方统计不同，首个分歧都是新兵或驻军的出口，发生时旁边有 2×2 可行走农田。覆盖档海岸两局中，己方旧田被毁后都出现了 7 次 `field_busy`，调工器把无视野的旧田误作自然资源。这批数据用来追查回归，不当作公平对战或训练集。

## 定向复算

使用[测试场景](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_settlement.py)中的 20 名村民、3 块田、帝王时代、参考规则、2 Hz 和 3 秒决策间隔。下面是没有来袭敌人的 240 秒机制检查，表内只统计已完工和已入库的数值。三组均无拒令。

| 初始条件 | 第一次决策中的采集分配 | 新田 | 重种 | 入库粮 | 入库木 |
|---|---|---:|---:|---:|---:|
| 每田余 175 粮，库存 1200 木 | 三田各 1 人 | 19 | 0 | 760 | 0 |
| 三田已空，库存 1200 木 | 先派 1 人重种 | 17 | 3 | 680 | 0 |
| 三田已空，库存 35 木，仅有一处 500 木林地 | 8 人伐木 | 3 | 3 | 150 | 420 |

可在仓库根目录用 Python 3.11 及标准库复算。

```python
from sim.tests.test_settlement import homestead
from sim.run import run

for options in ({}, {"remaining": 0}, {"remaining": 0, "timber": 500, "wood": 35}):
    world, policy = homestead(**options)
    result = run(world, {3: policy}, interval=3, until=240)
    row = result["players"]["3"]
    print(row["built"], row["renewed"], row["totals"]["delivered"], result["events"].get("rejected", 0))
```

运行以下检查覆盖分田、空田归仓、续建、伐木恢复、不同田名和价格、渔船、镜像及营地转移。

```powershell
py -3.11 -m unittest sim.tests.test_settlement sim.tests.test_fields sim.tests.test_match sim.tests.test_symmetry sim.tests.test_economy -v
```
