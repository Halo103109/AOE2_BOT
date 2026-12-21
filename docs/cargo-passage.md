# 跨岛运输、改派与资源对账

[跨岛运输测试](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_cargo_passage.py) · [经济系统](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/economy.py) · [交付路径](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/dropoff.py) · [赛后统计](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/accounting.md) · [跨岛舱单](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/crossings.md) · [会话恢复](sim-session-check.md)

用 [公开规则](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/reference.json) 和 [两岸场景](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/examples/coastal_landing.json) 验证运输。以下结果均来自离线模型。采集、下令、航行和交付走同一套 `Order` 与 `World.step()` 接口。游戏中的实际靠岸范围、等待时间和船只碰撞仍待校准。

## 一艘船的六种结局

3 号与 9 号结盟，对阵 7 号。3 号的村民在西岛农田采到 4 食物，带货登船。运输船到达海峡中段后，保存进度并从同一快照运行六个分支。

| 接下来的命令或事件 | 验证结果 |
|---|---|
| 登岸后采浆果 | 先前的 4 食物和新采的 6 食物合计交付 10。换地点时部分工时清零，舱单记 1 人跨岛 |
| 7 号用两艘战舰击沉运输船 | 船和乘员同时阵亡，人口减 2。4 食物记为在途损失，库存不扣第二次 |
| 在深水卸载并指挥船内村民 | 卸载失败，村民仍在船上，4 食物仍在途。乘员不能独立行动 |
| 下船后移动、待命并建造房屋 | 建房扣 25 木，人口上限增加 5，4 食物仍在身上。继续采集后交付 10 食物 |
| 途中西岛农田被摧毁 | 田中余量 171 单列为损失。带走的食物保留。原站点失效，改采浆果后仍能交付 |
| 登岸后改采黄金 | 先送回原有 4 食物，再采集并交付 10 金 |

另测了带木村民在没有伐木场时上岸的情况。未交货时有 1 名返程工人滞留。新建营地再派采金，先交 4 木，后交 10 金。分叉、存取与逐席回放都检查了另一名队友的指令、库存、人口和视野。

## 修复后的边界检查

| 最小场景 | 修复前 | 当前检查 |
|---|---|---|
| 西岛仓库近、东岛仓库远 | 带木村民在东岛上岸后选了西岛仓库，第 58 拍停住 | [陆地交货](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_ground_delivery.py)按本席所知路线选可到达的仓库，绕不开水道时使用同岛仓库 |
| 伐木场隔一格水道 | 第 115 拍直接交付 10 木 | 交付前检查局部地形，无法到达时保留 10 木并等待。新仓库建成或路线改变后重试 |
| 只有对岸的仓库 | 全图有同类仓库，滞留人数误报为 0 | [终局统计](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_stranded_access.py)按席位、资源、介质与通路判断。其他队友的仓库不计入。短时拥堵与地形阻隔分别报告 |
| 船在 `(12.25, 5.5)`，村民从 `(8.5, 5.5)` 出发 | 第 12 拍停在内陆并取消登船 | [靠岸测试](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_board_approach.py)检查村民继续接近合法岸格。没有可达岸格时不得隔障登船 |
| 航行与沉没 | 乘员位置仍在登船点 | [随船位置](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_carried_positions.py)检查本方观察值、嵌套载具和阵亡事件，登船前所在岛屿保留在舱单证据中 |

装卸和造船还受[码头相邻水格](sim-dock-blockade.md)约束。控制器只收到本席可见的命令回执，裁判依据事件和物理通路做赛后对账。不要把赛后可见的隐藏信息作为控制器输入。

从项目根目录运行下列命令可以复核上述五组测试。

```bash
python3 -E -S -B -m unittest sim.tests.test_cargo_passage sim.tests.test_ground_delivery sim.tests.test_stranded_access sim.tests.test_board_approach sim.tests.test_carried_positions -q
```
