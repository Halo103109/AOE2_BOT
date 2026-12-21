# 升级未完成时怎样继续生产

[生产逻辑](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/settlement.py) · [局部回归](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_production_recovery.py) · [原整局测试](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_progression_match.py)

公开合成场景中，席位 2 无法建造马厩、房屋、磨坊和普通营地。在种子 19 下，旧版于第 1,588 秒进入城堡时代，开始时只剩 18 食物。补村民与存升代费用使兵营没能完成需要 160 食物、90 黄金的 `pikes` 研究。生产计划只尝试升级后的单位，错过可以按正常价格训练的长矛兵与弓兵。直到第 2,600 秒只产出了不消耗食物的冲车。

启用进阶计划后，`Decisions.available_tier` 沿升级关系回查前置已经满足的低阶单位，跳过禁用项。先把目标配额映射到现有兵线，再按在场和排队数量分配。若只在排队失败后换兵，未升级的目标永远显示缺额，在两条兵线均能生产时也会反复抢占队列。原有的预算、人口、时代、建筑空闲与训练时间检查继续生效。研究完成后再使用升级单位。未启用进阶计划的策略保持原有逻辑。

## 换边复验

沿用原测试的两席配置、劳力计划、1 Hz 和 2,600 秒上限，只改变种子和地图方向。对照来自 `207ce58`，修复来自 `f2c5195`。每行两个方向的结局、结束步数、玩家汇总、交付次数和拒单数均一致，故每个种子只展示一次。每局两席都有食物、木材、黄金和石料到账，无拒单、无对账错误。

| 种子 | 席位 2 矛兵线产量，旧版 → 修复 | 席位 1 骑士，旧版 → 修复 | 席位 2 骑士，旧版 → 修复 |
|---:|---:|---:|---:|
| 19 | 0 → 16 | 5 → 1 | 0 → 0 |
| 13 | 20 → 18 | 15 → 3 | 7 → 11 |
| 31 | 1 → 19 | 2 → 0 | 1 → 0 |
| 47 | 7 → 11 | 12 → 4 | 7 → 9 |
| 73 | 8 → 31 | 1 → 0 | 9 → 18 |

这项改动恢复了可执行的低阶生产路径，改变了兵种取舍。种子 31 和 73 的席位 1 全局没有训练骑士。种子 73 旧版在第 2,488 秒结束，修复后到达时限。这些结果不支持胜率提升的结论。后续对照不同策略时要固定同一版生产执行层。

```bash
python -E -S -B -m unittest sim.tests.test_progression_match.ProgressionMatchIntegrationTests.test_synthetic_disabled_scout_stable_house_combo_match sim.tests.test_production_recovery sim.tests.test_progression sim.tests.test_settlement -q
```
