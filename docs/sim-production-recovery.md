# 升级未研究时的兵种生产回退

对应测试：[sim/tests/test_production_recovery.py](../sim/tests/test_production_recovery.py)，原回归 `sim.tests.test_progression_match.ProgressionMatchIntegrationTests.test_synthetic_disabled_scout_stable_house_combo_match`。只用公开合成规则 `sim/standard.json` 及测试内 `_combo_rules()`。

## 现象

基准 `0116697` 下，席 2（`eagle_depot_combo`，禁用马厩、房屋、磨坊和采集营地）在 1588s 进入城堡时代。兵营之后一直空闲，到 2600s 都没有训练戟兵或矛兵（断言 `produced[2, pikeman] + produced[2, spearman] == 0`）。城堡时代兵种表是 `knight, crossbowman, pikeman, ram`：

- `pikeman` 需要 `pikes`（160 食物、90 金），`crossbowman` 需要 `crossbows`。席 2 食物长期不足，从 1836s 起又为帝王时代存资源，这两项升级始终研究不起。
- `Decisions.produce` 只尝试兵种表里的名字。名字被未研究的升级卡住时，`queue()` 直接失败，同一兵种线上已经能训练的 `spearman`、`archer` 不会被考虑。最后只训练了不耗食物的 `ram`。

## 修复

`sim/settlement.py:Decisions.queue_line`：仅在启用进阶模式时生效（旧版控制器逐字节不变）。兵种表里的单位因前置未完成而无法训练时，沿 `Tech.upgrades` 反向查找同一升级线上的前一级单位（例如 `pikeman → spearman`、`crossbowman → archer`），跳过被禁用的单位，再交给原有的 `queue()`。所以时代、前置、人口、空闲建筑和按真实价格扣费这些检查都照旧执行，不赠送资源，也不写死席位或种子。升级研究完成后，别名会把前一级单位映射回升级后的单位，于是直接训练升级后的单位。

旧工单 `aoe-sim-progress-production-r8b` 留下的未提交补丁（防守征兵、建造顺序预留、`requires_any` 农田补建）没有采纳。在本工作区复核时，该补丁让同一对局多跑约 36 s，超过测试的 30 s 上限，而且大幅改变了两席的整局行为，超出本单范围。

## 复现

```bash
python3 -m unittest sim.tests.test_progression_match.ProgressionMatchIntegrationTests.test_synthetic_disabled_scout_stable_house_combo_match
python3 -m unittest sim.tests.test_production_recovery
```

在种子 19 下修复后，席 2 训练 16 个矛兵、18 个弓兵、3 个冲车，城堡时代仍未研究 `pikes`。新测试有 2 项正例（按真实价格训练矛兵、整局只花观察到的库存），在基准代码上失败；另有 4 项负例（价格不足、已研究升级、禁用前一级单位、旧版控制器），在基准和修复后都通过。
