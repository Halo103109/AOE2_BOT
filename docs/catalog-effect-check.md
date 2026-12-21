# 规则目录效果映射合成核对说明

对应测试：[test_catalog_effect_roundtrip.py](../tests/test_catalog_effect_roundtrip.py) · 相关实现：[sim_catalog_effects.py](../tools/sim_catalog_effects.py)、[sim_catalog.py](../tools/sim_catalog.py)、[civilizations.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/civilizations.py)

本说明记录完全离线的合成 cache 片段如何串联 `catalog.convert` -> `catalog.validate` -> `Rules.from_dict` -> `derive`，将映射后的实际派生数值与手算结果核对，不依赖本机 `build/` 目录或游戏安装。

## 核对维度与手算对照

| 维度 | 合成输入与契约路径 | 手算对照结论 |
|---|---|---|
| 不同资源序（黄金与石料） | DAT 序 `sim_data.RESOURCES = (food, wood, stone, gold)`；模拟序 `sim.rules.RESOURCES = (food, wood, gold, stone)`；单位属性 `PRICES` 中 `105=gold`、`106=stone`；科技 `op=101` 中 `resource=2` 为 `stone`、`resource=3` 为 `gold`；矿工任务 `input=2` 为 `stone`、`input=3` 为 `gold` | 单位四资源成本、科技单资源/全资源折扣、交换 `input=2/3` 异常拒绝均按预期落到正确的 `cost[2]`（金）与 `cost[3]`（石） |
| 成本/攻防/属性修正 | `translate` + `passive` + `civ_research` -> `Effect.changes` -> `damage` | 主攻击与基础护甲（类别 `3`/`4`）同步更新到成对向量 `attacks`/`armors`，附加伤害与非基础护甲类别保持原值；`hp`/`capacity`/`cost` 采用 `floor(x + 0.5)` 半入取整；征兵（`tid=315`）按 `round(1/amount, 6)` 缩放移动单位训练时间而不改建筑工期 |
| 采集科技与农田供给 | `worker_rate`（含被动 `300`/`385` 与 7 项林矿科技）、手推车/手拉车（`213`/`249`）、三项农田科技（`12`/`13`/`14`） | 同一资源两性别村民校验后只乘一次；被动与研究倍率连乘；农田供给累加为 `175 + 75 + 125 + 175 = 550` 且忽略同效果内其他命令；非采集单位忽略 `capacity` 修正 |
| 建筑时代差额 | `age_forms` -> 时代科技 `effects` -> 逐代 `derive` | 覆盖密集时代形态（含 `head_id` 负工期差额 `-10`）、稀疏时代形态（跳过时代沿用前代形态）以及时代科技附带单位属性加成；文明被动倍率与时代增量按先倍率后增量叠加 |
| 升级替换与文明特例 | `upgrades`（直连、影子科技、多转换、`BUILDING_UPGRADES`）、`civilizations`（`replacements`、`free_housing`、`FORM_IDS`） | 多段升级链经 `resolve` 收敛至最终形态；多转换科技在部分目标被禁用时仅保留可用分支，全部目标缺失时自动禁用；建筑替代在未研究任何科技时即生效；研究顺序不影响最终属性与别名 |

## 离线边界与注意点

- **非现网覆盖**：合成测试仅验证离线映射与派生契约，不替代本机 Build 缓存校验或实机数值标定。
- **已知契约语义（手算需对齐）**：
  1. 单个 `Effect` 同时包含同一属性的 `add` 与 `multiply` 时，`Effect.changes` 固定按 `base * scale + inc` 计算；同一效果内多次成本乘法会先合并系数再一次性取整，跨效果则逐步半入取整。
  2. 文明被动 `effects` 先于时代科技执行，因此文明对建筑生命的乘法倍率不会作用于后续时代差额增量。
  3. `age_forms` 与 `Effect.changes` 仅同步更新 `armors` 中已存在的 `3`/`4` 两类基础护甲；若起始时代形态原本缺少类别 `3` 或 `4` 且后续时代才新增，派生后标量 `armor`/`shield` 会变化但不会向 `armors` 向量补插缺失键（真实建筑通常两类均已存在）。
