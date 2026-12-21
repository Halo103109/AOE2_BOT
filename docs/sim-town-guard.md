# 可见火力保护与短步城镇中心避火控制（TownGuard）

[控制模块](../tools/sim_town_guard.py) · [离线测试](../tests/test_sim_town_guard.py) · [战术场景](../tools/sim_tactics.py) · [模拟器](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/README.md)

**仅为离线模拟对照，不代表实机胜率或游戏内强度。** 本文记录基于本仓 `sim` 与 `tools.sim_tactics` 的独立可插拔短步控制包装器 `TownGuard`，在同一模拟执行器（`sim.run.run(..., interval=0.5)`）与同一基础控制器（`Raider` 或 `tools.sim_tactics` 守方控制器）下，单独比较无保护、可见火力保护与全程撤退三组规则在互相冲突条件下的表现与代价。

当原目标不可攻击或落入火力区时，优先改选模拟规则允许攻击的安全目标。海岸场景中近战骑士不能转而追逐船只。没有合适目标时退回集结点或原地警戒。

## 信息边界与有界记忆

- **唯一输入**：`TownGuard(base, rules, ...)` 仅接收当前己方 `sim.View` 与公开静态 `Rules.types`，不读取 `World`、隐藏坐标、未来步、敌方订单、敌方驻军数（`Contact` 不暴露敌方 `capacity_used`）或场景标签。
- **有界历史记忆**：
  - `prev_hp`：仅保留当前存活己方近战单位上一拍血量，每步按当前存活集合裁剪。
  - `hazards`：隐蔽火力临时危险点列表 `(pos, expire_tick)`，每步清除过期项（默认 `hazard_s=25.0s`）并截断至 `max_hazards=8`。
  - `retreating` / `regroup_since`：当前撤退集合与安全集合区连续驻留起点，仅覆盖存活己方单位。
  - `triggers`：最近触发记录，同样截断至 `max_hazards=8`。
- **控制逻辑（跨条件无配置切换）**：
  1. **可见/记忆火力建筑**：从 `(*view.visible, *view.memory)` 读取已竣工且有攻击力的敌方建筑（如 `town_center`、`tower`、`castle`），按与 `sim.combat.separation` 一致的盒/圆边缘距 `edge_gap <= reach + buffer` 判定危险区。
  2. **隐蔽火力首次受损**：若近战单位掉血超过当前视野内非建筑敌人（按公开 `Spec` 射程、移速、装填估算）可解释的伤害上限，立即在当前坐标记入有界 `hazards` 并触发全队早撤。
  3. **外围安全目标与绕行**：目标本身在危险区内时，优先改打危险区外的可见工人/非建筑目标；目标安全但直连路径穿过已知火力区时，采用对称切线/肩点 `_detour` 绕开火力区。
  4. **早撤、重新集结与再袭扰**：无安全目标或单位处于火力区内/遭受隐蔽火力时撤回安全集结点，全员安全抵达并稳定 `regroup_s=1.0s` 后解除撤退锁，后续若有外围安全目标即可重新出击，避免一次性锁死在集结点。

## 同一控制器跨六类冲突条件对照

全部 6 组冲突条件共用同一套未改参数的 `TownGuard`，在 `tools.sim_tactics.Lane`（`64x48` 平地、`hz=4`、`interval=0.5s`、`limit_s=35s`）上从同一初始快照 `world.fork()` 派生 `raw`、`guard`、`retreat` 三条对照臂。下表为内置参考档（`rules=f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4`）、种子 `0..5` 与双向镜像（`reverse=False/True`）共 **72 组配对快照 / 216 局** 的汇总（`digest=eaeb422a9da964fef598087fe93d4a7e6734092eb8bbe64e5467b185b27fe220`，72/72 组镜像完全一致，拒单数全为 `0`）：

| 条件（各 12 组） | 控制器 | 拒单 | 击杀工人 | 骑士阵亡 | 伤工人 | 骑士受损 | TC 伤害 | 全程未交战 | 漏杀（较 raw） | 漏伤（较 raw） | 完成集结 | 撤后再袭扰 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `outer_safe` 远处安全工人 | `raw` | 0 | 12 | 12 | 300 | 1740 | 1740 | 0 | 0 | 0 | 0 | 0 |
| | `guard` | 0 | 12 | 0 | 300 | 0 | 0 | 0 | 0 | 0 | 12 | 0 |
| | `retreat` | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 12 | 300 | 0 | 0 |
| `near_bait` 近处诱饵 | `raw` | 0 | 12 | 24 | 300 | 2400 | 2400 | 0 | 0 | 0 | 0 | 0 |
| | `guard` | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 12 | 300 | 12 | 0 |
| | `retreat` | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 12 | 300 | 0 | 0 |
| `hidden_fire` 隐蔽火力首伤 | `raw` | 0 | 24 | 24 | 600 | 2400 | 2400 | 0 | 0 | 0 | 0 | 0 |
| | `guard` | 0 | 0 | 0 | 80 | 360 | 360 | 4 | 24 | 520 | 12 | 12 |
| | `retreat` | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 24 | 600 | 0 | 0 |
| `no_defense` 无防御反例 | `raw` | 0 | 24 | 0 | 600 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| | `guard` | 0 | 24 | 0 | 600 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| | `retreat` | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 24 | 600 | 0 | 0 |
| `empty_tc` 空驻军反例（保留失败） | `raw` | 0 | 12 | 0 | 300 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| | `guard` | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 12 | 300 | 12 | 0 |
| | `retreat` | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 12 | 300 | 0 | 0 |
| `re_harass` 已撤出重新袭扰 | `raw` | 0 | 24 | 6 | 600 | 1290 | 1290 | 0 | 0 | 0 | 0 | 0 |
| | `guard` | 0 | 12 | 0 | 300 | 0 | 0 | 0 | 12 | 300 | 12 | 12 |
| | `retreat` | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 24 | 600 | 0 | 0 |

关键边界验证（已写入单测）：
- `hidden_fire` 与 `no_defense` 第 0 拍 `View` 完全相同；首次触发 `unseen_fire` 前 `guard` 下达的命令序列逐拍一致，且触发时刻 `view.visible` 与 `view.memory` 均不含敌方城镇中心。
- `near_bait` 与 `empty_tc` 第 0 拍 `View` 完全相同，`guard` 全程下达完全一致的命令，不偷看隐藏驻军数。

## 直接接入 `tools.sim_tactics`（`forward_tc`）对照

在 `tools.sim_tactics.setup(Tactic("forward_tc", "early", active=True/False, limit_s=95, hz=4))` 推进至第 `54s`（敌方前置/本土城镇中心已实际竣工并完成 8 人驻军）后，向守方追加 2 名骑士并用同一 `TownGuard` 包装 `Raider(..., base=bots[1])`（种子 0、正反镜像完全一致，拒单全为 `0`）：

| `forward_tc` 条件 | 控制器 | 击杀工人 | 骑士阵亡 | 伤工人 | TC 伤害 | 说明 |
|---|---|---:|---:|---:|---:|---|
| `active=True`（前置 TC 挡路） | `raw` | 2 | 0 | 50 | 45 | 直线穿过前置 TC 火力区，吃到 45 点箭伤 |
| | `guard` | 2 | 0 | 50 | 0 | 绕开前置 TC 火力区侧袭敌方后方安全工人，0 伤双杀 |
| `active=False`（无前置 TC，敌本土 TC 有驻军） | `raw` | 2 | 1 | 50 | 115 | 冲进敌方本土 TC 射程，阵亡 1 骑士、吃 115 箭伤 |
| | `guard` | 0 | 0 | 0 | 0 | 见敌本土 TC 后主动脱离，保住全部骑士但放弃高危击杀 |

## 保留的失败项与已知局限

1. **空驻军城镇中心误撤（`empty_tc`，12/12 保留为 `false_caution_unobservable_empty_tc`）**：因为 `View` 不可观测敌方建筑是否驻军，`TownGuard` 对可见且竣工的敌方城镇中心一律按潜在满射程威胁处理，导致放弃本可无损击杀的工人（漏杀 12/12，全程未交战 12/12）。这是部分可观测边界下的真实代价，未通过读隐藏状态或特判规避。
2. **隐蔽火力有界 TTL 到期后的二次试探**：`hidden_fire` 中 `hazard_s=25.0s` 过期后（约第 `32.75s`），骑士会重新试探未见建筑的迷雾区域并再吃一轮 15 点齐射后再次撤离（单局总 `tc_damage=30`，0 阵亡，低于 `raw` 的 `200` 与全灭）。若进一步拉长 TTL 可减少二次试探，但会提高对已离开移动威胁的僵化封锁风险。
3. **高危击杀取舍**：在 `re_harass`（放弃射程内诱饵、仅杀外围工人）与 `tactics_plug(active=False)`（放弃敌方本土 TC 下的工人）中，`guard` 以漏杀换取 0 阵亡和 0 建筑伤害；本模块不替上层策略决定何时值得换兵。
4. **场景与规则范围**：当前仅覆盖内置参考档、平地开阔走廊与近战骑士（另附瞭望塔通用单测）；未验证悬崖/树林/围墙复杂地形下的绕行卡顿、本机城堡时代规则档或实机 AI 对抗。

## 离线复现与建议本地复测

```bash
python3 -m unittest tests/test_sim_town_guard.py tests/test_sim_tactics.py -v
python3 -m tools.sim_town_guard --seed 0 1 2 3 4 5 --mirror --tactics
python3 -m tools.sim_town_guard --seed 0 --mirror --tactics --output /tmp/sim_town_guard_report.json
```

建议本地 Verifier 重点复测：
- 结合本机提取规则档（`--rules build/sim-data/castle.rules.json`）复算 6 条件与 `forward_tc` 接入，核对视野差（如城镇中心/骑士视野变化）对 `hidden_fire` 首伤时刻与 `outer_safe` 判定的影响。
- 审查 `tools/sim_town_guard.py` 信息边界与有界记忆上限，确认无越界访问 `World` 或修改默认控制器。
