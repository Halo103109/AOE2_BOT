# 战斗加成与护甲类别核对记录

本记录对应独立离线测试 [test_damage_classes_match.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_damage_classes_match.py)，仅核实当前模拟器（[combat.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/combat.py)、[rules.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/rules.py)、[civilizations.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/civilizations.py)、[world.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/world.py)、[economy.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/economy.py)）对多伤害类别与科技/驻军边界的执行一致性。所有用例均使用手算合成规则，**不代表决定版实机伤害或胜率准确**。

## 核实结论

未发现执行逻辑与现有模拟器契约的冲突。核心路径确认如下：

1. **配对类别结算（`sim.combat.damage`）**
   - 当攻击方 `attacks` 与受击方 `armors` **均非空**时，按交集类别逐项结算 `max(1, sum(max(0, attack - defense[k]) for k, attack in a.attacks if k in defense))`。
   - **缺失类别与显式 0 区分**：受击方缺少类 `k` 时直接忽略（不按 0 护甲算）；攻击方缺少类 `k` 时即使受击方该类为负护甲也不触发伤害。显式 `(k, 0)` 正常参与匹配（含类别编号 `0`）。两非空向量无交集时停留在配对路径并保底 1 点伤害，不回退标量公式。
   - **负值与逐类截断**：负护甲放大对应类别伤害（含攻击类显式 `0` 对负护甲产生正差）；负攻击值仅在高于更深负护甲时产生正差，不会扣减其他类别伤害；单类高护甲截断为 `0`，不抵消其他加成类。
   - **最小伤害与失手**：命中时任何小于 `1`（含 `0` 与小数正差）的结果统一保底 `1`；`accuracy` 判失手直接记 `0` 并触发 `miss` 事件，不保底 `1`。
   - **回退路径**：仅当 `a.attacks` 或 `b.armors` 任一为空时回退至标量 `attack`/`armor`/`shield`/`bonus`（参考档 `reference.json` 与 `standard.json` 默认走此路径）。回退路径下 `pierce=True` 查 `shield`、`pierce=False` 查 `armor`，主伤害下限为 `0` 不侵蚀 `bonus`，且 `group` 与 `name` 不同时可叠加。

2. **近战、远程与科技/文明同步（`Rules.apply`、`Effect.changes`、`World.step`）**
   - 配对路径按 `attacks` 内的全部交集类结算，因此远程单位（`projectile > 0`）也可通过 `pierce=False` + 类 `4` 造成近战伤害，或同时携带类 `3` 与类 `4`。
   - 科技 `Tech.changes`、科技 `Tech.effects` 与文明 `Civilization.effects` 修改 `attack` 时，按 `primary = 3 if spec.pierce else 4` 将标量增量同步到 `attacks` 的主类；修改 `armor`/`shield` 时分别同步到 `armors` 的类 `4`/`3`。其余加成类与防御类保持不变，**不会**向原本缺失主类的向量注入新类别。
   - 局内研究完成时仅更新本席 `Player.types`，不污染其他席位或共享 `Rules`；研究完成前已发射的在途弹丸保持发射时伤害，完成后下一次射击及兵线升级（`convert`）后的单位自动生效。

3. **建筑驻军边界（`combat.armed`、`combat._launch`、`economy`）**
   - 射击条件：`armed(unit, spec)` 要求 `spec.attack` 为真、非地基（`builders_needed == 0`），且 `needs_crew=True` 时 `capacity_used > 0`。空驻军 `needs_crew=True` 建筑即使下达显式 `attack` 命令也不会开火；`needs_crew=False` 建筑空驻军仍按 `spec.shots` 开火。
   - 箭数与每箭伤害：`shots = spec.shots + capacity_used // 2`（例如 `shots=1` 时驻军 `0/1/2/3/4` 对应 `0/1/2/2/3` 箭，奇数阶梯与前偶值同箭数）。每箭独立调用 `damage(building_spec, target_spec)`，与驻军兵种自身攻击无关；高护甲保底 `1` 按箭独立生效（3 箭合计 `3` 伤）；建筑吃射箭科技后主类 `3` 同步增加且每箭生效。
   - 其余边界：最小射程（`minimum`）在满驻军时仍阻止近身开火；超容驻军拒单或竞态记 `full`；卸载（`unload`）后 `needs_crew=True` 立即停火、`needs_crew=False` 恢复基础箭数；目标在弹丸飞行途中入驻后原弹丸判 `miss` 不扣血。

## 已知契约边界与局限

- **标量武装门槛**：若合成对象 `attack=0` 但 `attacks` 非空，`combat.damage()` 会按配对类计算，但 `combat.armed()` 与 `World._command` 仍以 `spec.attack > 0` 作为武装门槛而拒绝开火。实际规则适配器需保持有武器对象的 `attack > 0`。
- **驻军近似**：核心固定按 `spec.shots + capacity_used // 2` 与建筑自身 `attacks` 结算，未按驻军个体火力（如村民与弓手差异）加权。
- **验证范围**：本测试仅覆盖离线合成对象与 `sim/` 独立引擎，未读取本机游戏目录，未验证决定版实机帧差、弹道散射或真实兵种数值。
