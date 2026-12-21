# 整局可开关追农停损与绕过枪阵战术控制器（离线模拟器）

[控制器实现](../tools/sim_safe_pursuit.py) · [离线测试](../tests/test_sim_safe_pursuit.py) · [基线总督](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/settlement.py) · [控制层替换对照](sim-control-swap.md)

**仅面向离线模拟器 `sim.settlement.Governor` 普通对局的独立战术过滤层。** 本模块只依赖项目公开合成规则（[reference.json](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/reference.json)）、公开地形网格与 Python 3.11+ 标准库，不修改 `sim/`，不读取任何训练集或评估布局，不做训练，不接入实机游戏，不宣称任何实机强度。

## 设计与信息边界

- **独立可开关接口。** `SafePursuitController(rules, terrain, ...)` 接收公开 `Rules` 与可选公开地形（`Grid` 或行字符串序列），提供实例方法 `apply(view, orders) -> tuple[Order, ...]` 返回修订后的可执行订单。通过 `SafePursuitConfig` 或构造参数可分别开关：
  - `enabled`：总开关；为 `False` 时纯透传，接入 `Governor` 后与原版世界校验和逐位一致。
  - `avoid_fire`：追农停损，回避已知城镇中心（TC）、岸堡/城堡、箭塔等固定火力，以及雾中未侦察伏击掉血后的主动脱战。
  - `bypass_spears`：绕过枪阵（基于 `Rules` 识别对骑兵高加成的长枪/长戟类单位），通过多方向分段净空评估主动侧翼绕行，而非原地停住。
  - `retreat_low_hp`：残血脱战（低血量面对战斗威胁时主动撤离至安全区，治疗恢复后可重新接敌）。
- **严格修订范围（透传不变式）。** 仅修订己方**已出场**（`not u.inside`）**近战陆地骑兵**（`group=="cavalry"`, `medium=="land"`, `reach < 1.0`, `attack > 0`, `speed > 0`）的移动/战斗类指令（`attack`、`assault`、`move`、`guard`、`idle`）。绝不改动：
  - 训练/科技/取消队列（`train`、`research`、`cancel`）；
  - 采集、建造、续田、完工、驻军/登船、卸客（`gather`、`build`、`renew`、`finish`、`board`、`unload`）；
  - 工人、建筑、已驻军骑兵，以及弓手、枪兵、冲车、战船等其他兵种订单；
  - 其余订单均按原顺序原样透传，且保证单拍单对象至多一条订单。
- **信息边界。** 决策仅使用当前席位 `View`（`own`、`visible`、`memory`、`allies`、`civ`、`techs`）、本席历史观测（自身血量变化与可见接触位移）和公开 `Rules`/地形，不接触 `World`、对手视角、裁判状态或任何外部对象私有属性（单测包含 AST 校验）。未侦察防御建筑不会提前规避，只有在进入视野或观测到 `View.own` 异常掉血后才触发主动撤离。
- **可运行 `Governor` 接入示例。**

```python
from sim.match import Match, setup
from sim.run import run
from tools.sim_safe_pursuit import SafePursuitGovernor, attach_safe_pursuit

cfg = Match(teams=(None, None), strategies=("balanced", "rush"), terrain="open", spacing=36, limit_s=1800, hz=2, interval=3)
world, bots = setup(cfg, seed=1)
bots[1] = SafePursuitGovernor(bots[1], avoid_fire=True, bypass_spears=True, retreat_low_hp=True)
# 或批量挂载：bots = attach_safe_pursuit(bots, seats=[1], enabled=True)
result = run(world, bots, interval=cfg.interval)
```

## 可复验小型世界对照（`seed=11`，`hz=4`）

全部由 `python3 -m tools.sim_safe_pursuit --mode small` 离线复现，每场均同步挂有独立 TC 训练村民订单（验证零干扰，全部正常完工）并通过 `sim.economy.audit(world)` 复式账本核对：

| 场景 | 组别 | 存活/起始 | 生命损失 | 防御火伤 | 枪兵伤害 | 打击/击杀目标 | 脱离 | 再接敌 | 干预次数 | 说明 |
|---|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|---|
| `no_threat_raid` | baseline | 1/1 | 0.0 | 0.0 | 0.0 | 6 / 2 | 否 | 否 | 0 | 无威胁基准 |
| `no_threat_raid` | safe | 1/1 | 0.0 | 0.0 | 0.0 | 6 / 2 | 否 | 否 | 0 | **零误报**，袭扰击杀与基线完全一致 |
| `lure_tc_known` | baseline | 0/1 | 100.0 | 100.0 | 0.0 | 3 / 1 | 否 | 否 | 0 | 被诱入已知 TC 射死 |
| `lure_tc_known` | safe | 1/1 | 0.0 | 0.0 | 0.0 | 1 / 0 | 是 | 是 | 82 | 安全区先出手 1 次，入界前主动撤离存活 |
| `lure_tc_hidden` | baseline | 0/1 | 100.0 | 100.0 | 0.0 | 3 / 1 | 否 | 否 | 0 | 未侦察盲追被 TC 射死 |
| `lure_tc_hidden` | safe | 1/1 | 0.0 | 0.0 | 0.0 | 3 / 1 | 是 | 是 | 41 | 正常追击至视野发现 TC 后主动脱离存活 |
| `lure_coastal_known` | baseline | 0/1 | 100.0 | 100.0 | 0.0 | 3 / 1 | 否 | 否 | 0 | 被诱入已知岸堡射死 |
| `lure_coastal_known` | safe | 1/1 | 0.0 | 0.0 | 0.0 | 0 / 0 | 是 | 是 | 93 | 兼顾岸线水域边界与已知岸堡火力，零伤存活 |
| `lure_coastal_hidden` | baseline | 0/1 | 100.0 | 100.0 | 0.0 | 4 / 1 | 否 | 否 | 0 | 未侦察岸堡伏击阵亡 |
| `lure_coastal_hidden` | safe | 1/1 | 45.0 | 45.0 | 0.0 | 2 / 0 | 是 | 是 | 64 | **无泄漏负例**：射界 > 骑士视野，吃 1 轮暗箭后凭 `View.own` 掉血主动脱离存活 |
| `spear_screen_bypass` | baseline | 2/2 | 192.0 | 0.0 | 192.0 | 6 / 2 | 否 | 否 | 0 | 硬冲双长戟残血（共掉 192/200 HP） |
| `spear_screen_bypass` | safe | 2/2 | 0.0 | 0.0 | 0.0 | 6 / 2 | 是 | 是 | 219 | 主动侧翼绕过枪阵，零枪伤全歼后方 2 农 |
| `low_hp_disengage` | baseline | 0/1 | 28.0 | 0.0 | 24.0 | 0 / 0 | 否 | 否 | 0 | 28 HP 残血骑士冲阵阵亡 |
| `low_hp_disengage` | safe | 1/1 | 0.0 | 0.0 | 0.0 | 0 / 0 | 是 | 否 | 112 | 残血主动移动脱战存活 |
| `allied_defense_and_spears` | baseline | 1/1 | 0.0 | 0.0 | 0.0 | 3 / 1 | 否 | 否 | 0 | 友军城堡与友军长戟旁袭扰敌农 |
| `allied_defense_and_spears` | safe | 1/1 | 0.0 | 0.0 | 0.0 | 3 / 1 | 否 | 否 | 0 | **零误报**：正确识别 `view.allies`，不避友军 |
| `ally_clears_spears_reengage` | baseline | 1/1 | 16.0 | 0.0 | 16.0 | 3 / 1 | 否 | 否 | 0 | 抢先撞枪吃 16 伤 |
| `ally_clears_spears_reengage` | safe | 1/1 | 0.0 | 0.0 | 0.0 | 3 / 1 | 是 | 是 | 122 | 拉扯引导敌枪入友军弩手射界，清枪后重新接敌击杀敌农 |
| `disengage_and_reengage_tc` | baseline | 0/1 | 100.0 | 100.0 | 0.0 | 3 / 1 | 否 | 否 | 0 | 追入 TC 阵亡 |
| `disengage_and_reengage_tc` | safe | 1/1 | 0.0 | 0.0 | 0.0 | 2 / 1 | 是 | 是 | 112 | 敌农躲入 TC 时撤离，敌农重出射界后立即重新接敌击杀 |

- **补充验证**：静止在已知 TC 射界外 2.6 格的敌农同样触发 0 次 `fire_brakes` 并正常击杀；席位互换 `(1,2)↔(5,9)`、左右镜像 `mirrored=False/True`、多种子 `{1,11,42}` 与 `hz=8` 均在单测中验证一致。

## 普通 `sim.settlement.Governor` 配对短测（8 组 / 16 局）

全部由 `python3 -m tools.sim_safe_pursuit --mode governor` 在公开 `sim/openings.json` 与 `sim/reference.json` 上运行（仅对席位 1 挂载 `SafePursuitGovernor`，对比 `enabled=False` 基线与 `enabled=True`）：

| 地形 | 策略组合 | 队伍 | 种子 | 骑兵阵亡 (基→控) | 骑兵受防御火伤 (基→控) | 骑兵受枪伤 (基→控) | 己方总损失值 (基→控) | 敌方总损失值 (基→控) | 干预 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `open` | `rush/balanced` | `S,S` | 1 | 1 → 0 | 45.0 → 0.0 | 0.0 → 0.0 | 760 → 1100 | 380 → 430 | 142 |
| `open` | `rush/balanced` | `S,S` | 2 | 1 → 0 | 45.0 → 0.0 | 0.0 → 0.0 | 1160 → 1020 | 650 → 670 | 168 |
| `open` | `balanced/rush` | `S,S` | 1 | 3 → 1 | 155.0 → 28.0 | 63.0 → 0.0 | 885 → 560 | 2290 → 3795 | 66 |
| `open` | `balanced/rush` | `S,S` | 2 | 2 → 1 | 14.0 → 0.0 | 109.0 → 45.0 | 735 → 835 | 3785 → 3020 | 9 |
| `coast` | `rush/balanced` | `S,S` | 1 | 1 → 0 | 35.0 → 0.0 | 0.0 → 0.0 | 1160 → 900 | 980 → 500 | 161 |
| `coast` | `rush/balanced` | `S,S` | 2 | 1 → 0 | 35.0 → 0.0 | 0.0 → 0.0 | 1340 → 1260 | 850 → 740 | 238 |
| `open` | `rush/bal/bal` | `1,1,2` | 1 | 1 → 0 | 35.0 → 0.0 | 0.0 → 0.0 | 980 → 660 | 800 → 620 | 129 |
| `open` | `rush/bal/bal` | `1,1,2` | 2 | 1 → 0 | 35.0 → 0.0 | 0.0 → 0.0 | 1160 → 660 | 800 → 620 | 128 |
| **合计** | 8 组配对 | — | — | **11 → 2 (-81.8%)** | **364.0 → 28.0 (-92.3%)** | **172.0 → 45.0 (-73.8%)** | **8160 → 6995 (-14.3%)** | **10535 → 10395 (-1.3%)** | 1041 |

- 全部 8 组均实现骑兵阵亡与防御/枪兵伤害大幅下降；净战损差 `(敌损 - 己损)` 由基线 `+2375` 提升至 `+3400`（`+1025`）。
- 实测镜像一致性：普通 `Governor` 对局 `reverse=False` 与 `reverse=True` 各项指标逐项一致。

## 误报、已知不足与边界

1. **只改骑兵导致的跨兵种联动副作用。** 在 `open rush/balanced seed=1` 中，虽然轻骑零伤存活（`1 → 0`），但存活轻骑持续点亮敌方基地并满足 `Governor` 的 `wave` 数量阈值，使基线未受保护的己方长枪兵更早冲入敌方 TC 火力，导致己方总损失值由 `760` 升至 `1100`。这属于按约束严禁改动步兵/集结逻辑后的真实耦合效应。
2. **偏保守撤离可能降低局部进攻压制。** 在 `coast` 与 `2v1` 早期对局及 `open balanced/rush seed=2` 中，骑兵避火/残血脱战降低了对敌前线粘滞，使敌方总损失值小幅下降（如 `3785 → 3020`、`980 → 500`）。
3. **长决策间隔（`interval=2~3s`）下的前瞻误差。** 正常 `Governor` 对局每 2–3 秒调用一次策略，期间敌方移动或新出现的枪兵/火力只能在下一拍观测到，因此在 `balanced/rush` 中仍可能出现残余防御伤（`28.0`）或枪伤（`45.0`）。
4. **不可见信息固有限制。** `View.Contact` 不包含敌方 TC 驻军人数与射程科技（如 `fletching`、`bodkin_arrow`）：对空 TC 仍按有驻军防御处理（存在保守误报可能，但可防 `Governor.shelter` 临阵驻军）；对未侦察岸堡/TC 仅能在首轮受击或入视野后脱离，无法提前预判。
5. **动态林木与狭窄地形。** 当使用 `terrain=None` 或开启动态采伐林地系统时，局部候选点未感知未同步的动态地形格，依赖 `World` 寻路；多骑士同拍绕行窄口时未做编队协同分流，可能出现局部绕路开销。

## 离线复现命令

```bash
python3 -m unittest discover -s tests -p "test_sim_safe_pursuit.py" -v
python3 -m tools.sim_safe_pursuit --mode small
python3 -m tools.sim_safe_pursuit --mode governor
```
