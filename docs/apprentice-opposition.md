# 按视野驱动的微型离线对练对手（`training/apprentice/opposition.py`）

[策略实现](../training/apprentice/opposition.py) · [离线测试](../tests/test_apprentice_opposition.py)

本模块提供**自研合成对练对手**，仅依赖 Python 3.11+ 标准库与仓库固定模拟器（`sim/`）的公开接口，用于离线单挑、多人含同盟和陆海混合小局的视野受限对练。不修改模拟器，不依赖其他未合入模块，不声称第三方或官方原版 AI 行为，也不代表实机强度。

## 接口与视野边界

```python
from sim import Rules
from training.apprentice.opposition import MODES, policy

rules = Rules.load()
opp = policy(rules, home=(8.0, 12.0), mode="bait")  # mode in ("hold", "press", "bait")
orders = opp(view)  # -> tuple[sim.Order, ...]
```

- **无状态与每席独立 `home`**：`policy(rules, home, mode="hold")` 只捕获不可变的 `rules`、校验后的二维非负有限坐标 `home` 及 `mode`，返回的 `decide(view)` 不保存任何跨拍可变状态；每个席位可独立构造各自的 `home` 与模式，重复调用幂等。
- **严格局部视野**：仅读取 `view.own`、`view.visible`、`view.allies`、`view.owner`、`view.civ`、`view.techs` 与公开 `rules`。绝不读取 `view.memory`、地图真值、场景标签、隐藏敌人坐标或单位 ID 编码约定。
- **任意席位与队伍**：按 `frozenset(view.allies) | {view.owner}` 划分友敌，不假设玩家编号连续或固定为 1/2，兼容单挑、2v1、多人同盟与 `SystemsView`。
- **复用引擎判据**：直接复用 `sim.combat.can_target` 与 `sim.Order`；己方属性通过 `rules.profile(view.civ, view.techs)` 解析，外方接触仅使用公开 `rules.types`，不猜测敌方隐藏科技或驻军。

## 三种对练模式

| 模式 | 行为要点 | 无可见敌军 / 已安全时 |
|---|---|---|
| `hold` | 己方机动武装单位就地发出 `guard`，在射程内还击而不追击。 | 仅首次设为 `guard`，单位原地不动，后续不重复下令。 |
| `press` | 己方机动武装单位主动 `attack` 经 `can_target` 过滤后的最近可见敌军；非攻城单位优先清除正在威胁己方脆弱民用单位（村民、渔船、运输船）的敌方目标，攻城单位优先建筑。 | 返回 `()`，不乱跑。 |
| `bait` | 近敌时，受威胁的己方村民与**最靠近敌方威胁的单一战船**向本席 `home` 短撤（单步 `RETREAT_STEP = 3.5` 格，距 `home` ≤ `SAFE_HOME_RADIUS = 2.5` 格即视为已安全）；陆地近战护卫在敌军进入伏击范围（距护卫 ≤ `POUNCE_RANGE = 6.5` 或距 `home` ≤ `HOME_DEFENSE_RANGE = 7.5`）时主动追击，其余时段与其他武装单位保持 `guard`。 | 无可见敌军返回 `()`；敌军未跟进或已退至安全半径内后不再乱跑。 |

## 不干预对象与去重/零拒单保证

- **不改变既有生产与无关经济**：所有模式均跳过建筑（`footprint > 0`），不改动训练/研发队列；跳过运输船（`transport > 0`）与渔船（水面且 `gathers` 非空）；跳过驻军/乘船单位（`inside != 0`）及未完工建筑（`not finished`）；`hold` 与 `press` 不操作村民，`bait` 仅操作当前受近敌威胁且尚未靠近 `home` 的村民，无关经济单位继续原有采集/建造工作。
- **避免重复令与拒单**：同一决策内每个单位至多一条指令；与 `unit.order` 相同的指令不重复发出；`bait` 中正在朝 `home` 执行短撤步的单位在抵达前不重复刷 `move`；攻击目标均经过 `view.visible`、非同盟与 `can_target` 三重检查。

## 离线验证命令

在仓库根目录单进程离线运行：

```bash
python3 -E -S -B -m unittest tests.test_apprentice_opposition -v
```

测试覆盖：参数校验与无状态幂等、每席独立 `home`、`hold`/`press`/`bait` 模式分化、民用单位优先保护（陆地与水面）、无敌与已安全不乱跑、建筑生产与无关经济/运输船/渔船/驻军不干预、非连续席位号 2v1 同盟（含零友伤核对）、陆海 `can_target` 不可达与自定义近战水单位、雾中隐藏坐标与 `view.memory` 不可见目标、诱敌跟进反扑与敌不跟进负例、重复令抑制、`SystemsView` 与科技配置，以及多种子正反镜像真实小局步进（全部 0 拒单）。

## 已知边界与局限

- 调用方需为每个席位提供位于地图范围内的 `home` 坐标；策略不接收地形网格，短撤沿当前位置到 `home` 的线段插值并由模拟器路径规划处理阻挡。
- 触发与伏击距离（`SAFE_HOME_RADIUS`、`RETREAT_STEP`、`POUNCE_RANGE`、`HOME_DEFENSE_RANGE`、`BASE_THREAT_RANGE`）为合成对练的固定公开阈值，不针对具体地图地形或实机数值调优。
- 仅用于离线模拟器中的受控对练，不声称代表任何真实游戏强度或第三方脚本策略。
