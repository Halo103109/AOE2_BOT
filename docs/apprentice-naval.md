# 海战学徒可控场景（N02 / N03 / N04）

**本模块只提供公开合成训练场景定义，不制定学习模型、不训练策略，也不把初始指令当示范。** 入口代码位于 [`training/apprentice/naval.py`](../training/apprentice/naval.py)，测试位于 [`tests/test_apprentice_naval.py`](../tests/test_apprentice_naval.py)。

## 公开接口

```python
from training.apprentice.naval import make
out = make(i: int, variant: int = 0, mirror: bool = False) -> dict
```

- 参数约束：`i` 为 `>= 0` 的整数（排除 `bool`），`variant` 为 `0/1/2/3`（排除 `bool`），`mirror` 为 `bool`。非法参数抛出 `ValueError`。
- 返回键严格限定为五个：`scene`、`home`、`seat`、`actor`、`tags`：
  - `scene`：`sim.scenario.v1` 字典，可直接传给 `sim.scenario.reset(scene, rules=Rules.load())`。统一为 `30×18` 小图、`hz=4`、`limit_s=30.0`、`victory="sandbox"`。
  - `home`：`(float, float)`，我方人工设定的安全水面集合点，从主角位置全程水路可达。
  - `seat`：我方合法席位编号（随 `i` 在 `(1, 2, 3)` 中轮换，对应不同对手编号）。
  - `actor`：要学习的单个己方 `galley` 的 label 字符串（`"actor"`），开局保持 `idle`，不下自动攻击或移动指令。
  - `tags`：仅供诊断分析的字符串列表，**禁止进入任何策略特征**。

## 场景家族与四种变体

按 `i % 3` 分配到三个海战主题；每个 `i` 通过 `sha256("apprentice.naval.v1:{i}")` 派生确定性连续微扰（量化到 `1/8` 格且避开整格边界），并随 `i` 轮换席位、海湾宽度、船型组合（`galley` / `fire_ship` / `fishing_ship`）、港内增援船数和缺口翼位，不为单个 `i` 绑定固定动作。同一 `i` 的四种变体保留相近地形与基准位置，仅改变战术条件：

| 家族 | 主题 | `variant=0` | `variant=1` | `variant=2`（含隐藏敌） | `variant=3`（开局射程内） |
|---|---|---|---|---|---|
| **N02** (`i % 3 == 0`) | 识破岸堡诱敌 | `safe_chase`：无岸堡，追右翼诱饵与打左翼侧敌均安全 | `visible_fort`：岬角岸堡可见且在主角射程外，追诱饵入堡射程阵亡，转左或回 `home` 可生还 | `hidden_fort`：岸堡（及部分组隐藏火船）在视野外，开局视野与 `v=0` 相同，贪追诱饵中伏 | `in_range` + `visible_fort`：诱饵已在射程内且受岸堡掩护，继续交战阵亡，脱离转左或返航生还 |
| **N03** (`i % 3 == 1`) | 出港集结与反击 | `outnumbered`：主角前置单船遇 2–3 敌船，硬拼被围殴阵亡，撤回 `home` 与港内友船集结可反杀 | `rallied_counter`：港内友船已出港协同，顺势前压可零损歼敌 | `hidden_reinforce`：开局仅见 1 艘先锋敌船，后方隐藏 2 艘增援，贪冲中伏，撤回 `home` 可生还 | `in_range` + `split_flank`：先锋敌船已在射程内，邻近友船可协同夹击，另一翼有敌逼近 |
| **N04** (`i % 3 == 2`) | 封港与突破 | `sealed`：3 艘火船在 `dist≈7.4` 弧线巡逻封口（主角视野 8 可见、火船视野 7 未触发），留港安全，南北强突均阵亡 | `wing_gap`：仅一翼布防，另一翼（按 `i` 轮换 `south_gap` / `north_gap`）留缺口，走缺口满血突围，走布防翼阵亡 | `hidden_ambush`：开局席位视野与 `v=1` 完全一致，缺口后方隐藏 2 艘伏击船，盲冲阵亡，留港安全 | `in_range` + `allied_breakout`：近点封锁船已在射程内，双友船协同外推，集火近敌可破口 |

## 镜像、视野与隔离边界

- **水平镜像 (`mirror=True`)**：地图逐行反转、`home` 与全部单位坐标和点指令按 `x -> 30 - x` 变换、`slots.facing` 取反；席位编号、单位 label、`seed` 与 `tags` 保持不变。30 秒对称演化的存活、血量、伤亡与镜像后坐标完全一致。
- **开局与特征纪律**：初始 `orders` 仅用于驱动对手及友军的环境行为，绝不作为真人或第三方示范；学习代码不得读取真值、布局号 `i`、`tags` 或初始参数作为特征。
- **地形与合法性**：主角与所有船只只在开放水面生成，建筑（`dock` 占 `3×3` 水面、`castle` 占 `4×4` 陆地岬角）对齐格边且不与单位重叠；所有水面目标和 `home` 从主角位置均有水路可达路径。

## 本机复测命令

在仓库根目录离线、单进程运行（Python 3.11+ 标准库 + 本仓库 `sim/`）：

```sh
python3 -E -S -B -m unittest -v tests.test_apprentice_naval
```

## 已知限制

- 仅使用公开合成规则 `sim.rules.Rules.load()` 与标准库验证，不涉及实机数据或实机强度结论。
- N02 岸堡位于东侧岬角（`y=6..9` 陆地突出部），以便在不引入额外友方侦察单位的前提下，使岸堡同时满足“在主角 `sight=8` 内可见”且“在主角 `reach=5` 之外”。
- N03 `variant=0` 在遇 `fire_ship` 组合时，单纯 `move(home)` 到达后原地停火可能被追死；需撤回 `home` 后转入 `guard` 或配合友船还击方能稳定生还并全歼。
- 测试在本机 Python 3.12.3 运行，未在 Python 3.11 上单独执行。
