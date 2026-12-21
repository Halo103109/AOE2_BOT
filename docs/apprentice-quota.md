# 将 Strategy Builder 固定配额转为逐人经济选择（弱示范）

[实现](../training/apprentice/quota.py) · [合成测试](../tests/test_apprentice_quota.py) · [配额来源解析](../tools/teacher_schedule.py) · [配额边界说明](teacher-schedule.md) · [旧全量配额模仿基线](worker-clone.md)

**本模块把 `tools.teacher_schedule.unique_fixed` 筛出的整数有效固定配额，转成逐名村民的可监督经济选择行与无目标泄漏的推理滚动接口。** 它只提供弱示范数据构造与状态推进接口，不读取上游或私有工作簿，不生成本地文件，不训练模型，也不宣称实机强度。

## 包结构与输入形状

`training/apprentice` 按命名空间包组织，不创建 `training/apprentice/__init__.py`。

`rows(points)` 接收 `tools.teacher_schedule.unique_fixed(books)` 返回的固定 `Point` 列表（或任意由固定 `Point` 组成的可迭代对象）。每条 `Point` 的真实字段为：

| 字段 | 含义 | 准入条件 |
|---|---|---|
| `villagers` | 总村民数 `V` | 普通正整数（`>= 1`） |
| `age_status` | 时代进度刻度 | 仅接受 `0`、`100`、`200`、`300`，映射为 `age = 1 + age_status // 100`（1..4） |
| `food, wood, stone, gold` | 四类采集目标人数 | 普通非负整数，且四项之和等于 `villagers`。注意 `Point` 字段次序为 `stone` 在 `gold` 之前，读取统一走具名映射 `Point.fixed()`（`food, wood, gold, stone`） |
| `unallocated` | 尚待外部经济分配器决定的人数 | 必须为 `0`（`point.state == "fixed"`） |

以下内容全部拒绝，不猜测、不补值：`origin`（`villagers == 0`）、`transition`（`age_status % 100 != 0`）、`requires_allocator`（`unallocated > 0`）、有理插值内部点、未解释的 `build-order` 与地图/文明选择器。

## 教学行格式与防泄漏约束

每条教学行是严格包含 5 个键的 `dict`：

- `topic`：固定为 `"quota"`。不同主题分开建模，同主题特征集合固定。
- `group`：仅由时代与总人数构成（`age{age}-v{villagers}`，例如 `age1-v10`）。同一 `(age, villagers)` 决策问题只属于一个组，由调用者按整组划分训练与验证集。
- `x`：固定 13 键、值为普通整数（`type(v) is int`，排除 `bool`）的可观察特征字典：
  - `age`（1..4）、`villagers`（总人数）、`assigned`（已分配人数）、`remaining`（剩余人数）、`progress_pm`（`assigned * 1000 // villagers`）
  - `food`、`wood`、`gold`、`stone`（当前已分配人数）
  - `food_pm`、`wood_pm`、`gold_pm`、`stone_pm`（当前已分配中的占比千分比：`count * 1000 // assigned`，`assigned == 0` 时为 `0`）
  - 严禁包含组号、地图、随机种子、席位编号、对象编号、计划名、动作标签、目标配额或任何伪造派工顺序。
- `legal`：不重复的有序非空动作列表，决策步恒为 `["food", "wood", "gold", "stone"]` 的独立拷贝，绝不按标签或目标配额裁剪候选。
- `label`：`legal` 中的一个动作字符串。

## 弱示范分解：基于已分配前缀的确定性均衡轮转

Strategy Builder 的 `vill-numbers` 只声明某个 `(age, villagers)` 节点上的最终四类人数总额，**不包含真实对局中的村民派工先后顺序**。为把静态配额转成可执行单步选择同时不伪造真实派工顺序，`rows(points)` 对已分配前缀 `counts`（已分 `k` 人，放置第 `k + 1` 人）采用纯整数确定性均衡轮转：

1. 对四种资源计算精确整数比例缺口：`(k + 1) * target[r] - V * counts[r]`；
2. 缺口最大者优先，相同时优先剩余目标 `target[r] - counts[r]` 更大者，再按 `("food", "wood", "gold", "stone")` 固定次序打破平局。

可证明的性质：

- **精确人数守恒**：每步四项缺口之和恒等于 `+V > 0`，而所有已满额资源（`counts[r] == target[r]`）缺口 `<= 0`，因此每步只可能选到未满额资源，第 `V` 步结束时最终人数必然严格等于 `target`。
- **前缀上界受控**：每步只有满足 `V * counts[r] < (k + 1) * target[r]` 的资源会被选中，因此任意前缀均满足 `counts[r] <= ceil((k + 1) * target[r] / V)`。
- **弱示范声明**：该顺序只是从目标人数构造的可执行均衡前缀，**不是**原始 AI 或真人的历史派工顺序；下游评估应以 `rollout` 最终产出的四种工人数为准，而非把逐步前缀一致当作真实历史顺序。

## 推理接口：`advance` 与 `rollout`

推理阶段与教学行共用同一套可观察状态转换（`initial`、`features`、`legal_actions`、`advance`），绝不读取目标配额：

- `advance(state, action) -> State`：仅依据当前可观察 `State` 与合法动作推进 1 名村民；终态或非法动作直接抛出 `ValueError`。
- `rollout(age, villagers, policy, *, assigned=None) -> dict[str, int]`：只接收可观察的 `age`、`villagers`、策略函数 `policy(x, legal) -> action` 及可选的当前已分配 `assigned` 计数。每步提供全新的 `(features(state), legal_actions(state))`，经 `advance` 逐人推进至全部村民分配完毕，返回四类资源的最终整数人数。

## 歧义、冲突、重复与已知未知

- **不同计划冲突**：在同一个 `(age, villagers)` 下，不同开局计划可以给出不同的固定配额（例如 10 村民封建前同时存在偏食物和偏木材方案）。`rows(points)` 会保留全部互不相同的 `Point`，并赋予同一个 `group`。因此在共享可观察前缀（例如 `assigned == 0`）上会出现相同 `x` 对应不同 `label` 的多标签歧义；这是计划/地图/文明条件不可见导致的真实歧义，不能靠塞入目标或计划泄露来消除。
- **不同计划重复**：若多个工作簿或输入列表包含完全相同的 `Point`，`rows(points)` 按 `unique_fixed` 相同口径去重并规范排序，避免同一配额被重复计权。
- **未覆盖与未知范围**：
  - 不包含真实派工先后顺序、开局建造队列、文明/地图适配、库存动态、营地距离、资源点容量或敌袭干扰。
  - 升代过渡节点、含 `unallocated > 0` 的节点与线性插值点全部排除。
  - 原始或生成的训练数据均不纳入 Git；本模块不包含任何训练器或仿真强度结论。

## 离线验证

单进程仅使用自建合成 `Point` 运行标准库单测（不依赖外部文件、缓存或网络）：

```bash
python3 -m unittest tests.test_apprentice_quota -v
```
