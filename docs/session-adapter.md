# 基于已验证会话的多席位训练适配器

[session_adapter.py](../training/sim_env/session_adapter.py) 是可选的外部多席训练接口，复用 [IntentSpace](../training/sim_env/actions.py) 与 [Session](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/session/README.md)，只依赖 Python 3.11+ 标准库和仓库内 [sim/](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/README.md)。不引入 Gym、PyTorch 或 numpy，不修改模拟引擎，不设计奖励，也不运行正式训练。

## 简短示例

```python
from sim import Order
from sim.match import Match
from training.sim_env.session_adapter import SessionAdapter, classify_order

# 2v1 常规局：第 1、2 席外接，第 3 席保留内置控制器
cfg = Match(teams=(6, 6, 9), strategies=("rush", "balanced", "boom"), terrain="coast", limit_s=120)
env = SessionAdapter.match(cfg, manual=[1, 2], seed=42, max_steps=6)

port1, port2 = env.seat(1), env.seat(2)
worker = next(u for u in port1.observe().own if u.kind == "villager")
food = next(n for n in port1.observe().resources if n[1] == "food")
order = Order(worker.id, "gather", food[0])
assert classify_order(order) == "economy"

out = env.step({1: [order], 2: []})
assert out[1].receipts[0].accepted and out[1].reward is None

# 分叉与控制权切换
branch = env.fork(manual=[2], max_steps=10)
branch.step({2: []})

# 校验存档与回滚续玩
blob = env.dumps()
rewound = SessionAdapter.loads(blob, expected=env.checksum, at=0, max_steps=6)
assert rewound.observe(1) == env.reset(seed=42)[1]

# 跑到截断或终局后，由外层请求原始裁判报告
while not env.done:
    env.step({seat: [] for seat in env.required})
raw_report = env.report()
```

竞技场与非连续席位手写场景使用同一接口：

```python
from sim.arena import Arena, Army
from training.sim_env.session_adapter import SessionAdapter

fight = SessionAdapter.arena(Arena(Army("knight:2"), Army("pikeman:3"), distance=6), manual=[1], seed=11)
shore = SessionAdapter.scenario("sim/examples/shore.json", max_steps=8)  # 席位 (2, 7)
```

## 接口说明

| 接口 | 用途 |
|---|---|
| `match` / `arena` / `scenario` / `create` | 基于 `Session` 创建适配器，支持任意人数、队伍、地图与非连续正整数席位编号 |
| `reset(seed=...)` | 按内嵌规则与配置重建第 0 拍对局并复位本地策略模板，返回受控席 `View` 映射 |
| `observe(k)` / `observations()` / `receipts(k)` / `space(k)` / `seat(k)` | 仅允许访问当前 `manual` 席位；`SeatHandle` 把单席限制在自身视角与回执内 |
| `step(actions, ticks=...)` | 所有活跃受控席同步提交命令；默认按 `IntentSpace.check` 校验全部基础动词，并仅在 `View.modules` 挂接对应模块时接受系统动词的寻址与公开目标检查（混批仍强制全批不重复 actor 且不绕过基础校验），再由 `Session.step` 原子提交，返回每席 `SeatStep`（含回执、`reward=None`） |
| `modules` | 返回当前对局挂接的公开系统模块名元组（与 `SystemsView.modules` 一致；未挂接系统时为空元组） |
| `control(manual=..., policies=...)` | 局中更换席位控制权，未指定席位保留原内置控制器或保持现令；移出 `manual` 后立即禁止再读该席视角 |
| `fork(...)` / `resume(max_steps=..., extra_steps=...)` | 独立分叉当前状态（含在途弹丸、随机流与策略记忆）；仅当对局因 `max_steps` 截断且底层会话未结束时允许继续 |
| `dumps()` / `save(path)` / `loads(...)` / `load(...)` / `verify(...)` / `replay(...)` | 复用 `sim.session.v1` 校验 JSON，支持 `at=N` 回滚整档复核；拒绝档内路径、回调或篡改 |
| `report()` | 仅在 `done` 后返回 `Session.referee_report()` 原始报告，对局进行中禁止调用 |
| `ORDER_CATEGORIES` / `SYSTEM_ORDER_CATEGORIES` / `SYSTEM_MODULE_VERBS` / `classify_order(order, *, modules=None)` | `ORDER_CATEGORIES` 保留 14 个基础动词归类；`SYSTEM_ORDER_CATEGORIES` 覆盖全部 25 个可选模块动词（`economy`/`production`/`exchange`/`diplomacy`/`gate`/`objective`/`support`/`endgame`）；`classify_order(..., modules=view.modules)` 按已挂接模块限制可选动词 |

## 边界与局限

- **终局与截断分离**：仅自然胜负/和局置 `terminated=True`；内核超时（`timeout`）和外部步数上限（`max_steps`）均置 `truncated=True`、`terminated=False`，且存活席位 `defeated=False`，不会把超时记作失败。同拍自然终局优先于截断。
- **隔离边界**：受控席之间与对手席之间不共享 `View`、命令或回执；隐藏敌方建筑、节点、移动与生产不改变未看见它的席位观察。进程内 Python 调用不提供操作系统级沙箱，外部多席调度器仍需只把对应 `SeatHandle` 或 `SeatStep` 交给对应策略。
- **可选模块与旧训练环境边界**：
  - `training/sim_env/actions.py`（`IntentSpace`）与旧版 `training/sim_env/environment.py`（`Environment`）保持原始基础动词集合不变，不引入可选系统命令。
  - 在 `SessionAdapter` 中，基础动词始终由 `IntentSpace.check` 做完整预检（资源预算、人口、前置、占地、射程、字段互斥等）；系统动词仅在当前 `View.modules` 包含对应模块时开放，使用 `sim.session.orders.prepare` 与当前公开视图检查寻址、已知目标和字段合法性（禁止跨席、未知圣物编号、未见句柄、越界坐标、跨类同 actor 重复下令），其余模块专属规则（价格/资源、市场/工兵/治疗/搬运资格、非伙伴、锁定队伍、无邀约等）交由模拟内核返回 `Receipt`。
  - 当单批混用“会改变库存的系统命令（如 `buy` / `cancel_build` / `cancel_job`）”与“消费资源的基础命令（如 `build` / `train`）”时，`check_intents=True` 仍按步前 `View.stock` 严格检查基础命令，不会绕过 `IntentSpace`；若需依赖同拍内交易或退款后再消费，可显式设 `check_intents=False` 交由 `Session` 顺序执行与回执。
- **IntentSpace 与扩展文明**：默认 `check_intents=True` 直接复用现有 `IntentSpace`（按参考规则检查前置、预算与射程）。若实验规则通过文明特效修改建造视野、多生产者或禁用单位导致与 `IntentSpace` 预检存在差异，可显式传 `check_intents=False`，改由 `Session` 与内核返回 `Receipt`（仍保持地址检查与错误原子回滚）。
- **不包含的内容**：本模块未定义任何奖励函数、策略网络或实机接入，测试仅验证离线模拟行为与回放一致性，不代表实机胜率。

## 离线测试

```bash
python3 -E -S -B -m unittest discover -s tests -p 'test_session_adapter*.py' -v
```
