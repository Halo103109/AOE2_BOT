# 会话多席接管与续局一致性核对

本记录对应离线集成测试 [test_session_continuity.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_session_continuity.py)，通过 [sim.session](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/session/README.md) 公开入口核对常规局与独立战斗在多席中途手动接管、先存后读、席位帧重放与分叉续玩下的一致性。仅使用仓库自有 Python 3.11+ 标准库实现与公开默认规则，未读取游戏原始数据，不代表实机表现或实机胜率。

## 核对用例与覆盖面

| 用例 | 模式与席位 | 核对要点 |
|---|---|---|
| `test_match_2v1_islands_takeover_transport_queues_cargo_research_replay_and_fork` | `Session.match`（`islands` 三人 2v1：`teams=(1, 1, 2)`，1/3 席接管、2 席保留原生 `IslandGovernor`） | 越权/缺席/跨席输入批原样回滚；双席并发命令批与不同拒令（`conflict`、`unknown_or_outdated_tech`、乘员指令 `unavailable`、深水卸载脱敏为 `rejected`）；跨海运输船载双乘客航行、未完成生产队列、村民带货、双席进行中研究同时在途存档并读档续跑至登陆/出兵/入库/研究完成与交回原生；全席 `Session.replay` 逐帧一致；`fork()` 与 `load(..., at=N)` 分叉改令不反向污染原局 |
| `test_armies_2v1_custom_roster_takeover_elimination_required_replay_and_fork` | `Session.create("armies", ...)`（`sim.armies.session_factory()`，非连续三席 `2, 5, 9` 2v1 自选兵种） | 战中接管 2/9 席（5 席保留原生 `_ArmyController`）；2 席先出局而战局未结束时 `active` 与 `required` 自动收缩为 `(5, 9)` 与 `(9,)`，继续提交已出局席位批次被 `ValueError` 拒绝且状态不变；出局后存读续玩至终局（`active == ()`、`required == ()`）；含已出局席位在内的全席 `Session.replay` 一致；回退到出局前 `at` 恢复 `required == (2, 9)` 并改令撤退不污染原档 |
| `test_arena_custom_duel_multi_seat_takeover_save_load_replay_and_fork` | `Session.arena`（内置双席自选兵种对决 `knight:3` vs `pikeman:4`） | 双席接管、各席独立拒令（`conflict` / `not_a_carrier`）、中盘存读、分叉不污染原局、交回内置策略直至终局清零 `required` 与双席 `Session.replay` 一致 |

## 核对结论

当前实现在上述全部路径均未发现分歧，原局、读档续玩与全席重放保持一致：

- **存读与续玩等价**：`save`/`load`（带 `expected` 摘要校验）在运输载客、在途生产队列、村民带货、在研科技与中途交接原生控制器后，继续执行相同命令批得到的 `dumps()`、`frame(seat)`、`referee_report()` 与 `referee_events()` 完全一致。
- **席位重放与隐私边界**：`Session.replay(path, seat, expected=...)` 对全部席位（含中途出局席位）逐帧匹配原局实时 `frame(seat)`；深水卸载内部原因 `no_landing` 对外统一脱敏为 `rejected`，在途乘员指令返回 `unavailable`，且不跨席泄露拒令。
- **分叉与回退隔离**：`fork()` 与 `Session.load(path, at=...)` 更改后续命令（如取消研究、改变航线或撤退避免出局）不会反向污染原局实例或已保存归档。
- **出局后输入列表收缩**：多席独立战斗中单席出局而对局继续时，`required` 仅保留存活手动席；对局结束后 `active` 与 `required` 均为空元组。

## 局限说明

- 仅核对默认离线引擎路径（`Session.match`、`Session.arena` 及通过显式 `factories={"armies": session_factory()}` 接入的 `sim.armies`）；`sim.armies` 属于宿主显式工厂模式，`python -m sim.session` 命令行默认不内置该模式。
- 未覆盖可选 `systems` 扩展模块（外交/市场/圣物等）或自定义外部策略实例的跨进程状态序列化；后者按 `sim.session` 契约由调用方通过 `load(..., policies=...)` 自行恢复。
- `Session.load` / `Session.replay` 通过从第 0 拍重演命令流验证完整性，长局大地图下多次重放开销随拍数线性增长；本套测试采用紧凑合法岛图以保持单测短小。
