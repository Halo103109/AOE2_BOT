# 同队微操模块替换与失败回退（离线对照）

[示例实现](../tools/sim_control_swap.py) · [离线测试](../tests/test_sim_control_swap.py) · [控制层](../tools/command_control.py) · [控制层说明](command-control.md)

**仅演示离线模拟器的独立执行层替换。** 本示例只使用项目公开合成规则（[reference.json](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/reference.json)）与 Python 3.11+ 标准库，未接入任何第三方 AI、原生 PER 脚本或实机游戏，不宣称任何实机强度。

## 结构与信息边界

- **复用不改控制层。** 驱动持有一个 `CommandControl(world)`，对同一席位分别授予编队 `squad`（突袭骑士）与生产 `queue`（己方城镇中心训练村民）两份独立授权；敌方诱饵村民亦通过敌方席位的 `squad` 授权移动，全程不绕过控制层发令，不读写控制层或世界私有属性（单测包含 AST 校验）。
- **只凭授权与本席 View 决策。** 两个可替换微操控制器 `BlindChase`（盲追可见敌方单位）与 `CautiousPursuit`（在安全区正常追击打击，仅依据 `View.visible`、`View.memory`、自身 `View.own` 掉血与公开 `Rules` 在已知火力边界前停追撤回）及独立生产控制器 `EconomyController`，均只接收 `(lease, view, own_receipts)`，不接触 `World` 或 `CommandControl`。
- **场景布局。** 地图 `56 × 32`，默认 `hz=4`，准备阶段 `12s`（已侦察组由己方轻骑自然侦察后退回安全点，绝不向 `memory` 注入私有状态），突袭观察窗 `30s`。同一起始快照分叉比较 `none`（无威胁）、`town_center`（8 驻军城镇中心于 `(38, 18)`）与 `castle`（岸线 `water_y=22` 旁岸堡于 `(40, 19)`），两者沿突袭线 `y=18.5` 的开火边界均为 `x=29.62`。

## 实测对照（默认种子 11，`hz=4`，席位 `(2, 7)`）

下表全部由 `python3 -m tools.sim_control_swap` 与离线测试实测产生，每项结束均通过 `sim.economy.audit(world)` 复式账本核对；所有用例均满足单拍单对象接单上限 `max_orders_per_actor_tick <= 1`、失授权后零追击 `post_loss_pursuit_ticks = 0`、零重复付款 `duplicate_payments = 0`。

| 用例 | 火力区时间(s) | 已知危险区(s) | 生命损失 | 存活 | 打击/击杀诱饵 | 编队/生产接单 | 守卫回退 | 生产支出(食)/入队/完工 | 回退/释放原因 |
|---|---:|---:|---:|:---:|:---:|:---:|---:|:---:|---|
| `no_threat_blind` | 0.00 | 0.00 | 0.0 | 是 | 3 / 是 | 1 / 2 | 0 | 100 / 2 / 1 | - |
| `no_threat_cautious` | 0.00 | 0.00 | 0.0 | 是 | 3 / 是 | 1 / 2 | 0 | 100 / 2 / 1 | - |
| `tc_blind` | 15.00 | 15.00 | 100.0 | 否 | 3 / 是 | 1 / 2 | 0 | 100 / 2 / 1 | `actor_lost,actor_lost` |
| `tc_cautious` | 0.00 | 0.00 | 0.0 | 是 | 1 / 否 | 3 / 2 | 0 | 100 / 2 / 1 | - |
| `tc_swap_mid`（第 28 拍换人） | 0.00 | 0.00 | 0.0 | 是 | 1 / 否 | 3 / 2 | 1 | 100 / 2 / 1 | `revoked,hold` |
| `tc_ttl_fallback`（TTL=16） | 0.00 | 0.00 | 0.0 | 是 | 0 / 否 | 1 / 2 | 1 | 100 / 2 / 1 | `timeout,hold` |
| `tc_crash_recover`（异常后换人） | 0.00 | 0.00 | 0.0 | 是 | 1 / 否 | 3 / 2 | 1 | 100 / 2 / 1 | `revoked,hold` |
| `tc_bad_order`（非法目标） | 0.00 | 0.00 | 0.0 | 是 | 1 / 否 | 1 / 2 | 1 | 100 / 2 / 1 | `dispatch_failed,hold` |
| `castle_blind`（岸堡） | 7.25 | 7.25 | 100.0 | 否 | 3 / 是 | 1 / 2 | 0 | 100 / 2 / 1 | `actor_lost,actor_lost` |
| `castle_cautious`（岸堡） | 0.00 | 0.00 | 0.0 | 是 | 1 / 否 | 3 / 2 | 0 | 100 / 2 / 1 | - |
| `castle_swap_mid`（岸堡换人） | 0.00 | 0.00 | 0.0 | 是 | 1 / 否 | 3 / 2 | 1 | 100 / 2 / 1 | `revoked,hold` |

### 边界与对照补充

| 补充用例 | 火力区时间(s) | 已知危险区(s) | 生命损失 | 存活 | 打击/击杀 | 守卫回退 | 生产支出(食)/入队/完工 | 说明 |
|---|---:|---:|---:|:---:|:---:|---:|:---:|---|
| `tc_swap_late_42` | 1.75 | 1.75 | 15.0 | 是 | 2 / 否 | 1 | 100 / 2 / 1 | 进入火力后战中换人，1 拍 `guard` 后脱离存活 |
| `tc_ttl_late_42` | 13.25 | 13.25 | 100.0 | 否 | 2 / 否 | 1 | 100 / 2 / 1 | 火力区内 TTL 到期，`guard` 停追但不撤离，原地阵亡 |
| `tc_queue_ttl_4` | 0.00 | 0.00 | 0.0 | 是 | 1 / 否 | 0 | 50 / 1 / 1 | 生产授权到期保留已付款村民（`preserve_queue`），不影响微操 |
| `unscouted_town_center_blind` | 15.00 | 0.00 | 100.0 | 否 | 3 / 是 | 0 | 100 / 2 / 1 | 未侦察盲追，未看到 TC 即被射杀 |
| `unscouted_town_center_cautious` | 3.75 | 0.00 | 15.0 | 是 | 3 / 是 | 0 | 100 / 2 / 1 | 未侦察靠 `View.own` 掉血脱离存活 |
| `unscouted_castle_blind` | 7.25 | 0.00 | 100.0 | 否 | 3 / 是 | 0 | 100 / 2 / 1 | 未侦察岸堡盲追阵亡 |
| `unscouted_castle_cautious` | 4.00 | 0.00 | 45.0 | 是 | 3 / 是 | 0 | 100 / 2 / 1 | 未侦察岸堡中一轮箭后靠掉血脱离存活 |

- **非零出手验证**：无威胁时 `BlindChase` 与 `CautiousPursuit` 均完成 3 次打击并击杀诱饵；近火力已侦察时 `CautiousPursuit` 在安全区先打出 1 次打击，随后在进入已知射界前主动脱离。
- **对称与稳定性**：双方编号交换 `(2, 7)` ↔ `(7, 2)`（全部 11 项默认用例）及 `(5, 11)` ↔ `(11, 5)` 结果逐项一致；左右空间镜像（`mirrored=True/False`）结果逐项一致；多种子 `seed ∈ {1, 11, 42}` 与 `hz=8` 均保持同样结论。

## 接口缺口与负例报告

以下为按现状复现、未修改 `tools/command_control.py` 的真实接口边界（均已在 `test_interface_gaps_and_negative_controls` 中固化为负例单测）：

1. **无同拍原子交接（1 拍 `guard` 间隙）。** `CommandControl.revoke(lease)` 后在当拍 `step()` 结算完成前，`owner(slot, actor)` 仍占用该对象，同拍 `grant()` 必抛 `ValueError("actor already controlled")`。因此每次战中换人至少产生 1 个物理步的 `guard` 停顿，下拍释放后才能授予新控制器。
2. **`dispatch_failed` 延迟 1 拍回退。** 控制器提交无效目标等触发拒绝的命令时，第 `T` 拍仅返回 `rejected` 与 `revoked(dispatch_failed)` 并保留占位，原先已安装的 `attack` 命令会继续执行 **1 个物理步**；第 `T+1` 拍才由控制层安装 `guard` 并 `released(hold)`，第 `T+2` 拍才允许新控制器接管。
3. **火力区内 `guard` 回退仅停追不撤离。** 如 `tc_ttl_late_42` 所示，授权在进入火力区后失效时，`guard` 能保证零继续追击（`post_loss_pursuit_ticks = 0`），但不会自动选择撤退路线，骑士仍会在射程内阵亡；安全脱离必须由外部驱动在释放后另授健康控制器发出 `move` 命令。
4. **缺少公开续期与关闭中状态查询。** `CommandControl` 未提供 `renew()`、`transfer()` 或 `is_active(lease)`。因 `owner()` 对关闭中的授权仍返回旧 `Lease`，驱动必须自行根据 `Receipt` 里的 `revoked`/`released` 跟踪状态，不能也不能通过私有 `_states` 探测。
5. **`View.Contact` 信息与视野边界。** 敌方 `town_center` 在 `View.Contact` 中不包含驻军人数（`garrison=0` 与 `garrison=8` 观测完全一致），且不暴露敌方射程科技；未侦察时骑士视野 `7.0` 小于 TC（`8.38`）与岸堡（`10.38`）实际开火中心距，未见防御建筑前已受箭伤，纯 `View` 策略无法在首轮受击前预判。
6. **生产队列传输故障不重复扣费。** 负例测试通过模拟 `World.issue` 在提交后抛出 `TimeoutError`，确认控制层返回 `unknown(reply_timeout)` 并于下拍 `preserve_queue`，单次训练只扣 50 食物，但队列授权随之撤销，需由驱动另行重授。

## 离线复现命令

```bash
python3 -m tools.sim_control_swap
python3 -m tools.sim_control_swap --swap-slots
python3 -m unittest discover -s tests -p "test_sim_control_swap.py" -v
python3 -m unittest discover -s tests -p "test_command_control.py" -v
```
