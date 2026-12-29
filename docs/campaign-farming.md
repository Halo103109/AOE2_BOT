# 农田建设、交货与续种的任务归属

[普通 1v1](campaign-ordinary.md) · [跨拍控制](campaign-control.md) · [裁判结算](../opening_policy/settlement.py) · [原生短场景](../tests/native_campaign_farming.py) · [固定回执](../tests/whole_farming_host.py)

**本批保留经济和建设混合控制。** 当前宿主无法把农田施工安全地交给 π。只保留建设混合控制仍会拦住规则给空闲农田补派采集者。`FARM_MIXED` 让 π 独占生产、科技、侦察、战术，建设和经济两域仍能接收规则提议。π 仍能选择非农田建设、非农田采集和调工。双方使用同一组模式和底座。保留这些权限不保证底座一定能选到合适的工人。

## 规则证据

- [冻结版 SIM 建设与续种](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/economy.py#L177-L245)分别检查地格、科技、资源和正在占用田地的工人。建田 `build` 需要坐标与项目。续种 `renew` 指向本席已经耗尽的农田建筑编号。普通采集 `gather` 指向本席资源编号。二者不可混用。
- [完工代码](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/economy.py#L704-L746)会把符合条件的最后施工者转到采集，续种会重新填充原资源节点。首发付款者、中途接手者和最终采集者可能不同。续建 `finish` 沿用已付款地基，不能重发 `build` 或 `renew`。
- [原控制器](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/settlement.py#L814-L833)在田地耗尽且无人持有采集任务时才尝试续种。[候选命令编译器](https://github.com/Halo103109/AOE2_BOT/blob/17db99de3c380cbb05b95301c1a0b166763a8882/whole_game/orders.py#L65-L74)禁止策略发起自带资源建筑的建设或续建。[宿主任务续期](https://github.com/Halo103109/AOE2_BOT/blob/17db99de3c380cbb05b95301c1a0b166763a8882/whole_game/authority.py#L153-L188)仅延长原授权，没有下达播种命令和扣款的含义。

## 真实规则的短场景

在云端单进程 CPU 运行 [SIM 4628b3e](https://github.com/Halo103109/AOE2_sim/tree/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb) 的 Python 参考执行器。默认规则摘要为 `f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4`。使用 36 × 18 的明地，2 Hz，城镇中心、磨坊、两名村民和 120 木材。测试只给出目标指令，移动、施工、采集、支付、资源变化、自动转工和回执来自该版 `World`。没有改费用、每田产量或采集速率。

| 游戏时间 | 观察到的行为 |
|---|---|
| 0 秒 | 村民甲建田，扣 60 木材，当前任务变成 `finish` |
| 15 秒 | 地基完工，田有 175 食物。甲自动采集，乙采同一田被拒，未耗尽时续种也被拒 |
| 622 秒 | 田里为零，仓库 170 食物，甲手里仍有 5 食物。乙尝试续种收到 `field_busy` |
| 642 秒 | 最后一趟已交货，仓库 175 食物，甲空闲。乙续种扣掉剩余 60 木材 |
| 644 秒 | 乙停工，甲对原建筑执行 `finish`，没有再次扣款 |
| 658.5 秒 | 同一资源编号恢复为 175 食物。甲自动转为采集，乙空闲。两次付款分别对应第 30 和 1317 拍的完成事件 |

时间与本场景位置、距离和工人动作有关，不作为策略里的定时触发器。此实验没有创建普通对局，没有调用真实整局策略，也不能提供胜率或整局经济稳定性结论。

## 混合控制与复查

1. [本席菜单](../opening_policy/menu.py)依据自有建筑和本席资源编号排除正在 `finish` 或 `gather` 的农民。最后一次交货尚未结束时仍保留这一约束。只在看到新的空闲状态后才重新提供可行调工。底座对这些单位仍按自身规则运行。工人或库存已有策略预留时，规则提议仍受统一保护。
2. `first_batch` 拒绝把经济或建设放入独占集合。混合控制从 `ordinary-campaign-2` 开始登记，当前[校验时钟与换边](campaign-integration.md)的版本为 `ordinary-campaign-3`。旧清单不能重标为新合同。一般控制器仍可单独做六域独占的诊断，不能把诊断配置当作本批常规对照。
3. 局后 `Trial.close().fields` 分开返回建田、付费续种和免费续建的 `FieldReceipt`。每条记录包含席位、下令拍、工人、来源、田地、是否受理、实际扣款及已知结果。被拒绝或尚未完成的项目不补成功标签。自动转工靠之后的本席观察确认。它没有新的策略动作概率。付款归属不用于给 π 增加奖励。普通训练存档不包含这份裁判侧清单，外层需要复查时应另存原始证据。
4. 固定回执另行测试了两次施工的不同工人、错席、错田、费用冲突、规则补派、拒绝和策略预留。场景使用真实候选仲裁方法，时钟和回执为预设数据。原生短场景和这组固定测试证明的环节不同。
5. 要放开农田独占，后续宿主必须先支持付费播种、同一田地排他占用、施工转采集时的授权移交以及转工后明确打断和返程。再以另一名工人完成、旧令迟到、农田被毁、退款和最后一车交货为反例。缺少其中的实际接口时保持混合模式。

按[固定版本导入说明](campaign-control.md#离线复核命令)设置目录。以下命令明确包含一个短时原生场景，不含正式对局。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -c 'import os,sys,unittest; sys.path.insert(0,os.environ["SIM_ROOT"]); sys.path.append(os.environ["WHOLE_ROOT"]); unittest.main(module=None,argv=["test","tests.native_campaign_farming","tests.whole_farming_host"])'
```
