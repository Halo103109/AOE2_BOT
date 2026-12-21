# 编队和生产队列的唯一指挥权

EXEC-02 · [控制层](../tools/command_control.py) · [集成测试](../tests/test_command_control.py) · [脚本接口证据](teacher-control.md)

**离线验收结论。** 本项目模拟器能把同一席位的编队和生产建筑分别交给不同控制器。测试覆盖编队减员、超时、撤销、生产退款、指令被覆盖、回执异常和部分接单。这里没有运行第三方脚本，也没有验证原生 PER 能完成同样的交接。

## 每步如何发令

1. 对局驱动持有一个 `CommandControl(world)`。策略只看自己的 `View` 和获授权的编队或队列。授权检查本席位的对象，队友没有代发权。`squad` 是一组可用移动单位，`queue` 是一座已建成的生产建筑。训练和研究共用同一条队列。重复、交叠、混入失效对象都整组拒绝。
2. `grant` 的 `ttl` 以模拟器 tick 计，有效区间为授予时刻至到期时刻前。`send` 需递增正序号、当前观察时刻和每位成员恰好一条命令。过时命令、复制或已撤销的授权、对象遗漏和同一步重复发送都在进入模拟器前报错。命令本身能否执行由模拟器判断。预留序号 0 给控制层事件和回退。
3. 每个物理步调用一次 `step()`，或者 `flush()` 后由驱动调用 `world.step()`。同一步跨席位合并为一次 `World.issue`，同席位多个生产者争用库存时按授权先后排序。回执携带时刻、授权、序号、原命令、状态和原因。按席位与对象匹配返回值，再核对实际可见订单或队列。`accepted` 仅代表已接单。移动、命中、完工和真实收益仍要分别测量。
4. `revoke` 立即禁止旧控制器继续提交。下轮发令前检查剩余期限、是否跨步漏发、对象是否仍可用、已安装的命令或队列有无可解释不了的变化。撤销尚未发出的命令时返回 `cancelled`。编队回退对在场成员发 `guard`，原地防守、停止主动追击。生产队列保留已付款项目，只有显式 `cancel` 才取消当前队首，提交后队列发生变化则放弃取消。
5. 部分接单、拒绝、回执丢失或重复、超时和状态不符会撤销整份授权。已接单动作可能继续 **一个物理步**，下步回退。仅守卫命令可重试。直到回退确认前，原对象保持预留。重新分配时用新授权，旧序号再大也不能重放。测试中丢失训练回执后仍只扣费一次。

## 可复现实例

以下例子在每秒 4 步下运行。第一步让骑士追击、城镇中心训练。第二步两项授权到期，骑士停止追击，已支付的村民仍会生产完毕。

```python
from sim import Order, Slot, World
from sim.map import Grid
from tools.command_control import CommandControl

w = World(Grid.plain(32, 24), [Slot(2, stock=(50, 0, 0, 0)), Slot(9)])
tc = w.spawn(2, "town_center", (6, 8))
rider = w.spawn(2, "knight", (11, 8))
w.spawn(9, "villager", (15, 8))
bus = CommandControl(w)
raid = bus.grant(2, "raid", [rider], kind="squad", ttl=1)
eco = bus.grant(2, "economy", [tc], kind="queue", ttl=1)
view = w.observe(2)
target = next(enemy.id for enemy in view.visible if enemy.owner not in view.allies)
bus.send(raid, 1, [Order(rider, "attack", target)], observed_tick=view.tick)
bus.send(eco, 1, [Order(tc, "train", item="villager")], observed_tick=view.tick)
assert [r.status for r in bus.step()] == ["accepted", "accepted"]
assert w.counts["trained"] == 0
print([(r.status, r.reason) for r in bus.step()])
assert w.units[rider].order.verb == "guard"
assert bus.owner(2, tc) is None
while w.time < 26:
    bus.step()
assert w.counts["trained"] == 1 and w.observe(2).stock[0] == 0
```

以 Python 3.11 在仓库根目录执行 `py -3.11 -m unittest discover -s tests -p test_command_control.py -v`。14 项测试均用真实的 [World](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/world.py)，每项结束核对经济账本。只有回执故障测试对返回值或异常进行人为干预。三方场景使用席位 2、6 同队对 15，未对人数或队伍结构设固定约束。

## 已知边界

- 唯一指挥权依赖同一场对局使用一个驱动。驱动应只向策略转交所属观察、授权和回执，不将世界或控制总线交给策略。授权是本进程对象引用，不能通过 ID 复制。模拟器快照不会自动复制外部控制层，做分支实验应在发令前建快照或一起复制驱动状态。
- 外部绕过控制层时，只能查出观察可辨认的变化。移动完成转为空闲、接敌移动结束转守卫、队首自然完工都合法。外部直接取消和自然完工都可能表现为队首消失。完全相同的替换或同一步内改回原状无法仅由 `View` 识别。不要把这种诊断当作反作弊保证。
- `guard` 不会自动选择撤退路线，也不能化解已飞出的弹丸。在塔下只停不退仍可能阵亡。战术策略须在授权有效时主动下达脱离命令。同步模拟器回执未实现跨进程延迟或重排协议，实机需另测扫描时差、对象可见性和改令生效时间。
