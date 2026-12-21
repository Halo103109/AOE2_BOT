# AOE2 Sim 的训练接口

[8 组数据的逐席导出与去重](sim-env-export.md)已核验全部 13 份样本。需要训练时按整局分组，直接取去重后的 7 份。重复跑的 Notebook 与命令行用于验证一致性。

[训练适配器](../training/sim_env/)把同一套 `reset`、`step` 和快照操作用于普通对局、自选兵种竞技场及手工场景。代码只依赖 Python 3.11 标准库和 [sim/](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/README.md)，模拟器可以单独复制运行。旧的 [sim_lab](sim-lab.md) 双动作实验和奖励探针维持各自的版本。

**这里验证采集、隔离和复算。** 内置教师是模拟器的示例控制器，尚未接入 Immortal 或官方 AI。本轮没有训练更新，也没有实机样本。每一步的 `reward` 固定为空，胜者、比分、隐蔽状态和全局伤亡不进入玩家数据。

在模拟器采用按席位分配资源编号后，适配器的本席映射仍保留，能兼容早期版本。当前代码下重新生成并核验了竞技场 12 轮与海岸二打一 45 轮记录。它们位于本机 `build/study-inputs/sim-env-v2/`。历史样本的核心和策略版本不变。

## 生成并核对单席轨迹

从仓库根目录执行。采集自动复算一遍，输出使用新目录。再次检查同一目录可以直接执行 `verify`。已有同名文件会保留。

```powershell
py -3.11 -B -m training.sim_env collect training/sim_env/arena.json build/study-inputs/sim-env-demo/private
py -3.11 -B -m training.sim_env verify build/study-inputs/sim-env-demo/private
py -3.11 -B -m training.sim_env export build/study-inputs/sim-env-demo/private 1 build/study-inputs/sim-env-demo/seat-1.jsonl
py -3.11 -B -m unittest tests.test_sim_env -v
```

- [竞技场配置](../training/sim_env/arena.json)示范两方各自用教师动作自博弈。可更换阵容、科技、地形、时长、侧向和频率。原生 `Arena` 是双边阵容。
- [常规局配置](../training/sim_env/match.json)示范两名受控玩家同队对阵第三席。可自由配置 `teams`、`strategies` 和 `agents`。用 `null` 表示独立阵营，`--book` 可传入开局册，`--rules` 可替换规则。
- 任意编号和多方自选兵种可用 `mode="scenario"`，把 [sim.scenario.v1 场景](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/examples/shore.json)放到配置的 `game` 字段。CLI 保持初始命令，不创建教师标签。通过 Python 可直接传入场景字典或 JSON 路径。
- [collect.ipynb](../training/sim_env/collect.ipynb)示范同一拍分支、生成一方的教师示例和离线复核。运行 Notebook 另需本地 Python 内核。命令行不需要 Jupyter。

## 接入策略

```python
from sim.match import Match
from training.sim_env import Environment, NATIVE, export_seat, save_private

game = Match(teams=(6, 6, 9), terrain="coast",
             strategies=("rush", "balanced", "boom"), limit_s=300)
env = Environment(game, agents=(1, 2), teachers={1: NATIVE, 2: NATIVE}, max_steps=45)
views = env.reset(seed=843012)
snapshot = env.snapshot()
other = snapshot.fork()
other.step({seat: [] for seat in other.active})

while not env.done:
    proposals = {seat: env.teacher(seat) for seat in env.active}
    transitions = env.step(proposals)

save_private(env, "build/study-inputs/sim-env-team/private")
export_seat(env, 1, "build/study-inputs/sim-env-team/seat-1.jsonl")
```

要接自己的策略，可将 `proposals` 换成 `{k: policy[k](env.observe(k)) for k in env.active}`。即使学习者选了另一种动作，教师建议仍单独记录。若省略 `agents`，默认控制显式 `opponents` 之外的全部席位。控制多席的调度程序负责把每个席位的视图只交给对应策略。

| 接口 | 语义 |
|---|---|
| `reset(seed=...)` | 重新建立世界、策略与空历史，返回受控席位到只读 `View` 的映射 |
| `observe(k)`、`space(k)` | 只读本席已知信息。后者的 `attacks(actor)` 列出可下达追击令的敌方观察句柄，`check(orders)` 校验并固化意图 |
| `teacher(k)` | 同一个决策轮重复查询返回相同建议，每轮最多推进一次该席教师状态 |
| `step({k: orders})` | 所有仍在行动的受控席位一次性给出命令。空列表保持现令。内核在同一轮观察上处理所有席位，再推进到下一决策时刻或终局 |
| `snapshot().fork()`、`env.fork()` | 内存分支独立推进世界、队列、弹丸、随机流、本席记忆、对手状态、已缓存的教师建议及轨迹 |
| `trajectory(k)` | 受控席位的不可变记录序列。每条含前后视图、自身意图、教师建议、退出状态、终局与截断标记 |

`NATIVE` 使用当前局面配置的内置控制器。自定义场景缺少默认对手时，必须显式提供回调或 `PASSIVE`，后者不发新命令。对手和教师回调签名都是 `policy(view) -> iterable[Order]`。可传入纯函数或可深复制的可调用对象。有状态的回调应把记忆和随机流保存在实例中。含闭包状态或默认参数的函数会被拒绝。不要依赖共享全局变量、外部文件游标和系统时间。这里是进程内的受信策略接口，没有对任意 Python 代码做安全隔离。

## 训练数据的边界

- 视野只给出己方对象、可见接触、最后目击和已知资源。进攻目标使用观察句柄，不能传入敌方真实编号或已不可见的旧句柄。资源按本席首次观察顺序编号，已有采集命令和己方田的 `resource_id` 同步转换。额外隐藏一座敌堡和一处金矿的测试仍得到逐字节相同的本席 JSONL。
- 意图检查只读本席视图、公开地形和规则。同一单位被重复下令、错误对象、越界坐标、可见占地、已知前置不满足或预算超支都会在推进前拒绝。实际接单仍取决于物理世界与同拍冲突。公开动作是提交意图。完整接单原因只留在私有包，避免用拒令探查隐藏占地。
- `inactive` 表示己方这一席已失去行动资格。队友可能仍在战斗。此时该席从 `active` 移除，若全部受控席位都已退出且比赛尚未结束，可用 `step({})` 继续。自然胜负或和局使 `terminated=True`，内核超时或外部 `max_steps` 使 `truncated=True`。同拍自然终局优先。不会根据剩余血量或兵力强制判胜。
- 交给学习者的单席 JSONL 只含 `view`、`actions`、`teacher`、`next_view`、`inactive`、`terminated`、`truncated`、`reward`。当前决策只能读取 `view`。教师建议可作监督标签，`null` 表示无教师，`[]` 表示教师选择保持现令。不要把下一视图、标签或截断标志输入同一步策略。

## 留存与复算

`save_private` 留存独立源码副本、完整规则与开局、种子、每席命令和教师标签、内核接单记录，以及文件、终态和各席轨迹的 SHA-256。**私有包、实验清单和跨席汇总都应与训练输入分开。** 自定义回调只记录输出，不序列化对象。其实现与模型权重需要作为独立训练材料另存。内置对手和教师会在重放时重新决策。自定义回调则按历史输出驱动，不自动加载代码或 pickle。

`replay` 用当前已导入的受信源码重建轨迹并核对摘要。返回只读记录。想从中途继续训练策略对象，可在同一进程中使用内存快照。磁盘重放没有还原外部自定义回调的任意内部状态。配置文件保留数值的原始 JSON 表示，`1` 和 `1.0` 即使决策相同，配置摘要也会不同。

若仓库已升级，先核对受信历史版本。对自己生成并已核实的本机包，可在其 `private/source` 目录用 `py -3.11 -B -S -m training.sim_env verify ..` 独立重放。不要执行来源未知的归档代码。校验摘要用于发现数据或版本漂移，不具备签名认证作用。

## 岛屿整局

[岛屿长局](sim-islands.md)与上述八次导出分开保存。对照 `fdf2775` 中的 `duel`，在参考规则独立采集种子 82151。每方每 3 秒一次决策，1,200 轮到时截断。两人合计 2,400 条连续记录，1,594 条明确保持，2,339 条具体命令。两席每条建议均等于执行意图，所有命令、空轮、行动席位、决策时刻和终态摘要与直接运行逐条相同。两份 JSONL 每份约 41 MiB。教师仍为例程，奖励全为空。[公开凭据](../experiments/sim-env/islands-v1.json)不含局面和轨迹。

```powershell
py -3.11 -E -S -B -m training.sim_env collect training/sim_env/islands.json build/study-inputs/my-islands/private
py -3.11 -E -S -B -m training.sim_env verify build/study-inputs/my-islands/private
py -3.11 -E -S -B -m training.sim_env export build/study-inputs/my-islands/private 1 build/study-inputs/my-islands/seat-1.jsonl
py -3.11 -E -S -B -m training.sim_env export build/study-inputs/my-islands/private 2 build/study-inputs/my-islands/seat-2.jsonl
```

以上用于新采集。核对已归档的 `sim-env-islands-01` 与 `islands-v1` 两个目录时，从项目根目录执行 `py -3.11 -I -S -B tools/sim_export_review.py --islands`。它先核对预存的清单摘要与 24 个源码及配置文件，再重放教师和双席命令，检查前后视图连续、边界、标签、每席文件与直接对局。两种入口共用同一场对照，不能重复加入训练或分别放进训练和测试集。

## 本轮离线检查

[实测摘要](../experiments/sim-env/smoke-v1.json)锁定内核 `e99fb345afddcf0e676ff51c50f29c15f3ff03af`，保留 22 个来源文件的规范化摘要。四次实验合计 734 条席位记录、278 条教师命令，未出现拒令。保持现令的回合也有记录。席位记录共享对局，不能按独立比赛计数。

| 场景 | 决策轮 | 结果 | 复核 |
|---|---:|---|---|
| 竞技场，种子 843011 | 12 | 第 47 拍自然结束 | 两席各自导出与重放一致 |
| 海岸 2v1，种子 843012 | 45 | 第 270 拍达到外部上限 | 两席各自导出与重放一致 |
| Notebook，种子 843013 | 12 | 第 46 拍自然结束 | 独立 CLI 使用相同参数，配置、命令、单席轨迹和清单逐字节一致 |
| 海岸 2v1，种子 843015 | 304 | 910 秒到时截断 | 控制器依次为 balanced、boom、rush。与 `sim.run.run` 直接执行的完整世界摘要相同 |

原始记录留在本机 `build/study-inputs/` 下的 `sim-env-arena-01`、`sim-env-match-01`、`sim-env-parity-01` 和 `sim-env-notebook-cli-02`。Notebook 的独立运行根目录为 `sim-env-v1-runner`，所生成数据位于其中的 `build/study-inputs/sim-env-notebook-01`。
