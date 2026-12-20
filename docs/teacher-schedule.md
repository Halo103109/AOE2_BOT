# Strategy Builder 的采集配额能否接入离线对照

2026-12-20 · [来源核验](teachers-audit.md) · [适配器](../tools/teacher_schedule.py) · [合成测试](../tests/test_teacher_schedule.py) · [汇总和摘要](../experiments/teachers/schedule-v1.json)

**可以做经济分配的局部对照。** 五份表有 78 个分配节点，其中 54 个给出了整时代、正数村民、无待分派人员的明确配额。去重后有 49 种，覆盖 35 种村民数与时代组合。把相同人数交给 AOE2 Sim 的同一套采集逻辑，换用这些配额，98 对试验中有 94 对的实际交付组合改变。

本次只核验作者公开的 Strategy Builder 输入。没有取得或运行 Immortal 原版、调用编译器、读取实机行为或训练模型。改变交付组合的次数不能用于强度排名。也没有证据表明实际执行程序一定会维持表内配额。

## 两版核验及输入边界

[1.0 Alpha](https://github.com/TMB-2197/aoe2-ai-strategy-builder/tree/da13a7413e017d31bdb681a2df7f3f78f1c1c450) 与 [10 月快照](https://github.com/TMB-2197/aoe2-ai-strategy-builder/tree/1a3773ee598e070d5f26d9161faf5929b717b488) 各按[来源清单](../experiments/teachers/sources.json)检查 17 份本机资料。只有 `readme.md` 改动，涉及编译器文件名大小写和使用门槛说明。五份工作簿、枚举、单位矩阵、设置和计量说明相同，两个版本不能算两份独立示范。

适配器先核对提交号、按相对路径排序的整组 SHA-256、各文件原始字节，再用同一份已核验字节读取工作簿。只接受指定的七个工作表和实际表头。拒绝公式、缺列、负数、浮点数、总人数不守恒、坐标重复或逆行、两轴同增等情况。读取和比较不访问网络。

| 输入 | 可确认的口径 | 处理 |
|---|---|---|
| `vill-numbers` 的 `V`、`A` | 总村民人数和时代进度，0、100、200、300 对应黑暗、封建、城堡、帝王 | 升代途中保留原进度值，不换算为秒，也不自动下达升代命令 |
| `F,W,S,G,U` | 依次表示采食、伐木、采石、采金、尚待自动分派的人数 | 逐行检查五项之和等于 V。用资源名传递，避免把 S、G 互换。保留 U，不能当成空闲人数或任选资源 |
| `build-order` | 说明中的 `eco-level` 可能高于实际村民数，实际列名为 `vill-count` | 68 条非空项目全部保留为未解释来源。没有把它们转换成训练、研究或建造命令 |
| 适用条件与配置 | 表中分为 `positions`、`civs`、`map-style`、`map-type`，最后一张分别给出条件为真和为假的列 | 490 个选择值中有 147 个 `maybe`。不自行确定地图、文明、位置是否可用，也不解释三条额外配置的运行效果 |

口径取自作者的[项目字段说明](https://github.com/TMB-2197/aoe2-ai-strategy-builder/blob/1a3773ee598e070d5f26d9161faf5929b717b488/documentation.md#L3-L11)和[调工说明](https://github.com/TMB-2197/aoe2-ai-strategy-builder/blob/1a3773ee598e070d5f26d9161faf5929b717b488/documentation.md#L79-L98)。自动分配还会参考城镇中心与预期军队，建造、侦察、文明、地图和库存控制都可能改变实际资源人数。本适配器没有这些决策的执行证据。

## 哪些值能用

`parse_points` 返回独立于模拟器的不可变 `Point`。每项包含总人数、时代进度、四项具名人数和待分派人数。`projection` 生成纯数据，包含来源相对路径与摘要、每份分配表的节点、未解释工作表的名称和数量。完整未解释项仍保留在本机经校验的源文件。转换结果不含项目订单、第三方脚本、人口阈值执行器或默认补值逻辑。

| 互斥分类，依表中顺序判定 | 节点数 | 处理 |
|---|---:|---|
| 总人数为零 | 5 | 仅保留坐标 |
| 待分派人数大于零 | 10 | 需要外部经济分配器 |
| 其余升代中节点 | 9 | 未证明模拟器的升代过程与进度刻度等价 |
| `fixed` | 54 | `Point.fixed()` 返回按名称区分的整数配额，其余分类调用会被拒绝 |

作者说明支持线性插值。实际相邻节点有 53 段只改变人数，20 段只改变时代进度。`lookup` 只在这些线段内用精确有理数计算，区分原节点、线段内点、路径外未知。不会沿第二维猜测，也不延长曲线。把轴上每个整数位置列为数学检查点，有 1,227 个内部位置，其中 496 个产生分数人数，731 个全部为整数，另有 271 个位置含待分配人数，后者与前两类重叠。**插值位置全部排除出接单实验**，因为没有确认舍入、自动平衡和过渡时机。它们也不是新增教师样本。

## 接入 AOE2 Sim 的实际对照

固定 [d76811d](https://github.com/Halo103109/AOE2_BOT/tree/d76811deb89c049f83f869d2186562590b2b0300/sim) 的 11 份模拟器与配额文件，使用内置参考规则。每种可用配额做一次原向和一次镜像，镜像同时更换席位。每个方向从同一快照分叉。

1. 单席位、无敌人、无战斗，初始提供城镇中心和充足住房。四种资源各有八个可见采集点。工人初始在中心外侧，库存为零。种子 269111，4 Hz，每次 90 秒。
2. 对照分支用项目现有 `Decisions.quotas`。干预分支只替换起始人数配额，检查时代、村民人数、已占工位与容量。两边后续都由 `Decisions.gather` 从本方 `View` 分配具体地点。每名工人只收到一次采集指令。试验中不建造、不追加生产、不自动改令。
3. 同步检查 `World.issue` 的回执，运行到截止时刻。逐资源检查采集总量等于交付与在途携带之和，交付等于最终库存。另核对源快照不变，比较镜像的配额、实际交付、携带和首次交付步数。

196 个分支共接收 5,272 条采集指令。所有分支都出现正交付且账目守恒，所有分配了工人的资源种类均有交付。49 种配额的镜像检查没有差异。94 对改变了派工数量，94 对改变了最终交付组合。不同配额可能共享同一基线局面，镜像也有依赖，不据此统计胜率。

**适用范围只到局部调工。** 试验能将明确的经济意图落实到可观察、可接单的分支。尚未验证随着人口变化如何切换节点、何时送工人建营、如何处理远矿和敌袭、将资源变成兵种或推进升代。不能将本对照标成 Immortal 的行为数据，或用“越接近表格越好”作奖励。

## 复核

从仓库根目录使用 Python 3.11。单测只用合成数据。实际导入要求已有[两版本机缓存](teachers-audit.md#4-复核与恢复)。缺失、任意字节变化或新版本会停止，工具不联网补文件。加 `--local` 才在已忽略的 `build/study-inputs/teacher-schedule-v1/runs/` 下保留私有数据。

```powershell
py -3.11 -m unittest discover -s tests -p test_teacher_schedule.py -v
py -3.11 -m tools.teacher_schedule --check
```

完整仿真复核使用同一提交的本机归档。首次运行可指定新的本机目录名，第二次用 `--check` 复查原数据，不覆盖既有目录。只核对公开摘要时可省略 `--local`。

```powershell
$work = 'build/study-inputs/teacher-schedule-v1'
New-Item -ItemType Directory -Path $work -Force | Out-Null
if (-not (Test-Path "$work/core-d76811d")) {
    git archive --format=zip --output="$work/core-d76811d.zip" d76811deb89c049f83f869d2186562590b2b0300 -- sim/
    Expand-Archive -LiteralPath "$work/core-d76811d.zip" -DestinationPath "$work/core-d76811d"
}
py -3.11 -m tools.teacher_schedule --probe --pinned --local repeat-01
py -3.11 -m tools.teacher_schedule --probe --pinned --local repeat-01 --check
```

本机 `preliminary` 已完成初跑与完整复算。`schedule.json` 为私有转换明细，`traces.json` 包含两个分支的仿真事件、库存结果和终态摘要，`report.json` 对应公开统计。项目只保留统计与摘要，不公开第三方订单、工作簿、转换明细或含派工的轨迹。省略 `--pinned` 可在工作区核心另做实验，核心摘要不符合时不会通过历史结果检查。
