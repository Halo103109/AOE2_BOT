# 移动靶和登陆拦截的短局核查

2026-12-20 · [shot-v2 预登记](../experiments/shot-calibration/protocol-v2.json) · [校验器与离线驱动](../tools/sim_shot_calibration.py) · [单测](../tests/test_sim_shot_calibration.py) · [实机空表](../experiments/shot-calibration/pilot-native.csv) · [仿真空表](../experiments/shot-calibration/pilot-sim.csv)

**实机已测 0 次。** 首轮安排 14 次短观察，计量窗共 120 游戏秒，另计场景布置、预行和重置。先看近远两次静止试射能否分辨首次喷射与扣血。若现场无法量到运动或开火，保留失败记录，避免耗完后续实机时间。工具只在本机处理文件和 AOE2 Sim。

本协议独立于 [lure-v1](sim-calibration.md)。旧协议保留原来的行、分组和判定。在[城堡档海上试跑](sim-lure.md)中，战船在 0 秒受理，0.1 秒发射，1 秒命中，1.7 秒才首次移动。旧表要求先移动后命中，四行只能记为 `unsupported`。v2 分开记录受理、射手首次移动、首次释放、首次正伤害。开火可以早于首次移动，射手也可以始终原地。它不替代旧协议的追撤排名。

## 首轮要区分的情况

| 条件 | 一次观察 | 只改变什么 |
|---|---:|---|
| `static_near`、`static_far` | 各 4 秒 | 一艘喷火船对静止空运输船，中心距分别为 1.5 和 3.25 格 |
| `cross_near`、`cross_far` | 各 4 秒 | 相同距离，运输船事先达到稳定横向航速 |
| `pause_far` | 4 秒 | 与远距横穿同初态，在 0.25 秒下令停船，1 秒后恢复原航线 |
| `direct`、`rally` | 各 20 秒 | 两艘喷火船拦截一艘载 4 名骑士的运输船。前者直航，后者在 0.25 秒下令停船，4 秒后恢复 |

每组沿东、西各一次，西向将所有横坐标变成 `48−x`，对调玩家 1 和 2，倒序执行七个条件。东向射手席位 1，运输船席位 2。`pilot` 的 Q01 共 14 次。`dev` 的 Q02 预留 14 次，`holdout` 的 Q03、Q04 预留 28 次。相同场景的两方向、动作、重复、弹丸和仿真频率均不算独立样本。未运行后两组对局。后续评估应先锁定候选、采集精度、频率和阈值，避免逐一查看保留局面后调参。

### 现场布置

- 目标 Build 188329，双方选法兰克、帝王时代、无额外研究。满血喷火船 529、运输船 545、骑士 38。只放指定单位，不加岸防、伤害、治疗、科技或其他目标。仿真配置使用基础属性，未施加文明效果。若实际对象形态、升级、自动攻击或位置无法按要求设置，记录差异并填失败状态。
- 局部区域 48 × 32，`9 ≤ x < 39` 为水面，两侧是空岸。Q01 东向运输船在 `t=0` 通过 (24.5, 15.5)。单船射手与它的 x 坐标相同，y 增加表中 `offset_y`。双船试验的第二艘沿 y 反向等距放置。距离按船心测量。精确布局由 `layout(row)` 和表中固定列给出，不沿用旧诊断的船体边缘距离。
- 每次由满血初态开始。射手保持原地，开火前禁止攻击。移动组在起点前稳定直航至少 1 游戏秒，到指定横截线时允许射手原地开火，记发令时间为 `t=0`。目标继续沿同一 y 驶向 (38.5, 15.5)。只有预定停船组中途停留。静止组不下移动命令。记录实际时刻和位置，不能把计划时间填入观测列。
- 登陆组在出发岸真实装载 4 名骑士。到对岸水格后向相邻陆格 (39.5, 15.5) 卸载，统计实际上岸人数。沉船时未上岸的乘员计损失。截点仍在活船里的乘员单列。这个短局隔离航道火力，不含诱饵识别和后续陆战。

## 如何记录

`status` 之前均为固定列，保持原行数、顺序和文字。待测行从 `status` 起留空。完成后将时间写成相对发令的游戏毫秒。可以写单一整数，也可写闭区间，例如 `240..280`。能确定在窗内未发生填 `-`，允许但无法分辨的事件填 `?`。录屏帧时间应先转换为游戏时间。多次扣血并在一帧时不能推断单发伤害。

| 观测列 | 填写约定 |
|---|---|
| `status` | 完整观测填 `ok`。无法执行用 `rejected`、`unsupported`、`script_error`、`unobserved` 或 `interrupted`。失败只写状态，保留原始失败证据 |
| `runner`、`sim_trace`、`native_capture`、`fixture` | 手工留空。`bind` 只绑定已有实机证据，不代填测量。仿真和合成数据使用独立列 |
| `range_mt`、`crossing_error_mt`、`speed_mt_s` | t=0 时第一艘射手与目标的中心距离、目标距预定截线点的绝对偏移、此前 1 秒目标实际位移除以时间。位置用千分之一格，速度用千分之一格每秒，静止速度为 0。不能据此假定有千分之一格精度 |
| `ack_ms`、`shooter_move_ms` | 射手首次受理，不可见可填 `?`。任一射手首次移动，正常全程原地填 `-`。发生移动仍记录，单列偏离固定守位 |
| `release_ms`、`repeat_ms`、`fire_count` | 首次可辨释放、同一射手第二次释放、窗内可分辨的总释放次数。无法分清连续喷火填 `?`。两艘船的首次释放取较早者，重复时刻填 `-`，总数合计。确认没有开火才填 `-,-,0` |
| `hit_ms`、`hp0`、`hp_end`、`first_loss_hp` | 首次实际扣血、初始与截止生命、第一笔可辨生命下降值。确认无伤填 `hit_ms=-` 和 `first_loss_hp=-`。有伤但首笔大小无法分辨可填 `?`。沉船剩余生命为 0 |
| `stop_ms`、`resume_ms` | 干预后的首次静止采样和首次恢复移动采样。无停船干预时均填 `-`。停船中沉没，恢复时刻填 `-` |
| `unload_ms`、`unloaded`、`sink_ms` | 第一人实际上岸时刻、截至窗口累计上岸人数、船沉没时刻。无人上岸填 `-,0`。未沉填 `-` |

无法确认必填事实时整行记 `unobserved`。同一个数字不能兼作“未知”和“没有发生”。喷火是否命中先用**是否产生正伤害**和实际生命损失衡量。释放到首次扣血的间隔还会受前几次射失影响。窗口末端仍在飞行的弹丸无法判为射失。不会把第一帧扣血当作第一发必然命中，也不以扣血次数除以发射次数来推断命中率。

## 实机证据与核对命令

以下命令使用 PowerShell 和 Python 3.11。`plan`、`bind`、`simulate` 都拒绝覆盖自己的输出。每批使用新的本机目录。额外分组需给各命令加同一个 `--split dev` 或 `--split holdout`。

```powershell
$root = 'build/study-inputs/shot-v2'
$n = Join-Path $root ('native-' + [guid]::NewGuid().ToString('N'))
py -3.11 -m tools.sim_shot_calibration plan "$n/draft.csv" --source native
Copy-Item -LiteralPath experiments/shot-calibration/native-runner.example.json -Destination "$n/runner.json"
py -3.11 -m tools.sim_shot_calibration check "$n/draft.csv" --source native
```

1. 在 `draft.csv` 录入观测。每次保留独立的原始记录 `001.capture`、`002.capture` 等，编号对应 `run`。可以是实际场景日志或短视频的本机副本。需涵盖场景身份、初态、命令与观测。失败行也要有来源。文件不上传。
2. 确认实机条件后再在 `runner.json` 中把 `origin` 写成 `local-game-observation`，写清 `method` 的场景版本、时钟、测距方式和取样步骤。`resolution_ms` 填整数 1 至 1000，表示最细可辨的游戏毫秒。非边界时刻的区间至少覆盖相应数量的毫秒。只读秒显示无法支持精细弹道结论。
3. 在真实资料齐全时执行以下命令。`bind` 读取配置和原始证据摘要，写出 `observations.csv` 与 `receipt.json`。既有批次需修订时保留原批次，另开目录。`--verify` 会检查摘要和转录表。普通 `check` 只看结构与进度，不能证明现场量过。

```powershell
py -3.11 -m tools.sim_shot_calibration bind "$n/draft.csv"
py -3.11 -m tools.sim_shot_calibration check "$n/observations.csv" --source native --verify
py -3.11 -m tools.sim_shot_calibration compare "$s/observations.csv" "$n/observations.csv"
```

`$s` 是下节生成的单个模拟批次目录。缺行或整行失败不出误差表。来源混用、同一份原始证据复用、已绑定文字被改、时序与生命损失矛盾均会拒绝。签收摘要能发现文件变动，不能认证人工陈述。必须独立复核实机资料与场景等价性。单测专用的合成行带 `fixture-` 来源，仅走 `synthetic_only` 路径。

## 仿真复核

[模拟摘要](../experiments/shot-calibration/sim-pilot-receipts.json)对应 [687b38a 的核心](https://github.com/Halo103109/AOE2_BOT/tree/687b38a780396d65df0d41d755ac415205dd45f1/sim)。它在移动完成后取瞄点，和[旧瞄准诊断](sim-aim.md)的时序不同。`--pinned` 使用本机归档并核对 8 个核心文件。省略该选项使用工作区版本，另存新的运行摘要。

```powershell
py -3.11 -m unittest discover -s tests -p test_sim_shot_calibration.py -v
$root = 'build/study-inputs/shot-v2'
New-Item -ItemType Directory -Path $root -Force | Out-Null
if (-not (Test-Path "$root/core-687b38a")) {
    git archive --format=zip --output="$root/core-687b38a.zip" 687b38a780396d65df0d41d755ac415205dd45f1 -- sim/
    Expand-Archive -LiteralPath "$root/core-687b38a.zip" -DestinationPath "$root/core-687b38a"
}
$batch = Join-Path $root ([guid]::NewGuid().ToString('N'))
$s = Join-Path $batch 'reference-4'
py -3.11 -m tools.sim_shot_calibration simulate $s --pinned --hz 4
py -3.11 -m tools.sim_shot_calibration check "$s/observations.csv" --source sim --verify
py -3.11 -m tools.sim_shot_calibration compare "$s/observations.csv" experiments/shot-calibration/pilot-native.csv
```

最后一条预期得到 `incomplete`。需要帝王档时，按[数据导出说明](sim-profile.md)准备本机基础数据。用以下命令生成单独规则和审计文件。每次输出含来源、模型和脚本摘要、逐试次初态与终态摘要、目标位置、动作与射击事件、测量表和签收文件。按 `receipt.json` 的 `sheet_sha256` 核对对应规则及频率。

```powershell
$rules = Join-Path $batch 'imperial.rules.json'
py -3.11 -m tools.sim_profile overlay build/sim-data/rules.json --age 4 --output $rules
foreach ($hz in 4, 8, 16, 32) {
    $s = Join-Path $batch "imperial-$hz"
    py -3.11 -m tools.sim_shot_calibration simulate $s --pinned --rules $rules --hz $hz
}
```

### 只使用仿真数据的预检

两档规则各跑 14 个试次 × 4 种频率，共 112 条。重新执行并逐文件核对一致。换边两个方向的测量列相同。`cross_far` 与 `pause_far`、`direct` 与 `rally` 分别核对干预前状态摘要。以下为帝王档目标每次实扣生命，初始 70。

| Hz | 静近 | 静远 | 横穿近 | 横穿远 | 远距停 1 秒 | 载兵直航 | 载兵停 4 秒 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 45 | 39 | 6 | 0 | 6 | 12 | 70 |
| 8 | 45 | 39 | 12 | 0 | 9 | 24 | 70 |
| 16 | 48 | 39 | 15 | 0 | 12 | 30 | 70 |
| 32 | 48 | 39 | 18 | 0 | 12 | 36 | 70 |

帝王档载兵直航均能让 4 人登陆，停船则在约 2.97 至 3.25 秒沉没。参考档初始 100，直航扣 30，停船扣 78，两者均能让 4 人登陆。参考档还采用即时伤害、不同速度与射速。不能把差异全归因于弹道。此处是固定守位几何，不能与 SEA-05 追击分支按发射次数直接换算。

## 怎么看误差

- 报告按族、场景、条件、朝向保存，给出仿真减实机的差。时间区间分别计算绝对误差下界与上界。下界超过阈值记 `flags`，仅上界超过记 `uncertain`。一个方向的异常保留在整组中。`-` 与实测事件相遇是发生与否不同，`?` 单列为未知。
- 释放、复射、首次扣血、停与走、首次伤害间隔、周期暂以 250 毫秒筛查，卸载与沉没用 500 毫秒，损失比例用 1000 基点。几何偏差、速度差、射手追出、未开火、起始生命不同和人员去向另标。每方向另算移动相对静止、停船相对直航的损失差。阈值属于工程诊断，未根据真实观测校准。
- 每份结果的 `training_eligible` 均为 `false`。目前近距损失仍随物理步长明显变化。即使一次实机对得上，也应先复核计时误差、喷火连续性、撞击范围和重复性，再单独决定哪些场景可用于训练。
