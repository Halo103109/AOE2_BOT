# 升时代排队与驻留

[脚本执行进度](host-opening.md) · [对照记录](../experiments/teachers/host-queue.json) · [提取和校验](../tools/host_queue_check.py)

## 排队造成多大的偏差

**Rehoboam 在这一组里升到封建早了 85 秒。** 首次凑足 500 食物提前了 5.5 秒，正式申请提前了 10 秒，排队等待缩短了 75 秒。两个版本的升级本身都用了 130 秒。食物只是其中一个条件，不能用首次达到 500 的时刻直接推算何时发令。

对比 [be3095f](https://github.com/Halo103109/AOE2_sim/tree/be3095f37670befa185f329d197e81fded3222d4) 和 [b332b95](https://github.com/Halo103109/AOE2_sim/tree/b332b9549307bbb44f093b2b5d92cbd5f779451d)。两版加载相同脚本、地图、每席 676 食物的七只畜群和种子 11。每秒推进两个模拟步，其中一次执行 PER 扫描，另一次做间隔管理，截止 1,800 秒。两席都执行原始脚本，允许已登记的模拟近似与经济辅助。时间以秒计。

| 版本和席位 | 首次 500 食物 | 升级发令 | 前置任务 | 等待 | 升到封建 | 最高队长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| be3095f · Rehoboam | 1,307.5 | 1,313 | 4 | 100 | 1,543 | 5 |
| b332b95 · Rehoboam | 1,302 | 1,303 | 1 | 25 | 1,458 | 2 |
| be3095f · 官方 | 736.5 | 737 | 4 | 88 | 955 | 5 |
| b332b95 · 官方 | 488.5 | 600 | 0 | 0 | 730 | 2 |

旧版一直允许最多五项，修订版按战略参数 264 控制当前任务以外的排队数，科技还要受 306 限制。发令取接单后时刻减一 tick。前面无任务时本 tick 就开始，有任务时取前项完成后队首首次出现升级的时刻。数据只适用于这几条跟踪过的单城镇中心开局。两个版本还同时改变了[字段 70](host-fields.md)，没有将整个经济轨迹的变化都归因于排队。此前累积的经济差异会继续影响后续接触。

旧版第 1,665 秒在 Rehoboam 第 1152 条停止，原样保留错误。后版运行到 1,800 秒仍在进行。不能把窗口结束当作战果，也不能据此认定两版都触发了同样的战斗分支。

## 可复查的命令

用两个独立检出目录依次运行。Windows PowerShell 7 下重定向为 UTF-8 JSON。第一项会生成带历史中断记录的文件并返回非零。对照工具只在旧版精确命中预期中断且新版完成时通过。

```powershell
py -3.11 -B -E -S -X utf8 -m tools.host_development_check --sim ../sim-be3095f --releases build/releases --game "D:/Steam/steamapps/common/AoE2DE" --timing --case rehoboam-official > before.json
py -3.11 -B -E -S -X utf8 -m tools.host_development_check --sim ../sim-b332b95 --releases build/releases --game "D:/Steam/steamapps/common/AoE2DE" --timing --case rehoboam-official > after.json
py -3.11 -B -E -S -X utf8 -m tools.host_queue_check before.json after.json --check
```

## 驻留另测

[ea5a482](https://github.com/Halo103109/AOE2_sim/tree/ea5a48200a732cf1d5997808bd06a3518991e71b) 支持 `--timing --shelter`。仍使用相同的地图、畜群、窗口和视野设置。从本机匹配摘要的目录读取每种生产建筑的容量，兵营、靶场、马厩、攻城武器厂各 10 个仅供新兵使用的席位。自动避险和解除时机尚未校准。没有预先指定某个时刻出楼。

每秒单独累加建筑内、室外无货空闲、室外带货空闲的村民读数。每一步按本席自己的对象 ID 区分主动进楼、首次出现就在楼内、从楼内出来、出来就有采集目标、此前在楼内而这一步不再可见。最后一项不推断原因。另存驻留命令回执和脚本调用次数，避免把发过命令等同于产生效果。当前环境验证全部禁作训练。

```powershell
py -3.11 -B -E -S -X utf8 -m tools.host_development_check --sim ../AOE2_sim --releases build/releases --game "D:/Steam/steamapps/common/AoE2DE" --timing --shelter --case core-immortal > shelter.json
```
