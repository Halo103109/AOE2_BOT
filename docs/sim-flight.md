# 移动目标的发射与命中时钟

**直航组在修正后有 128 发命中，8 艘运输船仍全部登陆。** 同样的船中途停 4 秒，8 艘全部沉没。修正解决了多算一次位移的问题，远程追击、转向和弹道仍需单独实测。这里没有使用游戏、教师对局或录像。

[逐发诊断](sim-aim.md) · [同开局比较](../experiments/flight/clock-02.json) · [汇总程序](../tools/sim_flight_audit.py) · [时钟测试](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/tests/test_projectiles.py)

## 发生了什么

每秒物理步数为 `h`。旧核心用本步移动前的坐标瞄准，在第 `D` 步飞行结束、移动完成后判定。最短飞行只占一步，却容纳了两步移动。位置与时间戳不一致。现在所有单位先从同一视图判定射程、前摇和冷却，再同时移动，随后按释放时刻的目标位置确定瞄准点和飞行距离。事件记录 `tick`、`aim`、`flight_ticks`、`impact`。命中结算前只多走 `D` 步。即时攻击在本步结算。步骤开始时已满足开火条件的攻击不会因目标恰在本次移动走出射程而取消。

例如目标直航速度 1.45 格/秒，每秒四步，命中半径 0.7 格。一步飞行移动 0.3625 格，二步移动 0.725 格。无散射时前者命中、后者偏离。测试还覆盖 10 和 20 Hz、静止、迎面、横穿与飞行过程中停航。没有预测目标位置或补偿射速。瞬时接触、射击资格和前摇仍随步长离散化。

## 配对重算

固定 [6c1830c](https://github.com/Halo103109/AOE2_BOT/tree/6c1830c9b369af462e633a7e748452cdf2163ea2/sim) 为修正前核心，只替换开火时序和事件记录。两种参数各有 512 个炮击分支和 128 个登陆分支。逐一检查配对的种子、方向、支援、策略、分支时刻世界摘要及脚本，核对四份本地事件流。以下每行只统计 `block` 下 8 个分支的次船。开火次数包含反复射击，不能作为独立样本数。

| 参数与航法 | 开火数，旧→新 | 正伤害次数，旧→新 | 沉船，旧→新 | 上岸人数，旧→新 |
|---|---|---|---|---|
| 帝王基础档，直航 | 272→272 | 0→128 | 0→0 | 32→32 |
| 帝王基础档，停航 | 304→256 | 192→192 | 8→8 | 0→0 |
| 参考档，直航 | 156→156 | 156→156 | 0→0 | 32→32 |
| 参考档，停航 | 272→272 | 272→272 | 8→8 | 0→0 |

登陆面板中，帝王档 16 行指标发生变化，参考档 128 行完全相同。炮击面板中帝王档 120 行、参考档 24 行发生变化。两档主要建筑与炮舰被毁的总次数均未变，参考档守方舰船损失从 272 增到 280。参考档的喷火伤害即时结算，其他武器仍有飞行时间。原表和旧核心均保留，不用这里的模拟命中率估算真实拦截概率。

另重跑了[参考档诱敌](../experiments/lure/clock-03/reference/summary.json)与[城堡时代基础档诱敌](../experiments/lure/clock-03/castle/summary.json)。后者隐蔽城镇中心下追击骑士第一次受伤从旧报告的 8.5 秒提前到 6.6 秒，撤回会合从 25 秒提前到 22 秒。海上的 4 条先受击再起步仍标为协议不支持。诱敌实验跨过多次核心修复，仅作回归观察，未用来隔离单项改动。

## 复核

从此报告提交的项目根目录运行。任何改动会改变摘要。`$root` 需选用空目录，已有文件时使用相同路径加 `--check` 只读复算两轮。帝王基础档由[数据适配](sim-profile.md)生成。`git archive` 只读取本项目历史。原始轨迹及表格随[本机归档](study-archive.md)保留，实际试验目录为 `build/study-inputs/flight-02/`。

```powershell
$root = 'build/study-inputs/flight-review'
New-Item -ItemType Directory -Path $root
git archive --format=zip --output="$root/prior.zip" 6c1830c sim
Expand-Archive -LiteralPath "$root/prior.zip" -DestinationPath "$root/prior"
foreach ($name in 'imperial','reference') {
    $extra = @()
    if ($name -eq 'imperial') { $extra = @('--rules','build/study-inputs/landing-v1/imperial.rules.json') }
    py -3.11 -c "import sys; sys.path.insert(0,'$root/prior'); import tools.sim_landing_report as t; t.main()" --split panel --output "$root/prior-$name" --trace "$root/prior-$name.jsonl.gz" @extra
    py -3.11 -m tools.sim_landing_report --split panel --output "$root/release-$name" --trace "$root/release-$name.jsonl.gz" @extra
}
py -3.11 -m tools.sim_flight_audit $root
py -3.11 -m unittest sim.tests.test_projectiles tests.test_sim_flight_audit -v
```
