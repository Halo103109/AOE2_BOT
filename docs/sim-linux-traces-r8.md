# Linux 独立逐拍复算：四种标准整局（linux8）

本文记录在 Linux 上对已复核候选 `a22f8ffa681d6daf8ac0f3d5b88aef45b3d2d331` 独立复算四种标准整局的逐拍镜像轨迹，供主控跨平台比对。紧凑摘要见 [linux-traces-r8.json](../experiments/sim-completeness/linux-traces-r8.json)。本次只用该提交中的公开合成规则 `sim/standard.json` 和开局 `sim/combined.json`，没有修改内核、场景或判定口径，也不对 Windows 一致性下结论。

## 运行条件

- 源码：提交 `a22f8ffa681d6daf8ac0f3d5b88aef45b3d2d331`，`sim/` 树 `4308a6a0e7ea05bf6ea90742b78eade85f90ca5d`。运行时 `sim/` 与 `tools/` 无本地改动。工具和输入的 blob 见摘要的 `source` 字段。
- 主机：Linux 6.8.0-64-generic x86_64，glibc 2.39，CPython 3.12.3，单进程顺序执行。
- 规则指纹 `24ddde3f…6d9583`，开局摘要 `d536ca15…61cddb`。四局记录的值一致，与 `sim.Rules.load` 和 `sim.rules.digest` 在本机重算的结果也一致。
- 调用：每个场景各起一个进程，执行 `tools.sim_release_review.record_traces("standard", Path("build/sim-linux-traces-r8"), "linux8", 17, [n])`，`n = 0..3`。命令行 `--probe standard --index n` 调用的是同一个函数，只是另外要求提供离线包路径。场景来自 `acceptance.skirmishes(4200)`，默认 2 Hz，决策间隔 3 秒。整批限时一小时，单场景沿用工具内置的 1800 秒墙钟上限。
- 原始输出保存在工作树中被忽略的 `build/sim-linux-traces-r8/`：`linux8-trace-standard-s17-{0..3}.json` 和 `run.log`。这些文件不提交，各文件的 SHA-256 记录在摘要的 `source_sha256` 字段中。

## 结果

| 序号 | 地形 | 席位与队伍 | 状态 | 已核拍数 | 对局时间 (秒) | 最大位置误差 | 最早差异 | 墙钟 (秒) |
|---|---|---|---|---|---|---|---|---|
| 0 | open | 2 席各自为战，balanced×2 | matched | 7873 | 3936.5 | 7.1e-15 | 无 | 77 |
| 1 | coast | 3 席，队伍 (1,1,2) | matched | 8400 | 4200.0 | 0 | 无 | 173 |
| 2 | islands | 2 席各自为战 | matched | 8400 | 4200.0 | 0 | 无 | 111 |
| 3 | open | 3 席各自为战，balanced/rush/boom | matched | 5329 | 2664.5 | 0 | 无 | 126 |

合计 4 个场景，8 个方向，全部为 `matched`，共核对 30002 拍。整批耗时 494 秒，在一小时预算之内。8 个方向的初始、末次和事件指纹汇总为 `directions_digest = aeef44bc13a489c6c1882b5398d33e8a13e0ddd8c4920a6832fd5f1582d37d02`，各方向的完整指纹见摘要中每个场景的 `runs` 字段。

每一拍都比较了正反两个方向的事件、在途投射物、单位、资源点和玩家状态。每个决策拍还比较了指令和回执。位置容差为 1e-5，数值容差为 1e-9。场景 0 的最大误差 7.1e-15 出现在第 2812 拍的一名村民上，属于浮点舍入量级，远低于容差。

## 附加核对

- 在新进程中用 `match.setup(..., reverse=False/True)` 重新生成四局的开局状态。8 个初始指纹全部与轨迹中记录的一致。
- 每局正反两个方向的初始、末次和事件指纹各不相同。这说明镜像确实改变了状态，没有把同一方向复制成两份。

## 已知限制与未做项

- 场景 0 和场景 3 在 4200 秒上限之前结束：探针在任一方向出现终局结果时停止，两个方向在同一拍停止且状态一致。轨迹文件只记录停止时间，不记录胜方。胜方需要从同种子的验收面板行（`reverse=False/True`）中核对。
- 本单没有跑验收面板，因此没有用 `verify_trace` 把轨迹和面板行绑定。主控可以用同一种子的标准面板，在 `review` 中把这四份原始轨迹（stage `linux8`）一起复核。
- 没有复跑全仓单测、catalog/work 数据档、Rust 原生内核或额外种子。没有声明与 Windows 一致，也没有声明实机强度。
- 墙钟时间受本机负载影响（运行期间 2 核，负载约 4），只作参考，不能当作性能基准。

## 复测

```sh
git checkout a22f8ffa681d6daf8ac0f3d5b88aef45b3d2d331
for n in 0 1 2 3; do
  python3 -c "import sys; from pathlib import Path; from tools.sim_release_review import record_traces; record_traces('standard', Path(sys.argv[1]), 'linux8', 17, [int(sys.argv[2])])" "$OUT" "$n"
done
```

`$OUT` 必须是一个已存在、且不含同名文件的目录。复测时比较每个场景的 `status`、`ticks_checked`、`runs` 三组指纹和 `max_pos_error`。`elapsed_s` 与机器有关，不参与比较。
