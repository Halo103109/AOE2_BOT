# 项目进度怎么维护

[根目录 ROADMAP](../ROADMAP.md)展示当前状态。每个小目标由一个稳定编号跟踪。[plan.json](plan.json)只写目标、验收条件和依赖，[events.jsonl](events.jsonl)按行追加进展。生成的总览随同两份源数据提交。无需启动游戏、登录或联网。

2026-12-29 起优先看[当前方向](../docs/ai-direction.md)。总览开头的生产说明来自旧模板，用于理解历史基线。0.7.4 置顶跟踪[独立单机回传](../docs/llm-live-probe.md)，不阻塞 0.7.5 的[整局策略](../docs/rl-whole-game.md)和 0.7.6 的[常规训练](../docs/rl-regular-training.md)。待办 PER-01 改接 REG-06。POOL-02 移至 0.8.2，三种正式对手过线后方可进入正式联赛。ROLE-02 在联赛后推进。保留原编号和既往验收记录。

## 每次接手

在仓库根目录运行，使用 Python 3.11 标准库。

```powershell
py -3.11 -m tools.roadmap check
py -3.11 -m tools.roadmap next --mode local
py -3.11 -m tools.roadmap history SEA-00
```

`next` 可省略环境筛选。`local` 为离线工作，`gpu` 和 `game` 分别列出需要 GPU 和实机时间的工作。按进行中、待验证、待开始排列，同一状态按计划顺序。工具只列出可推进的任务，不申请资源、不占用前台。

## 记录一次进展

`record` 每次追加一行并重建 [ROADMAP](../ROADMAP.md)。下面是命令格式示例，请按实际任务和观测结果填写。不要为演示运行写入正式记录。

```powershell
py -3.11 -m tools.roadmap record SIM-02 doing --note "已实现固定种子，分支隔离仍在测试"
py -3.11 -m tools.roadmap record SIM-02 review --note "轨迹已能重现，等待独立视野回归"
py -3.11 -m tools.roadmap record SIM-02 done --note "记录测试配置、结果和仍未覆盖的范围" --evidence docs/实际验收报告.md
```

| 状态 | 使用条件 |
|---|---|
| `todo` 待开始 | 新任务默认状态。方案废弃、回到待办时记录原因 |
| `doing` 进行中 | 已开始，记录做了什么、下一步是什么 |
| `review` 待验证 | 实现完成或旧证据失效，尚欠测试或实机确认 |
| `blocked` 受阻 | 记录具体阻碍和解除条件。单纯等待前置用 `needs` 表示 |
| `done` 已验收 | 所有前置已验收，本项满足书面条件，并提供仓库内的证据文件 |

- 结论、版本、场景和主要指标写入证据。工具检查路径存在及依赖关系，证据是否充分由维护者判断。历史证据文件保留至原路径。文档设计、实现、实测和正式验收分开记录。
- 验收失败时保留原记录，追加 `review`、`doing` 或 `blocked`。一个已验收任务被重开后，依赖它的已验收项逐级回到待验证，修好源头后仍需逐项重新验收。`history` 查看该编号的直接记录，联动复核原因见总览及前置项记录。
- 单次 Colab 训练的步数和曲线交给[训练记录](../docs/persistent.md)。里程碑只在产生新结果、受阻或结论改变时更新。不要提交原始录像、账号、聊天、密钥或未获许可的第三方文件。
- 允许先登记部分进展。缺少前置或证据不能验收。不要用已训练代替已部署，或用模拟胜率代替实机验收。

## 新增版本或小目标

在 `plan.json` 追加版本或在合适的里程碑添加任务。`id` 唯一且不复用，`accept` 写可核对的结果，`mode` 默认 `local`，`needs` 只引用更早列出的任务，避免环形依赖。实质性更改验收条件时保留旧任务并新建编号，或显式重开旧任务。版本顺序不强制串行。

```powershell
py -3.11 -m tools.roadmap build
py -3.11 -m tools.roadmap check
py -3.11 -m unittest discover -s tests -p test_roadmap.py
```

`check` 校验结构、日期顺序、编号、前置、证据路径及总览内容。若多个分支同时更新，按日期保留所有记录，同日按实际依赖顺序合并，再生成总览。提交前检查差异，将验收证据、源数据和总览一并同步。
