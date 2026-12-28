# π 迁移对局的独立接线诊断

[入口](../pi_match/__main__.py) · [预登记](rl-pi-match-plan.json) · [验收与日程](../pi_match/contract.py) · [执行与重放](../pi_match/runtime.py) · [回执统计](../pi_match/metrics.py) · [迁移验收流程](rl-continuity.md)

要回答的问题是，两份已验收的策略在同一底座上是否给出不同建议，差异是否进入实际接收的命令、实际生产扣款和自然终局。一族只能检验接线，不能估计胜率。评估保持 `formal_admission=false`、`training_eligible=false`、`champion_registration=false`。不训练，不生成学习样本，不读取封存对局，不进入联赛或升级冠军。#10 和 #16 涉及合法菜单预测基线，本诊断不重做那项分析。

## 开局前固定的合同

- 入口基于 BOT `2ab4c6dfa6a30591829017fb61a8fb45d263b2b5`。沿用采集生产者 `7c6ff35decae0de56fe21eacd898b8f19a411af7` 和 SIM `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc`。不修改 `training`、`tools`、`experiments/learning`、`continuity` 或模拟器。
- 验收输入是 2026-12-28 的原始 `continuity adapt clone` JSON。核对 57,987,452 字节、文件 SHA、完整内部封印、历史/目标训练/目标开发三个验收摘要和预训练摘要。两次拟合来自相同目标预算。仅读取 `adapted.model` 和 `target_only.model` 作为控制器权重，`checkpoint` 字段仅是摘要。所有身份和独立复核的固定值见合同源文件。
- 同一份公开 siege-course-v4 规则与开局书保留导出顺序。对照 `open-matrix-v2-5400-early` 完整方案的研究、参考策略和执行源码摘要。比较双方均为模拟代理。受测席固定为第 1 席，使用相同的 balanced Governor、生产权限与攻城预留。每 15 秒贪心决策，镜像只改变地图方向。
- 选择独立盐 `ab-pi-public-20261228-1` 从 2528000 起首个公开 dev 族 `opening-2528018`。核对两张公开表与已验收原件中的分配摘要，排除各 924 族，含诊断、训练、开发、校准、更新、审计、资格、测试、联赛和裁判预留。dev 只表示独立盐下的公开分区。没有向原研究添局。
- 计时上限 5400 秒。每个三元组按 warm、cold、base 顺序执行。两名固定对手各有正反两个方向。四组共享同一族，不作为四个独立样本。

| 编号 | 对手 | 地图方向 |
|---|---|---|
| 1–3 | pressure | 正向 |
| 4–6 | pressure | 反向 |
| 7–9 | range-pressure | 正向 |
| 10–12 | range-pressure | 反向 |

| 固定项 | SHA-256 |
|---|---|
| 日程与评估代码 | `32a4d7add602288526bc51168d93c1581b9207edca990becd3fd8e1f6faecc50` |
| 原 JSON 内部封印 | `aeaba69bcce731de89579f28b3acef931a9db0affd8daf9f2d70ced263b1a827` |
| warm | `454984aae8172d612a23dce9f4065a098fa0a764f878ec2d8d75d87de1451c11` |
| cold | `df0e6321eb50a5d7cff5f778e5f193f76d4817f3a344995d70290f097ed1ffe8` |

## 不跑长局的验收

在仓库根目录使用已有的 CPU Torch 环境。SIM 要用锁定版本的独立干净克隆，`PROFILE` 指向含原序 `match.rules.json` 和 `combined.json` 的公开目录。若缺公开配置，按[迁移说明](rl-open-migration.md)用原版模拟器导出。避免将旧子模块当成目标引擎。以下示例使用 Bash。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pi_match plan
python -B -m unittest discover -s tests -p test_pi_match.py
public=(--engine "$SIM" --profile "$PROFILE")
python -B -m tests.pi_match_smoke "${public[@]}"
python -B -m pi_match smoke "${public[@]}"
```

`plan` 无需引擎或权重。先独立核对并留存表中的日程摘要。任何源码或配置漂移都应重新复核。默认 `smoke` 使用固定随机初始化的小型网络，18 秒上限，独立开局 `opening-2530012`，临时目录自动清理。该夹具不能进入长局。另有两个已验收模型的短验收命令。仅在有权读取原件的环境执行。令 `RESULT` 指向原始 JSON，也可用 `--result -` 从二进制标准输入读入原字节。禁止重排、截取、重签，勿将原件、权重和存档纳入 Git。

```bash
PLAN=32a4d7add602288526bc51168d93c1581b9207edca990becd3fd8e1f6faecc50
accepted=("${public[@]}" --result "$RESULT" --plan "$PLAN")
python -B -m pi_match check "${accepted[@]}"
python -B -m pi_match smoke "${accepted[@]}"
```

`check` 在短测开局比较 12 次零拍预览，核对同组观察和菜单，不推进时间。带验收参数的 `smoke` 只在短测开局使用真模型，结果有独立日程摘要和 `software-only` 标记。它不会创建长局输出目录。

## 由 Dot 分配长局

仅在本轮长局另获主控调度后运行。令 `OUT` 指向源码库和研究根以外的专用新目录，`I` 为主控指定的单个编号。原生 `archive.collect` 只选该编号，使用 `Study.pool(extra)`、`games.schedule/play` 和 `proof.prove(branches=False)`。每次只占一个 CPU 工作进程。保留每次退出码和标准输出封印，放在 `OUT` 以外。输出的摘要用于核对内容，不能证明签发者或时间。

```bash
python -B -m pi_match run "$I" "${accepted[@]}" --out "$OUT"
python -B -m pi_match replay "$I" "${accepted[@]}" --out "$OUT"
python -B -m pi_match report "${accepted[@]}" --out "$OUT"
```

1. `run` 完成一个父局并逐帧重放，成功后写不可覆盖的证明。中断后仍用原编号，已有完整存档只补缺失重放，已有完整证明直接核对。检查 `played_now`、`replayed_now` 和 `receipt`。检查失败时保留原处材料，不换种子。
2. `replay` 可按需额外做一次只读物理重放。与首份独立保存的 `receipt` 对照，禁止覆盖原结果。
3. `report` 只读核对 12 局存档、重算统计和比对已保存的逐局证明。它不会隐式再跑 12 局。缺件、异源、重复局或损坏证明均拒绝汇总。运行错误退出 3，参数错误退出 2，失败不计作未决。

## 如何读报告

- `pairs_changed` 给出每种对照中轨迹不同的组数，分母均为 4。`pairs` 按对手和方向拆开，差值为名称左侧减右侧。轨迹比较不包含模型 ID。每组三方的初始观察和原始规格必须一致。
- `suggestions` 比较每个决策时刻的贪心动作。`issued` 是已下令的序列，含周期内后续命令。`accepted` 只取引擎确认接收的命令。拒绝原因单列。等待中的长期指令本身没有付款凭证。
- `paid` 取原生账本确认的训练和研发扣款，逐项核对时刻、执行者、动作、项目和回执。金额按食物、木材、黄金、石料排列，使用实际扣款总额，不抵销后续退款，也不推算建筑、续种或其他支出。`line_*` 仅计本次策略可调整的兵种生产线。
- `result` 按原生终局原因认定自然胜、负、和、未决。达到时限、按积分裁决和未知原因均保留未决。原始 `status`、`winners`、`ending`、时长及受测席统计可用于复查。公开短测不能推断完整对局表现。

## 本次短测记录

在 Windows 上通过 `py -3.11 -B -m pi_match` 验收，Python 3.11.2、Torch 2.8.0+cpu、单线程，无 GPU 或训练。已验收模型的 `check` 用时 15.73 秒，完成 12 次预览，4 组三方的初始观察与菜单一致，推进 0 拍。随后使用同一对已验收模型执行公开 `smoke`，用时 21.49 秒，12 个父局各 18 秒、各 6 帧，全部逐帧重放通过，零分叉。每个策略的四局合计如下。

| 受测策略 | 决策 | 非委托 | 等待 | 已下令 | 已接收 | 生产实扣 | 可干预兵种实扣 | 未决 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| warm | 8 | 8 | 4 | 72 | 72 | 20 | 4 | 4 |
| cold | 8 | 8 | 4 | 72 | 72 | 20 | 4 | 4 |
| base | 8 | 0 | 0 | 68 | 68 | 16 | 0 | 4 |

两份模型相对基底的建议、下令、已接收和付款轨迹各有 4/4 组发生变化。warm 与 cold 之间四项各为 0/4 组。这个开局的前两次决策尚未区分两份模型。没有自然终局，未运行 5400 秒日程。

| 本次软件凭证 | 内部 SHA-256 |
|---|---|
| 零拍验收 | `7eeebec45c8850653817abcd75029c53752d1dea31003b0b68504167e23de7b2` |
| 真模型短测日程 | `2da1a7a13cb8f169c8c9d4c19c8ff057ecd07ff865541100f789fef0b33254fa` |
| 真模型短测报告 | `b333049ff52565e9a604d30f548054f85a1c809200a88acfded6c27cc4963bb3` |

另用未训练夹具执行 `smoke`，12 局的重放均通过，4 组夹具之间均检出建议、接收和实扣差异。这只验证差异检测通道。13 项独立单测、4 项公开模拟器恢复测试、13 项已有的日程、结局、身份与重放证明回归，以及 3 项引擎微型终局场景均通过。运行已有回归时分开设置 BOT 和模拟器导入路径，避免两个仓库的同名 `tools` 包互相遮蔽。未在真模型上运行长局、正式入场或实机测试。
