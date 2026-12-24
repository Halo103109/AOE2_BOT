# G 全局裁判 v1：离线训练、校准与只读推断

2026-12-24 · [局面价值研究](ab-value.md) · [离线流程](rl-loop-runtime.md) · [验证方案](net-validation.md)

**目前只有软件，没有训练过的裁判。** 下面的检查都用公开的合成数据，不能说明真实预测能力，也不能说明增长趋势有用。真实对局数据由独立的数据端提供。

G 同时看到双方状态，只用于离线评估。它不接奖励、Q、在线控制或实机，也不供任何玩家控制器引用。`tests/test_referee_value.py` 会检查仓库内没有其他代码引用它。

## 要回答的问题

同样的数据划分、训练次数和随机种子下，加入 60、300、600 游戏秒的真实历史变化，是否比只看当前快照更准？

| 模型 | 用途 |
| --- | --- |
| 先验 | 只用训练集的平局比例，胜负对半 |
| 线性 | 双方标量差的加权和，系数可直接阅读，不读格子 |
| 共享席位网络 | 双方共用一个编码器，另有一个小卷积读取 12×12 格子 |

线性和共享网络各有 `snapshot`、`history` 两个版本，共四种。两个版本的输入形状、初始权重、批次顺序和更新次数相同，快照版只是把趋势列全部标为缺失。没有提前停止。

**对称性由结构保证。** 双方换序后胜负概率互换，平局概率不变。格子做翻转或旋转后预测不变。若数据端在标量里放入绝对坐标，这一项不受镜像保证。

## 输入与隔离

- 模型只接收数值、掩码、格子、格子掩码和计划中列出的 context 类别。`tick`、`hz`、采样原因、对局编号、开局族、分区、种子、哈希和标签都不进入张量。
- 特征名含身份或终局字样时拒绝整个包。缺失值只看掩码，占位数字不影响结果。
- 趋势的掩码为 1 时，对局必须已经进行了相应时长，否则拒绝。达到终局时刻的帧会剔除，因为它已显示结果。
- 某个 context 取值至少出现在两个训练开局族才进入词表，避免它变成开局编号。
- 未决和无效对局没有训练标签。未决比例按开局族统计，并随每条预测给出。以时限或计分为原因的“胜、平、负”标签会被拒绝。
- `test` 分区默认不解码。读取时仅计算整个文件的摘要，并从原始字节中取对局编号和分区名，其内容不会解析。只有 `final` 能打开它。
- `final` 会先写下回执，绑定数据包和已冻结的选择。同一结果目录内，换计划或模型后不能再次打开。**换一个结果目录可绕过此限制，因此正式评估须固定使用同一目录。**

## 与数据端待核对的格式

工单没有写明下列细节。模型端先采用这些约定，不符时报错，不会猜测。

| 项目 | 模型端当前约定 |
| --- | --- |
| 版本 | `manifest` 顶层的 `engine`、`rule`、`controller`、`producer`，非空文本或对象 |
| 对局清单 | `records` 列表，每项含 `match_id`、`family`、`split`、`recording`（录制的 SHA-256） |
| 分区 | `families` 为开局族到分区的映射，分区名沿用 `train`、`dev`、`calibration`、`test` |
| 文件摘要 | `files` 为文件名到 SHA-256 的映射 |
| 帧 | 双方数据放在 `players`，每行只含 `side`、`values`、`mask`、`grid`、`grid_mask` |
| `grid_mask` | 与 `grid` 同形，通道 × 12 × 12 |
| context | `{"shared": {…}, "players": [{…}, {…}]}`，后者与 `players` 同序 |
| context 类别 | 共用 `map`、`map_size`、`rules`、`start`，每方 `civ`、`policy`、`policy_version`。可在计划中改名增减 |
| 趋势命名 | 名称含 `60`、`300` 或 `600`，可带 `s`，例如 `delivered_rate_300s`。含 rate、growth 等字样却没有窗口时拒绝 |
| 标签 | `match_id`、`perspective`（等于 `side`）、`outcome`、`reason`、`end_tick`、`evidence`，每局两行 |
| 布尔值 | 帧内不使用 `true`、`false`，掩码写 0 或 1 |

清单和帧的其他顶层字段会列在 `ignored` 中，不使用。

## 在 Dot 上执行

环境需要 Python 3.11 以上、NumPy 和 PyTorch。训练命令须带 `--confirm-training`，**不要在 VPS 上执行**。

先做最小验收，它只用合成数据：

```bash
python -m unittest tests.test_referee_value
AOE2_REFEREE_TRAINING_TESTS=1 python -m unittest tests.test_referee_value_model
```

第二条包含真实优化器运行，核对重复训练一致、中断恢复一致、损失下降、校准不变差、最终评估不改选择。也可单独运行 `python -m tools.referee_value acceptance 新目录 --confirm-training`，`"ok": true` 为通过。

拿到真实数据包后：

1. 运行 `python -m tools.referee_value inspect PACKAGE`。此步不训练，列出覆盖、趋势字段和 `holds`。
2. 复制 [plan-v1.json](../training/referee_value/plan-v1.json)，填写 `analysis`，例如 `{"growth": "经济交付的 300 秒变化字段", "collapse": "军队价值的 60 秒变化字段"}`。查看任何模型结果前冻结计划。
3. 再次运行 `inspect --plan PLAN`，直到 `holds` 为空。
4. 依次执行：

```bash
python -m tools.referee_value fit PACKAGE --plan PLAN --confirm-training
python -m tools.referee_value calibrate PACKAGE --plan PLAN
python -m tools.referee_value compare PACKAGE --plan PLAN
python -m tools.referee_value final PACKAGE --plan PLAN
python -m tools.referee_value predict PACKAGE --plan PLAN --input OTHER --split dev --output 预测.json.gz
```

默认结果目录为数据根目录下的 `training/referee-value`，可用 `--out` 指定。中断后重跑 `fit` 会从最近检查点继续。计划、数据包、模块源码或 PyTorch 版本变化后，旧检查点不能续用。

## 怎样判定

- **统计单位是开局族。** 每个开局族权重相同，族内各局相同，局内各帧相同。区间由整族重抽样得到。
- 每个模型只用 `calibration` 拟合一个温度。`compare` 只看 `dev`，报告 Brier、对数损失、分档可靠性，以及地图、阶段、对手、换边、双方增长差距和军势急跌的分组结果。
- 增长差距以训练集中位数划分，军势急跌以训练集最低一成划分，两者都在看到开发集前冻结。
- 只有对数损失和 Brier 的配对区间都低于 0，才判定一方更好。历史版未胜出就选快照版，共享网络未胜出就选线性模型。
- 默认门槛是训练 100 个、其余分区各 40 个开局族，未决不超过 10%，校准误差不超过 0.1，并且优于先验。这些是起始值，尚无真实数据支持，应在 `fit` 前按样本方差调整。
- 合成数据永远不能通过门槛。

## 预测输出

| 状态 | 含义 |
| --- | --- |
| `ok` | 给出自然胜、平、负概率 |
| `out-of-range` | 给出概率，同时列出超出训练范围的字段 |
| `unsupported` | context 未在训练中得到支持，不给概率 |

引擎、规则、控制器、数据端版本或特征清单与训练时不同，整个包会被拒绝。每条预测另附归一化熵、不同种子间的胜率差、是否校准、该阶段训练对局的未决比例，以及训练集是否有过自然平局。没有自然平局时，平局概率不可作为依据。

## 已知限制

- 模型端无法从单帧核实趋势数值是否算对，只检查窗口是否可能存在。数值重算由数据端负责。
- 数据整体读入内存。每帧格子约占 `2 × 通道数 × 1.2 KB`，十万帧、十个通道常驻约 2.3 GB，加载和计算缩放时的峰值会高出数倍。
- 首版只支持公开陆图 1v1。
