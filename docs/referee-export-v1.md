# G 全局裁判数据导出 v1

把公开陆图 1v1 的真实录制逐帧重放，导出双方的全局状态、过去 1/5/10 分钟的变化，以及单独存放的真实终局。只供离线训练、校准和只读推断。本模块不训练，不接奖励、Q 或实机。

实现在 [`training/referee_data/`](../training/referee_data/)，入口是 [`tools/referee_export.py`](../tools/referee_export.py)。没有改动 Runner、训练管线、`sim` 子模块或任何固定版本。

**当前状态：只通过了纯逻辑测试。真实录制还没有跑过，需要在 Dot 上执行[验收](#dot-验收)。**

## 使用

`export` 和 `accept` 会真实运行模拟器，只在 Dot 上执行。`verify` 只读文件。

```sh
unset GIT_EDITOR   # 引擎核验拒绝继承的 GIT_* 变量
python tools/referee_export.py accept --engine ../AOE2_sim-evidence --output runs/referee-accept --long
python tools/referee_export.py export --engine ../AOE2_sim-evidence --request request.json --output runs/referee-v1
python tools/referee_export.py verify runs/referee-v1
```

`--engine` 是 [sim-evidence](sim-evidence.md) 规定的独立干净普通 clone，提交固定为 `85603a49bb15dc2f064d8cf0ac08411e06da7a9e`。输出目录必须不存在，且在引擎检出之外。退出码：0 成功，1 不一致或验收失败，2 输入无效，3 前置条件不足。

请求由可信宿主填写，路径相对于请求文件：

```json
{"schema": "aoe2.referee.export-request.v1", "salt": "<实验盐>", "fixture": false,
 "items": [{"recording": "game.json", "sha256": "<快照摘要>", "family": "opening-9100"}]}
```

`recording` 是 `Runner.snapshot()` 的封存 JSON，或归档里的 `evidence.json.gz`。`sha256` 始终是快照自身的摘要。

一次导出要么整包成功，要么不留文件。`verify` 传入多个包时，还会检查它们能否一起使用。

## 收哪些录制

| 要求 | 不满足时的原因 |
|---|---|
| 录制时的引擎和 `training/loop` 源码与当前完全相同 | `original_engine_required` |
| 每一帧、双方控制器记忆、收据和会话校验都能重放一致 | `replay_diverged` |
| `source=sim`，没有诊断控制器 | `wrong_source`、`diagnostic_controller` |
| 公开开阔陆图、两名对立玩家、公开参考规则 | `land_map_required`、`two_players_required`、`public_reference_rules_required` 等 |
| 没有外交、援助、目标点或奇观胜利 | `unsupported_match_system` |
| 分区不是 `test` | `sealed_test_partition` |

- 用旧 `sim` 子模块（`472b7a85`）录的对局会被拒绝，要在固定引擎上重新录制。旧录制缺少的全局历史不会从终局反推。
- `test` 分区只凭请求里的族名和盐就能判定，拒绝发生在打开、读取录制之前。v1 没有放行开关。
- 命令行只支持 `base`、`fixed`、`hold` 控制器。网络和外部脚本要由已加载可信策略的宿主调用 `replay.extract(..., bindings=...)`，否则返回 `controller_binding_required`。
- `fixture: true` 用于验收小场景，只收 `source=synthetic`。这种包标为 `purpose=fixture`，不能与真实数据混用，也不应拿去拟合。

## 包内文件

| 文件 | 内容 |
|---|---|
| `manifest.json` | 特征名和单位、网格通道、引擎/规则/控制器/生产代码摘要、族与分区、每局录制摘要、文件摘要 |
| `frames.jsonl.gz` | 每帧双方特征、网格和开局前已知的 `context` |
| `labels.jsonl.gz` | 每局每个视角的终局、原因、结束 tick 和证据 |
| `events.jsonl.gz` | 事件的真实 tick、前后帧和覆盖窗口，仅供审计 |

模型输入只有 `values`、`mask`、`grid`、`grid_mask` 和 `context`。`match_id`、`family`、`split`、`tick`、`sample_reason`、`side` 是身份或审计信息。尤其是 `event_before:*` 说明随后会发生什么，不能作为特征。

## 特征

`feature_names` 共 985 项，顺序以清单为准：

- **当前值**：库存、携带资源、人口、时代、科技、单位数量与存活价值、建筑数量与耐久、生产队列、位置和地图控制。
- **累计流量** `ledger.*`、`paid_for.*`、`finished.*`、`lost.*`、`damage_taken.*`：采集、交付、付款、退款、中断、交易、完工和损失各自单列。
- **相对值** `relative.*`：本方减对方。
- **趋势** `per_s_60/300/600.*`：与窗口之前最近一个真实状态的差，除以真实经过的秒数。相对值也有趋势。

数值都是原始单位，不做缩放，单位见 `feature_units`。价格取公开规则的标价总和，存活价值再乘剩余生命比例。

每一帧都核对两条账：开局库存加减各项来源必须等于当前库存；按用途归类的付款必须等于引擎的总付款。对不上就拒绝整份录制。

`mask=0` 表示不可知，对应的 0.0 只是占位。历史不足一个窗口，或最近的旧状态比窗口早 30 秒以上，趋势都标为不可知。

网格为 `[通道][行 y][列 x]`，共 16 个通道，`grid_mask` 形状相同。双方使用同一套绝对地形坐标，不做翻转。交换 `players` 和 `context.players` 的顺序就是交换双方。

## 采样

- 开局一帧，之后每游戏分钟取第一个到达该时刻的真实步边界，记录实际 tick。一步跨过的整分钟不补，列入 `missed_minutes`。
- 升时代、城镇中心或生产建筑被毁、大规模交战，另取事件前后最近的边界。交战指相邻不超过 30 秒的战斗阵亡，双方损失标价合计至少 500。
- 对局结束时的状态不作为帧。事件恰好结束对局时，`after_tick` 为空。
- 强制分叉的录制只保留干预之后的帧，之前的状态属于父局。
- `frame_weight` 让每个开局族的总权重为 1，先均分给各局，再均分给各帧。多采的事件帧不会增加开局的权重。

## 终局

| outcome | 含义 |
|---|---|
| `win` / `loss` / `draw` | 征服、全灭或认输的自然结果 |
| `unresolved` | `time_limit`、`time_limit_score`、`time_limit_draw` 或 `recording_truncated` |
| `invalid` | 引擎没有给出可核实的原因 |

到时计分的胜方和到时判和都不算胜负，原始状态留在 `evidence`。训练终局时只用前三种。

## 分区

沿用 `training/loop/splits.py`：族和种子一一对应，同族只在一个分区。另外用开局位置生成 `opening` 摘要，镜像和换边得到同一个值。同一开局出现在两个族、同一录制或同一终局重复出现，整包拒绝。

## Dot 验收

```sh
unset GIT_EDITOR
python tools/referee_export.py accept --engine ../AOE2_sim-evidence --output runs/referee-accept --long
AOE2_SIM_EVIDENCE_ROOT=/path/to/pinned/AOE2_sim python -B -m unittest -v tests.test_referee_export_engine
```

两条命令做同样的检查，任选其一。状态为 `PASSED` 才算通过：

1. 录制公开短局及镜像、一局最长 30 分钟的公开长局，和五个小场景。
2. 短局和小场景分别在有、无测量时各跑一遍，快照必须相同。这证明测量没有影响双方的输入、菜单、决策或世界。
3. 录制时直接测得的帧、标签和事件，与导出时重放得到的逐项相同。两次导出的文件逐字节相同。
4. 检查真实征服胜负、到时、到时计分、到时判和，以及毁城、交战、升时代事件和 10 分钟增长。
5. 摘要错误、换族、来源错误、篡改后重新封存、封存分区都必须被拒绝。

公开长局可能打到时限，因此不预设它的胜负。同归于尽的自然平局只有纯逻辑测试。

轻量检查不需要引擎：

```sh
python -B -m unittest -v tests.test_referee_export
```
