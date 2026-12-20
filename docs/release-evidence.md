# 发布验收证据核对说明

本文记录对 [tools/sim_release_review.py](../tools/sim_release_review.py) 验收校验路径（`verify_panel`、`verify_trace`、`native_results`、`join_native` 及配套读取入口 `reviewed` / `review`）的离线漏洞复核、最小修复与回归负例。基线为已审核候选 `2c78b5f25f4178a384bf447e5170b97db2d0963f`。本次改动不修改 `sim/`、其他工具、现有测试或既有合法报告输出格式，不要求私有数据，不加载动态库，不引入虚假密码学证明。

## 已复现并修复的验收漏洞

### 1. 两边同时漏报与隐藏分歧（`verify_panel` / `verify_trace`）

- **对照战局模式伪造**：原 `verify_panel` 仅检查 `mode != "match"` 行的 `name`，正反两侧同时将 `mode` 改为 `"unknown"` 仍会通过 `pairs` 与场景覆盖检查。现固定对照项为 `(mode, name)` 精确序列，且禁止常规局携带 `name` 字段。
- **对照局时间漏验与换边不一致**：原 `verify_panel` 仅对 `mode == "match"` 检查 `seconds`，对照局两侧同时报 `seconds=0` 或正反 `seconds` 不一致均可通过。现要求所有行 `seconds > 0` 且正反配对相等。
- **单局零事件逃逸覆盖率**：`open` 地形有双人与三人两局，原逻辑只做按地形 `any(...)` 覆盖检查，若 `open-3` 正反两侧同时上报 `counts={}` 仍会通过。现要求每个 `mode == "match"` 行事件总数 `sum(counts.values()) > 0`。
- **拒单明细换边不一致或畸形**：`acceptance.pairs` 不比较 `rejections` 明细，原逻辑允许正反拒单总计相同但 `verb`/`reason` 不同，或缺少 `verb`/`reason`、重复 `(verb, reason)` 项。现校验每条拒单结构唯一性并要求正反 `rejections` 一致。
- **树林统计与批处理最大值漏验**：真实报告携带 `starting_trees`/`remaining_trees` 或 `batch.maximum` 时，原逻辑未核对 `starting_trees - remaining_trees == counts.get("tree_cleared", 0)` 与 `batch.maximum` 归零。现按存在即严检，保持对省略可选字段的既有夹具兼容。
- **弱布尔与弱类型混淆**：原逻辑用真值判断或普通 `==` 比较 `pairs`、`observed`、`batch.all_match`、`batch.same`、`hp_error`、`ok`、`accounting_errors` 及 `runs[].reverse`，导致 `1`/`0`/`False` 等非目标类型可蒙混通过。现改为严格类型与规范 JSON `digest` 比对。
- **轨迹只验正向行**：原 `verify_trace` 未核对反向行 `other` 的 `mode`、`config`、`rules`、`tick`、`seconds`、`status`、`winners`、`players` 和 `reconciliation`，也未校验正反双方结果一致。现逐项对齐正反两行并校验对账状态。

### 2. 伪造零帧、镜像抄袭与未知状态（`verify_panel` / `verify_trace` / `native_results`）

- **轨迹双边零帧与提前超时**：原 `verify_trace` 仅检查 `ticks_checked == row["tick"]` 和 `time_s == row["seconds"]`，若面板行与轨迹同时报 `0` 拍 / `0` 秒，或 `status="timeout"` 时早于 `limit_s` 停表，或 `ticks_checked != hz * time_s`，均可通过。现强制正整数拍数、正有限时长、与 `hz * time_s` 一致、不超过 `limit_s`，且超时必须跑满 `limit_s`。
- **未知状态与非法胜者**：
  - 原 `verify_trace` 未校验 `row`/`other` 的 `status`（如 `"unknown"` / `"running"`）与 `winners`；
  - 原 `verify_panel` 允许 `winners` 为字符串 `"1"`、`["1"]`、重复 `[1, 1]`、乱序 `[2, 1]`，以及在非同队席位间同时宣称双方获胜（如 1v1 的 `[1, 2]`、2v1 的 `[1, 3]`）；
  - 原 `verify_panel` 允许 `transport.outcomes` 携带 `"unknown"` 或任意伪造键名。
  - 现统一由 `_check_outcome` 校验状态枚举、去重有序整数胜者及单一胜方阵营；`transport.outcomes` 限定为 `sim.crossings.OUTCOMES` 去掉 `"unknown"` 后的已知结果集合。
- **静止摘要与伪造换边**：原逻辑未拦截 `initial == final`（零推进）或反向行直接复制正向 `final`（`fwd["final"] == rev["final"]`）；`native_results` 亦未拦截反向原生分片复制正向 `final` / `trace`。现均显式拒绝。
- **非法输入与异常类型**：`reviewed` 现拒绝非 JSON 对象顶层值；`verify_panel` 校验 `key in PROFILES`、非负整数 `seed`、整数 `seconds == 4200` 与非空指纹；正反行顺序错配时显式抛 `ValueError` 而非底层 `AssertionError`。

### 3. 混入不同档的原生数据与分片篡改（`native_results` / `join_native` / `review`）

- **跨主机混拼**：原 `native_results` 仅在单档分片内由 `sim.native_join` 核对 `platform`/`machine`，未在 `reference`、`standard`、`catalog`、`work` 四档之间校验同一主机环境。现要求四档 `(platform, machine)` 一致，同时保持输出报告中 `shared` 字段结构不变。
- **跨档复用规则、会话或常规局摘要**：
  - 四档之间与 `join_native` 内均禁止重复的 `(rules, openings)` 组合；`review` 亦在三档验收面板间拒绝重复输入档；
  - `native_results` 禁止不同档复用相同的 `session.checkpoint`（`Session.checksum` 已绑定规则与开局配置）；
  - 对非常规对照局的 5 个常规对局用例（`duel`、`team`、`islands`、`coast`、`crowd`），禁止在 `match_rules` 不同时复用相同的 `final` 或 `trace`（`World.checksum()` 已绑定 `rules.fingerprint`），防止仅改写报告头字段就混入他档原生数据。
- **合并集合不齐**：原 `join_native` 在 `report["panels"]` 为空、缺档、多档或含未知档名时可能静默跳过。现要求非空且 `set(panels) <= set(PROFILES)` 并精确等于 `set(profiles) - {"reference"}`。

## 核验边界与不宣称事项

- **不加载动态库**：`native_results` 与 `join_native` 仅对本地离线保存的 JSON 分片做结构、守恒、跨档一致性与文件重组核对；正如 `sim/native_join.py` 所示，仅凭 JSON 摘要和调用计数无法在密码学意义上证明某个动态库二进制曾在外部执行，分片仍须来源于可信本机运行。
- **不含私有数据**：测试全部基于公开规则（`sim/standard.json`、`sim/combined.json`）、公开原生样例（`experiments/sim-completeness/native-default-v1.json`、`native-combined-v1.json`）、短时离线真实对局及临时目录构造的合成自定义档，不读取任何私有或未发布目录。
- **不宣称实机强度**：本核对仅验证离线验收与发布汇总脚本对坏数据的拒绝能力，不代表真实 AoE2 引擎一致性或对局强度。

## 本地验证命令

以下命令均仅使用本机 Python 3.11+ 标准库单进程离线运行：

```bash
python3 -E -S -B -m unittest tests.test_sim_release_review tests.test_sim_release_evidence -v
```

兼容入口验证（`--probe`、`--output`、`--check`、`--native-folder` 与按文件重组）已包含在 [tests/test_sim_release_evidence.py](../tests/test_sim_release_evidence.py) 中，可在无外部依赖环境下重复执行。
