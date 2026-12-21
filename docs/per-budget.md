# 0.5.6 正式包 PER 规则与嵌套元素预算审计

审计工具：[tools/per_budget.py](../tools/per_budget.py) · 回归测试：[tests/test_per_budget.py](../tests/test_per_budget.py) · 复用解析：[sim/per/language.py](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/language.py) 与 [tools/check_static.py](../tools/check_static.py)

**结论。** [0.5.6 正式包](../candidates/AOE2_BOT-Commanders-056.zip)全部 7 个自有入口均满足离线自包含扁平预算：真实 `defrule` 为 756 至 1,022 条（最小余量 8,978 条），单条嵌套元素峰值均为 23（最小余量 9），超限条数为 0，静态跳转风险为 `none`。同版本[单机诊断包](../candidates/AOE2_BOT-Commanders-056-Probe.zip)全部 7 个入口规则数为 757 至 1,024 条，均在预算内，但 `up-log-data` 探针规则已触达 32 元素上限（余量 0），新增任何条件或日志字段前必须先拆条。本审计仅检查静态语法预算与跳转风险，不执行脚本，不下载第三方资源，不给外部教师打分，也不宣称实机强度。

## 预算口径与支持边界

按决定版社区资料 [AoE2 Data Limits](https://airef.github.io/resources/articles/data-limits.html)：

- **规则上限**：每个 AI 入口最多 `10,000` 条 `defrule`。
- **单条元素上限**：每条 `defrule` 最多 `32` 个元素。每条事实命令、动作命令以及事实侧每个嵌套逻辑操作（`not`、`and`、`or`、`nand`、`nor`、`xor`、`xnor`）各计 1 个元素；`defrule`、`=>` 箭头与命令参数均不计入。例如 `AB-Control.per` 第 697 条规则表面只有 15 条事实 + 6 条动作（21 条浅层子句），因包含 2 处嵌套 `not`，真实元素数为 23。
- **静态跳转风险**：仅在动作命令头位置统计 `up-jump-direct`（区分常量 `c:` 与动态目标）、`up-jump-rule`、`up-jump-dynamic` 与 `up-get-rule-id`。存在绝对跳转、动态跳转或规则编号读取记为 `high`，仅存在相对跳转记为 `medium`，全零记为 `none`。
- **严格自包含前提**：仅支持无条件、自包含的扁平 PER 入口。忽略 `;` 注释与引号字符串，不把参数、常量名或前缀伪装（如 `defrule-like`、`not-a-op`、`up-jump-direct-fake`）误计为指令。一旦遇到 `load`、`load-random`、`include`、`#load-if-*` / `#else` / `#end-if` 预处理条件、空文件、无规则文件、不支持的顶层形式或语法错误，工具显式输出 `complete: false`、`status: "incomplete"` 与 `reasons`，并将预算计数、余量与 `within_budget` 置为 `null`、`jump_risk` 置为 `"unknown"`，绝不把字面文本计数当作运行时保证。

## 0.5.6 七个正式入口实测结果

归档 `candidates/AOE2_BOT-Commanders-056.zip`（SHA-256 `ecaa67d21be8dd8a112e9639baa7461f925c08357bf8c5d24eb8d65532cffa16`，`--strict --check` 全部通过）：

| 入口 | `defrule` | 规则余量 | 元素峰值（首条） | 元素余量 | 超限条数 | 跳转风险 | SHA-256 前 12 位 |
|---|---:|---:|---:|---:|---:|---|---|
| `AB-Control.per` | 756 | 9,244 | 23 (#697) | 9 | 0 | `none` | `d2c8ec41c1ee` |
| `AB-Khan.per` | 804 | 9,196 | 23 (#737) | 9 | 0 | `none` | `cfc1c9717d3a` |
| `AB-Pachacuti.per` | 1,022 | 8,978 | 23 (#774) | 9 | 0 | `none` | `ef3eab512159` |
| `AB-Richard.per` | 797 | 9,203 | 23 (#730) | 9 | 0 | `none` | `6df51d87578f` |
| `AB-Saladin.per` | 1,018 | 8,982 | 23 (#784) | 9 | 0 | `none` | `ba59535fef8f` |
| `AB-SunTzu.per` | 804 | 9,196 | 23 (#737) | 9 | 0 | `none` | `435c78d83896` |
| `AB-Sundiata.per` | 972 | 9,028 | 23 (#740) | 9 | 0 | `none` | `7f2423daeeaf` |

同版本诊断包 `candidates/AOE2_BOT-Commanders-056-Probe.zip`（SHA-256 `b7d7441b36ce988eaeca23b96cd7cd3845a0a1c5f812f09c341e5384a8be5f27`，`--strict --check` 全部通过）：

| 入口 | `defrule` | 规则余量 | 元素峰值（首条） | 元素余量 | 超限条数 | 跳转风险 | SHA-256 前 12 位 |
|---|---:|---:|---:|---:|---:|---|---|
| `AB-ControlLog.per` | 757 | 9,243 | 32 (#748) | 0 | 0 | `none` | `492aec13068e` |
| `AB-KhanLog.per` | 805 | 9,195 | 32 (#796) | 0 | 0 | `none` | `59dd0954645d` |
| `AB-PachacutiLog.per` | 1,024 | 8,976 | 32 (#849) | 0 | 0 | `none` | `34488b60348b` |
| `AB-RichardLog.per` | 798 | 9,202 | 32 (#789) | 0 | 0 | `none` | `5585cce6483d` |
| `AB-SaladinLog.per` | 1,020 | 8,980 | 32 (#845) | 0 | 0 | `none` | `b2cf70e2df17` |
| `AB-SunTzuLog.per` | 805 | 9,195 | 32 (#796) | 0 | 0 | `none` | `4a5a56f0655e` |
| `AB-SundiataLog.per` | 974 | 9,026 | 32 (#799) | 0 | 0 | `none` | `7e6f48c27d4e` |

## 替换与合入约束（需另行核验项）

1. **替换逻辑先剔除旧模块**：升级或替换经济、生产、营地或战术子模块时，必须先删除被替代的旧规则模块，再合入新模块并重新运行 `per_budget`，不要直接向前或向后堆叠新旧两套规则。直接追加不仅挤占规则预算，还会造成新旧规则在同一扫描拍内并发抢占队列或覆盖命令。
2. **绝对跳转与相对跳转另检**：`per_budget` 仅识别静态跳转风险等级与次数。若未来模块或外部候选引入 `up-jump-direct`（从零计数的绝对规则号）、`up-jump-dynamic`、`up-get-rule-id` 或 `up-jump-rule`（相对偏移），在插入、删除或重排规则前必须另做跳转目标重定位与控制流可达性校验。
3. **变量与控制权冲突另检**：通过规则与元素预算不代表状态槽位或发令无冲突。Goal 编号范围、战略编号（`sn-*`）、Timer 编号、本地/远端对象搜索状态与编组归属需要由独立校验（如 [tools/per_vm.py](../tools/per_vm.py)、[sim/per](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/README.md) 或静态槽位分配表）另行核验。
4. **生成器与探针余量提醒**：现有生成器 [tools/per_program.py](../tools/per_program.py) 的 `Program.rule` 仅检查浅层子句数，未计入嵌套逻辑操作；诊断包 7 个入口的探针日志规则均为 `2 事实 + 30 动作 = 32` 元素，余量为 0，后续扩展探针字段需拆成多条规则。本单不改动生成器。

## 离线复核命令

仅需本机 Python 3.11+ 标准库，全程离线运行：

```bash
python3 -m tools.per_budget --strict --check
python3 -m tools.per_budget --strict --check candidates/AOE2_BOT-Commanders-056-Probe.zip
python3 -m unittest -v tests/test_per_budget.py
```
