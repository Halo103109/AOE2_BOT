# G 封存对局的宿主录制

由可信宿主按冻结日程录制 G 自己的封存局，再交给现有的[封存请求与授权](referee-export-v1.md#g-自己的封存日程)。实现在 [`sealed_host/`](../training/referee_data/sealed_host/)，入口是 [`tools/referee_sealed_host.py`](../tools/referee_sealed_host.py)。

**当前状态：只有软件。** 没有录制过任何真实封存局，也没有批准任何录制。真实引擎的[公开演练](#在-dot-上做公开演练)尚未运行。

G 的封存局是**已见控制器加全新开局族**，与 π/V/Q 用未见对手的 `test` 分区无关，两者不能互换。

## 两次授权

登记处的正式授权（receipt）要写明每份录制的摘要，录制前不可能存在。因此录制前另有一份**录制许可**（permit），两者互不替代：

| | 录制许可 | 正式授权 |
|---|---|---|
| 何时 | 选择冻结后、录制前 | 全部录完后 |
| 由谁发出 | 本工具的 `approve`，需人重复许可摘要 | 现有 `referee_value authorize`，未改动 |
| 绑定 | 选择、模型研究、证明、日程、引擎、对手池、设置、宿主根、批准依据 | 选择、证明、日程和逐份录制摘要 |
| 能做什么 | 录制这份日程 | 导出并打开这批录制 |

只有录制许可时，导出仍会返回 `sealed_test_partition`。`record` 不会签发许可，也没有自动批准。

## 步骤

**第 4 步和第 7 步必须由人决定。** 第 4 步需要用户对这份日程和这个选择的书面批准。

```sh
H="python tools/referee_sealed_host.py"
AT="--sealed-schedule runs/g-sealed.json --registry $REGISTRY --root $HOST"
MODEL="--collection $COLLECTION --out $RESULTS --plan $PLAN"

# 1. 拟合前已冻结日程（referee_export.py sealed-schedule），并随 collect 写入采集证明
# 2. 预览：只读协议和日程，不打开任何录制
$H preview $STUDY --sealed-schedule runs/g-sealed.json
# 3. 模型端 compare 已发布选择且通过开发集门槛后，建一次宿主根，长期保留
$H create-root $HOST
# 4. 先显示许可，人工核对后再用显示的 permit 摘要批准
$H approve $STUDY $AT $MODEL --approval "<批准所在位置，如工单评论链接>"
$H approve $STUDY $AT $MODEL --approval "<同一文字>" --confirm <permit 摘要>
# 5. 分批录制，只在 Dot 上执行，可重复运行直到 COMPLETE
$H record $STUDY $AT $MODEL --engine $ENGINE --limit 8 --max-minutes 600
$H status $STUDY $AT
# 6. 全部录完后写映射，再走现有流程生成请求
$H mapping $STUDY $AT --output runs/g-sealed-map.json
python tools/referee_export.py sealed-request $STUDY --sealed-schedule runs/g-sealed.json \
    --recordings runs/g-sealed-map.json --registry $REGISTRY --output runs/g-sealed-request.json
# 7. authorize、export、final 见 referee-value-v1.md
```

退出码：0 完成，1 不一致，2 输入无效，3 需要批准、未完成或前置条件不足。

## 录制前核对什么

`approve` 和每次 `record` 都重新核对：

- 日程由冻结协议重新推导，逐局相同，开局没有被别的研究占用。
- 登记处和宿主根都是原来的那一个。被复制、移动、新建或无法确认时停止。
- 选择从 `--out` 中已发布的比较和模型文件重新读取，须通过开发集门槛，证明和日程一致。没有手工填写选择的入口。
- `approve` 另外重读开放研究的全部录制，采集须没有任何 `holds`。
- 宿主根与研究数据根、登记处、采集、结果和引擎目录互不包含。

一份日程、一个宿主根、一个开局族只能归一份许可，换选择或换根都会拒绝。开局族的占用不分研究。

**设置的书写顺序：** 引擎把规则和开局表中某些键的顺序当作内容，而协议按键名排序保存。`approve` 从各开放分区第一局录制中取回原文，要求一致，并把摘要写进许可。`record` 用同一原文开局，否则封存局与训练局会有细微差别。

## 录制与恢复

每个任务一局，由单独的隔离进程调用 `training.loop.games.play`，不带探测、分叉或训练数据。只保存该局真实的 `evidence.snapshot`，再从写好的文件重新读出摘要和身份。

| 状态 | 含义 | 再次运行 `record` |
|---|---|---|
| `recorded` | 文件完整，且正是这个任务 | 核对后跳过 |
| `pending` | 尚未开始 | 录制 |
| `interrupted` | 进程中途停止 | 重打。已有录制文件时，只接受完全相同的内容 |
| `failed` | 引擎出错、被拒或宿主超时 | 跳过，加 `--retry-failed` 才重试 |
| `damaged` | 文件缺失、截断、被改或属于别的任务 | 整个根停止录制，不自动覆盖，须人工查明 |

- 按日程顺序录制，不能指定任务或种子。失败留在分母里，历史记录不删除。
- 每批遇到第一个失败就停止。**宿主超时只是失败，不是胜负。** 对局自身到时结束则照实保存。
- `--limit` 和 `--max-minutes` 必填。剩余时间容不下一局的完整 `--timeout`（默认 7200 秒）时不再开局。`--min-free-mb`（默认 4096）和 `--max-root-mb` 在每局开始前检查。
- 同一个根同时只允许一个录制进程。文件锁和原子发布需要支持硬链接的 POSIX 文件系统。

## 保密

- 输出只有任务、位置、摘要、状态、计数和停止原因，**不含胜负、时长、大小或帧**。失败详情只写在宿主根的 `failed-*.json` 里。
- 正式评估前不要打开录制，也不要查看文件大小或单局耗时，它们会透露对局长短。
- `audit`、`collect`、`confirm`、`quality` 和模型拟合都不会打开或列出宿主根，有测试监视。

## 与其他部分的关系

- **正式开放研究（#80）：** 只依赖冻结的研究目录、`sealed-schedule` 文件和登记处，不读取也不修改它的计划或工具。两边约定相同：同一研究目录、拟合前冻结的同一份日程、同一个长期登记处。
- 带 `purpose: reference-pilot` 的试点计划只能演练，不能申请正式许可。其他计划只能走正式路径。
- 对手池须全部是内置控制器。含网络、外部脚本或 `bottom` 时返回 `controller_binding_required`。
- 代码放在子目录，不计入数据包和模型的来源摘要，**已有缓存、包、模型和研究编号都不变**。没有改动 `training/loop`、现有导出检查或任何门槛。

## 在 Dot 上做公开演练

用独立的公开计划、临时登记处和替身选择，在真实引擎上走完整条路径，**不是封存录制，也不能当作封存结果**：

```sh
unset GIT_EDITOR
python tools/referee_sealed_host.py qa --engine "$NEW" --version v2 --output runs/sealed-host-qa
```

它先打 2 局四分钟开放对局，再录 4 局四分钟 `synthetic` 对局，其中一局为检验恢复重打一次。共 17 项，`PASSED` 才算通过。内容包括许可前拒绝、分批、恢复后逐字节相同、严格重放、截断检测、普通流程零访问，以及这些录制不能进入封存请求。

轻量检查不需要引擎：`python -B -m unittest -v tests.test_referee_sealed_host`。

## 限制

- **防误用，不防作弊。** 工具无法确认批准者是人。同时改写登记处、宿主根和录制可以绕过，本地文件做不到更多。
- 录制许可不占用正式授权。若有人绕过本工具，用另一个选择先登记了同一批录制，`status` 的 `receipts` 会显示 `another-selection`，此时应停止并查明。
- 只改内容并重算全部摘要的录制，本工具查不出，要靠导出时的严格重放。
- 正式路径只用替身引擎和替身选择测过。真实模型选择与它的衔接要到首次正式使用前才能验证。
