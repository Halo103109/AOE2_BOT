# G 封存对局的宿主录制

由可信宿主按冻结日程录制 G 自己的封存局，再交给现有的[封存请求与授权](referee-export-v1.md#g-自己的封存日程)。实现在 [`sealed_host/`](../training/referee_data/sealed_host/)，入口是 [`tools/referee_sealed_host.py`](../tools/referee_sealed_host.py)。

**当前状态：只有软件。** 没有录制过任何真实封存局，也没有批准任何录制。Dot 已在 `2e0e8a3` 上用真实引擎跑过[公开演练](#在-dot-上做公开演练) 21/21。之后加入的[版本预检](#开放包须与当前代码配套)和[正式研究准入](#正式开放研究还须获准)只通过了轻量测试，演练不经过它们。与正式开放研究组合后的 `v3` 演练尚未运行。

G 的封存局是**已见控制器加全新开局族**，与 π/V/Q 用未见对手的 `test` 分区无关，两者不能互换。

## 两次授权

登记处的正式授权（receipt）要写明每份录制的摘要，录制前不可能存在。因此录制前另有一份**录制许可**（permit），两者互不替代：

| | 录制许可 | 正式授权 |
|---|---|---|
| 何时 | 选择冻结后、录制前 | 全部录完后 |
| 由谁发出 | 本工具的 `approve`，需人重复许可摘要 | `referee_value authorize`，需人另行决定 |
| 绑定 | 选择、模型研究、证明、日程、引擎、对手池、设置、宿主根、批准依据 | 同一份许可、选择、证明、日程和逐份录制摘要 |
| 能做什么 | 录制这份日程 | 导出并打开这批录制 |

只有录制许可时，导出仍会返回 `sealed_test_partition`。`record` 不会签发许可，也没有自动批准。

### 正式授权前的核对

`authorize` 在写入任何占用之前逐项核对。**任何一项不符都不改动登记处，也不占用封存局：**

| 核对 | 不符时的原因 |
|---|---|
| 登记处里有这份日程的录制许可 | `no_recording_permit` |
| 许可发给同一个研究、选择、证明、数据包和盐值 | `permit_of_another_selection` |
| 任务和开局族与许可相同 | `permit_of_other_games` |
| 宿主根就是许可写明的那一个 | `no_sealed_host_root`、`permit_for_another_host_root` |
| 没有录制进程或残留的 worker 在运行 | `another_recording_process_is_running` |
| 宿主已完成全部任务，文件重读后完好 | `sealed_schedule_incomplete`、`sealed_recording_damaged` |
| 请求中每个任务的录制摘要与宿主记录相同 | `not_the_recordings_of_the_host` |

- 录制摘要以宿主根里的实际文件为准，请求、映射和日程都不能代替。因此 `authorize` 须在能访问宿主根的可信宿主上运行。它重读录制只为核对摘要和身份，不输出终局、时长或大小。
- 共用同一份日程的另一个研究不能抢先登记。公开测试数据也不能占用许可已保留的开局族。
- 同一选择可以重复执行 `authorize`，中途停止后可以继续。
- 导出和 `final` 每次都会重新核对授权背后的许可。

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

- 开放包、固定引擎和日程与当前代码配套，见[下文](#开放包须与当前代码配套)。这一步先于显示许可。
- 日程由冻结协议重新推导，逐局相同，开局没有被别的研究占用。
- 登记处和宿主根都是原来的那一个。被复制、移动、新建或无法确认时停止。
- 选择从 `--out` 中已发布的比较和模型文件重新读取，须通过开发集门槛，证明和日程一致。没有手工填写选择的入口。
- `approve` 另外重读开放研究的全部录制，采集须没有任何 `holds`。
- 宿主根与研究数据根、登记处、采集、结果和引擎目录互不包含。

一份日程、一个宿主根、一个开局族只能归一份许可，换选择或换根都会拒绝。开局族的占用不分研究。

**设置的书写顺序：** 引擎把规则和开局表中某些键的顺序当作内容，而协议按键名排序保存。`approve` 从各开放分区第一局录制中取回原文，要求一致，并把摘要写进许可。`record` 用同一原文开局，否则封存局与训练局会有细微差别。

### 开放包须与当前代码配套

`final` 只接受与开放包身份完全相同的封存包，而封存包由**届时运行的代码**导出。开放包若出自旧导出代码，就永远配不上，但许可一旦发出，日程已被占用，无法收回。因此 `approve`（包括只显示许可时）和 `record` 先比较版本，不符就返回 `open_package_of_another_version/字段`，退出码 1，登记处和宿主根逐字节不变：

| 字段 | 含义 | 处理 |
|---|---|---|
| `producer` | 包由另一版 `training/referee_data/` 导出 | 从同一批录制[重新导出](referee-export-v1.md#代码更新后重新导出)，再拟合新包 |
| `engine` | 对局出自另一个 `training/loop` build | 重新导出无效，严格重放会拒绝。改用原 build 的 checkout，或另立研究 |
| `schedule` | 日程的引擎或盐值与包不同 | 使用随这个研究冻结的日程 |
| 其他字段名 | schema、特征、网格或规则与登记值不同 | 同 `producer` |

- 正式 `fit` 用同一条规则，`inspect` 会提前列出，见[准备报告](referee-value-v1.md#正式拟合前的准备报告)。
- 比较的是当前源码的实际摘要，没有旧摘要名单，也不会改写旧包的身份。
- 旧包的读取、`verify`、`confirm` 和历史证据不受影响。
- `authorize`、导出和 `final` 的核对没有放宽，仍各自重新比较。
- **从拟合到 `final` 请固定同一个 checkout。** 许可发出后再改 `training/referee_data/*.py` 或 `training/referee_value/*.py`，研究编号会变，许可仍只属于原代码。须回到原提交继续，工具不会退还日程。

### 正式开放研究还须获准

[正式开放研究](rl-open-study.md)的开局写在冻结表里。worker 直接调用 `games.play`，不经过执行层的检查，因此 `approve`（包括只显示许可时）、每次 `record` 和 `authorize` 都自己问[同一个准入检查](rl-open-study.md#执行入口的准入)：选格、注册、诊断的重放证明和 G 的判定现在是否仍成立。不成立时返回 `formal_study_not_admitted: 原因`，退出码 3，登记处和宿主根不变。

- `STUDY` 须是原数据根里的研究目录，旁边要有诊断单元。
- 每次 `record` 会重读一遍开放数据，用时与 `quality` 相近。请用较大的 `--limit`，不要一局一批。
- 冻结表以外的研究不受影响。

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
- 文件锁和原子发布需要支持硬链接的 POSIX 文件系统。

**宿主被强制终止时：** 同一个根同时只允许一个宿主和它的一个 worker。

- worker 与宿主共同持有宿主根的文件锁。宿主死后，只要 worker 还在，锁就不会释放，新宿主返回 `another_recording_process_is_running`，不会重打同一局。
- worker 发现宿主消失后会自行结束，锁随之释放，通常不到一秒。稍后重新运行 `record` 即可，已完成的局保留，中断的局重打。
- 是否有进程在运行只由系统的锁判断，不看进程号，也不看锁文件的存在或时间。**不要手工删除 `.lock`**，删除后系统无法再识别仍在运行的 worker。
- 若长时间仍报告有进程运行，说明 worker 被暂停或卡住，须人工查明，工具不会替你终止它。

## 保密

- 输出只有任务、位置、摘要、状态、计数和停止原因，**不含胜负、时长、大小或帧**。失败详情只写在宿主根的 `failed-*.json` 里。
- 正式评估前不要打开录制，也不要查看文件大小或单局耗时，它们会透露对局长短。
- `audit`、`collect`、`confirm`、`quality` 和模型拟合都不会打开或列出宿主根，有测试监视。

## 与其他部分的关系

- **正式开放研究（#80）：** 许可、录制和授权都要求它[已获准](#正式开放研究还须获准)，但不修改它的计划或记录。两边约定相同：同一研究目录、拟合前冻结的同一份日程、同一个长期登记处。
- 带 `purpose: reference-pilot` 的试点计划只能演练，不能申请正式许可。其他计划只能走正式路径。
- 对手池须全部是内置控制器。含网络、外部脚本或 `bottom` 时返回 `controller_binding_required`。
- 没有改动任何门槛。当前 `training/loop` 是已登记的 [`v3`](referee-export-v1.md#三个版本)。

## 版本与历史证明

授权规则写在 `registry.py`、`replay.py`、`collection.py` 和 `study.py` 中，它们计入来源摘要。**这次是真实的代码变化，摘要随之改变，不沿用旧身份：**

| 对象 | 与 `22a7108` 相比 | 旧产物怎样处理 |
|---|---|---|
| 开放录制、研究、封存日程 | 不变 | 直接使用 |
| 已发布的采集和数据包 | 新导出的包编号不同，985 项特征和各行内容相同 | 仍可读取和 `confirm`，**包编号、来源记录和证明都不变** |
| 重放缓存 | 键含来源摘要 | 旧文件保留但不复用，首次采集会重放一遍 |
| 模型、比较、研究编号 | 含代码摘要，编号不同 | 新代码不会找到或冒认旧模型，须重新拟合。旧结果用原提交核对 |
| 录制许可 | 格式不变，但绑定研究编号 | 旧代码下的许可只属于旧研究，新研究须另行批准。没有签发过正式许可 |
| 正式授权 | `holdout.v3` 改为 `holdout.v4`，加入 `permit` | 原文件保留，只供诊断，不升级。导出返回 `older_receipt_without_recording_permit`，它占用的局也不能再批准 |

**版本预检（与 `2e0e8a3` 相比）：** 只改了 `referee_value/` 和 `sealed_host/`。

- 导出代码的摘要不变，因此用 `2e0e8a3` 导出的包和重放缓存仍是当前版本。`22a7108` 及更早的包须重新导出。
- 模型代码的摘要改变，研究、模型和选择的编号随之改变，须重新拟合。旧代码下的许可不能沿用。

**与正式开放研究组合后（与 `d3bdce8` 相比）：** 两边的改动合在一起，摘要都要重算。

| 对象 | 组合前 | 组合后 |
|---|---|---|
| 对局 build | `v2`，`4670755b…` | `v3`，`73461dd4…`，与 `66c0c2be` 相同 |
| 导出代码 | `2432c4b6…`，另一侧为 `86492015…` | `e464e46f…` |
| 模型代码 | `27a97338…`，另一侧为 `3559c28a…` | `63fb3b87…` |

- 用 `66c0c2be` 录的对局可以直接使用，但它导出的包须[重新导出](referee-export-v1.md#代码更新后重新导出)。
- `v2` 的包仍可读取和核对。它的对局出自旧 `training/loop`，不能再拟合或申请许可，会报 `engine`。

合成的公开测试数据没有许可，流程与以前相同，也永远不能打开真实封存局。

## 在 Dot 上做公开演练

用独立的公开计划、临时登记处和替身选择，在真实引擎上走完整条路径，**不是封存录制，也不能当作封存结果**：

```sh
unset GIT_EDITOR
python tools/referee_sealed_host.py qa --engine "$NEW" --version v3 --output runs/sealed-host-qa
```

它先打 2 局四分钟开放对局，再录 4 局四分钟 `synthetic` 对局，其中两局为检验恢复各重打一次。共 21 项，`PASSED` 才算通过。内容包括许可前拒绝、分批、恢复后逐字节相同、严格重放、截断检测、普通流程零访问，以及这些录制不能进入封存请求。

其中一步会真实终止宿主，需要 Linux：

1. 第二局的 worker 启动后，演练先把它暂停，再用 SIGKILL 只终止它的宿主。
2. 此时 worker 仍在，第二个宿主必须被拒绝，尝试次数不增加。
3. 恢复 worker 后，它必须自行结束。
4. 续录后第一局不变，四局的尝试次数为 `[2, 2, 1, 1]`，第一局的两次来自前面的恢复检查。

演练只对自己启动的进程发信号。

轻量检查不需要引擎：`python -B -m unittest -v tests.test_referee_sealed_host`。

## 限制

- **防误用，不防作弊。** 工具无法确认批准者是人。同时改写登记处、宿主根和录制可以绕过，本地文件做不到更多。
- 仍在使用旧代码的机器可以向同一登记处写入旧式授权。新代码不会据此导出，`status` 的 `receipts` 会显示 `older`，此时应停止并查明。
- 只改内容并重算全部摘要的录制，本工具查不出，要靠导出时的严格重放。
- 正式路径只用替身引擎测过。选择由真实的 `Study._selection` 从已发布的比较和模型文件读取，但文件里的数值是编造的，没有拟合过模型。
