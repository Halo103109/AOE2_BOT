# 正式 π、V、Q 的 Colab 交接与无 GPU 预检

2026-12-25 · [正式开放研究](rl-open-study.md) · [交接工具](../tools/loop_open_transfer.py) · [硬件核查](../tools/loop_hardware.py) · [正式笔记本](../training/open_data/colab.ipynb) · [先导笔记本](../training/loop/colab.ipynb)

把正式研究连同全部准入证据搬到 GPU 机器，在那里用同一套代码重新判定，再由人决定是否拟合。

**当前状态：** 只完成了软件和合成测试。没有连接 Colab，没有分配 GPU，没有拟合，也没有正式数据可交接。真实公开 QA 的搬迁演练由 Dot 执行，见[验收命令](#在-dot-上验收)。

## 为什么旧的 heads-in 不够

`loop_handoff` 的 heads-in 只带训练分片。正式研究的[执行层准入](rl-open-study.md#执行入口的准入)每次拟合都要重新核对选格、注册和重放证明，缺了这些文件就只能拒绝。旧格式保持不变，先导研究继续使用。

| 内容 | heads-in | 正式交接包 |
|---|---|---|
| 训练分片、冻结协议、开局登记 | 有 | 有 |
| 三个开放分区的每局录制、证据和失败记录 | 无 | 有 |
| 选格、注册、封存日程（只有公开计划） | 无 | 有 |
| 全部已冻结的诊断单元及其证明 | 无 | 有 |
| 父局与分叉的重放证明、G 采集包 | 无 | 有 |
| 规则预设原文件、代码与引擎的身份 | 无 | 有 |

**始终不带：** `reference/test`、资格赛、验证等后续阶段，模型和 PPO 产物，本机写下的准入记录，凭据。遇到后续测试阶段或不认识的文件，导出直接停止。G 采集的 `request.json` 去掉本机路径后再打包。失败记录只有结构与冻结计划一致、属于程序自身的错误，且原因全是普通文字时才放行。出现斜杠、文件名、主机名、盘符等任何一种，或是 `OSError` 一类系统错误，就停止导出，请先人工查看。原因里单独一个用户名看不出来，这种情况仍靠人工。

## 怎样保证两边结论相同

1. **导出**先运行真实的 `quality` 判定。证据缺失、损坏或不属于本研究时拒绝。所列的头有一个未通过也拒绝。
2. 每条开局登记都由冻结协议重算种子、分区和归属，内容不同就停止。每局和每份证明须属于冻结日程，每个训练分片须列在索引里。
3. 每个研究由既有的 `training.loop.transfer` 打成一个 tar 和一份 manifest。索引 `handoff.json` 记下提交号、三个源码目录的摘要、引擎、预设、注册身份、每个 tar 的清单摘要和判定摘要。
4. **规则预设**在导出、恢复和检查时都核对内容，不需要引擎。两个文件必须正是计划写明的来源，并得出冻结协议里的规则和开局。计划用 `opening` 扩展过开局的，先核对来源开局，再按计划重算扩展后的开局。预设在导出途中变化也会停止。
5. **恢复**到一个全新目录。写入之前先核对代码、索引里的每个目录名和角色、每个 tar 的全部字节与文件名，出现多余、缺少或越界的一项就整包拒绝。解包只写在临时目录内，再核对预设、重算开局登记并重新判定。任何一步不符都不留下文件或目录。
6. **检查**再判定一次，并用固定引擎重建同一个研究，询问执行层的准入。
7. 拟合仍用原命令 `loop_open_study fit`，它自己还会判定一次。

索引里的判定摘要只用来比较，**不是许可**。改写索引并重新封装后，恢复仍按磁盘上的证据得出结论。整套来源被一起伪造时查不出来，这点与原准入相同。`seal` 要与文件分开保存。

| 命令 | 作用 | 写入 |
|---|---|---|
| `export` | 导出已通过的头所需的全部证据 | 一个新文件夹 |
| `restore` | 恢复并重新判定 | 一个新目录 |
| `check` | 只读预检。`READY` 退出码 0，`HELD` 为 3 | 无 |
| `rehearse` | 导出、恢复、检查和七种损坏反例，一次做完。带 `--profile` 时另加两种 | 一个新目录 |
| `save`、`load` | 搬运未完成拟合的每轮断点 | 一个 tar，或缺少的断点 |

任何命令都不采集、不拟合、不晋级。

## 从本机到 Colab

`$STUDY` 是正式研究目录，`$G` 是它的 G 采集，`$PROFILE` 是规则预设。工作树须干净，提交须已推送，否则另一台机器取不到同样的代码。

```sh
T="python -B -m tools.loop_open_transfer"
$T export "$STUDY" runs/open-sent --collection "$G" --profile "$PROFILE" --heads clone value     # 打印 seal，另行保存
```

把整个 `runs/open-sent` 上传到 `/content/sent`，打开[正式笔记本](../training/open_data/colab.ipynb)。直接全部运行只显示状态。第一个单元先用标准库重算索引摘要，并核对两个完整提交号，通过后才会下载或运行仓库代码。每个阶段单独打开：

| 阶段 | 做什么 |
|---|---|
| 取代码 | 从公开仓库取索引写明的两份提交，不登录 |
| 硬件核查 | 报告实际资源和建议 |
| 恢复、判定 | 即上面的 `restore` 和 `check` |
| 拟合 | 填入研究编号前 16 位才会开始 |
| 导出 | 未完成的用 `save`，已完成的用原来的 heads-out |

- **每个头单独判定。** Q 未通过时不能列入 `HEADS`，π 和 V 不受影响。
- **G 不在这里拟合。** 它的注册设备是 CPU，有自己的命令和门槛。交接包带上 G 采集，只因为父局证明来自它的严格重放。
- 全程只用一个 GPU 运行时。工具看不到账号下的其他会话，这一点由人保证。

## 硬件核查

```sh
python -B -m tools.loop_hardware --study "$STUDY" --heads clone value --path .
```

它读取 CPU 逻辑核与可用核、内存（含容器上限）、磁盘、GPU 型号与显存、驱动、Python、Torch 和 CUDA。不建张量，不打开 CUDA 上下文。`advice` 给出：

- `parallel_heads`：由核数、空闲内存、空闲显存和头数中最紧的一项决定，`limited_by` 写明是哪一项。
- `batch`：**固定为注册值 256。** 改批量等于改注册计划，资源不够时换机器。
- `simulator_workers`：只适用于打对局，拟合已录数据时用不到。
- `against`：不宜开始的原因，如 `no-cuda`、`gpu-in-use`、`little-disk`。

每头 3 GiB 内存和 2 GiB 显存是保守假设，**没有实测**。首次真实拟合后应按峰值修正。

## 断点与恢复

```sh
$T save "$STUDY" /content/epochs.tar --heads value                          # 在两次拟合之间执行
$T load epochs.tar "$STUDY" --manifest-sha256 "$KEY"                        # 新运行时恢复交接包之后
```

- 每轮文件含参数、AdamW 状态和更新次数，逐字节搬运。之后执行相同的 `fit` 即从最后一轮继续。
- 轮次必须从 1 连续，属于同一数据、设置和 Torch 构建。本机进度更靠前时拒绝载入，已有文件不覆盖。
- 是否能续训由原 `learner` 决定，它要求 Torch 构建、数据和设置完全相同。
- 完成的头仍用 `loop_handoff export --kind heads-out` 导出，在本机用 `import` 接收。

## 在 Dot 上验收

以下都不需要 GPU，也不拟合。`$NEW` 是 `a4d23fc2` 的独立干净普通 clone。

```sh
unset GIT_EDITOR
# 1 合成全程：诊断、注册、采集、交接、恢复、准入。只有时钟在走，不是真实对局。两条可同时运行
PYTHONPATH="tests:$NEW" python -B -m unittest -v tests.test_open_transfer
PYTHONPATH="tests:$NEW" python -B -m unittest -v tests.test_open_colab tests.test_loop_handoff tests.test_loop_transfer tests.test_loop_cached_fit

# 2 真实公开 QA：先实打小研究，再搬到干净目录比较。这些局到时结束，不能训练
python tools/referee_export.py pilot --engine "$NEW" --version v3 --output runs/joint-pilot
QA=$(dirname "$(ls runs/joint-pilot/joint/*/protocol.json.gz)")
python -B -m tools.loop_open_transfer rehearse "$QA" runs/joint-moved --collection runs/joint-pilot/collected

# 3 将来有真实正式数据时，同一命令走正式准入
python -B -m tools.loop_open_transfer rehearse "$STUDY" runs/open-moved --collection "$G" --profile "$PROFILE" --engine "$NEW"
```

- 第 2 步应为 `PASSED`，`kind` 为 `open-qa`，`admitted` 为空，七个反例都有拒绝原因，其中 `outside-folder` 是越界目录，`changed-opening` 是改过分区的开局登记，来源不变。已有的 QA 加上它冻结时用的 `--profile`，另有 `other-rules` 和 `other-opening-book` 两个反例，再加 `--engine` 就由固定引擎重建一次。QA 不属于冻结表，**永远不会得到准入**。
- 第 1 步在装有 torch 时另查优化器状态能被原 `learner` 原样取回，不做更新。
- `rehearse` 需要约两倍于研究大小的空闲磁盘。报告在输出目录的 `report.json`。

## 限制

- 合成测试的对局只有时钟在走，不说明正式数据能否达标。
- 正式包含 832 局录制和全部诊断单元，实际大小与判定耗时尚未测过，导出时会报告字节数。
- `training/loop` 的源码没有改动，producer 仍是[登记的 `v3`](referee-export-v1.md#三个版本)，G 的代码编号也不变。
- 本页的命令不代表批准使用 GPU、拟合或合并主线。
