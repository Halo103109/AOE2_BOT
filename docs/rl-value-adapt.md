# V 暖启动与冷启动的逐轮恢复和配对分析

[原有连续学习流程](rl-continuity.md) · [滚动基线恢复](rl-rolling.md) · [命令入口](../value_adapt/__main__.py)

`python3 -B -m value_adapt` 只用于独立研究。全部结果保留 `formal_admission=false`。只有 `adapt` 进行拟合。没有采集、重放、读取封存对局、修改原研究或签发正式准入的入口。

## 先确定是否已有完整报告

旧预训练和此前缀验收绑定了整个 `continuity` 目录的摘要。这里使用独立顶层包，原 `python3 -B -m continuity adapt value` 可照常运行。它已经产生完整报告时，只做下面的 `compare`，避免重复训练。`rolling fit` 的冷启动断点缺少暖臂和旧域身份，不能导入本目录。

使用已获准的 Linux 私有环境、Python 3.11 以上和与旧预训练相同的 CPU Torch。预训练计划按完整 `torch.__version__` 校验，`2.8.0` 和 `2.8.0+cpu` 不可互换。`OLD NEW` 指各自含 `protocol.json.gz` 的正式根。`PRE` 是原 `continuity pretrain value --device cpu` 输出的完整封印 JSON，含原生检查点和优化器。`PRE_SHA` 为独立保存的预训练封印。`H T D C` 分别取历史、目标训练、开发、校准前缀独立验收的 `continuity review` 摘要。不能依据手边文件现算摘要自动授信。以下 Bash 示例使用旧 22 族和目标各 8 族。

```bash
V=(python3 -B -m value_adapt)
S=(--device cpu --old "$OLD" --history 22 "$H" --checkpoint "$PRE" "$PRE_SHA"
   --new "$NEW" --target 8 "$T" --evaluate 8 "$D" --calibrate 8 "$C")
```

已有 `ab.continuity.adapt.v2` 报告 `ADAPT` 时，`ADAPT_SHA` 取独立保存的报告外层 `sha256`。

```bash
"${V[@]}" compare "${S[@]}" --report "$ADAPT" "$ADAPT_SHA"
```

`compare` 重验四个输入、旧模型、迁移和两臂协议，重新在 calibration 上核对温度，在 dev 上复算预测和区间，不启动模型或基线拟合。原生报告只有目标检查点摘要，不能从中恢复目标优化器或独立证明每步确已执行。

## 本次校准前缀复核

仅适用于新版固定 641–672 的 8 族。主控在原调度完成父局重放后，用 `python3 -B -m continuity review "$NEW" calibrate 8` 生成候选清单，按既定流程独立验收。取得已批准的 `C` 后，如需单独复核顺序和未决数，可执行下列只读检查。它不会补跑、替换或跳过任何局。后续 `adapt` 仍检查完整支持条件。

```bash
python3 -B - "$NEW" "$C" <<'PY'
import sys
from continuity.__main__ import _accepted
from continuity.source import equal
from training.open_data import sheet
from training.loop import data
from training.loop.protocol import require
p = _accepted(sys.argv[1], 'calibrate', (8, sys.argv[2]))
equal(p.jobs, sheet.jobs(p.frozen.plan)[640:672], 'calibration 641-672')
require(len(p.records) == 32 and all('parent' in x['proofs'] for x in p.records), 'parent proof')
n = data.validate(p.dataset('value'))
p.inputs.check()
require(n['families'] == 8 and n['episodes'] == 32 and n['censored'] <= 3, 'calibration support')
print({k: n[k] for k in ('families', 'episodes', 'censored', 'samples')})
PY
```

## 新开对照或恢复断点

仅在主控确认资料和计算资源后使用。沿用原生 V 验收、整族前缀、跨域隔离和独立留出，另检查 `rolling` 的 V 开局与对手分层支持。每个分区至少 8 族，32 局最多 3 局未决，训练区至少两种自然结局。未决保留为第四类。V 接受已核验的完整父局证明，无需补分叉。不得跳过未决局或根据 dev 改动样本和超参数。

`STORE` 必须是仓库、研究及其他快照以外的专用空目录。只在首次开始时创建。已有进度时沿用原目录和完全相同的参数。程序只在这个目录发布持久文件，标准输出为封印 JSON，日志另存到目录外。每个目录只允许一个写进程。

```bash
mkdir -m 700 -- "$STORE"            # 仅在开始新实验时执行一次
A=("${V[@]}" adapt value "${S[@]}" --store "$STORE")
"${A[@]}" --max-epochs 2            # 可选，暖臂第 2 轮后退出 75
"${A[@]}" --max-epochs 8            # 从上述状态续跑到暖臂 8、冷臂 2，退出 75
"${A[@]}"                           # 继续到完成，也可以从空目录直接一次跑完
"${A[@]}"                           # 复核已完成结果，body.new_updates 应为 0
```

- `--max-epochs` 限制本次进程跨两臂合计新增的完整轮数，必须为正数。原表每臂 8 轮，批量 256，学习率 0.0004，宽度 64，种子 2311。每臂更新数为 `8 × ceil(目标训练行数 / 256)`，不包含历史预训练。暖臂只迁移同名词对齐的 V 编码器。两臂共用目标训练词表、相同的新输出层初值及采样计划，分别新建 AdamW，互不传递优化器、温度或曲线。
- `binding.json.gz` 固定四方验收、登记、数据身份、预训练封印、迁移权重摘要、原生计划、Python 和 Torch 版本、代码及随机数计划。原生训练器以 `Random(digest([2311, "value", epoch]))` 重建每轮采样顺序，初始化局限在独立 Torch RNG 中。变更证明集合、任一前缀、代码或环境需重新核对，不能在原目录换参数。
- `warm/` 和 `cold/` 各有最新 `checkpoint.json.gz` 与逐轮 `epoch-N.json.gz` 回执。采用无链接读取、互斥锁、原子更名、文件及目录 `fsync`。检查点已经发布但本轮回执缺失时只修复这张回执。恢复完整轮的模型、AdamW 计数与两个矩、轮次和曲线，已提交的完整轮不会重复优化。进程在轮内或原子发布前退出时，该轮尚未提交，下次从轮首重新计算。无批内断点。
- 两臂完成前不发布评分。`control/` 共用一次目标 train 的先验和逻辑回归，按 PR 210 先记开始再提交原副本。只有开始回执却无原副本时停止并保留现场，按[基线故障说明](rl-rolling.md#v-基线的发布和待恢复状态)核实备份，不自动重拟。
- 完成退出 0。退出 75 有两条路径。主动停轮时标准输出含封印 JSON，须校验摘要、`body.status=INCOMPLETE`、本次更新数和回执。资源不足、目录占用或超时会在标准错误给出 `PAUSED` 和原因，标准输出为空。这时保留目录，恢复条件后用原命令续跑。两个通道都为空时按异常中断核查，不能据退出码推断已提交轮数。损坏、错配、资料不全退出 3 并报告 `BLOCKED`。保留目录，核对最后可信版本，不删回执或换目录重试。所有进度同时丢失或一致伪造无法只靠本地摘要识别。
- Linux 文件系统须支持目录 `flock`、同目录原子更名和 `fsync`。沿用 rolling 单路资源检查，工作内存 2 GiB，另预留 1 GiB，磁盘预留 5 GiB、1024 个 inode，单次命令 180 分钟。数值线程设为 1，只接受 CPU。检查在操作边界执行，不会终止进行中的单个算子。换硬件或数值库仍可能产生浮点差异。

## 归档及复验

独立保留完成输出的 `body.archive` 为 `ARCHIVE_SHA`，区别于命令回执自身的 `sha256`。`body.file` 指向单个 `archive-<摘要>.json.gz`，可脱离工作目录核验。归档包含四个已核验前缀的 V 分片索引和席位审计、两臂未校准的完整检查点和优化器、曲线、基线、校准及评分、逐行摘要、标签、权重和两臂概率。含私有研究派生记录，只保留在获准的私有位置。无需复制原对局。

```bash
FILE="$STORE/archive-$ARCHIVE_SHA.json.gz"
"${V[@]}" verify "$FILE" "$ARCHIVE_SHA"
# 可选，导出原生 v2 格式到一个新路径
(set -C; "${V[@]}" verify "$FILE" "$ARCHIVE_SHA" --emit-report > "$EXPORT")
# 如需从已批准来源重复核验，REPORT_SHA 取上面 verify 的 body.report
"${V[@]}" compare "${S[@]}" --report "$EXPORT" "$REPORT_SHA"
```

离线 `verify` 需要相同版本的代码和 CPU Torch。它从索引重建四个验收摘要，对照公开登记表复核开局顺序与预算，核对样本、未决数和历史更新数。它还检查外部摘要、两臂结束状态、模型结构与非 V 参数、优化器及评分归属，并复算两项配对区间。`source_rechecked=false` 表示未读取原研究。`compare` 可在获准的原始前缀上重新推理。摘要为 `protocol.digest(body)`，与 gzip 字节摘要不同。摘要不能证明签发人、授权、签发时刻或每次梯度的真实性。

每臂仅用目标 calibration 的原生温度网格选温度。将两条预测流与原始 dev 行流严格按顺序核对完整内容，缺行、重复、换序、标签、权重或特征漂移即拒绝。`body.paired.brier` 和 `body.paired.log_loss` 均为**冷减暖**。使用四类 Brier 和自然对数损失，概率下限为 1e-15。先按行权重求每个开局族的平均差，再让各族等权。固定种子 17，整族有放回配对抽样 2000 次，`low/high` 取排序后从零起第 50/1950 项。正差表示暖启动在这批 dev 上误差更小。8 族的区间可能很宽，重复查看 dev 属于探索，不代表正式准入或实际对局胜率。

## 手写夹具

先在同一 Linux 环境检查 Python 实际选用的临时文件系统、可用内存和整 CPU 配额。`TMPDIR` 如需指定，应在启动 Python 前设为已获准、在仓库和研究目录之外的私有本地目录。工作区剩余空间不代表临时目录的可用空间。例如临时目录可用 5,225,668,608 字节时，低于 5 GiB 的 5,368,709,120 字节预留，启动会收到 `PAUSED low-disk`。启动还须留出 4 个块，发布时另留待写文件的空间。不要修改正式预留量。以下读数只用于诊断，CPU 夹具会在合成预训练前用正式目录锁和 `Store.room(start=True)` 再检查一次，后续写入仍逐次检查。

```bash
python3 -B -c 'import tempfile; from tests.value_adapt_cpu import headroom; p=tempfile.gettempdir(); print(p, headroom(p))'
python3 -B -m unittest tests.test_value_adapt tests.test_value_adapt_store
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B -m unittest tests.value_adapt_cpu.CPU.test_restart_verify_compare
```

第一组使用手写概率及训练回调替身，含 Linux 进程在原子写入后、回执发布前退出的恢复测试。第二组需获准的 CPU Torch。只在临时目录构造历史、训练、开发、校准各 8 族的单决策夹具，把两份虚构表的宽度改为 8、批量改为 13，单轮三批含尾批。经两次暂停、恢复和完成复用，对照原 `continuity adapt value` 连续拟合的参数、AdamW、曲线与完整报告，检查归档和配对复算。夹具只验证软件路径。
