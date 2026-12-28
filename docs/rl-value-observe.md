# V 绑定前的进度诊断

## 已经运行的命令

保持原进程和工作树不变。不要再启动一份适配，也不要发信号、挂接调试器或读取另一进程的文件内容。下列命令以同一账号针对已知的 Python PID 采样。间隔 60–120 秒重复两三次，先确认 `start_ticks` 没变。若系统限制读取，沿用已有调度指标。

```bash
python3 -B - "$PID" <<'PY'
import os, sys, time
from pathlib import Path
p = Path('/proc')/str(int(sys.argv[1]))
s = (p/'stat').read_text().rsplit(')', 1)[1].split()
io = {k: int(v) for k, v in (line.split(':') for line in (p/'io').read_text().splitlines())
      if k in ('rchar', 'syscr', 'read_bytes', 'wchar', 'syscw')}
print(dict(t=round(time.monotonic(), 1), start_ticks=int(s[19]), state=s[0],
           cpu_s=(int(s[11])+int(s[12]))/os.sysconf('SC_CLK_TCK'),
           minor=int(s[7]), major=int(s[9]), rss_pages=int(s[21]), **io))
PY
```

- `cpu_s` 是累计 CPU 秒。用它的增量除以同段墙钟秒数可得约占多少个核心。`rchar` 和 `syscr` 记录逻辑读取，包含命中页缓存的读取，物理 `read_bytes` 可以长期不变。这些计数包含解释器、代码和资源检查开销。
- CPU 与逻辑读持续增长支持仍有工作。单份大 JSON 的解析、规范重编码、特征遍历或模型检查可暂时只增长 CPU。活动计数不能证明完成了多少局，也不能证明已有梯度。
- 连续 5–10 分钟 CPU、读写、缺页和已知提交标记均不变时，结合 `ps -p "$PID" -o pid=,stat=,etimes=,wchan:24=` 及已有的容器限流、内存压力和存储告警核查等待。D 可能在等 I/O，T 是暂停，Z 是已退出待回收。此窗口仅用于触发排查。若计数持续增长却迟迟没有标记，按原独立审查的速度和输入量评估，不凭墙钟时间中断。
- `value_adapt/run.py` 使用非阻塞目录锁。新目录首次写入 `binding.json.gz` 前，本次还没有执行 V 优化。写入后还需读回校验、装入两臂断点、训练前复核和首批读取。单有绑定文件不能证明完成更新。既有实验须区分之前的文件和本次新增的回执。训练进度最终以核验通过的检查点与逐轮回执为准。
- 命令一般在返回时才写封印结果或拒绝原因。180 分钟限时从构造 Store 起算，到期后要等下次轮询才能触发退出。新版 Part 在读文件时轮询，历史 Prefix 没有逐文件轮询。提前重启会重复建 Study。资源暂停和正常停轮均可能退出 75，处理方式见[原操作说明](rl-value-adapt.md)。

## 为何读很多遍

以下对应 `f8291bdd`，旧域 88，新域 train、dev、calibration 各 32 个父局，结构化 V。按成功路径计算，`parents` 统计 Prefix.game 返回，`loads` 统计 Stream._load 返回。二者相加是录制文件的累计成功读取次数，同一父局会计入多次。每个阶段还可能因后续验证失败而拒绝。

| 完成阶段 | 本段录制读取 | 累计 | 额外工作 |
|---|---:|---:|---|
| 四个前缀 review | 184 | 184 | 旧模型封印、登记和日程、逐局摘要、evidence、座位、已有 proof、独立性 |
| 四个 support | 368 | 552 | 每份录制建索引一次，再逐分片验证一次 |
| compatible | 96 | 648 | 新版三个分区再次验证并检查交叉身份 |
| verify_pretraining | 176 | 824 | 历史 prepare 与重建词表各 88，另验原权重和优化器 |
| 目标准备 | 64 | 888 | train 的 prepare 与词表各 32，另做迁移和计划校验 |
| 绑定计数、输入复检 | 64 | 952 | dev、calibration 各 32，再复查路径身份 |
| binding_verified | 0 | 952 | 保存并回读绑定后才进入第一个臂的装载 |

设四份录制的压缩字节总量分别为 H、T、D、C。录制逻辑读约为 `5H+6T+5D+5C`，另加一次各局证据、摘要、现存证明、模型与控制文件。不能把整个数据根目录的大小代入这个公式。

`inventory.metadata` 每次解压、解析并按原始协议重新编码、验印。首次 `check_game` 还复算整个 evidence 与 recording，检查座位相关信息。后续 768 次流式读取都重建 V 数据、验特征并计算分片摘要，其中 648 次还会做第二次行检查。每个结构化状态的地图就有 50 × 12 × 12 个值，实体和其他表另计。`seats.parent` 逐帧切剩余列表，最坏按帧数乘决策数复制引用，只出现在初审。词表还需去重和排序。未发现跨所有父局两两解压的循环。为保持完整性，不消除任何复核。

## 仅供未来获准的启动或恢复

独立入口只在新解释器内注册 CPython 3.12+ 的局部监控事件。不改原包、预算、审批、标准输出或原有错误流。解释器和 Torch 仍须满足既有身份校验，不能为观察更换已有实验的环境。只在主控已决定运行的那一次，用下列入口替换原入口。参数数组 S 和 STORE 均按[原操作说明](rl-value-adapt.md)准备。不要在另一路并行运行。

```bash
# PRIVATE_LOG_DIR 是仓库、研究、STORE 之外的私有本地目录
umask 077
VLOG=$(mktemp "$PRIVATE_LOG_DIR/v-preflight.XXXXXXXX") || exit 1
python3 -B -m value_observe adapt value "${S[@]}" --store "$STORE" 3>>"$VLOG"
```

若原命令已有轮数限制，原样保留。fd 3 必须是本账号的独立、空、私有、单链接普通文件，按追加方式打开。缺失日志或没有可用监控槽位会在开工前拒绝。日志运行中写失败会停止报告，不重试任务。请使用本地盘，避免慢日志阻塞同步写。

日志每行只含阶段、事件、调用序号、单调时间差和计数。review 与 support 各自的第 1–4 次依次为历史、目标训练、开发、校准。嵌套用时有重叠，不能相加。在长阶段，距上条记录至少 60 秒且有一局或一次重建成功返回时才追加进度。没有独立心跳。进入首次臂装载时记录 `binding_verified` 并解除事件。日志不参与任何验收，也不保存路径、摘要或样本。

短测使用 `python3 -B -m unittest tests.test_value_observe`，只含手写样本和拒绝路径，不启动训练。
