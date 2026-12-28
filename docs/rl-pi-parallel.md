# π 公开对照的四路调度与恢复

[原预登记](rl-pi-match-plan.json) · [冻结条件与统计口径](rl-pi-match.md) · [入口](../pi_parallel/__main__.py) · [调度](../pi_parallel/runner.py) · [归档](../pi_parallel/store.py) · [合成验收](../tests/test_pi_parallel.py)

这是供 Dot 主控启动的一次接线诊断。首版并行调度基线为 `a02dfa1654971192a3b44d98e94425fe719c9fde`。原入口的整个 `pi_match/` 目录参与日程摘要，所以新命令独立放在 `pi_parallel/`。启动时先重新计算已登记日程，必须与下方 64 位摘要一致。不能选择其他种子、调整模拟时限或替换模型。

- 开局族固定为 `opening-2528018`，每局模拟时间上限为 5400 秒。编号 1–3 和 4–6 对 pressure 正向和镜像，7–9 和 10–12 对 range-pressure 正向和镜像。每组三臂依次为 warm、cold、base。按登记编号派发，允许异步完成，汇总恢复登记顺序。
- 使用原 `Diagnostic` 验收装载，保留 BOT `2ab4c6d` 入口、冻结采集 BOT `7c6ff35`、SIM `4f4f113`、原序 siege-course-v4 profile、两个模型与内外封印的全部校验。运行和报告各在主进程验收一次，单线程 CPU 子进程通过 Linux fork 继承已加载的只读模型。归档不写权重或输入 JSON。
- 全程 `formal_admission=false`、`training_eligible=false`、`champion_registration=false`。无分支，未接训练、资格、封存或冠军注册。四组共用一个开局族，只用于检查建议、命令接收、实际训练和研发支付及终局差异。超时、按分裁定和未知原因仍归未决。失败不产生任何对局标签。

## 准备和短测

使用 Linux、项目已有的 CPU Torch 和可执行 Git 的环境。在 BOT 仓库根目录运行。输出放在新的私有本地目录，文件系统须支持硬链接、目录锁、目录 fsync 和同卷原子改名。`SIM` 是冻结提交的干净独立克隆，`PROFILE` 是保留原始键顺序的公开 `match.rules.json`、`combined.json` 所在目录。`QA` 和 `OUT` 分开，均放在源码、研究根和输入之外。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PLAN=32a4d7add602288526bc51168d93c1581b9207edca990becd3fd8e1f6faecc50
python3 -B -m pi_match plan
python3 -B -m unittest -v tests.test_pi_match tests.test_pi_parallel
common=(--engine "$SIM" --profile "$PROFILE" --workers 4)
python3 -B -m pi_parallel smoke "${common[@]}" --out "$QA"
```

单测不需要 Torch 或模拟器。调度单测用合成开局替代模拟器，走真实 Linux 子进程、原生归档、`proof.prove` 校验循环及统计。上面的 `smoke` 命令另需真实公开模拟器和 Torch，固定使用未训练夹具与另一开局族 `opening-2530012`，每局 18 秒，不接受 `--result`。短测档案无法进入长局。

## Dot 单独绑定唯一输出

在主控选定的 Linux 环境中，用同一有效 UID 和同一共享的本地 `/tmp` 完成绑定、运行和恢复。主控只选一个绝对路径 `OUT`。首次绑定使用空目录或尚不存在的目录，目录须归当前用户所有，组和其他用户不能写入。不要把多个输出目录、机器或各自隔离的临时文件系统当成并行槽位。

```bash
python3 -B -m pi_parallel bind --plan "$PLAN" --out "$OUT"
python3 -B -m pi_parallel bind --check --plan "$PLAN" --out "$OUT"
```

两条命令均不读模型，不载入模拟器，也不派发。第一条只由主控执行一次，原目录重复绑定幂等。第二条从独立进程只读验证已有绑定。确认两次退出码均为 0、`body.plan` 和 `body.output` 相同且第二次 `body.checked_only` 为真，再安排长局。若平台未提供共享锁域，或目录锁、绑定校验失败，应停止。不要改用新的 `OUT`、清理标记或手工分发编号。

## 只由 Dot 启动已登记的 12 局公开诊断

`RESULT` 指向已验收的原始 continuity adapt clone JSON，可用 `--result -` 从标准输入一次提供全部原字节。使用原文件时执行以下命令。不要手工拆成多条 run、同时另起 replay 或把串行入口指向暂存目录。

```bash
accepted=(--result "$RESULT" --plan "$PLAN" --out "$OUT")
python3 -B -m pi_parallel run "${common[@]}" "${accepted[@]}"
python3 -B -m pi_parallel report "${common[@]}" "${accepted[@]}"
```

中断后重复同一条 `run`，保留原 `OUT`、Torch 版本和输入。需要让出资源可下调 `--workers`。`report` 只读核验完整发布和汇总，不实际重放。进度和尝试编号在标准错误，成功时标准输出是一份带摘要的 JSON。退出码 0 表示绑定命令成功或运行及报告汇总完整，2 表示参数错误，3 表示输入、证据或进程异常，4 表示忙、资源不足或调度收到中断信号。退出非零时先看具体原因与已有档案。不要删除失败记录或手工补写证明。

## 资源与互斥

- 重用 `training.open_parallel.guard` 的 CPU 亲和性与容器配额、内存余量、进程占用、线程变量和父进程死亡保护。开放研究协调器依赖研究目录和停止规则，这里只调度原来的 12 个诊断编号。
- `--workers` 为 1 到 4，默认 4。一个槽位从父局执行一直覆盖它的逐帧重放，不再创建重放池。新开一局前为在途进程尚未用足的预算留出空间。默认 `--worker-gib 2 --reserve-gib 1 --disk-gib 5 --job-minutes 180`。每个在途位置另预留 64 MiB 磁盘和 16 个 inode，保留 1024 个 inode。初始四路需至少 4 个整核配额，模型装载后约 9 GiB 可用内存和 5.25 GiB 可用磁盘。
- 资源不够四路时降并发。单路也不够时暂停。每轮检查资源，活动时轮询间隔 0.2 秒。单路 RSS、时长或公共余量触线可中止本次子进程并保留证据。监测会采样，不能保证覆盖瞬时峰值。墙钟上限包含父局与重放，不会修改对局内 5400 秒上限。
- 沿用 `rolling` 的非阻塞排他目录锁 `flock`。长局先锁住固定的 `/tmp/aoe2-pi-<有效 UID>-<日程 SHA256>` 私有目录，再锁主控授权的输出目录。工作目录、源码路径、`HOME`、`TMPDIR` 和 `--out` 都不改变共享锁域。短测只锁自己的目录，拒绝使用已绑定的长局输出。这里不使用套接字。
- 绑定时两侧各有一个同名的 `.pi-owner-<摘要>` 空目录。摘要覆盖登记日程、用户、规范路径、设备号和目录 inode。运行期间换目录会遇到 `plan-busy`，锁释放后另一个输出仍无法取得授权。锁在最后一个继承描述符关闭后才释放。普通单路失败时停止新派发，其他已启动的父局继续收尾。
- `run`、`report` 和 `bind --check` 都不会创建或修复授权。若主机重启导致原共享 `/tmp` 被清理，核实无存活任务及原输出身份后，仅由主控在同一挂载环境对保留完整标记的原 `OUT` 重新执行绑定与复验。输出目录被替换、标记冲突或丢失时，保留现场，不能另开空目录重做。本机制没有跨主机或跨独立挂载的全局仲裁能力。

## 证据与恢复边界

| 路径 | 含义 |
|---|---|
| `binding.json.gz` | 原日程、设置、池、模型与运行环境绑定 |
| `stage/I/` | 编号 I 独占的未发布原生档案。只有摘要齐全的父局可直接补证明 |
| `verified/I.json.gz` | 独立保存任务、日程和重放回执摘要。已核验目录失踪时拒绝重开 |
| `parents/I/` | 核验通过后整目录原子发布，含原生日程、游戏、快照和 `proofs/I.json.gz` |
| `attempts/编号/` | 每次调用独立记录启动、返回、失败、资源和中断。保留之前的失败 |
| `comparison.json.gz` | 全部 12 局再次核验后一次发布的原生三臂比较 |

恢复时先验证已有输入、归档和回执。完整父局且缺证明时，`Diagnostic.one` 只补 `proof.prove(..., branches=False)`。已有有效证明时只验证和发布。已发布档案直接复核，汇总不会额外重放。父局未写完摘要时只能从开局重新执行该位置，重放未写出有效证明时只能重新重放该位置。已有的归档文件均不覆盖，冲突或损坏时停止。目录里的临时半写文件不计入结果。

`body.comparison` 为原生比较内容摘要，对应 `comparison.json.gz` 内的 `sha256`。调度耗时、进程和恢复记录不进入这个摘要。`body.report` 与串行报告同口径，含自然胜负、平局和未决的逐臂计数、四个镜像对手组、三种两两差值和逐局轨迹。`body.resources.peak.active` 是最多已派未回收的进程数，`overlap` 取成功调用真实起止时间的重叠峰值。程序不会等待凑齐并发。

## 2026-12-28 软件验收与平台修复

旧版 `a02dfa1` 在 Dot Linux Python 3.12 上创建套接字时被拒绝，原 28 项中有 6 项失败和 3 项出错。修复后在本机 WSL Ubuntu 22.04、Python 3.10.12 下，原 28 项和 5 项新锁测试全部通过。新锁测试使用公开临时标识与独立进程真实争锁，核对切换目录、切换环境、描述符继承和异常拒绝。另用同一组小型合成回执通过命令行入口比较单路和四路，使用主机实际资源读数和默认轮询间隔。两次均执行 12 个父局夹具和 12 次原生证明循环，重启后复用 12 个编号，新增执行和重放均为零。单路和四路成功调用区间的重叠峰值分别为 1 和 4，比较摘要均为 `5288022adb06ce338fc6f540c10d6e8194729d2bc08f2846097d65ec64e40d17`。

本轮对单路、四路和重启做了被动审计，未记录到套接字操作。没有加载私有模型或运行 5400 秒对局。Dot Python 3.12 尚需主控独立复验。验收环境的 Linux Python 没有 Torch，带公开模拟器的 `pi_parallel smoke` 留给已有依赖的 Dot 环境。合成用例不代表长局资源用量、加速比或胜率。
