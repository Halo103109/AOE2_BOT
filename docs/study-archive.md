# 训练资产归档与恢复

[最新恢复记录](#2026-12-20-再次恢复) · [初始归档摘要](../experiments/archive/baseline-20261220-e38ca91.json) · [归档工具](../tools/archive_study.py) · [安全测试](../tests/test_archive_study.py) · [持续训练流程](persistent.md)

独立模拟器接入后，快照校验父仓提交中的子模块版本和源树，再把对应 Git 对象展开为 `project/sim/`。`history.bundle` 保存父仓历史，子模块本身的 Git 历史在[独立仓库](https://github.com/Halo103109/AOE2_sim)。重放可直接用解出的源码。新对局目录不自动并入旧训练快照，见[数据说明](project-data.md)。

2026-12-20 已在本机完成归档和隔离恢复。**初始包固定提交 `e38ca91`，保留当时已提交的项目和本机已取得的训练文件。** 包位于 `build/archive-local/baseline-20261220-e38ca91.zip`，大小为 39,110,903 字节。归档工具、这份说明和之后的变更要到下次快照才会进入包内。

Git 只接收脱敏摘要。原包、恢复目录、运行环境、教师材料和权重留在已忽略的 `build/`。本机副本能应对误改和文件丢失，仍与原始数据共用一块磁盘。压缩包未经加密，含 Git 历史和本机材料。如需异地容灾，应另行选择受控的私有存储。本次未上传备份。

## 资产在哪里

| 资产 | 初始归档内容 | 可核验范围及缺项 |
|---|---|---|
| 源码、依赖配置和试验方案 | `project/` 取自 Git 对象，覆盖该提交的全部文件，含 `training/` 89 个文件、`experiments/` 99 个文件、`sim/` 18 个文件及静态候选包。`history.bundle` 保存该提交可达的历史 | 仅记录当前提交及其祖先。不收集工作区未提交的改动、其他分支、Git 配置或凭据。归档工具无需导入模拟器或训练框架 |
| 版本与 Notebook | `project/training/raid.ipynb`、`selfplay.ipynb`，`project/build/colab/` 下的 `raid-replication.ipynb`、`ppo-crowd.ipynb`。`notebooks/<提交>/` 另存按路径和 Git 文件对象去重的 8 个历史版本 | `frozen/<任务>/` 按[正式试验清单](../training/studies.json)和[首次回防训练](../training/raid.md)提取 69 份指定版本的源码与输入，各自用预先记录的 SHA-256 校验 |
| GPU 正式训练 | `project/build/colab/` 原样保留 `raid-confirm`、`raid-duration`、`field-stop`、`ppo-production`、`ppo-crowd`、`ppo-lines`、`ppo-waves` 七包。含 45 个 `.pt` 和 15 个 `.npz` 条目，以及配置、日志和指标 | 摘要对应[正式运行记录](../experiments/colab-runs.json)，每项 5 个种子，恢复后核对到 35/35。只核对文件与元数据，没有反序列化权重、执行 Notebook 或复训 |
| 早期回防实验 | 同目录保留种子 20261219 和 20261220 两包，各有 `best.pt` 和 `last.pt`。状态记录均为 3,000 步完成 | 第一包与先前发表的摘要一致。第二包只在本次记录 `known_inputs.replication_zip`，缺少早先独立登记的原包指纹。两轮的随机流有交叠，按[实验方案](raid-protocol.md)单列 |
| 训练数据和评估 | [离线实验](offline-lab.md)的聚合输入、策略、测试结果、模拟脚本和多步训练配置随项目保存。`project/build/` 还包括 192 条交战配置、`order-labels.npz`、开局、训练、复核与候选包等文件。现存散装 `.npz` 共 76 个 | 数量不含 ZIP 内部条目。动态生成且从未导出的逐步轨迹无法恢复。在已查 Git 历史和本机实验文件中，尚未找到独立的进化算法 Notebook、种群或断点 |
| 教师 | `project/build/teacher.json` 保留 100 条静态弱标签。来源摘要与官方 `Promisory/units.per` 一致。`AoeBotLab/` 保存本项目生成的实验入口。`teacher-source/` 内 Strategy Builder 两个版本的资料分别核对 17/17 | [教师来源](teachers-audit.md)记录官方脚本指纹和社区候选缺口。静态规则不等于实机示范。未收集官方原脚本，尚无核准的 Immortal 等社区原包和完整微操示范。生成器输入不证明拥有原版 AI |
| 规则与训练环境 | `project/build/sim-data/` 的规范化规则和解析器轮包与[已锁定摘要](sim-data.md)一致。根目录的 `environment.json` 保存归档机的系统、架构、Git、Python 和软件包版本。本机 Python 3.11.5、NumPy 1.24.3 | 运行时记录另留在各实验输出。例如两次早期回防记录 PyTorch 2.14.1+cu130、CUDA 13.0。早期 Colab 没有完整虚拟机镜像和依赖锁文件。本机清单无法替代当时的 GPU 运行环境。未收集原始游戏安装文件 |

## 复核与恢复

在仓库根目录使用 Python 3.11 标准库。若在新机器恢复，将来源可信的私有包放到 `build/archive-local/`，从独立保存的 Git 摘要取得 SHA-256。只从备份本身读取哈希无法发现整包被替换。初始恢复演练的目录名以 `-check` 结尾，以下命令使用另一个新目录。

```powershell
$name = 'baseline-20261220-e38ca91'
$index = Get-Content -Raw -Encoding utf8 "experiments/archive/$name.json" | ConvertFrom-Json
py -3.11 -m tools.archive_study verify $name --sha256 $index.archive_sha256
if ($LASTEXITCODE) { throw '校验失败' }
$copy = "$name-review"
py -3.11 -m tools.archive_study restore $name $copy --sha256 $index.archive_sha256
if ($LASTEXITCODE) { throw '恢复失败' }
$restored = "build/archive-restore/$copy"
git bundle verify "$restored/history.bundle"
py -3.11 -m training.colab_jobs --overview "$restored/project/build/colab"
```

`verify` 先核对整包摘要，再检查清单、路径、大小及逐文件 SHA-256。`restore` 重做这些检查，在新目录中逐项写入、回读并再验摘要。`manifest.json` 记录私有的相对路径、大小与指纹，便于单独找回某个断点。不会改写训练目录或回滚当前仓库。中断后改用新目录名，未通过校验的副本不得当成恢复成功。`--overview` 使用当前工作树的任务定义，比较旧实验时要核对归档内的 `project/training/studies.json` 与 `project/experiments/colab-runs.json`。

初次演练的路径为 `build/archive-restore/baseline-20261220-e38ca91-check/`。除私有清单外，823 个文件共 71,282,946 字节，全部回读一致。在独立的空 Git 仓库中导入 `history.bundle` 后，`git fsck --full` 检查通过，核到 80 个提交。逐份比对 69 份冻结文件和 8 个历史 Notebook。9 个结果 ZIP 的 CRC 通过，合计 49 个 `.pt` 条目。没有运行包内代码或连接 Colab。

**校验通过只表示归档完整。** 另查 `studies[].archive`。`matched` 表示和已知结果摘要相同，`missing` 为本机缺包，`mismatch` 表示内容与已存结果有差异，`unindexed` 表示尚无独立的结果摘要。出现后三种情况时保留原文件，查明来源后再决定能否复用。教师和规则的核对结果单列在 `teachers` 与 `rules` 中。

## 2026-12-20 再次恢复

[第二次归档摘要](../experiments/archive/offline-20261220-ca24f9c.json)固定 `ca24f9c`，覆盖当时的模拟器、训练环境和本机试验。`build/archive-local/offline-20261220-ca24f9c.zip` 共 281,895,030 字节。恢复目录为 `build/archive-restore/r20-growth-verify/`。以下结果在独立恢复副本上取得。

- 除清单外，6,721 个文件共 991,591,909 字节，逐项回读通过。向空仓库导入 `history.bundle` 后，`git fsck --full` 通过，核到 265 个提交。压缩包和恢复目录仍在同一块磁盘，均未加密。
- Git 版本内有 9 个 Notebook，另存 45 份本机和 15 份历史 Notebook。按文件核对格式与单元，不按件数推断独立实验数。9 个 Colab 包的 CRC 全部通过，含 49 个权重条目。7 份正式任务的 35 个种子均与已登记结果一致，七套输入均能单独放入新目录。未加载权重或连接云端。
- [强化学习和进化流程](sim-lab.md)中的 `sim-lab-restart-02` 使用当次的 18 份输入，与归档历史 `0ffa87e` 对应文件的内容一致。重算 3 轮、1,028 条样本，与原摘要及单独运行的 Notebook 结果一致。直接用新版主线执行会触发源码差异保护。须先核对历史文件，再明确选用对应快照，保留这项保护。
- [单席轨迹](sim-env-export.md)复算 8 组 454 轮，重新核对全部 13 份导出。单独重放群岛 1,200 轮、双席 2,400 行，与留存结果一致，时间截断。两版 Strategy Builder 材料各匹配 17/17 份，100 条静态弱标签核对通过。它们不能证明已获得完整实机教师示范。
- [科技路线](tech-paths.md)从包内 Git 历史取出原版 `bc09386`，配合还原的规则和输入，四个目录均通过 `verify`。Build 188329 数值摘要复核通过。`engine-evidence-r5-v1/` 中 37 份模拟和引擎对照材料与独立清单一致。恢复版模拟器另做了 20 秒上限的启动和镜像检查，8 对均一致。完整对局和实机校准仍需单独验收。

下列示例在已校验的还原目录 `project/` 下运行，使用自己的项目源码。执行本机快照前需要逐文件核对来源，不能仅凭压缩包中的自报指纹信任任意 Python 文件。

```powershell
py -3.11 -E -S -B -m tools.study_books --stage-check
py -3.11 -B -m training.colab_jobs --overview build/colab
py -3.11 -I -S -B tools/sim_export_review.py
py -3.11 -I -S -B tools/sim_export_review.py --islands
py -3.11 -B -m tools.sim_numeric_audit --check
Push-Location -LiteralPath 'build/study-inputs/sim-lab-restart-02/source'
try {
    py -3.11 -E -S -B -m training.sim_lab verify sim-lab-restart-02
    if ($LASTEXITCODE) { throw '重放失败' }
} finally {
    Pop-Location
}
```

## 给新实验留档

1. 在实验实际使用的 Python 环境运行 `python -m tools.archive_study runtime trial-001`，记录环境到 `build/study-inputs/trial-001/environment.json`。该命令采集当前解释器的软件包名称与版本，不读取账号或环境变量。另留 GPU、显存、CUDA、依赖锁文件及启动参数。若运行端临时，回收前先把相关文件取回本机。
2. 将本轮私有材料放入 `build/study-inputs/trial-001/`，使用独立实验编号。至少保存问题、数据和教师版本、划分与随机种子、训练配置、Notebook、日志、测试指标、可恢复断点及导出物。强化学习保留策略和优化器状态，进化实验另留种群、适应度、变异规则、谱系和随机数状态。保留失败或中止的记录。涉及第三方文件时先核实使用范围，排除凭据、个人信息和不相关材料。
3. 停止写入本轮文件后再归档。新建的正式结果包按既有工作流放在 `build/colab/`。需要版本追溯的公开脚本、配置及实验索引先提交。运行下列命令，记录本次摘要并按上一节恢复抽验。

```powershell
$name = 'trial-001-' + (git rev-parse --short HEAD)
py -3.11 -m tools.archive_study create $name --index
if ($LASTEXITCODE) { throw '归档失败' }
$index = Get-Content -Raw -Encoding utf8 "experiments/archive/$name.json" | ConvertFrom-Json
py -3.11 -m tools.archive_study verify $name --sha256 $index.archive_sha256
py -3.11 -m unittest discover -s tests -p test_archive_study.py -v
```

`create` 需要完整 Git 历史与支持硬链接的本机文件系统。校验成功后才发布新包。包名、恢复目录和可选的 `--index` 摘要文件均拒绝覆盖。公开摘要仅含已公开任务编号、计数、状态、提交和摘要，不包含本机文件名、软件清单、日志或原始训练内容。文件名使用无个人信息的短英文编号。核查新建的 `experiments/archive/<编号>.json` 后再单独提交该摘要，勿强制添加 `build/`。

本机额外文件按工具顶部的 `LOCAL_DIRS`、`LOCAL_FILES`、`VIEWER_DIRS`、`SUFFIXES` 和项目发布包命名规则选择。新增数据优先放在 `build/study-inputs/`。常见脚本、模型、Notebook、JSON、CSV、NumPy、Parquet、轮包和 ZIP 可直接保留。其他格式先打成审核过的私有 ZIP，或扩展白名单及测试。图片、真人录像、缓存和恢复目录不在本机散装收集范围。内层压缩包、模型和 Notebook 作为字节保存，工具不会展开运行。

- `build/land/` 只收陆战试验的 CSV 与 JSON。公开摘要在 `local.land_csv` 和 `local.land_reports` 中分别计数。
- `build/viewer/` 和 `build/viewer-check/` 只检查第一层 HTML，不进入子目录或其他 `viewer*` 临时目录。`build/study-inputs/` 也可保留本项目生成的独立战局页，以及源码快照内的 `sim/viewer/page.html` 和 `sim/viewer/viewer.css`。不通配收录网页、样式表或浏览器配置。对应计数为 `local.viewer_html`、`local.study_html` 和 `local.study_css`。
- 独立战局页含采样帧。工具只读检查页面结构、数据标记和内嵌脚本摘要，兼容项目的手机布局测试封装，每页上限 65 MiB。格式检查无法认证来源，归档前仍要核实文件来自本项目。查看器帧仅用于复查，逐步训练样本应另外落盘。

本版本最多允许 30,000 个成员，单文件 2 GiB、总解压量 8 GiB、元数据 12 MiB，保留至少 64 MiB 空闲检查余量。拒绝链接、目录跳转、设备名、大小写冲突、重名和异常压缩项。超过上限先规划分卷及容量，避免删除唯一一份原始数据。
