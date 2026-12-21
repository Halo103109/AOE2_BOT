# 实机与模拟结果的默认写入位置

基线 `c6f2dac`。范围是仓库受控 Python 入口的真实默认读写，不含历史报告里写过的命令。用 `argparse` 的非测试模块共 128 个，下表按入口类别归并。“stdout”表示不给路径就只打印，“必填”表示没有默认路径，“隐式”表示不给参数也会落盘。`/build/` 已被 [.gitignore](../.gitignore) 忽略，`experiments/` 和 `docs/` 受版本控制。

## 离线模拟、批处理与 2D 查看器

| 入口 | 默认 | 覆盖方式与写法 | 结论 |
|---|---|---|---|
| [`python -m sim`](../sim/__main__.py#L57) list/scenario/arena/match | stdout | `--output` 新建文件，建父目录，[`open("x")`](../sim/__main__.py#L147) 已存在即报错 | 保留 |
| [`sim.batch`](../sim/batch.py#L379)、[`sim.matrix`](../sim/matrix.py#L911)、[`sim.acceptance`](../sim/acceptance.py#L246)、`sim.armies`、`sim.timeout_report` | stdout | 同上，仅新建。batch 写文件后 stdout 仍打印去掉 rows 的摘要 | 保留 |
| `sim.native_check`、`sim.native_join`、`sim.preflight` | stdout | `--output` 仅新建。前两者不建父目录，preflight 写文件后仍打印报告 | 保留 |
| [`sim.viewer`](../sim/viewer/__main__.py#L70) | 必填 | `--output` 必须以 `.html` 结尾，[已存在拒绝](../sim/viewer/__init__.py#L356)。stdout 只打印文件名和帧数 | 保留 |
| [`sim.session`](../sim/session/__main__.py#L95) new/step | 必填 | 位置参数 output，[`open("xb")`](../sim/session/core.py#L249)。show/replay/verify 只读并打印 | 保留 |
| [`sim.perspectives`](../sim/perspectives.py#L618)、[`sim.reproduce`](../sim/reproduce.py#L427) | stdout | `--out`/`--out-dir`、`--output`、`--fork-out` 等全部仅新建。多座位导出必须给 `--out-dir` | 保留 |
| [`training.sim_env`](../training/sim_env/__main__.py#L61) collect/export | 必填 | 目录和 JSONL 路径由调用者给出 | 保留 |

## 实机统计与对战记录

| 入口 | 默认 | 覆盖方式与写法 | 结论 |
|---|---|---|---|
| [`tools.read_probe`](../tools/read_probe.py#L130)、[`tools.save_snapshot`](../tools/save_snapshot.py#L209)、`tools.audit_ai` | stdout | 只读日志、存档或安装目录 | 保留 |
| [`tools.probe_review`](../tools/probe_review.py#L83) | stdout | `--sheet` 仅新建观察表，`--observed` 只读 | 保留 |
| [`tools.duel_benchmark`](../tools/duel_benchmark.py#L59) plan/score | 必填 | plan 新建计分表，score 只读 | 保留 |
| `tools.sim_matches` | 必填 | 目录必须不存在（`exist_ok=False`），`--verify` 只比对 | 保留 |
| [`tools.sim_match_table`](../tools/sim_match_table.py#L106)、[`tools.sim_release_review`](../tools/sim_release_review.py#L443) | 必填 | `--output` 用 `xb` 新建，`--check` 只比对。`--folder` 默认 `Path("build/field-trials")`，相对**当前目录**。release_review 的 `--probe` 把轨迹写入该目录，且 `root=Path(".")` | 建议锚定仓库根 |

## 本地游戏转换数据（保留为 build 缓存）

| 入口 | 默认写入 | 写法 |
|---|---|---|
| [`tools.sim_data extract`](../tools/sim_data.py#L448) | `build/sim-data/rules.json` | 两次校验后原子替换。inventory/check 只打印，`--report-only` 不写 |
| [`tools.sim_catalog`](../tools/sim_catalog.py#L16) | `build/sim-data/catalog-v1/` | [`destination()`](../tools/sim_catalog.py#L466) 只接受该树下的子目录，内容不同时拒绝覆盖。`--summary` 仅在 `experiments/catalog/coverage-v1.json` 缺失时新建，否则比对 |
| [`tools.sim_work`](../tools/sim_work.py#L18) | `build/sim-data/work-v1/` | 同上。`--summary` 对应 `experiments/catalog/work-v1.json` |
| [`tools.sim_profile`](../tools/sim_profile.py#L303) | `build/sim-data/<代>.rules.json` | 必须在 `build/` 内，不得与输入同名，原子覆盖 |
| [`tools.export_per`](../tools/export_per.py#L13) | `build/AOE2_BOT-03/` 和同名 `.zip` | 覆盖后回读核对 |
| [`tools.generate`](../tools/generate.py#L123)、[`tools.league`](../tools/league.py#L222)、[`tools.openings`](../tools/openings.py#L25) | `build/`、`build/openings.json` | 直接覆盖，属本机派生物 |

## 训练、检查点与 Colab

| 入口 | 默认写入 | 写法 |
|---|---|---|
| [`training.sim_lab`](../training/sim_lab/__main__.py#L23)、[`training.worker_clone`](../training/worker_clone/__main__.py#L23)、[`training.tech_paths`](../training/tech_paths/runner.py#L22)、[`tactical_clone`](../training/tactical_clone/archive.py#L98)、[`knight_search`](../training/knight_search/protocol.py#L16) | `build/study-inputs/<标签>/` | 拒绝覆盖。从快照的 `source/` 运行时改写到快照上两级。worker_clone 的 `--index` 只能在原检出 verify 后写 `experiments/worker-clone/results-v1.json`，已存在时只比对 |
| [`training.colab_jobs`](../training/colab_jobs.py#L123) | `--prepare` 覆盖 `build/colab/<作业>.ipynb` | `--overview` 默认只读 `build/colab` |
| [`tools.archive_study`](../tools/archive_study.py#L482) | `build/archive-local/`、`build/archive-restore/` | 已存在即报错 |
| [`training.ppo`](../training/ppo.py#L241) `train_gpu` | **当前目录**下的 `ppo-production/<种子>/` 和 `.zip` | [`checkpoint.pt` 原子替换](../training/ppo.py#L83)，[存在即续训](../training/ppo.py#L202) |

## 必须改默认写入的地方

1. [`training.matches --out`](../training/matches.py#L118) 默认是 `experiments/layouts`。不带参数运行会覆盖受控的 `report.json`，`--record` 会往受控目录新增轨迹。[生产协议](production-protocol.md)第 22–23 行已写 `--out build/layouts`。默认应改为 `build/layouts`。
2. [`training.train_campaign --output`](../training/train_campaign.py#L161) 默认是 [`experiments/campaign-v2`](../training/campaign.py#L8)，会覆盖受控的 `policy.json`、`results.json`，`--bias-only` 还会覆盖 `bias/`。其中 `campaign-v2/policy.json` 是 `ppo-crowd` 作业的锁定输入。[campaign-v2.md](campaign-v2.md) 第 51–52 行已写 `--output build/campaign`。默认应改为该目录。
3. [`tools.training_report`](../tools/training_report.py#L296) 没有输出参数，每次运行都覆盖 `docs/training-dashboard.html`。`--capture` 还会覆盖 [`experiments/colab-runs.json`](../tools/training_report.py#L294)，`tests/test_studies.py` 读取它核对 Colab 记录。应增加 `--output`/`--check`，默认写 `build/`，发布看板时显式给出路径。须同步 [persistent.md](persistent.md) 第 56 行、[batch-report.md](batch-report.md) 第 40–41 行。

## 归档与 Colab 重放的例外（不宜改默认）

- 下列旧评估器默认用 `write_text` 覆盖受控的 `experiments/*`：[`production_eval`](../training/production_eval.py#L151)/[`focus_audit`](../training/focus_audit.py#L52)（campaign-v3）、[`crowd_eval`](../training/crowd_eval.py#L85)、[`raid_eval`](../training/raid_eval.py#L21)、[`raid_duration`](../training/raid_duration.py#L20)、[`per_eval --report`](../training/per_eval.py#L19)、`lines_eval`（[lines-v1](../training/lines.py#L9)）、`stopping_eval`/`stopping_pack`（[stopping-v1](../training/stopping.py#L13)）、`order_tree`/`order_eval`（[order-v1](../training/order_tree.py#L21)）、`raid_trials`（[field-raid-v1](../training/raid_trials.py#L19)）。现有文档的复算命令（[production-results.md](production-results.md) 第 37–39 行、[crowd-results.md](crowd-results.md) 第 23 行、[raid-robustness.md](raid-robustness.md) 第 50 行）依赖“原位重算再看 git diff”。导入新训练包时文档已写 `--out build/...`。风险在于 `--unpack` 不给 `--out` 会覆盖档案。以后宜补 `--check`，不宜改路径。
- Colab 作业由 `training/studies.json` 锁定提交和文件摘要，笔记本按该提交从远端取源码（[studies.py](../training/studies.py#L32)），所以改当前树不影响旧作业重放。`ppo-production/<种子>/progress.json`、`checkpoint.pt` 的布局被测试锁定，不要动。
- `build/study-inputs` 的快照改写是重放约定，不要动。

## 锁定路径或接口的测试

- 仅新建：[test_viewer.py](../sim/tests/test_viewer.py#L224)、[test_session.py](../sim/tests/test_session.py#L246)、[test_perspectives.py](../sim/tests/test_perspectives.py#L387)、[test_probe_review.py](../tests/test_probe_review.py#L71)、[test_duel_benchmark.py](../tests/test_duel_benchmark.py#L29)、[test_worker_clone.py](../tests/test_worker_clone.py#L95)、[test_sim_release_review.py](../tests/test_sim_release_review.py#L123)。
- build 路径：[test_sim_catalog.py](../tests/test_sim_catalog.py#L92)（`catalog-v1`，拒绝写到根目录、`experiments/`、越界路径）、[test_sim_work.py](../tests/test_sim_work.py#L147)、[test_sim_profile.py](../tests/test_sim_profile.py#L166)（`build/sim-data/castle.rules.json`）、[test_sim_lab.py](../tests/test_sim_lab.py#L44)、[test_tech_paths_pipeline.py](../tests/test_tech_paths_pipeline.py#L429)（文档须提到 `build/study-inputs`）、[test_archive_study.py](../tests/test_archive_study.py#L151)（`build/colab`、`archive-local`、`archive-restore` 的收录规则）。
- Colab：[test_studies.py](../tests/test_studies.py#L15)（`experiments/colab-runs.json`、`ppo-production` 多种子布局）。上述 3 处必改项目前没有测试锁定默认路径，改动时应补负例。

## 核验与未完成

```bash
grep -nE "add_argument\(['\"]--(out|output|report|folder)['\"].*default" tools/*.py training/*.py training/*/*.py
python3 -m sim arena --left knight:2 --right spearman:2 --seconds 20 --output build/x.json   # 第二次运行报文件已存在
python3 -m sim.viewer arena --left knight:1 --right spearman:1                             # 报 --output 必填
python3 -m unittest sim.tests.test_viewer sim.tests.test_session sim.tests.test_perspectives tests.test_sim_catalog tests.test_sim_profile tests.test_sim_work tests.test_sim_lab tests.test_worker_clone tests.test_probe_review tests.test_duel_benchmark tests.test_studies tests.test_archive_study tests.test_sim_release_review tests.test_tech_paths_pipeline
```

本机 Python 3.12 的结果：最后一条共 128 项通过，6 项跳过（缺私有规则缓存、工种缓存或浏览器）。`sim`、`sim.batch`、`sim.viewer` 已实测行为与上表一致。旧训练评估器和 `training.ppo` 只读源码核对，没有运行：前者会覆盖受控文件，后者需要 torch 和 CUDA。各研究专用的 `tools/sim_*`（另有 32 处 `required=True`）只按模式抽查，没有逐个核对写法。
