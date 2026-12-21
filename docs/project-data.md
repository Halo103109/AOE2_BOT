# 模拟器与项目数据

模拟器的独立仓库是 [Halo103109/AOE2_sim](https://github.com/Halo103109/AOE2_sim)。本项目维护 AI、训练代码、实机观察和实验结果。研究用的模拟器源代码固定在[版本清单](../experiments/simulator-source.json)中。无论从哪个目录运行对战工具，默认都保存在 **AOE2_BOT/data/**。在模拟器仓库中单独启动模拟器，结果则归当前模拟器项目。

用于复现实验的版本为 [0.6.8](https://github.com/Halo103109/AOE2_sim/tree/afc48bef5a3fb1e8087c159e9d6ae9966ef60394)。骑士实验会验证当时全部运行源码的摘要，其中也包含命令行文件。独立模拟器 [0.6.9](https://github.com/Halo103109/AOE2_sim/tree/31865b97f5d6919627fd91a0da71e2477c613095) 增加默认保存和 `.env` 设置，BOT 的 `tools.play` 可调用这两个经过核对的版本。旧版的 `python -m sim` 在省略输出路径时只打印 JSON。需要自动保存时在 BOT 中使用 `tools.play`，或在独立版 0.6.9 中使用 `python -m sim`。

## 下载与更新

新下载时使用 `git clone --recurse-submodules https://github.com/Halo103109/AOE2_BOT.git`。在已有副本中，先保存本地源码修改，执行 `git pull --ff-only` 后再执行 `git submodule update --init -- sim`。每次切换 BOT 版本后都要重新对齐子模块。用 `python -m tools.sim_source` 验证当前文件和版本。只需要运行静态游戏模组时不必下载子模块。

GitHub 的主仓库源码 ZIP 不包含子模块内容。没有 Git 时可取[固定版模拟器](https://github.com/Halo103109/AOE2_sim/tree/afc48bef5a3fb1e8087c159e9d6ae9966ef60394)，将其 `sim/` 放在 BOT 根目录，确保存在 `sim/__init__.py`。制作可复查的[离线包](sim-bundle.md)和[研究快照](study-archive.md)仍需要完整 Git 副本。

模拟器的改动在 [AOE2_sim](https://github.com/Halo103109/AOE2_sim) 单独开发。BOT 使用对应 `package` 分支的固定提交，`git submodule update --remote` 会越过实验记录的版本。升级需同时复核版本清单、模拟结果和既有训练的复现条件。

## 运行与查看

从 BOT 项目根目录运行。以下示例使用 Python 3.11 和标准库。Windows 可将 `python` 换为 `py -3.11`。人数和队伍由当次输入决定。

```powershell
python -m tools.play arena --left knight:4,archer:2 --right pikeman:6 --seconds 45 --seed 17 --trace
python -m tools.play match --terrain coast --teams 1,1,2 --strategies rush,balanced,boom --seconds 180 --seed 17
python -m tools.play scenario sim/examples/shore.json
python -m tools.play viewer scenario sim/examples/shore.json
python -m tools.play batch --workers 2 --repeats 1 --verify
python -m tools.play acceptance --seconds 90 --strict-mirror
```

程序打印实际输出路径。每次默认生成一个独立目录，写入 `result.json` 或 `replay.html` 和 `manifest.json`。清单含类型、参数、模拟器来源摘要、退出码、长度和内容摘要。路径参数会被隐藏。运行失败且没有完整文件时不会发布空清单。验收未过但生成了完整报告时保留负例与失败退出码。

```powershell
python -m tools.play verify data/simulations/替换为本次编号
python -m tools.play match --seconds 90 --output "D:/matches/coast-test.json" --terrain coast
python -m tools.play viewer scenario sim/examples/shore.json --data-dir "D:/family"
python -m tools.play --sim-root ../AOE2_sim arena --left knight:2 --right pikeman:3
```

- `--output` 直接指定一个新文件，只写这个文件，已有文件会报错。`--data-dir` 指定这次使用的数据根目录，保留自动命名和清单。二者不能同时使用。设置数据根目录时，子目录仍按[约定](../data/README.md)划分。
- 希望跨次复用配置时可复制 [示例](../.env.example) 为项目根目录的 `.env`。可写 `AOE2_DATA_DIR=D:/matches`，或者另外配置 `AOE2_SIM_ROOT=../AOE2_sim` 指向可信的**完整模拟器仓库**。命令行参数优先，其次是进程环境变量和项目 `.env`，最后使用项目默认值。相对配置项以项目根目录为准。启动新版本前将核对已登记的模拟器源文件。源目录必须是可信本地路径。
- 仅接受相应键的字面值，允许用引号包住含空格的路径，不执行脚本。无需 API 密钥或其他凭据。配置文件和默认结果目录已忽略。自己指定的其他目录按各自的版本控制规则管理。
- 单独调用底层库不会自动写盘。项目里要自动存对局时使用 `tools.play`。旧脚本传入的显式路径仍有效。运行独立模拟器时，文件相对路径按模拟器的工作目录解析。

## 实机和示范数据

```powershell
python -m tools.teacher_trials plan --scope candidates=jester
python -m tools.duel_benchmark plan candidates/AOE2_BOT-Commanders-056.zip
python -m training.sim_env collect training/sim_env/arena.json
```

两条 `plan` 命令省略目标文件时在 `matches/plans/` 创建待填写的表。将填好的表交给相应的 `check` 或 `score` 命令，可在通过结构检查且有实际填写记录后另存结果。记录由操作者提供，表格校验不证明实际对战发生过。模拟器数据不能作为实机统计。既有版本支持的游戏存档用 `tools.save_snapshot` 导出计数，只保留提取结果，不复制原始存档。这三项读取命令均可使用 `--stdout-only` 取消自动归档。

`training.sim_env collect` 省略输出目录时将完整演示存到 `simulations/`。用 `python -m training.sim_env export <演示目录> <席位>` 生成该席位可见的训练文件，默认放到 `training/`。不要把裁判视角或其他席位的信息混入示范。`training.matches` 和 `training.train_campaign` 也会为新输出分配独立目录，避免覆盖受版本控制的历史结果。

## 旧文件和归档

已有的 `build/field-trials/`、`build/study-inputs/`、`build/sim-data/`、`build/colab/` 和 `experiments/` 保留原位。带固定指纹的历史实验继续使用原输入与重放路径。公开汇总经审核后单独提交，原始记录、游戏数据、教师包和权重不跟随 Git 发布。`data/` 也不自动装进以往的研究快照，复制仓库或重建环境时应一并保护本地原始数据。
