# 正式 GPU 任务的 Notebook 与离线准备

[匿名复核摘要](../experiments/archive/books-v1.json) · [生成与核验工具](../tools/study_books.py) · [初始归档](study-archive.md)

七个任务的预选版均由现有 [Colab 入口](../training/colab_jobs.py) 和 [固定任务配置](../training/studies.json) 重新生成。所有副本的输出为空，执行计数为空。生成阶段不执行单元。之后在独立目录用本地 Jupyter 内核运行了离线准备版 4 个代码单元。未连接 Colab、加载模型或训练。

## 历史记录与再生副本

初始归档中的 8 个历史 Notebook、当前 `training/selfplay.ipynb` 和本机 `ppo-crowd.ipynb` 合计能找到 5 个正式任务的预选入口。未发现预选 `raid-confirm` 或 `raid-duration` 的历史文件。`ppo-crowd` 旧入口与当前模板有差异。仅 `ppo-waves` 保留了能与训练 ZIP 摘要对上的 Notebook 执行输出。早期单种子 `raid-replication` 单列，未计入本次七项。

独立于 Notebook 输出，七个原始训练包均匹配[历史运行记录](../experiments/colab-runs.json)。每项 5 个种子的进度与断点校验标记均已核对。35 个进度记录留有 PyTorch 版本，10 个回防进度记录留有 CUDA 版本。另从 `ppo-waves` 的输出读到 PyTorch、CUDA 和 NumPy 版本。这些记录不能确定其他任务的 NumPy 版本、完整 Python 环境或系统驱动。

## 本地使用

本机材料在 `build/study-inputs/colab-notebooks-v1/`。另有 `build/study-inputs/offline-notebook-check-v1/executed-prepare.ipynb`，是按默认选项实际运行的离线检查记录。它从经摘要校验的副本开始，准备了 `ppo-waves` 的 16 项输入，运行训练的开关保持关闭。生成器收据中的 `notebook_executions=0` 只描述生成阶段。

| 文件 | 用途 |
|---|---|
| `<任务>.ipynb`，共 7 份 | 原样调用生成器预选一个任务。适用于 Colab，准备单元仍可能从 GitHub 下载源码 |
| `offline.ipynb` 与 `inputs.json` | 新增的本地适配版及输入。七套共 68 份冻结源码和数据按摘要去重后为 34 份，包含 `field-stop` 的推理参数。旧版先导任务的第 69 份输入另留在初始归档 |
| `environment-evidence.json` | 按任务和种子记录观察到的版本及设备，缺失值保留为空。未收录软件安装包 |

离线使用时，将 **`offline.ipynb` 和 `inputs.json` 一起复制**到受控空目录，从该目录打开 Notebook。先选任务，再运行准备单元。准备仅需 Python 标准库和已有的 Notebook 运行环境。程序先验证整份输入和所选文件的 SHA-256，再写入新建的 `study-` 子目录。每个任务及版本独立，同一内核内再次准备会校验并复用原目录。重启内核后会新建目录。已有文件被改动时停止。

本地适配版默认 `RUN_TRAINING = False`。若以后要训练，需先单独准备兼容的 NumPy、支持 CUDA 的 PyTorch 及 GPU，再明确开启训练。同一时间只运行一个任务。执行前应独立核对摘要与来源。保留结果包和原工作目录，再做独立评估。本次仅验证文件准备，未检验 GPU 数值等价性，也无法补回从未保存的逐步训练记录。

## 可复查命令

在项目根目录使用 Python 3.11。第一条仅需项目和本机离线材料，在临时目录演练七次准备并复查复用，不执行任何单元。第二条还需原始 `build/colab/` 和已恢复的初始归档，逐字节比对再生结果。第三条只用项目和合成样本。

```powershell
py -3.11 -E -S -B -m tools.study_books --stage-check
py -3.11 -E -S -B -m tools.study_books
py -3.11 -E -S -B -m unittest tests.test_study_books -v
```

默认从 `build/archive-restore/baseline-20261220-e38ca91-check/` 的 `frozen/` 和 `notebooks/` 读取数据。若使用另一个已核验的恢复目录，可用 `--restored <目录名>` 指定 `build/archive-restore/` 下的目录。仅在本地材料目录尚不存在时添加 `--build`。首次生成且公开摘要尚不存在时才加 `--index`。两处均拒绝覆盖。
