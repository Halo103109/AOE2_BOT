# 独立模拟器离线包

[打包与校验工具](../tools/sim_bundle.py) · [离线测试](../tests/test_sim_bundle.py) · [模拟器说明](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/README.md)

本工具仅用 Python 3.11+ 标准库，从当前仓库版本控制下的 `sim/` 生成可直接解压运行、同输入字节一致的独立 ZIP 离线包，并支持按实际内容、包内清单与本地受跟踪源做一致性校验。

## 代码来源

工具支持整仓旧版和独立模拟器子模块。子模块模式下先核对父提交、索引、版本清单、子模块提交和 Git 树，再从子模块的已跟踪文件生成相同的 `sim/` 目录。缺少依赖时运行 `git submodule update --init -- sim`。打包本身不会联网。

## 用法

在仓库根目录执行（输出路径须指向尚未存在的文件，拒绝覆盖旧包）：

```bash
python3 -E -S -B -m tools.sim_bundle --output /tmp/aoe2-sim.zip
python3 -E -S -B -m tools.sim_bundle --check /tmp/aoe2-sim.zip
```

解压到任意空目录后，可直接以独立标准库解释器运行模拟器，不依赖仓库其余目录、训练代码或外部依赖：

```bash
python3 -m zipfile -e /tmp/aoe2-sim.zip /tmp/aoe2-sim
cd /tmp/aoe2-sim
python3 -E -S -B -m sim --help
python3 -E -S -B -m sim arena --left knight:2 --right pikeman:3 --seconds 30 --seed 1
```

需要针对指定仓库根目录执行时，可附加 `--root <path>`（默认取当前仓库顶层目录）。

## 纳入范围与拒绝规则

- 在旧版工作区中，通过 `git ls-files -z -- sim` 选择当前受版本控制的 `sim/` 源码、内置规则、测试、说明、示例与离线查看器前端资源；`git ls-files -s -z -- sim` 同步核对索引模式与合并阶段。未跟踪文件、本机游戏缓存、训练产物、用户数据及仓库内 `sim/` 之外的文件均不会进入离线包。
- **确定性封装**：条目按固定顺序（`sim-bundle.json` 在首，随后按 POSIX 相对路径字典序排列 `sim/...`）写入，统一采用固定时间戳 `(1980, 1, 1, 0, 0, 0)`、固定 Unix 普通文件权限 `0o100644`、`ZIP_DEFLATED` 与固定压缩级别 `9`，不含目录条目、注释或扩展字段。
- **安全与卫生拒绝**：打包与校验均拒绝跟踪的缺失文件、符号链接（含链接目录与 ZIP 内链接项）、路径逃逸（`..`、绝对路径、反斜杠、非法字符）、重复或大小写冲突条目、`.git`/`target`/`__pycache__` 等缓存与构建目录、常见密钥文件或私钥片段，以及意外二进制或非 UTF-8 字节。

## 清单格式（`sim-bundle.json`）

清单放在压缩包根目录，不写入任何本机绝对路径或日期时间：

```json
{
  "format": "sim.bundle.v1",
  "source": {
    "commit": "<40位十六进制 HEAD commit>",
    "tracked_changes": false
  },
  "files": [
    {
      "path": "sim/README.md",
      "sha256": "<64位小写十六进制 SHA256>",
      "bytes": 1234
    }
  ]
}
```

- `source.commit` 为当前 `HEAD` 完整提交哈希。
- `source.tracked_changes` 来自 `git status --porcelain=v1 -z --untracked-files=no -- sim`，仅反映 `sim/` 下是否存在受跟踪的暂存或工作区变更，忽略未跟踪文件及 `sim/` 以外的改动。
- `--check` 会同时验证 ZIP 完整性（`testzip`）、无重复/非法条目、清单结构与排序、各条目实际解压字节与清单 `bytes`/`sha256` 一致，以及清单与实际内容均与本地当前受跟踪的 `sim/` 源完全一致。

## 验证与边界

运行本工具离线单测：

```bash
python3 -E -S -B -m unittest tests.test_sim_bundle -v
```

- 本工具只负责离线打包与本地复核，不提供发版上传或网络服务，也不会在仓库内提交 `.zip` 产物。
- 离线包保留 `sim/native/` 的受跟踪 Rust 源码与清单，但不包含 `target/` 或预编译动态库；需要本机原生加速时须在解压目录自行按 `sim/native/binding.md` 构建。
- 独立离线包仅用于可复现的离线模拟研究与验证，不代表实机胜率或游戏内校准结果。
