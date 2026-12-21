# 原版实机对手的注册与对阵卡

2026-12-21 · [来源核验](teachers-audit.md) · [实测清单](teacher-trials.md) · [配对评测](native-benchmark.md) · [原生 AI 边界](native-ai.md) · [工具](../tools/native_opponents.py) · [测试](../tests/test_native_opponents.py)

**本工具没有实测数据，也不认定 BASE-03。** 它只读取本机文件、计算摘要和把 PER 当作文本解析，不执行脚本，不安装模组，不联网，不启动游戏或模拟器。对阵卡中的结果列全部留空。官方 Extreme 与 Immortal 的实战局数仍为 0。

## 分工

| 已有 | 本工具复用或补充 |
|---|---|
| [teacher_audit](../tools/teacher_audit.py) | 复用 `official()` 读取官方 PER 加载图，复用 [sources.json](../experiments/teachers/sources.json) 中的固定 Build、28 个文件的树摘要、镜像 blob 和候选登记 |
| [teacher_trials](../tools/teacher_trials.py) | 复用其中 Hardest 和 Extreme 的名称与字符串编号。实测证据仍用它的空白表和 `check` 填写校验，本工具不再写一套采证表 |
| [duel_benchmark](../tools/duel_benchmark.py) | 复用 `check_package()` 核对候选 ZIP 中的普通 `AB-Control`，以及 3,600 游戏秒上限 |

## 宿主注册表

`registry` 打印只读注册表。所有条目的后端都只有 `game`。

| 名称 | 角色 | 身份依据 |
|---|---|---|
| `official-extreme` | 对手 | 本机游戏根目录的官方脚本树与 sources.json 在固定 Build 188329 下一致 |
| `immortal` | 对手（可选） | 操作者提供的本机包目录、版本、来源地址和预期摘要。作者渠道始终记为未核实 |
| `AB-Control` | 候选 | 候选 ZIP 的 SHA-256 和普通指挥官入口 |

原版只在游戏后端运行。`host(name, backend)` 对任何非 `game` 后端都拒绝，包括大小写和连字符的变体。模拟器（如 [sim/per](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/per/README.md)）不能以 `immortal` 或 `official-extreme` 的名义代跑，模拟结果也不能记成原版结果。

## 官方 Extreme：校验脚本树

```powershell
py -3.11 -m tools.native_opponents official $GameRoot --build 188329
```

Build 由操作者在游戏中读取后填写，工具不从可执行文件或脚本摘要推断版本。

| 状态 | 含义 |
|---|---|
| `not-checked` | 没有给出游戏根目录 |
| `build-unstated` | 读取了树，但未说明 Build，不能对照 |
| `build-unpinned` | Build 与固定值不同，树没有可比较的基准，不算核实 |
| `drift` | 同一 Build 下有文件摘要不同，`changed` 列出相对路径，返回 1 |
| `verified` | 同一 Build 下 28 个文件全部一致。只证明脚本文件一致，不证明引擎、地图或操作频率一致 |

## Immortal：可选的本机包检查

只有操作者明确给出包目录时才检查。不会自动搜索订阅目录或模组目录。

```powershell
py -3.11 -m tools.native_opponents immortal $PackageDir --version 1.2c `
  --source https://forums.aiscripters.com/viewtopic.php?f=8&t=4156 --sha256 $Expected `
  --game-root $GameRoot --candidate candidates/AOE2_BOT-Commanders-056.zip
```

预期摘要的计算方式与 teacher_audit 的树摘要相同：包目录下全部普通文件的相对路径（`/` 分隔）及各自 SHA-256 组成紧凑 JSON，再取 SHA-256。未被加载的文件也计入。作者若只公布归档摘要，须由操作者另行核对归档，本工具不能把两种摘要互相换算。

包可以是模组布局（`resources/_common/ai/`），也可以是只有 AI 文件夹的平铺布局。入口须是 AI 文件夹顶层唯一的 `.ai`，并有同名 `.per`。从入口沿字面 `load`、`load-random` 和 `.xs` 的 `include` 递归查找。路径中的反斜杠按 Windows 写法处理，文件名按不区分大小写匹配。

| 错误代码 | 反例 |
|---|---|
| `version-missing` / `ambiguous-version` | 未给版本，或给了 `1.2c or 0.10f` 这类多个版本。目录名写着“Immortal 1.2c 作者原版”也不会被当作版本 |
| `source-missing` / `source` / `mirror-source` | 未给来源，来源不是 https，或来源是 sources.json 中的第三方镜像仓库 |
| `hash-missing` / `hash` / `hash-mismatch` / `mirror-as-package` | 未给摘要，格式不对，与树摘要不同，或把 40 位 Git blob 当作包摘要 |
| `no-entry` / `ambiguous-entry` | 没有 `.ai` 入口，或有多个入口且没有用 `--entry` 指定 |
| `missing-dependency` / `nonliteral` / `unexpected-include` | 加载的文件不存在，加载目标不是字面字符串，`include` 的不是 `.xs` |
| `ambiguous` | 两个文件名只差大小写，在 Windows 上会变成同一个文件 |
| `link` / `outside-package` | 包内有软链接或目录联接（不跟随），或加载路径含 `..`、绝对路径或盘符 |
| `package` / `isolation` | 包根目录不存在或是链接；包在仓库内（`build/` 除外）；与游戏根目录或候选包重叠；包内带有 `AB-*` 入口 |

全部通过时状态为 `operator-pinned`，`author_verified` 始终为 `false`。入口字节与镜像 blob 相同只给警告，不升级身份。版本不在登记线索中也只给警告，仍是操作者声明。工具不判断许可，也不证明包能在当前 Build 加载。

## 对阵卡

```powershell
py -3.11 -m tools.native_opponents card
py -3.11 -m tools.native_opponents card --pairs 2 --seeds 1234,5678 --map Arena --civ Byzantines
py -3.11 -m tools.native_opponents card --formats 1v1 --teams "H+H:C" --teams "C+C+C+C:O+O+O+O"
py -3.11 -m tools.native_opponents card --game-root $GameRoot --build 188329
```

默认候选是已核验的 [0.5.6 普通包](../candidates/AOE2_BOT-Commanders-056.zip)中的 `AB-Control`，可用 `--package` 换成其他普通包。候选包中如有注册对手的 `.ai` 入口，直接拒绝，保证候选来源与对手隔离。

- 默认编队为 `1v1`（`C:O`）、`2v1`（`C+C:O`）、`1v2`（`C:O+O`）和 `2v2`（`C+C:O+O`）。`C` 为候选，`O` 为官方 Extreme，`H` 为真人席位。`--teams` 可追加自定义队伍，共 2 至 8 席。候选不能与对手或真人同队，必须有一队不含候选。
- 每个配对打 A、B 两局。B 局反转队伍顺序，因此席位互换，队伍编号保持不变，地图种子相同。所有席位同一文明，AI 席位都设为 Extreme。默认一共 8 局 24 个席位。
- `--seeds` 只填实际观察到的种子，按编队、配对顺序分配。种子须互不相同，未分配到的留空。留空时记录该配对 A 局的首次随机种子。本机能否复现种子仍未验证，不能复现时这一对不成立。
- `--difficulty` 只接受 Extreme、极限或 11365。Hardest、极难、10786、11216 都会报错，不能代替 Extreme。
- 结果列 `game_build`、`elapsed_s`、`result` 留空。

卡片的 `evidence` 分开记录三件事：身份（候选 `verified`，官方按上表状态），有效实测 `measured_games=0`，地图与文明支持 `unknown`。身份核实不是实测，支持未知也不等于不支持。`base_03` 固定为 `undecided`。实测结果按[实测清单](teacher-trials.md)或[配对评测](native-benchmark.md)的表格填写和校验。

## 返回值与测试

`registry`、`card` 正常返回 0。`official` 或 `card` 的官方树漂移、`immortal` 有错误时返回 1。参数、文件或难度错误返回 2。输出为 ASCII JSON，可在 Windows 控制台直接重定向。

```powershell
py -3.11 -m unittest discover -s tests -p test_native_opponents.py -v
```

测试只用临时目录中的合成包、合成官方树和仓库内公开的 0.5.6 ZIP。网络请求在测试中被替换为断言失败。

## 尚未完成

- 没有开过游戏，没有读取过真实的 Immortal 包。所有结果为空。
- Build 号靠操作者填写，工具不能证明它与游戏实际版本一致。
- 软链接测试在不能创建链接的系统上跳过。大小写冲突测试在不区分大小写的文件系统上跳过。Windows 目录联接只在 Python 3.12 起直接识别，3.11 上依靠解析后路径是否越界拦截，指向包内的联接在 3.11 上识别不了。
- 来源地址只检查形式和已知镜像，无法证明它是作者渠道。
- 没有真人 2v1 的结果表，也没有八人局实测。`H` 席位只出现在配置卡中。
