# BASE-03 教师原版实测的最小证据清单

2026-12-20 · [来源核验](teachers-audit.md) · [指挥接口](teacher-control.md) · [0.5.6 实测](native-056-results.md) · [配对评测](native-benchmark.md) · [工具](../tools/teacher_trials.py) · [测试](../tests/test_teacher_trials.py)

**这里只有空白模板和离线校验，没有实测数据。** 工具不启动游戏，不运行模拟器，不排名，也不判定 BASE-03 是否通过。官方 Extreme 和社区候选的实战局数仍为 0。没有取得 Immortal 或其他社区作者原包。

## 与已有工具的分工

| 已有 | 覆盖 | 本清单补充 |
|---|---|---|
| [teacher_audit](../tools/teacher_audit.py) | 官方 28 份依赖和衍生工具输入的摘要 | 读取同一份 [sources.json](../experiments/teachers/sources.json)，用其中的官方树摘要和 Build 核对实测席位，并识别镜像 Git blob |
| [per_profile](../tools/per_profile.py)、[teacher_flow](../tools/teacher_flow.py) | 静态命令计数和控制流 | 静态计数不填进本表。操作频率只取实测窗口内看到的命令 |
| [duel_benchmark](../tools/duel_benchmark.py) | 自研指挥官对官方 Extreme 的单挑配对评分 | 评测对象换成教师候选本身，加入 2v1 和四人混战，只记录能否加载和行为证据，不计分 |
| [probe_review](../tools/probe_review.py) | 自研诊断包日志 | 外部教师没有日志，只能填写画面或存档中观察到的值 |
| [sim/preflight](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/preflight.py) | 模拟器规则和开局册的启动检查 | 模拟器输出不算实机证据，检查到 `source` 不是 `real` 即报错 |

## 候选分类

| 类别 | 含义 | 本表中的候选 |
|---|---|---|
| `verifiable_opponent` | 文件能按摘要固定，决策不可读，只作对手 | 官方 Extreme（Build 188329，树摘要见 sources.json） |
| `demonstration` | 版本可固定且取得示范授权 | 目前没有。席位填 `use=demonstration` 时须同时有 `demo_permission=yes` 和 64 位包摘要 |
| `static_lead` | 只有登记、论坛或第三方镜像的静态线索 | Immortal、Rehoboam、Barbarian、Jester，以及尚未生成产物的 Strategy Builder 配置 AI（`builder-generated`） |

操作员填入自己取得的包摘要后，社区候选也只是“操作员指纹”，作者来源仍未核实。报告中不升级其类别。

## 试次结构

陆地用 Arabia 和法兰克镜像，海图用 Islands 和拜占庭镜像。这些只是试验设置，不代表各包的支持范围。支持情况由每个席位的 `map_supported` 和 `civ_supported` 记录。所有席位都设为 Extreme，限时 3,600 游戏秒。

| 候选 | 陆 | 海 |
|---|---|---|
| official-extreme | ✓ | ✓ |
| immortal | ✓ | ✓ |
| rehoboam | ✓ | |
| barbarian | | ✓ |
| jester | | ✓ |
| builder-generated | ✓ | ✓ |

- `1v1`：候选对官方 Extreme，同一种子打两局，交换 1、2 号席位。
- `2v1`：先让候选单独对两名官方 AI，再让两个候选席位组队对一名官方 AI。用官方 AI 占队友席位只是替身，**不能代替两名真人组队对一名 AI**，那项要另做真人表。
- `ffa4`：四人各自一队，候选依次坐 1 至 4 号位，共 4 局。

每个配对内的局使用同一种子和同一 Build，不同配对必须换新种子。默认每格 1 对，`pairs=` 最多 4 对。全量模板 9 格、72 局、234 行席位。

## 填写和检查

固定列不可改动，也不可删除、增加或调换行。每局填写 `source`、`game_build`、`map_seed`、`record_sha256`、`elapsed_s`、`timebase`、`outcome`，同一局各席位必须一致。每个席位填写包版本、包摘要、来源、地图与文明支持、实际难度、加载、采集、造兵、真实交战、看到的命令数、成功数和观察窗口，以及用途和示范授权。

- 空白表示还没填。`unknown` 表示无法观察。`0` 表示看到为零。`n/a`、`-`、`?`、`无` 等含糊写法会被拒绝。
- 只要一局里有任一格填了，这局所有格都必须填写，避免漏掉席位。
- `orders_observed` 只计看到的命令，是下限，不等于引擎每分钟操作数。只有 `timebase=game_s` 且窗口大于 0 时才计算每游戏分钟的可见命令数，否则记为未知。实时秒（如 `wall_s`）会被拒绝。

| 报错代码 | 反例 |
|---|---|
| `hardest` / `difficulty` | 填了 Hardest、10786 或 11216，或其他非 Extreme 的难度 |
| `offline-as-live` | `source` 为 sim、offline、replay 或模拟等 |
| `reused-game` | 记录摘要重复，或种子已在另一个配对用过 |
| `pair` / `game-mismatch` | 同一配对的种子或 Build 不同，或同一局各席位填得不同 |
| `zero-or-unknown` | Build、时长为 0，种子未知；未确认加载（`loaded` 不是 `yes`）却填了命令数（即使是 0），或观察窗口为 0 秒却记有命令 |
| `omission` / `structure` | 行数变化、固定列被改、某局只填了一部分 |
| `mirror-as-package` | 40 位镜像 Git blob 被当作包摘要，或来源写成镜像 |
| `static-as-live` | 静态线索候选写了已加载，却没有包摘要 |
| `official-drift` | 同一 Build 下官方树摘要与固定值不一致 |
| `contradiction` / `count` / `limit` / `demonstration` | 未加载却有采集、造兵或交战，成功数多于看到的命令数，超时与时长不符，没有授权就当示范 |

同一配对内 Build、种子和时长三项全同只给警告，可能是同一局录了两次。只打了一半的换边也只给警告，作为进度提示。

## 命令

只用标准库，离线运行。`plan` 拒绝覆盖已有文件。`check` 无错误返回 0，有错误返回 1，文件或参数错误返回 2。

```powershell
py -3.11 -m tools.teacher_trials plan build/teacher-trials.csv
py -3.11 -m tools.teacher_trials plan build/immortal-land.csv --scope "candidates=immortal;envs=land;formats=1v1,2v1"
py -3.11 -m tools.teacher_trials check build/teacher-trials.csv
py -3.11 -m unittest discover -s tests -p test_teacher_trials.py -v
```

## 尚未完成

- 没有开过游戏，模板中所有实测列均为空。官方 AI 的加载、经济、交战和可见命令频率仍未知。
- 社区候选没有作者核实的原包，`builder-generated` 还没有生成产物。没有它们的包摘要时，不能把任何一局记为“已加载”。
- 地图种子能否在本机复现尚未验证（见[配对评测](native-benchmark.md)）。不能复现时，换边配对就不成立。
- 没有真人 2v1 表，也没有八人局。
- 工具不能证明数字是从画面或存档中观察到的，只能拦下格式错误、互相矛盾和重复使用。
