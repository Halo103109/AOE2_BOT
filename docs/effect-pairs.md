# 操作码与属性审查

[工具](../tools/effect_pairs.py) · [登记表](../experiments/sim-data/effect-pairs.json) · [测试](../tests/test_effect_pairs.py) · [DAT 严格读入](sim-data.md#dat-严格读入) · [来源准入](conversion-coverage.md#来源准入)

**严格读入只拒绝未知操作码。** 操作码 0、4、5 会修改对象属性。同一个操作码换成没人审核过的属性时，读入回执会计数，但照常准入。本工具按 Build 逐项核对“操作码与属性”组合，找出这类情况。

**这是第一版离线报告，没有接入生产。** `read_dat`、`extract`、`conversion_release` 和训练都不会调用它，报告拒绝也不会阻止它们。登记表目前是空的，因为仓库没有任何真实 DAT 或组合清单。所以现在检查任何文件都会得到 `refused`。

## 核对内容

| 种类 | 操作码 | 核对方式 |
|---|---|---|
| `attribute` | 0、4、5 | 操作码与属性编号逐对核对，次数也要相同 |
| `plain` | 1、2、3、6、7、8、101 至 103 | 按现有分类没有属性字段，`attribute` 为 `null`，只核对操作码和次数 |
| `unknown` | 其他 | 一律拒绝。不知道它有没有属性，所以不写编号 |

分类沿用 [dat_strict.py](../tools/dat_strict.py) 的清单。清单以后有变动时，旧登记会因分类不符而失效，需要重新审核。

报告不涉及无属性操作的其他参数，例如操作码 8 改动科技的哪个字段，也不涉及目标、数值和行为。这些列在 `not_covered` 中。

## 首份待审数据

在有合法安装的电脑上，从仓库根目录执行。解析器轮包的下载方法见[本地复现](sim-data.md#本地复现)。

```powershell
$game = Read-Host 'AoE2DE 安装目录'
$dat = "$game/resources/_common/dat/empires2_x2_p1.dat"
$build = Read-Host '游戏标题画面显示的 Build'
py -3.11 -B -E -m tools.effect_pairs survey $dat --build $build
```

程序只读取这一个 DAT，不启动游戏，不联网。结果存入被 Git 忽略的 `build/sim-data/effect-pairs/`，状态固定为 `pending_review`。它只含 Build、摘要、字节数、操作码、属性编号和次数，不含名称、数值和本机路径。

**清单只说明文件里有什么，不代表审核通过。** 游戏更新会覆盖旧 DAT，更新前先保存一份清单，之后可以比较：

```powershell
py -3.11 -B -E -m tools.effect_pairs diff <旧清单> <新清单>
```

`diff` 列出新增、删除和次数变化，只供参考。

## 登记审核结果

1. 逐项确认含义。可以参照旧 Build 的登记，但每个 Build 都要单独登记。
2. 在登记表的 `builds` 中以 Build 为键新增一行，把清单的 `source` 和 `commands` 原样复制过去。
3. 确认过的条目在 `basis` 中写明依据。没确认的保留 `null`，整个 DAT 会继续被拒绝。
4. 同步更新测试 `test_the_published_registry_has_no_review`，经代码审查后合入 `main`。

工具只读取仓库中固定位置的登记表，没有参数可以换成别的文件。清单若自带依据或通过状态，会以 `self_declared_review` 拒绝。

## 检查与复核

```powershell
py -3.11 -B -E -m tools.effect_pairs check $dat --build $build
py -3.11 -B -E -m tools.effect_pairs verify <检查回执> $dat --build $build
```

`check` 重新读取 DAT，与该 Build 的登记比较，并保存回执。`verify` 再读一次 DAT 并重算整份回执，任何一处不同都算 `differs`。回执绑定 Build、DAT 摘要、解析器轮包、清单、登记表和该 Build 的登记行。登记表改动后，旧回执不再相符。

| 原因 | 含义 |
|---|---|
| `build_not_reviewed` | 登记表没有这个 Build。此时 `differences` 为 `null`，表示无从比较 |
| `dat_belongs_to_another_build` | 这个 DAT 只登记在其他 Build 下，或属于锁定的 188329 |
| `not_the_pinned_file` | 声称是 188329，但 DAT 摘要与锁定清单不同 |
| `another_source` | DAT 版本、摘要、大小与登记不同 |
| `unknown_operations` | 出现未知操作码 |
| `commands_differ` | 有新增、删除或次数变化，见 `differences` |
| `commands_not_reviewed` | 有条目没有登记或没写依据，见 `not_reviewed` |

| 退出码 | 含义 |
|---:|---|
| 0 | `survey` 已生成清单，`check` 或 `verify` 全部相符，`diff` 没有差异 |
| 3 | 报告已生成，但被拒绝、不相符或有差异 |
| 2 | 输入无法使用，没有报告。只给出固定代码，不重复输入内容和路径 |

出现 `dat_or_parser_refused` 时，在本机用 `py -3.11 -m tools.sim_data dat $dat` 查看偏移等细节。

## 限制

- `matches_review` 只说明这个 DAT 与登记一致。`certified`、`build_verified`、`training_eligible` 和 `calibrated` 始终是 `false`。Build 由操作者填写，DAT 不能证明它。
- 摘要不是签名。能改动本机仓库的人也能改登记表，所以要对照 `main` 上的登记表摘要 `registry_sha256`。
- 188329 的锁定清单、固定摘要和已发布文件都没有改动。它在生产读入中的例外照旧，但在本工具中同样要登记后才算相符。
- 接入生产需要先有审核过的真实清单，并给新 Build 的准入回执升级格式。现在接入会让所有新 Build 的导入和相关既有测试失败。
- 尚未用真实 DAT 运行。测试只用合成数据。
