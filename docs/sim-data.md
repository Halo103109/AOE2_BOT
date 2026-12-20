# 仿真用本机规则数据

[路线图](../ROADMAP.md#v0-6-2) · [数据源锁定清单](../experiments/sim-data/sources.json) · [核验结果](../experiments/sim-data/verification.json) · [提取工具](../tools/sim_data.py)

**DATA-01 和 DATA-02 已完成本机静态核验。** 2026-12-20，Windows、Python 3.11，读取[首局实测版本](native-056-results.md)对应的游戏规则。两次独立解码得到相同的规范化 JSON，七兵种旧实验的生命、费用、生产位置、生产时间、对应升级费用和研究时间全部匹配。没有启动游戏。高度、碰撞、伤害、射击数量、追击响应和实际采集效率仍需 DATA-03 的实机短局。

## 输入和输出

| 数据源 | 核对内容 |
|---|---|
| 先前游戏界面的 Build 188329、EXE 文件版本 101.103.57257.0、Steam Build 26272505 | 三个编号分别保留。用 Windows 版本资源读取 EXE 版本，只取 Steam 清单的 buildid 行，未从版本号猜测补丁 |
| `resources/_common/dat/empires2_x2_p1.dat` | DAT 为 VER 8.9，提取对象、科技、效果、生产队列参数、投射物、工作任务和部分动画时间 |
| `civilizations.json` 与 `CivTechTrees/*.json` | 排除 Gaia 和非 base 时代后共 56 份文明树。保留同一兵种的不同生产建筑、文明特例与升级触发 |
| `unitlines.json`、`airesourcetypes.json`、`dropsites.json` | 单位线、资源类型、交付地点和工种或文明限制 |
| 英文与简体中文的 `key-value-strings-utf8.txt` | 用对象或科技名称编号查短名，脚本与实验用 ID 关联。多个对象可能同名 |

目录结构由调用者提供。脚本独立于模拟器和训练框架。只有本机的 `build/sim-data/rules.json` 包含规则，已被仓库的 `/build/` 忽略。提交物只包含提取器、合成测试、文档和溯源摘要。不要提交本地 JSON、安装数据、解析器轮包或用户文件。

## 本地复现

从仓库根目录执行。设置 `$game` 为当前 Steam 游戏目录。`inventory` 仅读取版本和摘要，无需解析器。完整提取要求 Windows 上可核对匹配的 EXE、Steam、DAT、科技树和双语字符串文件。

```powershell
$game = Read-Host 'AoE2DE 安装目录'
py -3.11 -m tools.sim_data inventory $game
py -3.11 -m pip download --index-url https://pypi.org/simple --only-binary=:all: --no-deps --require-hashes -r experiments/sim-data/parser.txt --dest build/sim-data/wheels
py -3.11 -m tools.sim_data extract $game
py -3.11 -m tools.sim_data check $game --legacy
py -3.11 -m unittest discover -s tests -p test_sim_data.py -v
```

下载只需要首次准备。[genieutils-py 0.1.2 的 PyPI 记录](https://pypi.org/project/genieutils-py/0.1.2/#files)与[源码](https://github.com/SiegeEngineers/genieutils-py)可核对版本及来源。工具直接用校验过 SHA-256 的纯 Python 轮包，不向全局环境安装依赖。已有该轮包时可跳过下载，提取命令可用 `--wheel <文件>` 改位置。内存占用主要来自一次性解析所有文明，建议串行执行。

- `check` 不带游戏目录只检查输出缓存、规则关系和锁定摘要，无需轮包。带目录时还检查当前安装。`--legacy` 额外对照[旧七兵种核表](../experiments/lines-v1/kernel.json)，同补丁下按 ID 比对，未写入旧训练结果。
- 缓存缺失或损坏时执行 `extract`。先检查来源，解码后再次检查来源，核验内存和临时文件后再替换原缓存。失败时不以半份新规则覆盖旧结果。
- 补丁变化时，先用 `inventory` 对比差异，人工确认新 Build 与格式后维护独立的锁定记录。仅在来源已匹配时用 `extract $game --report-only` 检查候选摘要与新增例外，不写缓存。复查关键关系和新旧参数，再更新对应的核验基线与回归实验。旧版结果不能直接外推。
- 清单中的 `input_sha256` 是来源清单规范化后的摘要。`rules_sha256` 对规则使用相同规范，键排序、UTF-8、紧凑分隔、末尾一个 LF。当前规则 SHA-256 为 `e606e3904b3a648214a9828cfbf596ae5aa8f0df1e23adc6d17c13e7339b6fd7`。

## 使用约定

`schema=1`。各索引用十进制字符串键，记录中的 ID 是整数。`units` 与 `techs` 是独立命名空间，数字相同不表示同一对象。`-1` 通常意味着没有关联项，`null` 表示缺失或无法推算。不要把负 ID 当成数组尾部，也不要用英文名合并单位。

| 索引 | 字段与解释 |
|---|---|
| `units` | 287 个科技树对象加 37 个时代形态、3 个补充形态，共 327 项。按分类含 223 个陆地单位或形态、28 个船只、76 个建筑或形态。按 DAT 的 Gaia 模板取共同基础值，没有套用开局文明加成 |
| `cost`、`population`、`time_s` | 用 `food/wood/stone/gold` 名称取费用，避免旧实验里的顺序差异。`cost_entries` 保留原始类型、数值、标志。人口与提供的人口空间分开。默认时间按首个地点取，`train_locations` 或 `research_locations` 列出各地点和秒数 |
| `collision`、`clearance`、`speed`、`los` | DAT 水平两轴碰撞半尺寸及选址净空字段，速度用格每游戏秒，视野用格。实际可通行宽度要实测。建筑的 `head_id`、`stack_id` 区分建造对象和完成后的功能对象 |
| `attacks`、`armors` | 以护甲类号查值，保留负修正、零值和按原顺序排列的 `attack_entries/armor_entries`。重复类在本版均有零值占位，映射采用按类求和。不要将所有攻击类或 UI 攻击直接相加。未列出的护甲类与显式零防御不同 |
| `range`、`min_range`、`reload_s`、`accuracy` | DAT 最大及最小射程、装填秒数、命中率百分数。`frame_delay` 保留帧数，`attack_delay_s` 按攻击动画单帧时长乘以延迟帧数估算，无有效动画时留空。没有模拟弹道、目标移动或攻击取消 |
| `projectile_id`、`secondary_projectile_id` | 关联主、副弹丸并取各自速度。`projectiles/max_projectiles` 为 DAT 数量字段，`garrison` 为容量，`garrison_firepower` 为单位原始火力字段。字段不直接给出一次攻击的真实伤害或驻军箭数 |
| `civs` | 保留 56 个 base 槽位与各自 `entries`。过滤 `NotAvailable`，保留其余节点的状态、年龄、建筑编号和升级触发。年龄 1 至 4 依次表示黑暗、封建、城堡和帝王。顶层 `age` 取界面节点的常见值，文明条目优先。界面可见不代表当前已解锁或玩家持有 DLC |
| `techs`、`effects`、`triggers` | 包含 1510 个科技槽和 1500 个效果槽，含隐藏、空白和非标准条目。`required` 是候选前置，`required_count` 是要求数量。效果按类型和四个操作数保存。`triggers` 只核对直接升级、显式启用和一跳隐藏科技，不能替代完整科技执行器 |
| `economy` | 28 个工种或捕鱼船的工作率、容量、任务与交付列表，47 个资源对象，30 条按建筑分组的交付规则。工种的工作率还受任务、资源、文明和科技乘数影响，实际收入还要计入搬运、拥堵和停工。资源储量字段不能直接当成农田或渔网的最终总产量 |

## 对首批实验有影响的差异

- **城镇中心。** 建筑实体 109 的训练位置缺失，建造入口为 621。建造时应按后者的时间和费用，建成后用前者的火力与容量。升代后通过 `age_variants` 找到实体 71、141、142。船坞 45 的后续形态为 133、47、51。
- **驻军火力。** 城镇中心 109 和船坞 45 没有主弹丸，却有副弹丸。城堡 82 自带基础弹丸并有上限。应分别测空建筑、少量驻军、满载，以及撤出时的变化。炮舰 420 等有主弹丸但数量字段为零。火船存在命中率为零的字段，不应据此判成永远失手。
- **兵种和科技。** 同名长矛兵 93/1786、长枪兵 358/1787 分属不同生产入口。冲车 35 与 1258 同属一条线，负近战护甲不能截掉。研究 34 同时覆盖数条舰船升级线，重型战船 35 经隐藏科技 911 才找到大型战舰 442 的转换关系。不能把所有依赖科技看成必须全满足。
- **未解决项。** 123 条界面触发中，120 条能关联升级、2 条能关联显式启用。吴文明剑士 1974 的界面触发 1156 没找到对应效果，另有科技 1075 提供启用命令，暂不自动覆盖。单位线 ID 1906、2415 未收入目录。1260 消耗特殊资源，禁止按免费单位处理。1665 基础最大射程小于最小射程，需要核对解锁时修正。
- **适用范围。** 13 个对象的界面时代因文明而异，21 种界面生产位置与默认 DAT 入口不同，88 个科技槽的前置计数需要进一步的隐藏条件。单位与建筑形态、科技效果和队友加成必须按对局处理。已验证的静态关系不能证明原生脚本可训练每个对象，也不能当作伤害或胜率验证。

## 下一步实测

先复核[岸堡诱敌与城镇中心追击](simulator-plan.md)的射程边界、转身撤离、命中时间及驻军变化。对临界布局分别保留无火力和隐藏火力对照。拟合参数、留出检验、旧包回归分开。发现高代价排序反转时停用相应近似。这里只建立同版本的输入基线，没有启动实机、GPU 或训练任务。
