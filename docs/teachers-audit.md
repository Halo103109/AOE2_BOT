# 社区教师来源核验与 Immortal 衍生接口

**后续核对**　[本机教师库](teacher-library.md)已保存用户提供的 Rehoboam 压缩包和 Immortal 镜像文件。下文保留首次核验时的来源与保存状态。

2026-12-20 · [路线图](../ROADMAP.md) · [版本和摘要](../experiments/teachers/sources.json) · [复核工具](../tools/teacher_audit.py) · [离线测试](../tests/test_teacher_audit.py)

**BASE-02 已固定本次能取得的官方脚本及 Strategy Builder 输入。** 能确认文件身份的只有本机官方脚本和作者的生成器资料。四个社区原包均没有凭作者渠道核验的 SHA-256，清单保留空值。没有新增 AI 示范或实机战绩。

**EXEC-01 的静态核验支持局前配置。** 可以设计自己的开局、调工和微操对照。未找到能据此在局内交出特定小队的正式接口。将动态指挥、冲突处理及失败回退列为独立实现。尚未编译、运行或验证作者程序，也未将它设为模组依赖。

补充的[指挥接口与四组脚本统计](teacher-control.md)核查了七个自研入口、官方全部分支及两个第三方镜像入口，区分直接命令、动态参数和待实机验证的行为。

[进一步的列表与编组分析](teacher-flow.md)核对候选镜像中搜索、筛选、跳转、存组和发令的先后关系。能证实的类型判断和不能确认的实战行为分开列出。

## 1. 已核实的内容

| 来源 | 固定版本和证据 | 支持设置与依赖 | 目前用途 |
|---|---|---|---|
| 本机决定版 | [首测记录](native-056-results.md) Build 188329，文件版本 `101.103.57257.0`。`PromiDE.per2` 入口、25 个字面加载的 PER 和 2 个直接 XS 引用，共 28 个文件。树摘要 `81478532b93233432bfdec285341b376d32d2a9939f004e3006edf060913bdec` | 已安装、同 Build 的游戏与自带资源。正式选择 Extreme，Hardest 单列。静态扫描覆盖所有条件分支 | 作为游戏自带对手，保留相对文件名及摘要。没有保存、改写或分发官方脚本。脚本一致不能证明引擎、地图或操作频率一致 |
| [Strategy Builder 1.0 Alpha](https://github.com/TMB-2197/aoe2-ai-strategy-builder/releases/tag/1.0) | [发布提交 da13a74](https://github.com/TMB-2197/aoe2-ai-strategy-builder/tree/da13a7413e017d31bdb681a2df7f3f78f1c1c450) 与 [10 月快照 1a3773e](https://github.com/TMB-2197/aoe2-ai-strategy-builder/tree/1a3773ee598e070d5f26d9161faf5929b717b488) 比较。上游目录只有 `readme.md` 的文件对象号变化，17 份输入和说明的 SHA-256 分别保存 | 作者声明支持决定版、征服、低到高资源、非加速，地图和文明覆盖要按版本验证。生成需要 Windows、VC++ 运行库、`AICompilerDE.exe` 和随附 `xlnt.dll` 等。只读查验只需 Python 3.11 | 仅使用公开数据和文档做局前参数研究。EXE、DLL、示意图只记录上游 Git 对象编号，未下载、未加载。生成器自述以 Immortal 为基础，具体对应的原版版本不明 |

原生入口摘要为 `91b6b898e1f59baf582122541cf8544e87368972167432f6dc9309971e9b1ba8`。按现有[静态扫描规则](../tools/audit_ai.py)计 7,766 处规则定义，`watercontrol` 中 116 处，包含 16 处按对象下令和 23 处按地点下令。不能从这些数字推断实际执行了撤退或成功突围。清单中的树摘要对按名称排序的相对路径与各文件 SHA-256 组成的紧凑 JSON 再计算 SHA-256，原包另行验证。

[作者许可草案](https://github.com/TMB-2197/aoe2-ai-strategy-builder/blob/1a3773ee598e070d5f26d9161faf5929b717b488/license.md)区分输入、生成物和程序本体。草案明确允许使用及修改表格和配置，对生成物提出署名、链接、保留游戏内提示和付费使用条件。[该版本说明](https://github.com/TMB-2197/aoe2-ai-strategy-builder/blob/1a3773ee598e070d5f26d9161faf5929b717b488/readme.md)仍要求 Alpha 期间暂不再分发生成脚本。本项目不将第三方原始文件、生成物或程序纳入仓库和静态包。生成器的输入条款不能替代 Immortal 原包授权。

## 2. 社区原版的版本线索与缺口

本机安装 AI 目录、订阅和本地模组里未找到以下名称的原始包。社区登记表只用于筛选初测设置。先比对照能否正常打完，再比较强度。依赖、许可、版本和适配结果必须分别记录。

| 候选及来源 | 当前可追查的版本线索 | 初测与范围 |
|---|---|---|
| [Immortal](https://aoeaidatabase.pythonanywhere.com/ai?name=Immortal) · [作者论坛](https://forums.aiscripters.com/viewtopic.php?f=8&t=4156) | [另一份静态审计](https://github.com/daominah/age_of_empires_ror_hd/blob/745eeea198259c269cbeae364679111311bbf6df/data2_daominah/aoe2de_ai/how_ai_scripts_work.md)记录 0.10f 与[模组编号 264791](https://www.ageofempires.com/mods/details/264791/)，另报论坛附件 1.2c。登记站写无官方模组，不能由编号认定上传人或两包相同 | 优先阿拉伯、法兰克镜像、Extreme、标准速度。竞技场另验，海战单列。先查入口与 PER，再按实际包解析其他依赖 |
| [Rehoboam](https://aoeaidatabase.pythonanywhere.com/ai?name=Rehoboam) · [论坛](https://forums.aiscripters.com/viewtopic.php?f=8&t=4012) | 同一份审计报告[模组编号 44695](https://www.ageofempires.com/mods/details/44695/)，报告文件名 1.80k 和头部 1.80f 不一致，须按实际字节区分 | 阿拉伯、法兰克或波斯单挑，玛雅只列作多人边家候选。与 Immortal 比较先用双方都支持的设置 |
| [Barbarian](https://aoeaidatabase.pythonanywhere.com/ai?name=Barbarian) · [论坛](https://forums.aiscripters.com/viewtopic.php?f=8&t=2522) | 2.18 仅作检索线索。社区登记提醒有未经作者同意上传的模组及 DE 兼容问题 | 用海上开局观察经济与生产，核查多文件加载。未证实能执行跨海运输或适配当前舰种 |
| [Jester](https://aoeaidatabase.pythonanywhere.com/ai?name=Jester) · [论坛](https://forums.aiscripters.com/viewtopic.php?f=8&t=4097) | 目前只有作者与功能登记，暂无线索能锁定包版本 | 海岛、混合图、跨海运输和重建单独核验。登记支持不代表反封锁实力 |

**来源检查。** 查询 [TMB-2197 的公开项目](https://github.com/TMB-2197?tab=repositories)及其 Releases，五个仓库中只有 Builder 1.0 这一项发布，未找到另附 Immortal 原包的资产。Immortal 论坛请求返回 HTTP 403，其他论坛页未取得附件资料。官方模组详情静态页面没有给出可确认的版本与上传者。[官方安装说明](https://support.ageofempires.com/hc/en-us/articles/360050397471-Scenario-Mods-Download-and-Installation-Instructions)要求网站登录或在游戏中订阅，本轮未登录、订阅、启动游戏或绕过访问限制。截至本次核查，未确认作者授权的免登录直接下载地址。

[第三方镜像目录](https://github.com/ApoloEM/aoe2-AIchecking/tree/8118c51dd520e013fe90ab2916459dd9624ce6c5)中 Immortal 0.10f 入口 PER 的 Git blob 为 `9beb27ea050bf58f610b0835012cc8f6dca93675`，Barbarian 2.18 的为 `558f20088fa02e5d4d29adbd48fc33786bccb957`。这是第三方目录中单个文件的对象编号，未确认作者授权，也没有与原版逐字节比对。不能据此填入作者包摘要、作为可再分发来源或宣称已安装原版。

取得可核实的原包后，将日期、原帖或订阅来源、上传人、版本、完整归档摘要、入口及递归依赖、所需补丁、设置和许可单独登记。仅在允许本地保留时放入忽略目录。自动更新后重新取摘要。对战、示范采集、改编与分发分别确认。现阶段四个社区候选都不作为已验证教师或训练数据。

## 3. 从可见配置能控制什么

核验了两个版本的[数据目录](https://github.com/TMB-2197/aoe2-ai-strategy-builder/tree/1a3773ee598e070d5f26d9161faf5929b717b488/data)和[说明](https://github.com/TMB-2197/aoe2-ai-strategy-builder/blob/1a3773ee598e070d5f26d9161faf5929b717b488/documentation.md)。下列控制都发生在生成前。模板、开关存在只证明输入可表达，实际产物及运行效果仍待测。

| 模块 | 静态观察 | 研发决定与验证 |
|---|---|---|
| 开局与位置 | `setup.ini` 的 `StrategyOverride` 初始为空，`DisplayStrategy` 开启。4 个具名示例和 1 个通用表。按地图、文明与位置提供适配信息 | 采用独立的开局选择器，实验时一次只指定一个策略。记录最终选择与是否发生回退。局内切换不能依赖重写 INI |
| 经济 | 村民分配表用人数和时代进度做节点。全局配置有 6 个重新调工选项，包含已有近营地时改派远行者 | 将调工与选址拆开验证。改派不等于会新建营地。补营地、开新矿、扩产及资金预留由自己的算法控制 |
| 兵种转型 | `UnitComp.xlsx` 的常规、低金和相对强度三张表有相同 16 类陆战轴，常规与低金 256 格中 222 格不同 | 适合提出缺金条件下的选兵对照。没有海军轴。不能将配置分数直接当作伤害、概率、对局标签或公开训练权重 |
| 微操 | 全局开关为 `EnableEcoMicro`、`EnableSoilderMicro`、`EnableDefenceMicro`、`EnableScoutMicro`，默认均为 1。士兵键的拼写来自实际文件。另有 35 个防御参数 | 先比较同开局下全开与仅关士兵微操。文档的 `micro-level` 需另验。开关粒度不能保证单支小队交接，现行方案独立控制编队、选目标、危险区撤离、攻城车护送和改令时限 |
| 海军 | 海岛表实际有 21 条非空订单和 14 个分配节点，明确包含船坞和渔船。枚举中能找到新版舰种与升级名。模板中也保留较早的升级名 | 验证订单实际生产结果和科技映射。海军集结、出港存活、封锁、运输、岸堡停追和登陆诱敌需独立实现。不得把示例表当作完整海战老师 |
| 人格与指挥权 | 没有找到能让外部指挥员在战斗中抢占、归还指定单位并接收执行回执的公开协议 | 自建每席位的任务所有者、意图序号、过期与撤销、失败回退。人格决定目标与风险，禁止重复派兵或越过视野 |

**接口上的实际差异。** 文档描述的布尔值和单个地图页与试读样本不同，实际表中存在 `yes/no/maybe`、`map-style` 和 `map-type`。骑士与特色兵示例的单挑标记都是 `maybe`。不能把它解释成确定可选。表头的 `vill-count` 与说明中 `eco-level` 也需核查。海岛示例有 3 个防御覆盖项，不能与无覆盖示例直接对比后把差异全归给海军。未确认的选项一律作为待测假设。

**下一次小成本验收。** 在来源允许且能够本地生成的情况下，先隔离输出路径，分别固定陆地弓手和海岛示例。每种只改变士兵微操键，记录编译能否通过、生成文件差异、实际选中开局、是否重复下令、首次受击至退出、生产中断与控兵效果。以有无岸堡、守军和诱饵作对照。若接口不能单独交出部队，保持教师独立运行，本项目自行发令。未取得第三方程序时继续开发独立执行路径。无需使用录像或账号信息。

[调工输入的局部复算](teacher-schedule.md)已覆盖能明确解释的 49 种配额。两个版本的示例数据相同。配额能影响实际送达资源，仍未验证订单字段口径、原版微操或对局强度。

## 4. 复核与恢复

使用 Python 3.11 标准库。`check` 只查仓库内清单。`builder` 和 `game` 只读本机文件。游戏根目录由操作者提供，不能从脚本摘要推断安装版本。无需安装 Excel 或第三方编译器。

```powershell
py -3.11 -m tools.teacher_audit check
py -3.11 -m tools.teacher_audit game $GameRoot
py -3.11 -m tools.teacher_audit builder build/teacher-source/strategy-builder
py -3.11 -m tools.teacher_audit builder build/teacher-source/strategy-builder-1.0 --version alpha
py -3.11 -m unittest discover -s tests -p test_teacher_audit.py
```

新克隆的仓库没有本机忽略目录。仅显式执行 `restore` 才从固定的 GitHub 提交取回说明、INI 和 XLSX，复核 SHA-256 后才写入。路径存在但内容改变时拒绝替换。此处不能恢复游戏资产、第三方编译器或社区原版脚本。

```powershell
py -3.11 -m tools.teacher_audit restore build/teacher-source/strategy-builder
py -3.11 -m tools.teacher_audit restore build/teacher-source/strategy-builder-1.0 --version alpha
```

核验步骤包括按上游 Git blob 对照初次取得的字节、按清单复查两个固定版本、在空临时目录另做一次 10 月快照恢复、重新提取工作簿结构与汇总值，以及本机官方依赖复查。试验未写入游戏目录。
