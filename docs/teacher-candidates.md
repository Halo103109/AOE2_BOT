# 教师候选与验收顺序

2026-12-23　[本机样本](teacher-library.md) · [运行环境验收](host-opening.md)

优先补海图、岸防与破局。名单来自用户提供的 Gemini 调研。原文的数字引用缺少出处，比赛名次、Elo、历年统治力、对人强度和最新版兼容性暂不采用。**候选仅用于选样。目录里能查到名称，不代表已拿到脚本或已认可其战力。**

## 先用手头样本验环境

1. 用固定版本的 AB-Core 和 AB-NetK 验证条件编译、PER 执行、XS 回执、可见信息和生产订单。保留严格模式的首个失败点。接下来验证多种资源、调度、完成与取消。
2. 用 Immortal v0.10f 镜像、Rehoboam 1.80k 用户包及本机官方 build 188329 脚本核对不同写法。记录原生操作、模拟器辅助和缺失能力各自的影响。官方脚本展开时启用极限难度条件，不据此宣称模拟器具有官方极限水平。
3. 新增原包前先确保目标场景所需的指令和世界对象能工作。每份包单独登记来源、版本、许可范围、入口、依赖和摘要。原包、移植版、模组合集、同一 AI 的不同版本、人格和二次开发版分别标识。没有可靠发布来源的条目留在候选区。
4. 接入后先复核静态分支和严格执行，再测场景内能否实际下令、执行、完成。地图、文明与敌方可见性保持相同，做换边复核。有限实机用于校准关键偏差。出现影响战术的辅助、替代动作或未知分支时，该局不能标作原版教师演示。暂停训练期间不采样建训练集。

## 第一批，海图与封锁

[Steam 社区实测指南](https://steamcommunity.com/sharedfiles/filedetails/?id=3491589853)记录了以下三个水图样本的运输行为。这是作者的个人测试。能运兵上岸不能证明能处理家里的城堡诱船和堵船坞。具体版本和现行兼容性仍待复核。

| 目录名称 | 建议先核对的版本 | 分开测试的行为 |
| --- | --- | --- |
| [Bright Spark](https://forums.aiscripters.com/viewtopic.php?t=4207) | 指南列出的 v50，另留可核实的新版本 | 遭遇岸防时能否停止逐艘追击，主力舰队能否掩护运输，登陆后是否继续补给 |
| [GamesGod AI](https://forums.aiscripters.com/viewtopic.php?t=4090) | 指南所用包需核对，与同名新版分开 | 岛屿开局产船、护航、换海岸线、替代船坞和重建制海权 |
| [Naga](https://forums.aiscripters.com/viewtopic.php?t=4117) | v0.11 与可核实的新版分别留样 | 同图同文明比较海图差异，陆地做开局、运营与转兵对照。核对与官方脚本共有的依赖，避免重复计作独立证据 |

**水图验收场景**

- **岸堡引诱。** 令敌船前出再退到城堡下，对照相同岸线无城堡的场景。记录进入已知射程的舰数、孤舰损失、撤出时刻和航线改动。另设城堡尚未被侦察的对照。
- **封锁船坞。** 令敌舰守在主要出船口，变换安全海岸是否存在。记录下水即损失的比例、分散造船、集结后突围、重建成本和渔业恢复。无安全岸线时允许改为保经济和陆防。
- **炮舰和登陆。** 在同等海上火力下更换登陆点和陆路诱饵。记录运输船存活、卸载人数、补给、滩头控制和陆军在舰炮覆盖区的暴露。同步记录不出船、不拦截以及不守关键资源的代价。

## 第二批，补陆地图的策略差异

下表将用户提供的风格当成待验证的问题。链接按 [AoE AI Database 公开目录](https://aoeaidatabase.pythonanywhere.com/list) 的论坛主题号整理，去掉会话参数。目录命名与下载版本可能不同。复核时论坛部分链接返回 HTTP 403，当前没有从这些链接取得安装包。

| 名称 | 优先验证的问题 |
| --- | --- |
| [Illuminati](https://forums.aiscripters.com/viewtopic.php?t=4329) | 封建防塔、直城与反击能否根据敌方压力相互切换，遭到封锁是否会主动破局 |
| [The SuperVillain](https://forums.aiscripters.com/viewtopic.php?t=4328) | 拆分人格后的出兵、目标和转型差异是否稳定，随机人格单独记录 |
| Ares | 本次公开目录未能确认同名 DE 脚本的作者和发布入口。先核实身份，再测常规开局与反制 |
| [The General](https://forums.aiscripters.com/viewtopic.php?t=3556)、[PharaoN](https://forums.aiscripters.com/viewtopic.php?t=3466)、[Odette](https://forums.aiscripters.com/viewtopic.php?t=3980)、[Shadow](https://forums.aiscripters.com/viewtopic.php?t=4106) | 先查适用版本、文明和开局，再测试能否提供与现有样本不同的处理方式 |
| [Barbarian](https://forums.aiscripters.com/viewtopic.php?t=2522) | 归入历史和兼容性对照，区分旧引擎原版与非官方 DE 移植版 |

现有 [Rehoboam](https://forums.aiscripters.com/viewtopic.php?t=4012) 和 [Immortal](https://forums.aiscripters.com/viewtopic.php?t=4156) 保留各自真实来源。公开目录的作者主题不能替换[本机来源记录](teacher-library.md)。本轮仅登记候选，未安装游戏模组，也未把任何新增条目加入对手池。
