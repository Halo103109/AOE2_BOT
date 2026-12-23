# 侦察撤退冷却按单位编号记录

2026-12-23 · [生成器](../tools/net_scout_identity.py) · [测试](../tests/test_net_scout_identity.py) · [K1 说明](net-075a.md)

**状态**　独立候选，未接入私有 K 包，未打包，未实机运行。K0、K1 的生成内容、标签、日志和发布设置不变。对照基线为 main `a0a56f91`。

## 问题与改动

K1 按名单位置 `var5152` 保存侦察兵的 2 秒冷却。用[指令解释器](../tests/contact_stub.py)执行 PER 可以复现两种错误。

| 情形 | K1 | 候选 |
| --- | --- | --- |
| 501 在槽 3 撤退，100 毫秒后 502 接替槽 3 并受击 | 不下令，继承了 501 的冷却 | 502 正常撤退 |
| 501 撤退后从槽 3 换到槽 4，100 毫秒后再受击 | 重复下令 | 保持原命令 |

- 候选保存 12 条“单位编号与截止时间”记录。只有剩余时间在 1 至 2000 毫秒内的记录有效。初始值、过期记录和更早时钟留下的数值都视为空位。
- 选中单位与名单编号不符、编号无效或生命值不大于零时，不下令也不写记录，交还原脚本。位置超出 0 至 11 时沿用 K1 的做法，同样交还。
- 12 条记录全部有效时，新单位交还原脚本，不挤掉别人的冷却。
- 探图、攻击村民、6.5 格撤退和名单选取沿用 K1。编组、避塔等 115 条规则逐字相同，地址也相同。
- 占用 Goal `13100–13130`，避开 `13000–13080`。接入底座前须先用 `occupied()` 确认底座没有使用这一段。
- 新增 `abScoutIdentityRecord`，记录单位编号、名单位置和截止时间。`split()` 先取出这些记录，其余字节原样交给冻结的读取器。K1 原有的侦察记录照常写入。

## 复现

在项目根目录执行，无需私有文件或游戏。第一条输出规则数与指纹，第二条输出候选 PER 片段。

```powershell
py -3.11 -B -m tools.net_scout_identity
py -3.11 -B -m tools.net_scout_identity --per
py -3.11 -B -m unittest tests.test_net_scout_identity tests.test_net_contact_per tests.test_net_contact_link tests.test_net_contact_wire tests.test_contact_wire_identity
```

| 片段 | 规则数 | SHA-256 |
| --- | ---: | --- |
| K1 | 129 | `04cf1a02fdbccf9b2ba986f564891dff7efcf5d804448fa4a9fc2066efeb0f31` |
| 候选 | 134 | `13db98b4395e7d2506848843e34c7fd6fc5beda2dd298ce4baadec42e671c65b` |

## BLOCKED

- 缺少私有 K 包，未核对底座的 Goal 占用，未生成或校验整包。
- 测试人工更换名单，只证明更换之后的指令行为。阵亡、退役和重排时原生名单如何变化尚未观察。
- 实机移动、寻路和伤亡未验证。
