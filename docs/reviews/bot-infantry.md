# 独立复查：步兵优势接敌候选

2026-12-24 · 工单 #19 · 审查者 Claude · 等待人工审核

**基线**　`e85e187ffc9cbac90e5fad2ccaf9091443dc3a85`。只审查，未改功能代码。
**范围**　[生成器](../../tools/net_infantry_commit.py)、[K1 规则](../../tools/net_contact_per.py)、[测试](../../tests/test_net_infantry_commit.py)、[说明](../net-infantry-commit.md)。

## 结论

**有保留，不是无条件 PASS。** 在公开指令解释器里，候选行为与说明列出的条件一致，K1 默认生成内容未变，编组证据没有串用。另发现三项问题。F1 使候选无法按现有链接方式接入，接入前必须解决。F2、F3 需要在实机对照前作出取舍。候选默认不启用，三项都不影响当前发布的 K0、K1。

| 编号 | 严重度 | 问题 |
| --- | --- | --- |
| F1 | 高（阻断接入） | `reset()` 有 30 个动作，按现有方式并入 #1885 后为 42 个元素，上限 32 |
| F2 | 中 | 攻击者计数大于 1 时仍按“只有一名射手”交回 |
| F3 | 中 | 3 格边界没有滞回，敌人在 2.9 与 3.1 格间往返时仍反复撤退 |

## 发现

### F1　重置动作超出 #1885 的元素上限

位置：`tools/net_infantry_commit.py:95-100`，接线方式见 `tools/net_contact_link.py:70-71`，上限检查见 `tools/native_inventory.py:106`。

- 公开的[规则特征表](../../experiments/teachers/ab-core-signatures.csv)记录 #1885 有 1 个条件、11 个动作，共 12 个元素，余量 20。
- K1 重置加 17 个动作，合计 29，可以接入。候选重置加 30 个，合计 42，用同规模的合成规则执行 `edit_rule` 后被 `measure` 拒绝。
- 即使宿主规则只剩一个条件和锚点动作，合计也正好是 32，没有余量。
- `evidence()` 报告的 `max_elements=30`（第 329 行）只统计追加片段，不含这条接线规则，容易误读为元素预算已通过。

说明已把“重置新增动作后的预算”列为待查。这里的公开数据足以判定原位并入不可行。特征表来自 AB-Core，私有 K 的 #1885 未直接核对。

**建议**　把候选新增的重置动作移到追加区子程序，由 #1885 跳入再返回，并增加一条覆盖接线后元素数的测试。

### F2　忽略已读到的多名攻击者证据

位置：`tools/net_infantry_commit.py:104`，来源见 `tools/net_contact_per.py:123-126`。

`HIT` 取 `under-attack` 与 `attacker-count` 的最大值，候选只检查 `HIT > 0`。扫描中只有一名射手、`attacker-count` 为 2、3、10 时，候选都交回原生逻辑，K1 会撤退。扫描未返回的塔、雾中射手等攻击者因此不会触发否决，与“任何证据不足都回退”的原则不符。

`attacker-count` 在引擎中的确切含义未经实机确认，所以定为中等。

**建议**　`HIT > 1` 时否决，或在说明中写明不使用该信号的理由，并补对应测试。

### F3　远近切换仍会反复撤退

位置：`tools/net_infantry_commit.py:19`、`:108`。

每 1.5 秒重扫一次，敌人与组中心的距离在 2.9 和 3.1 格间交替，撤退命令按完整执行模拟，共 8 次：

| 版本 | 结果 | 累计后退 |
| --- | --- | ---: |
| K1 | 撤退 4 次，停住 4 次 | 20 格 |
| 候选 | 交回与撤退交替，各 4 次 | 20 格 |

候选在这一情形下的撤退次数和后退距离与 K1 相同。说明写明了 3.01 格撤退，但没有写往返切换。现有 `test_reported_rescans` 只测固定 2 格。1.7 与 1.8 格交替时没有撤退，表现正常。

**建议**　交回后短时放宽退出距离，或限定连续切换次数。阈值须另行校准。若暂不处理，应写入已知局限。

## 观察，不计为缺陷

- **计算量**　单次 guard 调用执行的规则数，K1 为 39 条，候选在 4、12、24 名步兵时为 272、688、1,312 条。测试的步数上限为 1,500。实机耗时未知，接入时应测量。
- **站姿**　K1 反击命令带 `stance-stand-ground`，撤退命令带 `stance-no-attack`。候选交回时不改站姿。原生逻辑是否会重设未知，实机应检查交回后是否站着不动。
- **重复检查**　单独删除 `gate()` 的 `UNSEEN` 条件，测试仍全部通过，因为 `live_roster()` 会再查一次。两处同时删除则有 2 项测试失败。这是冗余保护，不是测试漏洞。

## 重点验收

| 项目 | 结果 |
| --- | --- |
| 优势条件 | 符合说明。另写判定程序比较 1,500 个随机场景，其中 200 个交回，0 处不一致 |
| 距离边界 | 符合说明。1.75 格反击，1.76 至 3.00 格交回，3.01 格撤退，斜向和反向一致 |
| 其他威胁 | 扫描到的第二个单位、活建筑均否决。未利用攻击者计数，见 F2 |
| 远近切换 | 1.75 格附近正常，3 格附近仍反复撤退，见 F3 |
| 编组隔离 | 通过。同一时刻两组交错扫描，建筑否决、撤退冷却和扫描许可均不串组 |
| 旧默认不变 | 通过。K1 仍为 129 条规则，两个片段的 SHA-256 与说明一致 |

## 测试

环境为 Linux、Python 3.12.3，说明中的命令使用 Python 3.11。

| 模块 | 运行 | 通过 | 跳过 | 失败 |
| --- | ---: | ---: | ---: | ---: |
| `test_net_infantry_commit` | 29 | 29 | 0 | 0 |
| `test_net_contact_per` | 11 | 11 | 0 | 0 |
| `test_net_contact_link` | 3 | 2 | 1 | 0 |
| `test_net_contact_wire` | 6 | 6 | 0 | 0 |
| `test_contact_wire_identity` | 12 | 12 | 0 | 0 |
| `test_net_contact_observations` | 2 | 0 | 2 | 0 |
| `test_net_scout_identity`（相邻回归） | 22 | 22 | 0 | 0 |
| `test_net_route_recheck`（相邻回归） | 22 | 22 | 0 | 0 |
| 合计 | 107 | 104 | 3 | 0 |

跳过的 3 项都需要私有 K 包，其中 2 项还需要模型。

另做 8 处单点改动检验测试灵敏度，未改动的对照全部通过。支援倍数、接敌距离、建筑否决、组号核对、绕路上限、支援距离和敌对关系 7 处改动均被测试发现。第 8 处即上述 `UNSEEN` 冗余条件。

## 复现

在项目根目录用 `python3 -B -` 从标准输入执行，无需私有文件或游戏。

```python
from unittest import mock
from tests.test_net_infantry_commit import Group, archer
from tools import (native_inventory as inv, net_contact_link as link,
                   net_contact_per as c, net_infantry_commit as n)

# F1：1 个条件加 11 个动作的合成规则，规模与公开特征表中的 #1885 相同
host = ('(defrule\n(true)\n=>\n(up-modify-goal 12224 c:= 0)\n'
        + '(up-modify-goal 1 c:= 0)\n'*10 + ')\n')
for name, actions in (('K1', c.reset()), ('candidate', n.reset())):
    with mock.patch.object(c, 'reset', lambda: actions):
        row = link.edit_rule(1885, host, {}, 0)
    try:
        print('F1', name, inv.measure(row)['max_elements'])
    except ValueError as error:
        print('F1', name, len(inv.HEAD.findall(row)) - 1, error)

# F2：只有一名可见射手，攻击者计数递增；1560 为交回，1873 为撤退收尾
for count in (1, 2, 3, 10):
    f = Group()
    f.actions(n.reset())
    f.selected = {'under-attack': 1, 'attacker-count': count}
    f.actions(c.damage())
    f.cover()
    f.target(archer())
    print('F2', count, f.run('guard'), f.orders)

# F3：敌人在组中心外 2.9 和 3.1 格之间交替
for k1 in (True, False):
    f, seen = Group(k1=k1), []
    f.pos(82, (10, 30))
    for i in range(8):
        x = f.pos(363)[0]
        order = f.scan(archer(x - 3000 + (290, 310)[i % 2]))[1]
        seen.append(order)
        if order == 'action-move':
            f.pos(363, f.orders[-1][1])
            for s in f.soldiers:
                s['precise-x'], s['precise-y'] = f.pos(363)
        f.g['timemilli'] += 1500
    print('F3', 'K1' if k1 else 'candidate', seen, 3000 - f.pos(363)[0])
```

## 未验证

- 未读取私有 K 包，未核对 Goal 占用、真实 #1885 内容、整包链接和扫描钩子的实际调用次数。
- 未运行游戏或训练。解释器不模拟移动、伤亡、寻路和原生交回后的行为。F3 的敌人位置由人工设定。
- `var132`、`var154`、`attacker-count` 的引擎含义和两次原生扫描的范围未确认。
- 未运行全项目测试。本工作树未初始化 `sim` 子模块，只运行了上表模块。

以上结果不能说明候选在实机中更容易获胜。
