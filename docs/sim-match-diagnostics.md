# 营地交付和建筑火力复查

[整局验收](sim-release-r8.md) · [配对汇总](../experiments/sim-completeness/match-review-r8.json) · [单局复算](../tools/sim_match_review.py) · [汇总工具](../tools/sim_match_table.py)

对 `a22f8ff` 的 3 套规则、4 类整局逐一重跑，核对两向共 24 份初态、终态、结算和事件摘要。加入观察采样后，所有原始摘要与账目仍然匹配。下表只数正向，各项在反向重新统计后相同。每档 4 局共有 10 个席次。不同配置的模拟结果不能当作真实游戏的观测。

## 建成以后有没有实际送货

表格按玩家和建筑种类分开，分子为至少收到一次交付的建筑，分母为本局完成施工的建筑总数。首座包括后来被毁的建筑，后续按完成施工顺序计数。村民回到城镇中心交货不会算作营地交付。

| 输入 | 首座伐木场 | 后续伐木场 | 首座采矿场 | 后续采矿场 |
|---|---|---|---|---|
| 公开综合 | 10/10 | 35/35 | 9/10 | 17/19 |
| 本机目录 | 10/10 | 25/26 | 10/10 | 18/21 |
| 本机工种 | 10/10 | 30/30 | 8/10 | 17/17 |

工种档的两个零交付首矿都在海岸二对一，建筑完工后分别存续了 3,392 秒与 3,362 秒。单靠完工或资源总量都不能解释选址。还要检查营地附近有哪些可采资源、实际工作点、竞争交货点和建造后的工人分配。一次收货也不能证明节省的路程已抵消造价。

## 实际伤亡和目标

| 输入 | 死亡总数 | 城镇中心直接击杀 | 敌方建筑直接击杀 | 被敌方建筑直接击杀时正在攻击工人 | 击杀村民 | 对军事生产建筑伤害 | 对市场伤害 | 命中敌方建筑的冲车 |
|---|---|---|---|---|---|---|---|---|
| 公开综合 | 1,071 | 307 | 307 | 90 | 347 | 9,981 | 5,493 | 5/5 |
| 本机目录 | 965 | 348 | 351 | 106 | 347 | 13,174.6 | 3,020 | 7/17 |
| 本机工种 | 1,302 | 291 | 291 | 122 | 453 | 9,830 | 4,277.55 | 9/12 |

死亡包含所有实体。建筑最后一击与协助击杀分开。攻击工人按受害者当时的攻击指令判定，不能据此推断追击是死因。总伤害受目标生命值、建筑数量和战斗长度影响，无法据此反推每次选目标的优先级。未对建筑造成伤害的冲车可能在移动、被挡或提前阵亡，需要逐车检查。

12 组整局中有 4 组决出胜负，另有 5 组到时仍为双向交战，2 组单向交战，1 组只见非战斗活动。公开分岛局最后一次有效伤害发生在第 7,812 拍，距离终局 294 秒。两席余木 11 和 21，均未排队，终局当时可排的单位清单均无船，前一拍仍有交货。这个快照不足以证明无法恢复生产。

[Linux 公开整局复算](sim-linux-traces-r8.md)的 8 个方向与本机 Windows 的初态、终态及事件摘要逐项一致。[海岸封港对照](sim-coast-r8-verification.md)的 60 个方向在两个系统的逐局集合摘要和汇总一致。

## 重算

在保留验收原始文件的工作目录执行。每次只写入新文件，`--check` 只读核对。若重跑到新目录，需同时保留对应的原始验收 JSON 和那一轮发布汇总。

```powershell
$dir = 'build/field-trials'
foreach ($p in 'standard','catalog','work') {
    foreach ($i in 0..3) {
        foreach ($side in 'fwd','rev') {
            $reverse = @()
            if ($side -eq 'rev') { $reverse = @('--reverse') }
            py -3.11 -E -S -B -m tools.sim_match_review "$dir/v8-$p-s17.json" --profile $p --index $i @reverse --output "$dir/q8-$p-$side-$i.json"
            if ($LASTEXITCODE) { throw 'match review failed' }
        }
    }
}
py -3.11 -E -S -B -m tools.sim_match_table experiments/sim-completeness/release-v1.json --output experiments/sim-completeness/match-review-r8.json --check
```

对公开分岛局的终局生产和活动，另用 `python -m sim.timeout_report match --terrain islands --seed 17 --seconds 4200 --rules sim/standard.json --openings sim/combined.json`。
