# 将本机数据转换为模拟器规则

[数据提取和版本锁定](sim-data.md) · [适配器](../tools/sim_profile.py) · [隔离测试](../tests/test_sim_profile.py) · [独立模拟器](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/README.md)

适配器把本机核验过的 Build 188329 缓存转换成 `sim.rules.v1` 文件。模拟器核心只读取最终规则，单独复制 `sim/` 仍能使用内置参考规则。适配器在工程侧调用 `Rules.load` 校验，转换时只需 Python 3.11 和已生成的缓存。所有本机输出都留在 `build/` 下。

## 保留参考规则中的别名

在仓库根目录先按[数据文档](sim-data.md)生成缓存，再执行以下命令。

```powershell
$src = 'build/sim-data/rules.json'
py -3.11 -m tools.sim_profile overlay $src --age 3 --output build/sim-data/castle.rules.json
py -3.11 -m tools.sim_profile overlay $src --age 3 --output build/sim-data/castle.rules.json --check
py -3.11 -m sim arena --rules build/sim-data/castle.rules.json --left knight:3 --right pikeman:5 --pairs 2 --seed 77
```

- 默认按城堡时代选择建筑形态。`--age 1/2/3/4` 分别对应黑暗、封建、城堡、帝王时代。建筑形态固定在导出时，局中升代不会自动重取属性。这一选项不改变玩家初始年龄，也不自动研究科技。村民用 83，骑士用 38，战船用 539，城堡用 82。城堡时代的城镇中心取完工对象 141 与施工入口 484，船坞取 47。
- [参考档](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/reference.json)现有的 32 个别名和 9 个科技都能转换。`--reference` 可指定同一组别名下的其他前置或采集设定。费用按资源名读取，核对单位与科技的生产地点。保留参考档的年龄门槛、前置关系、简化科技效果、采集率、采集与交付类别、`supplies` 中的产出假设。费用、时间、生命、攻防类别、速度、视野、占地、人口、射程、装填等取自本机模板。
- 使用 Gaia 基础属性，未执行文明、队友、隐藏科技或全部升代效果。侦察骑兵等移动单位可能与特定时代实战不同。[CAL-01](sim-calibration.md)预设的双拜占庭仍需核对文明修正。本档供离线调试，不可标作实机匹配。

## 按游戏 ID 选择单位

```powershell
py -3.11 -m tools.sim_profile list $src --ids 38 93 1786 358 539 21 420 529
py -3.11 -m tools.sim_profile arena $src
py -3.11 -m tools.sim_profile arena $src --check
py -3.11 -m tools.sim_profile arena $src --ids 38 93 1786 358 539 21 --output build/sim-data/six.rules.json
py -3.11 -m sim arena --rules build/sim-data/six.rules.json --left id38:3 --right id358:5 --pairs 2 --seed 77
py -3.11 -m sim arena --rules build/sim-data/arena.rules.json --left id539:3 --right id21:2 --pairs 2 --seed 77
py -3.11 -m unittest discover -s tests -p test_sim_profile.py -v
```

`list` 显示 ID、中英文名、类型和排除原因。竞技场按精确 ID 取形态，例如长矛兵 93 和 1786 分别为 `id93` 和 `id1786`。当前默认导出 109 个陆地单位或形态、5 种船和 59 个建筑或形态。建筑可在场景中放置，不能编入竞技场移动编队。此档没有生产或科技树，工人也仅用作战斗或目标对象。

未指定 ID 时导出已检查的集合，其余 154 项在随附清单中列出原因。指定了未知、重复或不支持的 ID 会直接报错。例子包括范围伤害、贯穿、多弹丸、持续喷火、自爆、破甲、僧侣和未审核的特殊效果。新增适配须先检查兵种机制、同名形态和关联弹丸，再更新清单并补测试。

## 模型假设与复核

| 项目 | 当前处理 |
|---|---|
| 近战与伤害 | 零射程用碰撞体边界接触。保留显式零值和负护甲。只对匹配类别逐项计算攻击减护甲的正差，再合计并保底 1 |
| 时序与弹道 | 时间、速度等转为六位小数以减少浮点噪声。前摇按可查动画估算，缺失时按零。远程依赖模拟器瞄准点、速度与命中率判断，未还原散射、穿透与提前量 |
| 驻军 | 城镇中心与船坞要求驻军并使用副弹丸速度。城堡采用基本箭数。额外箭数由核心简化计算。未导入普通生产建筑藏兵和冲车载员加成，运输船容量只用基础值 |
| 两个仅供参考档的例外 | 炮舰 420 按单发无溅射处理。喷火船 529 的零命中字段不适用于常规命中模型，改为单个瞄准弹丸，移动目标仍可避开。严格竞技场档排除这两类近似 |

每个 `*.rules.json` 旁有 `*.rules.audit.json`，记录输入摘要、适用形态、建造入口、近似、输出 SHA-256 与 `Rules.fingerprint`。前者按规范化文件字节计算，后者包含模拟器补齐的默认字段。重新执行同一命令并增加 `--check` 可以验证两份文件和加载结果，不改已有输出。执行转换命令会重新生成同名规则和清单，需保留不同实验时请使用不同文件名。

2026-12-20 的城堡时代参考覆盖档指纹为 `47cbba905d7c676a6d6e90516b40ed56424673c489fbe20910a7f5934be9a6fd`，完整竞技场档为 `ac24adb4f4a17bec107b9f743b16ebd1273afc032b1236f99f1b33f9f87fc6d8`。本机逐项对照 125 个有武器的对象和 173 种目标，21,625 次计算与缓存的配对类别公式一致。这只能验证导出映射。以下代码可在仓库根目录的 Python 交互环境重查。

```python
from sim import Rules
from sim.combat import damage
from tools import sim_data as data

units = data.load(data.LOCAL_RULES)["units"]
types = Rules.load(data.WORK / "arena.rules.json").types
count = 0
for name, actor in types.items():
    if not actor.attack:
        continue
    attacks = units[name[2:]]["attacks"]
    for target, defender in types.items():
        armor = units[target[2:]]["armors"]
        expected = max(1, sum(max(0, attacks[k] - armor[k]) for k in attacks.keys() & armor.keys()))
        assert damage(actor, defender) == expected, (name, target)
        count += 1

print(count)
```
