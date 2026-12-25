# 在 AOE2 Sim Studio 里使用本机转换档

[模拟器的启动和操作说明](https://github.com/Halo103109/AOE2_sim/blob/main/docs/studio.md) · [联合档合并依据](host-battle.md) · [本地转换来源](sim-data.md) · [全量覆盖核对](conversion-coverage.md)

实用入口在独立模拟器仓库的 `Studio.cmd`。在当前机器完成一次导出后，模拟器只读取自己的 `data/profiles/`。不需要同时启动 Bot 仓库、游戏、Steam 或训练服务。

## 生成本机配置

前提是已有 188329 版的本地转换输入，含 `rules.json`、`catalog-v1`、`work-v1`、`combat-v1` 和对应的 `host-reference-v1.json`。从 Bot 仓库根目录运行以下命令。路径可换为本机的目录。

```powershell
py -3.11 -B -E -m tools.export_studio --sim E:/AOE2_sim --profiles build/sim-data
```

该操作在目标的 `data/profiles/live-v1/` 生成四个配套文件。先核验原输入，复用 [host_battle_profile](../tools/host_battle_profile.py) 的三方合并，再从磁盘重读校验。再次导出遇到不同内容即停止，保留原件。升级时用 `--output` 指向新目录，确认匹配后再切换模拟器的 `AOE2_PROFILE_DIR`。

| 文件 | 用途 | 内容摘要前 12 位 |
| --- | --- | --- |
| `rules.json` | 常规局和 Arena 共用的单位、建筑、科技和文明规则 | `02d7d0dd0c1b` |
| `openings.json` | 经济、开局、地图、采集和战斗机制 | `acc8b1d5bf26` |
| `systems.json` | 仅用于对战的计时、投射物和范围伤害 | `8e848f75c99d` |
| `lookup.json` | 对象、研究映射和本机名称索引 | `3f449ea2eab2` |

## 可选的本机脚本

在上面的基础上，以下命令读取本机文明表和本项目已经归档的两个版本。它只复制校验通过的 AB-Core 0.6.0、AB-NetK 0.7.5 压缩包以及本机配置。不会修改游戏目录。

```powershell
py -3.11 -B -E -m tools.export_studio --sim E:/AOE2_sim --profiles build/sim-data --game D:/Steam/steamapps/common/AoE2DE --releases build/releases
```

在 **模拟器仓库** 根目录的本机 `.env` 指定以下路径。

```dotenv
AOE2_PROFILE_DIR=data/profiles
AOE2_STUDIO_AI=data/profiles/local-ai/registry.json
```

原始文明表只用于核对编号。`live-v1/civilizations.json` 保留可校验的特色单位、升级和研究编号及绑定所需的索引字段。现有 56 份文明规则中有 55 份通过脚本编号核对，意大利两项特色科技的时代无法唯一确定。内置控制器仍能选择意大利。脚本目录中的“实验近似”和“辅助派工”必须随实验记录保留。选中脚本并运行几秒只能验证离线开局，完整兼容性和对局水平需要另行评测。

## 验证边界

- 两种模式均核验规则和各自的机制摘要。缺失、混用或内容变更时停止，不回退到简化参数。
- 143 个单位或建筑、113 项科技和 56 个文明对应本次转换范围。界面只把 110 项非升代科技列为可选项。移动命中、区域伤害、碰撞、经济策略和脚本服务仍有建模误差。
- 实时回放是本机观测记录。导出收据的 `training_eligible`、`calibrated` 均为 `false`。训练继续由独立协议和版本管理。旧实验、历史子模块版本及原始输入不变。
- Git 只收录转换代码、测试、说明和界面源码。不要提交本机数据、脚本包、回放或 `.env`。
