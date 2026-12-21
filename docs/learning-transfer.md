# 学到的决策与直接复用的底座

2026-12-21 · 仓库 `8cf5f52` · AB-Core 0.6.0 · Strategy Builder `da13a74` · 模拟器 0.6.8 固定提交 `472b7a8`

**AB-Core 0.6.0 不含任何训练产物。**[构建代码](../tools/native_core.py)只读取[配方](../experiments/teachers/ab-core-060.json)和作者输入，不加载模型权重。五项离线训练没有学习原版 AI，也没有实战收益记录。

| 项目 | 实际来源 | 学了什么与局限 | 训练产物 | 在 AB-Core 中 | 证据 |
|---|---|---|---|---|---|
| 1 直接沿用的底座 | TMB-2197 的 AI Strategy Builder 1.0 Alpha。作者称以 Immortal 为基础，是否等同比赛版未确认 | 未训练。经济、侦察、作战与防守微操沿用作者默认，编译后共 8,715 条规则 | 无 | 是，构成脚本主体 | [构建说明](native-core.md) · [编译检查](../experiments/teachers/ab-core-060-checks.json) |
| 2 我们修改的条件 | 配方中的固定数值，仓库未记录其来自训练 | 三套开局 6 处表格和 7 个防守参数，只调整行动门槛。13 份撤回对照只证明改动进入产物 | 无 | 是 | [配方](../experiments/teachers/ab-core-060.json) |
| 3 E02 公开配额模仿 | 作者的五份示例开局工作簿，即 AB-Core 编译的同一组表。配额不含真实派工顺序 | 未见局面换岗比例 10.54%，原规则 13.61%。整本开局留出时为 13.87%，不如原规则 | 有，CPU 权重未进 Git | 否，脚本直接执行作者表格 | [调工模仿](worker-clone.md) · [汇总](../experiments/worker-clone/results-v1.json) · [逐人对照](apprentice-economy.md) |
| 4 E03 E04 补建 | 自研模拟器中不建、立即、推迟三分支结算 | 只学时机，不选新地点。留出净收益 +35.75 和 +31.86。伐木场与小决策树相当，采矿场略低于小树，收益随矿石估值变号 | 有，仅在本机 | 否 | [留出结果](apprentice-results.md) · [对照数据](../experiments/apprentice-results-v1.json) |
| 5 骑兵、冲车、舰船模型 | 我们自写的可见状态规则示范，同一未校准模拟器 | 留出动作命中率均在 99% 以上，也复制了老师的短板。骑兵对工人伤害 11.94，盲冲 35.48。冲车未出手 22.08%，盲冲 11.25%。两项复测收益未达事前门槛 | 有，仅在本机 | 否 | [训练](apprentice-gpu.md) · [留出结果](apprentice-results.md) · [复测](apprentice-followup.md) |
| 6 可核验的原版对手实战 | 官方 Extreme 只能作对手，决策不可读。未取得 Immortal 原包 | 官方 Extreme 和社区候选实战 0 局，没有可学的示范 | 无 | 不适用 | [实测清单](teacher-trials.md) · [0.5.6 实测](native-056-results.md) |

## 投资口径

[GPU 记录](../experiments/apprentice-gpu-v1.json)中的 7.55 秒是单张 T4 上正式训练循环的用时，包含定期验证和断点写入，不含启动、数据生成、上传和下载。**它不表示总工时，也不是 Colab 账单。** 15 个模型共 18,000 次更新，峰值张量约 274.2 MiB。示范采集、模拟和评估在其他环节完成，本文没有估算这些耗时。

已证的产出是可复算的离线模型、对照和两项弱点诊断，均未进入 0.6.0 脚本。

## 实机迁移

**已证** AB-Core 0.6.0 在 Windows 本机重复编译逐字节一致，并已安装。五项离线评估均标记为未校准模拟器且未部署，见[对照数据](../experiments/apprentice-results-v1.json)和[复测数据](../experiments/apprentice-probes-v1.json)。

**未证** AB-Core 是否已在对局中执行，对官方 Extreme 的胜负，以及 13 处改动是否提高强度。[实机记录](native-core.md#实机)中最初几次启动在主菜单前黑屏，单机可玩性仍在验证。

**假设** 离线学到的补建时机和单位动作能否迁移到实机，取决于模拟器与决定版的一致性。目前没有校准数据支持或否定这一点。
