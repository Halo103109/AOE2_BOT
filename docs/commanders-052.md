# 名将候选 0.5.2

[普通包](../candidates/AOE2_BOT-Commanders-052.zip) · [仅供单机的日志包](../candidates/AOE2_BOT-Commanders-052-Probe.zip) · [测试和回退方法](playtest.md)

**这是一组可供实机试验的静态脚本。** 解压后的文件只有 `resources/_common/ai` 下的 `.ai` 和 `.per`。无需联网、Python、XS 或大模型。脚本没有安装进游戏，也没有经过联机和官方极难对照。0.5 与 0.5.2 的名字相同，测试时只启用一个版本。

## 一局能试什么

- 选成吉思汗 **AB-Khan**、萨拉丁 **AB-Saladin** 或无人格对照 **AB-Control**。文明独立选择。先从普通陆地开局和可使用骑士的文明开始。两位真人同队挑战一个 AI 时不用填满其他席位。对自己都敌对的两位玩家可能是队友，也可能互相为敌。
- 和 AI 双向结盟时，在发给这位盟友的消息开头输入 `231`，等候四分钟承诺的回复。需要援助时用 `232` 并立刻标记地点。`233` 取消本人尚未执行的求援和约定。对方未承诺仍可求援。请求和坐标分开计时，只配对来自同一玩家的信号。更多例子见[性格与关系说明](generals.md)。
- 若萨拉丁仍有约、本人安全、部队充足，收到完整求援后可在常规决策间隔内先派援。他仍需留至少三个军事人口，已有一次出兵时受原冷却限制。成吉思汗会权衡救援和袭击。明确下达命令不保证引擎实际派出或及时到达。
- 游戏内只有短英文事件台词，与自由聊天分开。多个 AI 各自记录本局关系。向不同盟友分别发信后可检查承诺是否串用。没有跨局存档记忆。

## 改动与证据

1. [开局](opening-results.md)把铁匠铺与马厩放在市场之前，前期适当推迟农田和两项经济科技。[两套补田假设](muster-results.md)下，平均分别早 142.4 和 143.9 游戏秒凑齐六名野战兵。
2. [一对二紧急生产](waves-results.md)在本镇受袭且只有两名双向敌人时临时启用七兵种选择。没有盟友情报时不猜测对方的联盟关系。专用新模型增益不足，保留原七兵种权重。模拟两敌一直同步抵达的战况仍然很差。
3. [及时求援](relay-results.md)让盟友在受袭时有机会提前发出数字和坐标。萨拉丁的已承诺援助不再总要多等一次十五秒轮次。实验中挡住敌人的机会增加，也会多损失兵力。
4. [生成与读回](../experiments/commanders-v1/package-052.json)比对每种指挥官的记忆、选兵、生产、普通和带日志指令。在常规决策时刻，四千余组私人状态与原 0.5.1 行为一致。编队和外交使用游戏可执行的原生指令候选，离线解释器无法判断寻路、原生分组和协议兼容。

## 独立静态核对

使用 [AOE2 AI Parser 固定版本](https://github.com/joerollman/aoe2-ai-parser/tree/3dfa2583b7c2ec36b85ccb421ebd0abe9ff276ba)的包检查。该项目[将 `sn-number-defend-groups` 归到旧版参数](https://github.com/joerollman/aoe2-ai-parser/blob/3dfa2583b7c2ec36b85ccb421ebd0abe9ff276ba/docs/extracted/non-de-strategic-number-archive.md)。本机官方 AI 中亦有把它设为 0 的用例，无法据此确认设为 1 的效果。在 0.5.2 中去掉该设置，保留编队人数和留守检查。用 [Python 3.14.11 免安装版](https://www.python.org/downloads/release/python-31411/)从 ZIP 单独核对六个入口，无警告、报错或不可达文件，未使用告警过滤。[外部核验记录](../experiments/commanders-v1/parser-052.json)含文件摘要。外部解析器与解释器均不随模组分发。

```powershell
py -3.11 -m tools.package_relay
py -3.11 -m unittest discover -s tests -q
py -3.11 -m tools.check_static <独立解析器目录> build/AOE2_BOT-Commanders-052.zip build/AOE2_BOT-Commanders-052-Probe.zip --python <Python3.12以上解释器路径>
```

普通包 SHA-256 为 `25c65f21032d06b7f14b0dd7d45ade7a5e03f4e0864267b9c7c52a2a0ab05975`。诊断包中的名称带 Log 后缀。读取常规记录用 `py -3.11 -m tools.read_probe <日志>`。只查看额外派兵时加 `--urgent`。解析器遇到缺字段、人数矛盾或不合法目标会报错。游戏能否写出这些日志仍需确认。
