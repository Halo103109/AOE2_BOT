# 可复核的整局 π 与标量价值头

2026-12-29 · [跨拍控制](campaign-control.md) · [整局技术路线](rl-whole-game.md) · [训练与独立评估](rl-regular-training.md) · [配对结果复核](campaign-comparison.md)

**这是一个独立的 NumPy 冷启动原型。** 已把本席输入、合法动作评分、同拍多条命令、跨拍历史、逐席仲裁、联合概率重算和损失梯度接在一起。这里没有调用优化器、修改历史权重、生成真实游戏轨迹或测量胜率。测试中的权重来自固定种子的初始化，胜平负标签仅用于数学检查。

## 一条数据经过哪些步骤

1. [控制器](../opening_policy/campaign.py)只把本席公开状态交给网络。历史为最近四次已结算的唤醒，保留当时的游戏时钟、资源、人口、已知接触数量和策略自己所选的领域、动作与项目。没有对手出生点、原始命令、裁判 G、宿主支付或胜负标签。短窗口尚不能替代持续的循环记忆。
2. [特征](../opening_policy/features.py)的当前 `campaign-view-2` 为 245 个局面输入、每项候选 168 个输入。相对首版新增成员选择字段、队伍规模、总生命、兵种数量、中心位置与离散程度。原 `campaign-view-1` 的 161 维候选权重不能当成新版加载，初代代码保留在[提交 569bf90](https://github.com/Halo103109/AOE2_BOT/tree/569bf902574d06c4d997e444ad3afcaefd1e68ff/opening_policy)。单位编号只用于匹配本席行。改变这些编号而保持单位属性不变不应改变特征。字段不同，候选对应的后续合法集合也不同。先应用已选参数和合法掩码，再对每一项可行的完整命令特征取均值。未知单位归入未知项。
3. [网络](../opening_policy/network.py)使用共享的本席局面编码器。动作分支把编码与候选向量结合，对每个合法选项给出一个分数。另一个分支只对动作前状态输出一个标量，供 PPO 估计优势。它没有读取独立四分类 V、反事实 Q 或全局 G。默认宽度 32，检查点为非可执行的 JSON，要求精确的文件摘要、输入版本、模型格式和张量形状。
4. [行为复算](../opening_policy/choice.py)按条件分布、原温度和记录前缀重新计算。编组选择按一个条件分布记入，执行时拆成逐人命令，不按回执数量额外计奖。采样选择终止时保留其概率，自动达到上限时不附加选择。每次唤醒只计算一次联合比率和一次 PPO 裁剪。[损失实现](../opening_policy/objective.py)还提供沿原前缀计算的条件熵项、标量价值误差和全部解析梯度。纯强制拍只保留价值部分，贪心评估拒绝进入损失。
5. [批次核对](../opening_policy/batch.py)一次接收完整的预登记训练局表和独立分区的开局族。拒绝版本漂移、时钟断裂、重复局、未知局、来源不合、动作记录缺失及付费指令没有对应支付证据。对有自然结局的部分先按族等权，再按同族不同局等权，最后按每局唤醒数等权。同一局按一席计算。未决局保留在总数中，不发胜负标签。全部未决时无损失、无梯度。
6. 这些检查假设调度器提供可信的开局登记、行为来源、事件和终局。它们不能证明外部文件的来源、真实完局、合法迁移、正式训练资格或独立评估成绩。原有生产版的登记和历史复验协议不变。

## 开发接口

```python
from opening_policy.network import ActorCritic
from opening_policy.treasury import DIRECT
from opening_policy.bridge import Campaign
from opening_policy.batch import inspect_batch
from opening_policy.credit import CLOCK

frozen = ActorCritic.initial(seed=policy_seed, width=32)
controller = frozen.controller(
    rules, match=game.beat.match_id, generation=game.beat.generation,
    seat=seat, seed=game_seed, ttl=lease_ticks, save_ticks=reserve_ticks,
    exclusive=DIRECT,
)
driver = Campaign(game, {seat: controller})
# 经可信宿主按拍结算，完整登记结束原因和事件后，才可核对整批。
summary = inspect_batch(frozen, frozen, episodes, roster=training_matches,
                        held_out=held_out_families, schedule=CLOCK, exclusive=DIRECT)
```

示例中的 `game`、局表、轨迹和结束标签由外层提供。`DIRECT` 展示六域接管范围，不支持的建农田和续种不会由规则自动补齐。对照双方与批次核对须冻结相同的[逐域权限](campaign-control.md)。训练局表将对局 ID 映射到开局族。训练和独立开发必须预先分开。`CLOCK` 用 900 游戏秒半衰期进行研究，也可对同一批比较固定 λ 和整局回报。返回值是核对结果，不能覆盖模型或写出新检查点。生产训练若要使用，仍需版本登记、完整的可复核轨迹、优化器状态、断点和独立对照。

## 已经验证的范围

- [数值与数据测试](../tests/test_campaign_network.py)在 5 组参数各取一个非零坐标与两个向量方向，共 15 次中心差分。解析导数与数值差分绝对误差均在 2 × 10⁻⁸ 内。正、负优势均有应裁剪与不应裁剪的例子。
- [跨接口测试](../tests/whole_campaign_host.py)用固定观测驱动 7 次唤醒，网络直接选择动作，项目仲裁器接收请求，测试夹具返回回执。每拍旧策略复算比率均为 1，动作前价值逐拍匹配。使用假定的平局只检查公式。这个夹具不产生真实胜负。
- 对同一批人造数据，开局族 A 的两局权重分别为 1/4，族 B 的一局为 1/2。另一个未决族不产生梯度。总损失和梯度与逐局独立计算后按此比例加权一致。

在有 NumPy 和现有 SIM 定义的 BOT 根目录运行 `python3 -B -m unittest tests.test_campaign_network`。跨接口部分按[控制器版本与复核方式](campaign-control.md)运行。当前没有真实多域策略的泛化成绩，也没有部署到游戏。
