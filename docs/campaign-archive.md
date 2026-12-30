# 一次采集，多次复核

2026-12-29 · [原型代码](../opening_policy/archive.py) · [持续记忆](campaign-network.md) · [固定样例](../tests/test_campaign_archive.py) · [对照评估](campaign-comparison.md) · [普通局自动判定](campaign-ordinary.md)

**以一局一席的完整训练记录为单位保存证据。** 此处是新多域分支的存取接口。它不会启动对局、执行训练、保存模拟器世界、恢复未完局或为生产 PPO 发放训练资格。只读结果复核、更新参数和独立评估有不同的数据要求。把原策略的样本重算一遍，不能充当新策略采集的一批新数据。

## 能复用什么

- 使用 `Registration` 绑定预登记计划、对局、开局族、镜像、对手、随机流、引擎、规则、开局书、执行器、权限、观测版本、评估设置、截止拍、席位、模型、代际与独占域。文件名取登记摘要，调用方只提供已存在且受信任的目录。训练分区固定为 `train`，开发和独立结果走[不同的输入表](campaign-comparison.md)。
- 每次真实唤醒保存本席菜单及其语义字段、合法选择前缀、采样分布、随机种子、动作前价值、记忆、预留、分成员结果、压缩过的命令来源和支付证据。只用白名单数据类、不可变元组、基本数据类型和 JSON，不使用 pickle。`campaign-record-2` 的末行含结束类型、结束拍、真实唤醒数和[终局结算证据](campaign-terminal.md)。初次淘汰后引擎可继续推进而不再唤醒本席。旧记录由原版本复核。
- 发布前和恢复后分别按照原模型复算行为概率、价值、记忆、计时和采样种子，核对逐人结果与命令来源。缺少付费证据、动作被替换、模型不合、错误分区和中断数据不能作为完整训练记录发布。未决局可完整保留供检查，不能产生胜负标签或损失。失败与未完局由外层保留启动账本和原始错误。
- 在目标目录内写临时 gzip 文件，关闭并同步后以不覆盖既有目标的硬链接发布。若文件系统不支持硬链接则报错，不能改成覆盖旧文件。相同登记和内容重复发布只核对旧内容，不改原件。单行原始大小上限 16 MiB，全局展开后上限 512 MiB。当前上限只用于控制内存占用，真实长局尺寸和吞吐尚未测量。尚未验证断电后的文件系统持久性。

## 局后一次核对跨拍付款、退款和完工

[整局结算](../opening_policy/settlement.py)直接取已结束的同一局。普通采集不必每拍重复复制整局事件。首次接入时只使用从第 0 拍开始、初始队列为空、直到结束都有连续受控席位的记录。读档换代或途中换席需要另行设计。全程保持同一个 `Campaign`，外层在启动前登记开局族和策略，拿到宿主生成的实际局号后立即绑定本次尝试，随后才允许发出第一拍。以下片段仅对已经获得的记录工作。新的[普通 1v1 接口](campaign-ordinary.md)会对比原生结束记录和唯一终局事件，自动填入结局。采用它时不再单独调用下方的 `settle_after_play`。

```python
from opening_policy.archive import publish
from opening_policy.batch import Episode
from opening_policy.settlement import settle_after_play

# turns 按原始时间顺序保留每次 driver.step 返回的 (records, decisions)。
by_seat = settle_after_play(driver, turns)
episode = Episode(registration.fixture.family, "train", verified_target,
                  driver.game.beat.tick, by_seat[registration.conditions.seat])
seal = publish(folder, registration, behavior, episode)
```

1. 以结束时的局号、代际、时钟和每拍各席实际回执为准。只调用一次 [Session.referee_events](https://github.com/Halo103109/AOE2_sim/blob/4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb/sim/session/core.py#L157-L158)。逐席核对时刻、对象、命令、项目、目标、坐标与受理结果。该接口通过候选宿主内部的 `_session` 取会话。换宿主后先核对接口。
2. 沿用[原付款追踪器](../training/loop/trace.py)，把实际扣款关联到订单，把训练队列中的取消、完成和损失关联到原付款。出厂时科技可能已经改变兵种名，按生产者和队列位置跟踪。科技完成只给出席位和项目，需要唯一匹配的队首。地基另核对编号、所属席位与建筑种类。施工恢复时的 `finish` 不增加建造费用。
3. 输出新副本，仅补充付款及后续事件。原始记录、行为概率、记忆和动作不变。原账出现价格冲突、受理却无扣款、退款大于付款或收据与事件不符时，保留原始证据查因。仍在排队的工作没有完成标签。未决局不会因为生产有进展变成胜局。`verified_target` 仍由可信终局记录独立提供。
4. [固定输入复核](../tests/whole_settlement_host.py)使用与[仲裁测试](campaign-control.md)相同的候选依赖。两个反例曾把另一席的房屋或本席的磨坊误算成本席房屋完工，现均拒绝。另测同拍两项支出、两席同时研究、同建筑两笔订单只取消其中一笔、部分退款、错误序列和已付款样本读回。测试只用人工回执和人工事件，不代表已核实真实开局的支付。

此接口只在裁判侧调用。真实宿主仍需保留独立可复查的事件源。传入的记录本身不能证明来源真实或事件未被删减。整局事件导出与保存所有拍的峰值内存尚未测量。

## 中断后如何避免重复发局

`publish` 返回 `Seal`，包含登记摘要、未压缩的规范内容摘要和末尾统计。调用方要把它保存在独立的可信账本，并在发起对局前先登记尝试。`inventory` 接收已经登记的开局、原行为模型、独立摘要及所有尝试过的局号。它不替调用方发出任何新请求。

| 分类 | 条件 | 后续 |
| --- | --- | --- |
| `reusable` | 文件、摘要、登记及原策略复算都吻合 | 读原件直接复盘，无需再次采集 |
| `absent` | 没有文件、没有摘要、也没有登记过启动尝试 | 外层再检查预算和在途任务。该分类自身不构成启动许可 |
| `review` | 有文件没有摘要、曾启动但无记录、缺文件、校验失败或证据冲突 | 先对照原始账本和运行记录，不丢弃、不覆盖、不自动重跑 |

```python
from opening_policy.archive import inventory, publish, restore

seal = publish(folder, registration, behavior, episode)
# 外层独立保存 seal，并保留启动时已登记的 attempted。
saved = restore(folder, registration, behavior, expected=seal)
state = inventory(folder, registrations, behavior, seals=seals_by_match,
                  attempted=attempted)
```

调用方仍需核验实际对手、原始宿主回执、独立支付事件、脚本与终局来源。摘要只能确认与已有内容一致。归档没有世界状态、租约重建器、优化器进度或完整随机流快照，不能据此直接从中途继续推演。脚本局、普通对手、静态包和实机不得混用。

## 可复核证据

`python3 -B -m unittest tests.test_campaign_archive` 使用临时目录和人工记录。前馈及循环模型的样例都可原样读回，结局冲突保持原件不变。截断、冒名写令、缺失记录、未封存和启动后中断均能区分。在[逐席宿主对照](campaign-control.md)中，四人小队只有第 8 号成员被预设为拒绝，恢复后的分组仍能准确定位该成员。没有使用实际游戏数据。
