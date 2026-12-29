# V0.1 城堡诊断的 G 适用域与增量研究

黑暗时代、200 人口的陆图使用[独立标准域入口](rl-standard-land-g.md)。两种归档不互认。

接续 [四网原型](rl-four-net.md) 的提交 `3ade7513536a49106a54ab4badd01928eec41f37`。这里有两条独立路径。原课程仍只认 #239 登记的联合原件。新研究用独立的 `ab.four-net.g-study.v1`，只在 SIM V4 城堡场景研究一个确定的有序对手组合。没有标准陆图、实机、课程晋级、冠军、部署、动作或奖励接口。

## 原课程何时停止

* `evaluate` 及有最终报告的 `verify` 在回放训练父局前即可检查已知的外部脚本版本和候选的 network 类型。此时尚未读到经过原生复核的候选。旧词表只有内置类型时，返回 `BLOCKED`，退出 3。原因如 `G unsupported before dispatch: 1/official/controller.type, ...`。顺序为席位、参与者和未支持字段。
* 进入 [curriculum.evaluate](../four_net/curriculum.py) 后，先核对整个实际参与池与登记、脚本 binding、候选权重和策略配置，再检查整张测试表。按 [replay.controller_version](../training/referee_data/replay.py) 计算版本，包含策略、权重或宿主摘要及权限配置。greedy 和采样版不同。缺词、版本变化、代理、校准阻断均在创建新测试归档和派局前停止。若仅候选的确切版本未知，可能先有旧父局的只读复核。调用方若已持有候选，可直接先用 `referee.preflight(g.spec, actors.entries, p["jobs"]["test"])` 离线检查。
* 这一步只判断开局前可知的身份。原 [predict_frames](../four_net/referee.py) 仍逐帧执行完整上下文检查。未见类别保留原因与空概率，数值越界单列。前缀损失和 ECE 只属于原域。原 `--pi-only-research`、V 专项研究及未要求新对局 G 的阶段保持独立，不能凭单头结果晋级。

## 公开软件验证

在仓库根目录用已有的 NumPy、CPU Torch 运行。缺少可选依赖时检查 unittest 的 skipped 数。无需 SIM、游戏、脚本、模型文件或训练。

```bash
PYTHONPATH=tests CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B -m unittest -v tests.test_four_net_g
```

[夹具](../tests/test_four_net_g.py) 用手写双席帧、终局和支付回执、未训练网络及人工构造的检查点。测试覆盖零派局、实际 CPU 前向、趋势复算、登记和分区、回执错配、断点和冻结、温度与模型摘要。另有一次合成 CPU AdamW 更新及恢复检查。人工构造的摘要只用于测试读者，不能用于真实登记。通过这些测试不能说明训练有效、真实可恢复、宿主与实机等价或新域已校准。

## 事先登记

以下步骤供 Dot 在另行授权的环境执行。所有输入、输出目录与验收摘要各自保存在项目外。先固定干净的 BOT 版本、原序规则和开局书、SIM `4f4f113`、真实控制器、预算和未用 cohort。只有外部独立验收账本能确认签发来源、种子未复用和实际预算。命令成功只表明软件检查通过。

把下列结构写入 `$CFG`。尖括号须替换为独立核准的 SHA-256。数字仅展示最小软件规模，不代表获准采集或建议的样本数。

```json
{
  "candidate": "<冻结候选模型摘要>",
  "opponent": "official",
  "binding": "<inspect 产生且经核准的宿主 binding>",
  "host": "<独验宿主回执 body 的摘要>",
  "cohort": 0,
  "families": {"train": 2, "dev": 2, "calibration": 2, "test": 2},
  "fit": {"epochs": 1, "batch": 128, "seed": 17},
  "transfer": null
}
```

* 一个研究只登记一个对手。脚本为 `official`、`immortal` 或 `rehoboam`，沿用原版的独验宿主要求。历史网络用 `history`、`binding` 填冻结模型摘要、`host` 填 null。两席不能用相同摘要。换候选、宿主、脚本版本或策略均需新登记。两席均用真实控制器，对手为 1 号，候选为 2 号，一族两种出生朝向。
* cohort 为 0–9，每个有独立的一万种子区间，首个从 3000000 开始。四分区各 2–256 族，按原生 family 和 salt 分配。开放预算为训练、开发和校准族之和的两倍，独立测试另计测试族数的两倍。每局至多 5400 模拟秒。上述例子是 12 局开放、4 局独测。镜像与所有帧同族，禁止看到结果再补局或替换失败。
* 可选迁移只接受原 V4 的已核验 history G。`transfer` 填 `{"g":["<报告摘要>","<模型摘要>"],"calibration":"<旧校准前缀摘要>"}`。从 check 开始另传 `--source-paths "$PATHS"`，文件为含 `study`、`g_run`、`g_cache` 直接路径的 JSON。原读者复核历史证据和模型。只迁移共享编码器第二层、空间卷积和输出层。新输入层、词表、尺度、AdamW 状态和温度均重新建立。旧研究的开发分、校准帧和测试局不计新域覆盖。
* 已有本入口产出的兼容开放证据时，可在预先批准的扩展登记中增加 `"reuse":{"registration":"<旧登记摘要>","evidence":"<旧开放索引摘要>"}`。同一 cohort，必须保留所有原开放作业、身份、分区和朝向，仅新增预先批准的位置。独测保持封存，已经用过的测试族不能再次用于独立结论。无须重采原研究的 832 局。

```bash
python3 -B -m four_net.g_study register --config "$CFG"
```

输出为 `{body,sha256}`。独立留存并复核 `body.registration` 为 `$REG`，查阅 `body.plan` 中的双方版本、程序来源、每局开局、代码和预算。登记不创建研究、打开档案或启动仿真。

## 另行授权的采集

[采集 API](../four_net/g_data.py) 只接收已绑定的内存参与池。沿用四网 `runtime.bind` 得到的 `ex.study` 和独验的 `ex.hosts`，也可由同一宿主用 `pi_ppo.plan.load` 和 `opponents.bind` 构造。冻结候选必须从已复核的归档取得。在 Linux 宿主的 `if __name__ == "__main__"` 内调用，避免 spawn 子进程再次执行入口。示例的 `candidate`、`history` 是宿主核验后的模型对象，`hosts` 是按名称索引的已批准宿主。路径使用 pathlib.Path。

```python
from four_net import evidence, g_data, opponents
from four_net.g_study import Study

name = cfg["opponent"]
models = {"candidate": candidate}
if name == "history":
    models["history"] = history
actors = opponents.participants(study, models, {} if name == "history" else {name: hosts[name]})
actors.models = {key: evidence.Policy(value) for key, value in actors.models.items()}
open_pin = g_data.collect_open(cfg, reg, open_dir, actors, study, workers=1, input_roots=paths)
```

`paths` 是用户声明的全部输入根，可传路径列表或映射。Study 和 collect_test 也接受 `input_roots`。已加载 SIM 树和实际脚本工厂路径自动受保护。禁止在已有 G 归档中嵌套新的 G 或 PPO 输出。

有 `reuse` 时，给最后一行另传 `reuse=(old_cfg, old_open_dir)`。新目录按原摘要导入旧开放证据，旧目录保持只读。中断后沿用相同参数和目录，已有完整作业重新读取，只有未完成位置会派发。任一失败回执阻断。采集调用原 `collect.dispatch` 和 `collect.play`，保留资源守卫、真实脚本确认和全局 Tap。作业 stage 为 independent 以开启 Tap，分区由 Runner 按真实开局计算。没有 PPO 任务、抽样或 G 参数传入 worker。使用同一登记的已有整批开放证据时，直接进入 check。

原始证据需另行验收，`$OPEN_PIN` 是独立核准的 `open_pin`。读者重查每一局的作业、原序 profile、控制器、tape、终局、执行和帧摘要。对照真实步边界，复算两席相对量、60/300/600 秒变化与掩码，核对地形和网格。只取开局及终局前整分钟，不插值，不补缺帧。缺可复算锚点阻断。验收摘要绑定文件内容，离线检查不会重新跑 SIM，不能鉴别整套连同验收摘要一起伪造的证据。

## 开放研究、恢复和冻结

```bash
common=(--config "$CFG" --registration "$REG" --samples "$OPEN" --evidence "$OPEN_PIN")
python3 -B -m four_net.g_study check "${common[@]}"
python3 -B -m four_net.g_study step "${common[@]}" --run "$RUN" --tip "$TIP"
python3 -B -m four_net.g_study resume "${common[@]}" --run "$RUN" --tip "$TIP"
python3 -B -m four_net.g_study freeze "${common[@]}" --run "$RUN" --tip "$TIP"
python3 -B -m four_net.g_study load "${common[@]}" --run "$RUN" --frozen "$FROZEN"
```

1. check 只读开放档。首个 `TIP` 取独立留存的 `body.run`。词表和尺度只来自自然结束的训练族。每类至少两个支持族，拒绝未知身份。使用原 V4 白名单、共享网络、两席状态与历史，排除绝对坐标。每个分区须有可判胜负的自然局及三窗双席有效历史。超时和积分结局保留在覆盖统计中，不进自然三分类。
2. 每次 step 只发布一个 epoch。每步独立留存 `body.tip`，下次以它继续。CPU 单线程、固定种子、宽度 8、AdamW、按族等权，在登记的 1–100 个 epoch 和 1–256 batch 内运行。只有训练分区进梯度。resume 只读核验连续链、步数、损失、参数变化、AdamW 矩与权重回读，不增加更新。缺步、错误 tip、设备环境或输入变化应停止检查。用独立空目录和支持硬链接、文件锁的文件系统。
3. freeze 要求预算用完。只在 calibration 求温度，拒绝边界温度或损失恶化。固定后在 dev 报告逐类可靠性、Brier、对数损失、相对训练先验的整族 bootstrap 差值和限制项。保存 `body.frozen` 为 `$FROZEN`。冻结后禁止继续 step。load 重新核对完整链及冻结包，复算温度和开发报告，恢复只读模型。旧联合读者不会把它当作旧 G。
4. 另获独测许可后，宿主重建 `run = Study(cfg, reg, open_dir, open_pin, source_paths=source_paths)`，无迁移时 `source_paths=None`。调用 `test_pin = run.collect_test(run_dir, frozen, test_dir, actors, study, workers=1)`。该入口在派局前验证冻结和身份。新目录与冻结摘要绑定。独立核准测试索引后再执行下列命令。

```bash
python3 -B -m four_net.g_study test "${common[@]}" --run "$RUN" --frozen "$FROZEN" \
  --test-samples "$TEST" --test-evidence "$TEST_PIN"
```

输出逐帧 1 号席胜、自然平、负概率和支持状态，按族等权评分。测试标签只在盲前向后合入。原 [正式计划](../training/referee_value/plan-v2.json) 的最低训练/开发/校准/测试族数 100/40/40/40、最低支持 0.9、最高未决占比与 ECE 各 0.1 保留在结果中。不足或未优于先验记入 hold。研究允许小样本跑通软件，任何分数均无正式资格，单次拟合不能替代多种子复验。退出 0 只表示该操作完成，参数错误为 2，阻断为 3。真实增益、资源用量、断点续训一致性、校准稳定性和跨对手外推均待 Dot 独验。
