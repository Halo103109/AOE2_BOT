# 在 SIM 4628b3e 上独立研究 PPO

[公开登记](../pi_ppo_4628/registration.py) · [零拍对照](../pi_ppo_4628/probe.py) · [权重与协议桥接](../pi_ppo_4628/bridge.py) · [命令入口](../pi_ppo_4628/__main__.py)

**旧实验继续原样运行。** #218 首批 8 局、已有 π/V、Q/G 和旧研究各自保留生产时的引擎、BOT、目录、模型和复核命令。此入口只为后续实验登记。无需重采 832 局，不读历史 rollout、断点或封存数据。没有正式准入、冠军登记或部署。

## 公开检查

在 BOT 根目录使用已有环境。独立的 `plan` 给出登记、输入编码、奖励和开局编号。有 #218 时还列出实际 PPO 参数、验证规则和逐局配对。开发基点 `0041148` 尚未包含 `pi_ppo`，缺包时计划显示 `runtime.status=BLOCKED`，仍可做以下公开检查。

```bash
python3 -B -m pi_ppo_4628 plan --rounds 2 --device cuda --workers 2 --batch 128
python3 -B -m unittest discover -s tests -p test_pi_ppo_4628.py -v
python3 -B -m tests.pi_ppo_4628_fixture "$OLD_SOURCE" "$NEW_SOURCE"
python3 -B -m pi_ppo_4628 check --engine "$NEW_SIM" --profile "$PROFILE"
```

- 前两条无需 Torch 和 SIM。两项 #218 集成测试需要其 `pi_ppo` 包。可在已有 #218 源码上通过 `PYTHONPATH` 提供该包，已验证的接口提交为 `f1239c06b18c830d51351fa963433db0986ed9bc`。本目录独立于 `pi_ppo/`，避免改变旧归档的适配器摘要。
- 第三条在两个进程中分别加载可信的公开源码目录，各含对应版本的 `sim/`。测试专用 profile 从公开预设重建，必须命中原始内容和键序摘要。测试只检查实际加载内容，无 Git 准入和权重。
- 第四条及所有实际阶段要求 `NEW_SIM` 为精确提交的干净独立 Git 检出根，`PROFILE` 为[原序 siege-course-v4 目录](rl-open-migration.md)，含 `match.rules.json` 和 `combined.json`。先验提交、树、索引和文件，再验实际加载的内核、构建、规则、默认书、显式 profile、研究和零拍对照。源码导出、链接工作树、夹带构建产物、不同顺序或省略 profile 均无法通过。请使用 `-B`。

### 两版身份

| 项目 | #218 原版 | #220 新版 |
|---|---|---|
| SIM | `4f4f11335e6a52b9cc2819c3f1f46eacc21fa0fc` | `4628b3e0da2dc68bb1183a718f8b4e2dc964e8fb` |
| SIM tree | `5e22ac0b…` | `51eec5734c8fd0346bc2067a5deb95ed36f9a147` |
| kernel / build | `01390cbc…` / `fb9fba1f…` | `644f5213…` / `6d88e000…` |
| 引擎含 BOT loop 和 siege | `885b21a3…` | `ca3083c5…` |
| study / reference | `4365ab46…` / `65b7bcdb…` | `c7724436…` / `bd36e187…` |
| 协议 | `ab.pi-ppo.v1` | `ab.pi-ppo.4628b3e.v1` |

两版各自登记的规则 `f78108ff…` 与默认书 `22f95ae3…` 内容相同。为控制变量，新版仍用显式书 `8459d351…`，规则和书的合并原序摘要为 `bc715da2…`。在当前默认书上重套旧预设会多出 `economy.gather_access`，得到 `ed40e802…`，会改变村民资源分配路径，拒绝使用。完整摘要见 `plan`。

输入为席位可见态 `ab.loop.seat.v3`（`51cde92a…`）及 152 维历史向量，合法掩码固定 40 位（`79e1ffe4…`）。每个合法位置对应一行有序选项描述。仅开放原周期生产菜单，15 秒一次，保留攻城预留，不加战术、科研或其他指令。只从自然胜、平、负得到 +1、0、−1，时钟和计分截断均未决，无 PPO 行。保持 `terminal-signed-v1`、γ=1、λ=0.95。

### 共享环境验收范围

公开种子 2790000，`rule` 对两个模拟对手，零拍、不调用 `Session.step`。每个选项单独复制初始世界，经 `prepare` 和真实 `World.issue` 校验本席命令、回执和生产扣款。两版对照摘要均为 `1601d8c72bbb71aeb1148253c95a552377cdb66c2c367e43e8f1e1c6df169b15`。

| 对手 | 两席合法选项数 | 各选项累计接受命令 | 其中已扣款的生产线命令 |
|---|---|---|---|
| pressure | 8、3 | 125、47 | 5、2 |
| range-pressure | 8、8 | 125、125 | 5、5 |

各选项互相独立，数量不能相加为一局的生产量。该检查不覆盖同时竞争、后续补单、终局、整局回放、真实迁移、GPU 数值或战力。任一输入、菜单、回执或奖励对照漂移都会阻止后续运行。

**原生后端尚无此负载的加速证据。** 对照两版相差的 14 个提交，并检查 `sim/native/unified.py`、`sim/settlement.py` 与 BOT `Runner` 调用路径。当前使用 Governor、可见规则和网络，无 PER 宿主扫描。Rust AI 对内置控制器可选覆盖选址、劳力配额和选敌，其余核心、命令、战斗、经济和研究也需显式启用。这里核对六组上下文都未启用，使用 Python 路径，无需动态库。PER 吞吐不能外推到 PPO。若后续另立原生版本，需逐 worker 核对库身份、调用和回退、可见决策及执行一致性，再以相同负载配对计时。

## Dot 独立验收和运行

以下命令供有权使用原始 JSON 和 GPU 的 Dot 执行。使用包含 #218 接口并通过数值验收的 BOT 组合版本，保留相同 Torch、设备和配置。沿用 [#221 的同权重前向与更新验收](rl-pi-ppo.md)，原 CUDA 独立拟合诊断仍为 **FAIL**。若改变了冻结的 `training/loop` 构建，需另行复核登记。不要改摘要绕过检查。

```bash
args=(--engine "$NEW_SIM" --profile "$PROFILE" --result "$RESULT"
      --device cuda --workers 2 --batch 128)
python3 -B -m pi_ppo_4628 bind "${args[@]}"
python3 -B -m pi_ppo_4628 sample "${args[@]}" --out "$NEW_OUT" --rounds 1
python3 -B -m pi_ppo_4628 fit    "${args[@]}" --out "$NEW_OUT" --rounds 1
python3 -B -m pi_ppo_4628 audit  "${args[@]}" --out "$NEW_OUT" --rounds 1
python3 -B -m pi_ppo_4628 verify "${args[@]}" --out "$NEW_OUT" --rounds 1
```

1. `bind` 只读。由 [contract.accepted](../pi_match/contract.py) 核验 `RESULT` 原始文件、内外封印、88+32 的来源及开发验收和两模型身份。只把历史 warm π（`454984aa…`）的 actor、原词表和已验证为零的标量 critic 复制到新建结构化网络。未使用的 V/Q 头独立初始化，旧优化器不进入。保留 clone 谱系，在两组新版公开可见态上复算原、新策略分布和 critic。旧 reference 只作历史证据。新版行为摘要由实际导出确定，记录在 `config.warm`，连同 actor、词表、协议摘要交独立复核。预检不提前签发模型身份。
2. `NEW_OUT` 须在源码、输入、正式研究和所有既有研究归档之外，使用支持 Linux 目录锁及硬链接的独立新目录。建目录前逐级检查路径，遇到符号链接、独占锁、G 实验、Q/滚动存储、π/V 归档或未完成的发布标记就停止。恢复时只用原 PPO 根目录，协议摘要必须一致。每次重新核对登记和初始化，使用原 PPO 的不可变归档、逐帧验证、同策略分片检查和开发门槛。不接收 `--reuse-214`。旧卷、改签样本、协议或行为不合均拒绝。缺包、引擎不符、无可用设备、档案不符等返回 `BLOCKED`（3），证据不足或开发保护触发按原规则 hold（4），不自动降级。
3. `run` 可替代逐阶段执行，如 `python3 -B -m pi_ppo_4628 run "${args[@]}" --out "$NEW_OUT" --rounds 2`。轮数是累计尝试上限。每批 8 个新训练族、2 个独立开发族，从 2820000 起按新盐分配，严格小于 #218 起点 3211000。排除原公开预约、诊断、夹具和新 Study 元数据中的编号。仅构造 Study，无正式采集或解封。旧版已有归档请继续使用对应原生产者及原 SIM。
4. 只评审同一新版的 behavior / candidate 配对。两个对手各一新开局，正反各一对，共 8 局。分列胜负、自然平局、未决、经济、产兵、战损、命令和付款，复盘进攻、防守、合理撤退、再接战、消极不出兵和滥产。两个开发族仅供反馈。新旧版各自出报告，不能用跨版胜率差认定训练增益。

## 907202e 的 CUDA 归档跨 GPU 恢复

**覆盖范围**　公开夹具已覆盖两轮历史及第三轮接续。真实 A100 → L4、私有归档和实际训练未覆盖，目标设备复验由 Dot 完成。原协议只记录 `cuda`，无法从中证明源 GPU 型号。原生产环境的同设备恢复继续使用原命令，默认校验没有放宽。

### 最小公开验收

在仓库根目录复用现有 Python。无需安装 Torch、SIM 或读取真实输入。

```bash
python3 -B -m unittest discover -s tests -p 'test_pi_ppo_resume.py' -v
```

[数值夹具](../tests/test_pi_ppo_resume.py)用两个合法选项，原 logits 为零，候选第一项累加 `4, -4, x`，其中 `x = 2⁻⁸ + 2⁻²²`。每次相加后转 FP32。先加 `4 + x` 再减 4，和先抵消 ±4 再加 x，所得概率相差 `2⁻²⁴`。两次 `changed` 都是 1，`max_abs`、`mean_abs` 和按均匀分布计算的 `decision_kl` 字节不同。另一个两轮夹具替代设备前向、优化器和模拟器，给两项 KL 和概率施加受控微差，复现原生 `artifact digest mismatch`。

在 [907202e 的原生流程](../pi_ppo/cycle.py)中，`_fit` 把重算的整个 `policy_change` 放进摘要，`_review` 又保存它和 fit 摘要。即使 KL 已通过 [policy_change](../pi_ppo/update.py) 的容差检查，任一浮点字节差都足以改变 fit、review，继而改变下一轮 sample 的 `prior`。夹具只证明这种失配可以发生。实际失败字段尚未确认。

### Dot 在目标 GPU 上只读复验

1. 仅使用停写后逐文件 SHA 已独立核对的完整副本 `OUT`。保留原始档案与原始清单。取原 A100 可信运行报告的 `body.rounds[-1].review` 作为 `TIP`。也可从已由原清单确认的最后一轮 `dev/review.json.gz` 内取 `sha256`。这是内容封印，和压缩文件的 SHA 不同。缺少可信来源时停止，不从待查内容自行补签。
2. 沿用上文的 `NEW_SIM`、`PROFILE`、`RESULT` 和原 Torch 版本。下例按原配置填写 batch、workers，`--history` 固定为已完整复盘的历史轮数。保持专用输出目录、锁、硬链接与原生预算检查。

```bash
args=(--engine "$NEW_SIM" --profile "$PROFILE" --result "$RESULT" --out "$OUT"
      --device cuda --workers 2 --batch 128 --history 2 --review "$TIP")
python3 -B -m pi_ppo_resume verify "${args[@]}" --rounds 2
```

[恢复入口](../pi_ppo_resume/__main__.py)重做原登记、零拍对照和 bind。基线 `9842daf` 的 `pi_ppo` 指纹和原生产提交相同。两版 `pi_ppo_4628` 的差异仅在输出路径保护。读取端同时限定当前桥接指纹和原生产桥接指纹，使用当前路径保护，按原协议精确核对根标记。任何其他配置漂移都会失败。

- [历史核验](../pi_ppo_resume/cycle.py)只读原始样本、轨迹、每个 epoch 及保存回执、最终状态、AdamW、更新步数和曲线。原 fit 的策略统计保留原值，其他字段按检查点和复验决定逐项重建。开发局、回归、生产、hold 和决策照常复算。完整 fit 和 review 都要精确命中，最后一个受信 review 通过 fit、sample、prior 锚定前序，检查点另以 `prior_update` 串联。
- 每个已拟合轮次对同一批数据在目标 CUDA 设备分别前向初始和候选，保留合法菜单、完整行为概率、critic、有限梯度及 KL 停机检查。只有 `origin_kl`、`decision_kl`、`max_abs`、`mean_abs` 允许有限的 `math.isclose(abs_tol=1e-6, rel_tol=1e-5)` 差异。两份候选 KL 还必须各自吻合原曲线且停机判断相同。`positions`、逐局面严格超过 `1e-6` 后的整数 `changed` 必须精确相等。即便 1 变 2 也会拒绝。
- 保存标准输出，检查退出码和 `body.compatibility`。独立回执绑定源协议、读取端与复验代码、历史摘要、实际 CUDA 序号、型号、算力、可用时的 UUID 摘要和 Torch/CUDA 版本。逐轮查看 `body.compatibility.body.rounds[].recheck` 的 `saved`、`actual` 和 `delta`（复验减原值）。原报告的 `rounds` 继续展示历史值。退出 3 表示阻断，4 表示原规则 hold，均须保留现场。只读验证不会补档或写回。

### 验收通过后接续

仅供 Dot 获准继续新轮时使用。核实目标设备和回执后，令 `RECEIPT` 为上述输出的 `body.compatibility.sha256`。保持 `TIP` 和 `--history 2` 不变。

```bash
python3 -B -m pi_ppo_resume run    "${args[@]}" --rounds 3 --receipt "$RECEIPT"
python3 -B -m pi_ppo_resume verify "${args[@]}" --rounds 3 --receipt "$RECEIPT"
```

每次都重新核验前两轮和目标设备。首次接续在根目录另存不可变的 `pi-ppo-resume.json.gz`。第三轮样本协议绑定该回执，`prior` 保持第二轮原 review 摘要，优化器和模型从已通过的原检查点接续。新轮走原生严格流程。重复相同上限只核验已完整提交的轮次。已有后继却缺回执、设备或复验结果变化、旧档损坏均会阻断，不自动重建历史。不要将私有输出加入仓库。
