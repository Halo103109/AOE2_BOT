# 新版模拟器证据接入（仅审查，不训练）

BOT 继续使用原有 `sim` 子模块 `472b7a850337d50a9792ee9022a5e96c60543010`。本入口不改变子模块、既有训练器、旧归档、冻结配置、正式数据资格或实机候选。新版模拟器由专门的干净外部检出提供：

| 对象 | 固定身份 |
|---|---|
| AOE2_sim revision | `85603a49bb15dc2f064d8cf0ac08411e06da7a9e` |
| Git tree | `167ab36cd9734c74075b1faeb9fd6916911877da` |
| kernel fingerprint | `4b02ecdb6e7f39f1cac0aac1f2b7c097bc9765d3279b22abbb3c270cba2841a9` |
| public reference rules | `f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4` |
| 已执行历史摘要版本 | `played_history_version: 2` |

这些规则是 `research-1 (illustrative, uncalibrated)`，不代表实际游戏的联合转换档数值。不能将它们作为真实游戏标定或正式训练证据。

本入口仍只接受上表版本。训练计划和课程可以在 `engine` 字段写明更新的版本，沿用本文的 Git 检出检查，见[引擎版本](rl-siege-course.md#引擎版本)。

## 调用

准备上述精确提交的独立干净普通 Git clone；不要将它覆盖到 BOT 的旧子模块或正在开发的模拟器工作目录，也不要使用链接的 worktree、共享的对象库、稀疏检出或带自定义 Git 检查配置的仓库。输入和输出放在该独立检出以外。从 BOT 根目录执行：

```text
python -B -m training.loop.sim_evidence --engine ../AOE2_sim-evidence --request host-request.json
```

请求是由可信运行宿主独立填写的声明，不是模拟器导出的证明，不能从待审查的裁判文件反推并当作可信声明。示意（尖括号不是有效身份值，请用真实宿主独立提供的值替换；外部控制席逐一填写）：

```json
{
  "schema": "ab.loop.sim-evidence-request.v1",
  "salt": "<宿主固定的分区盐>",
  "fork": false,
  "items": [{
    "archive": "public-run.json",
    "evidence": "public-run-evidence",
    "family": "<宿主已登记的原开局族>",
    "origins": {
      "1": {
        "controller": "<宿主登记的真实64位十六进制控制器摘要>",
        "input": "seat-view",
        "assists": [],
        "approximations": [],
        "diagnostic": false
      }
    },
    "seat": 1,
    "tick": 4
  }]
}
```

目录必须包含原版模拟器 `tools.rl_training_eligibility export` 写出的 `referee.json` 和全部、仅有对应席位的 `inputs-seatN.json`。原会话文件和证据文件保持独立，路径相对于请求文件；不接受路径转向、未知文件或缺少宿主身份。宿主必须为每一个实际外部控制席声明来源（无外部席可明确提供空对象）。提供源声明不等于已证明真实控制器只读可见信息；辅助、近似、诊断、隐藏信息等由原引擎审查结果如实保留。宿主必须是有权接触双方裁判资料的可信主体。

旧版本导出的裁判文件如果缺失当前整数版本 2（包括无版本的旧历史摘要），必须以新固定提交从**原会话**重新导出，并用同一可信宿主声明完成逐份 `verify`。不能手填版本或用旧 `root`、`final_state` 推断新历史摘要；入口返回 `MISMATCH / evidence_reexport_required`，不产生观察探针。即使标记为版本 2，所有原字段及历史摘要也须完全匹配真实重放：

```text
python -E -S -B -m tools.rl_training_eligibility export --archive /path/to/original-session.json --family <trusted-family> --origins /path/to/trusted-origins.json --output /path/to/new-evidence
python -E -S -B -m tools.rl_training_eligibility verify --archive /path/to/original-session.json --family <trusted-family> --origins /path/to/trusted-origins.json --evidence /path/to/new-evidence
```

以上两条在独立新版模拟器根目录运行，输入及新输出目录均保持在该检出之外，不能覆盖旧档案。

### 从上一固定版本迁移

上一固定版本是 `33e75e8084586e9cab37a382c17103dd99fb2ec3`（kernel `d72dec4411354015562bd4bd03af41db8c8c96f787bdf1b48d99b5937100f535`），历史摘要同为版本 2，但内核指纹不同。它导出的证据在原内核上仍然 MATCH，本入口不再接受：

| 原会话 | 返回 | 处理 |
|---|---|---|
| 能在新内核完整重放 | `MISMATCH / evidence_reexport_required` | 用新版从原会话重新导出并 `verify`。双方席位输入文件逐字节不变，裁判文件只有 `engine` 和 `played_history` 不同 |
| 不能在新内核重放 | `MISMATCH / original_engine_required` | 保留原档，用录制它的版本读取。不改写旧档，不补造伤害来源 |

第二类包括配置了移动弹体或范围武器且已发生伤害的会话，新内核的 `damage` 事件多出 `splash` 字段。升级冲车的自动列阵在新内核开局位置不同，这类会话使用自定义规则和宿主工厂，本入口先以 `public_reference_rules_required` 拒绝。证据自称的内核只用来说明拒绝原因，不会因此放行；改写内核名并重新封存仍被拒绝。

一次最多审查32份会话。对同一父局的兄弟分叉，把各会话作为独立 item 提供，`fork: true`；各项 seat、tick 必须指向真实分歧的同一席位、同一拍。换边/镜像的同族开局可在 `fork: false` 的检查中一起比较，不将不同镜像的根冒充同父分叉。BOT 的原 `splits.check` 检查族、种子、比赛身份与保留种子，使用宿主提供的盐计算分区；不宣称已创建冻结日程、已通过既有分区门禁或已解封测试集。不要把本入口指向未授权的封存数据。

## 身份、观察和真实执行证据

1. 父进程在运行前后核对外部 Git commit、tree 和实际检出。每个 Git 检查都使用绝对路径的宿主 Git、`--no-replace-objects`、显式的 Git 目录及工作树（读取显式本仓配置文件时除外），隔离系统/个人 Git 配置，不继承 Git 选择仓库/对象/配置/检查的环境覆盖，也不触发缺失对象的远程补取。仅允许普通 clone 的本仓配置键；拒绝替换 refs（含打包的 refs）、外部对象库、共享或被转向的 Git 元数据以及未知配置。检查原 commit 和所有 tree 对象内容摘要，核对全部固定路径和文件内容（允许普通 UTF-8 文本 CRLF 换行），以及 index 与实际工作树；未知、被忽略、重定向、缺失文件或非普通 index 标志均拒绝。不会读取个人 Git 配置或修改 Git/系统设置。出现 BLOCKED 时请提供符合上述条件的独立普通 clone，而不是关闭检查。
2. 子进程使用同一 Python 的 `-I -S -B`，明确加载外部新版 `sim/tools` 和 BOT 自有 `training.loop`。不继承 `PYTHONPATH`，不碰旧 sim 导入路径，不在已核验的检出内产生缓存。再次检查真实内核指纹和参考规则指纹。
3. 使用该引擎真实重放原会话，并对每席输入、每拍裁判、收据、扣款/退款、终局和拒绝原因逐项调用 `verify`，family 和 origins 取宿主的外部声明。重新封存的 JSON 或修改后的校验摘要本身不能代替重放。
4. 在已经验证的记录中，按目标席位和真实决策拍重建实际 `sim.model.View`，核对席位、时钟和观察摘要。调用原 BOT `observation.frame(view, public_rules)`；这里没有 row、seat document、seed、family、match、root、裁判支付、其他席隐藏状态或未来结果参数。诊断报告只给出所选观察摘要、特征摘要和宽度。Python API 的 `Review.frames` 是单拍数值观察探针，与裁判 `Review.report` 分开；它使用原编码器的无历史默认参数，不是训练窗口、菜单或分片。对于相同的实际决策 View，改变录制身份或未来终局不得改变实际输入特征。
5. 原引擎分叉/归档集合审查与 BOT 的族隔离检查分别记录。内置场景的已执行历史身份（版本 2、`played_history`）由新版引擎完整重放给出，包含有效开局、实际联合帧、执行步幅、收据、事件及检查点；仅忽略未改变实际历史的调度默认值、未执行的最后控制分配及终局后未执行的请求步数。两个原始录制 checksum 或 `root` 不同，实际历史仍可能相同，集合须按引擎的 `match_duplicate` 拒绝。不同实际步幅/原始控制历史仍不合并。此摘要不会替代分叉的原始 `root`、`final_state`、共同祖先或决策身份，所有这些只在裁判侧出现。入口只采用固定版本的 `audit_set`、`compare_forks`，不自行重新分类或绕过拒绝；每对兄弟的实际扣款多重集须不同，后续可控制指令带须可核验为相同条件。即使两份单档 `verify` 都 MATCH，续打不同、等实际付款、等价录制、未决终局等仍可导致整组 REFUSED，且不返回任何特征。自然终局、到时计分、到时判和、普通超时、截断不混为一谈。所有原审查拒绝仍有记录；重放一致并不说明有训练资格。

CLI 默认只向 stdout 输出 **裁判级 JSON**，不写训练数据文件，不输出原始座位文档或特征向量。裁判报告含双方实际执行事实和结果，必须保管在授权的裁判侧，不能送入模型；不得上传私有输入或报告。精确复查只适用于可信宿主声明及可信、专用、无并发修改的 Git 检出，不是任意第三方恶意输入执行的安全沙箱或外部可信签名。

| 状态 | CLI 退出码 | 含义 |
|---|---:|---|
| MATCH | 0 | 逐局重放和所请求集合检查通过；各席审查仍可能拒绝 V/Q 或策略证据 |
| MISMATCH | 1 | 录制重放和提供的证据不一致 |
| INVALID | 2 | 档案/字段/选择不合法或不一致 |
| REFUSED | 3 | 逐局重放已核实，兄弟分叉、归属或集合检查拒绝 |
| BLOCKED | 3 | 可信声明、正确引擎或支持的输入等前置条件不足 |

任何结果都保持 `training_eligible: false`、`legal_menu: null`、`labels_generated: false`、`dataset_generated: false`。拒绝集合不返回观察探针。现有学习工作流不会自动读取本报告；正式接入必须另行核实冻结协议与样本资格，不能把已重放的裁判事实改写成不存在的合法动作集合、标签和训练样本。

`replay_verified` 专指所请求批次全部录制及提供的事实与可信固定版本重放一致。已经重放一致但缺少某个实际外部控制席的可信来源，或已重放一致但目标席位/决策拍不成立时，单记录报告也可以是 `true`，同时明确 BLOCKED 或 INVALID，绝不返回特征。

BOT 既有 `pool.build_id` 会纳入 `training/loop` 源文件，因此新代码版本的运行时指纹正常变化；旧冻结研究不应被悄悄重写或强行沿用。若未来确需开启一个新的正式实验，仍须用原有冻结与验收流程独立批准它，不能用本报告覆盖旧协议。

## 公开回归

Linux 从 BOT 根目录执行：

```sh
AOE2_SIM_EVIDENCE_ROOT=/path/to/pinned/AOE2_sim PYTHONPATH=tests:sim python -B -m unittest -v test_loop_sim_evidence
```

另有两份可选的旧公开检出，只用来生成对照，生产入口拒绝执行它们，未提供时跳过对应用例：

| 环境变量 | 精确提交 | 用途 |
|---|---|---|
| `AOE2_SIM_EVIDENCE_R3_ROOT` | `33e75e8084586e9cab37a382c17103dd99fb2ec3` | 由上一固定版本真实录制、导出和核验，再检查上表的迁移与拒绝 |
| `AOE2_SIM_EVIDENCE_LEGACY_ROOT` | `1a6055459985c6581eb00af166b3e605643bf37d` | 无历史版本号的更早导出，须从原会话重导 |

联合验收另需 CPU 版 Torch：

```sh
AOE2_SIM_EVIDENCE_ROOT=/path/to/pinned/AOE2_sim PYTHONPATH=tests:sim python -B -m unittest -v test_loop_sim_joint
```

它在固定引擎的独立进程里运行 BOT 原有的 Study、参考采集、合法菜单、分叉和分片流程，录制 32 局训练/开发小场景与 16 局校准小场景，再逐局核对引擎证据：终局、扣款、单席编码、分区和换边一致，未决分叉没有 Q 标签。随后用未经更新的合成检查点走完三网络 heads-in、发布、heads-out、导入、只读评估和策略诊断。开局是手工布置的，每个分区只有 4 个开局族，低于正式门槛 8 族，也没有合格教师，因此正式训练资格仍为 BLOCKED。这些结果不代表学习提升或实机表现。

时钟触发的探针在生产线都忙时，几个菜单动作可能发出相同订单，得到同一份录制。引擎按 `match_duplicate` 拒绝比较，BOT 也不再从中生成 Q 标签，见 [Q 的比较资格](rl-loop-runtime.md#q-的比较资格)。

同一规则另有专门回归，两组小场景在固定引擎上并行录制，需要 CPU 版 Torch，不拟合：

```sh
AOE2_SIM_EVIDENCE_ROOT=/path/to/pinned/AOE2_sim PYTHONPATH=tests:sim python -B -m unittest -v test_loop_q_comparison
```

付款归因和索引完整性各有一组回归。前者在两个引擎版本上实际建房、取消、完工和续种，并逐笔对照引擎自己的付款记录。后者用手写归档逐一检查各入口，不需要外部引擎：

```sh
AOE2_SIM_EVIDENCE_ROOT=/path/to/pinned/AOE2_sim PYTHONPATH=tests:sim python -B -m unittest -v test_loop_q_payments
PYTHONPATH=tests:sim python -B -m unittest -v test_loop_q_integrity
```

来源身份和三分区隔离的手写用例在 `test_loop_q_integrity` 的 `SourceTests`、`FinalTests`，跨机交接的在 `test_loop_handoff`。真实录制的对照在 `test_loop_q_comparison`：`PinnedEngineTests` 把 8 个有效对比族中一局的 `engine` 或 `salt` 改掉后重新封存，内存和分片都应拒绝。`PinnedPartitionTests` 另录训练、开发、测试各 2 局公开小场景，走完最终评估、挑战和发布复核。两个分区共用一个完整分叉终局的反例只能手写，因为引擎的录制编号绑定开局种子。

`test_loop_q_comparison` 重现 8 个开局族、16 组、48 条旧标签的反例，确认旧的数值门槛会接纳而现在拒绝，并把抽样的保留组和剔除动作交给引擎的 `compare_forks` 核对。

Windows PowerShell 将 `AOE2_SIM_EVIDENCE_ROOT` 设为同一精确版本外部检出目录，在 BOT 根目录运行 `py -3.11 -B -m unittest discover -s tests -p test_loop_sim_evidence.py`。未指定外部检出时这些真实回放测试跳过，不会尝试访问本机私有游戏文件或联网获取实际数据。

适配器测试使用新版公开小场景真实执行、保存和回放，覆盖扣款退款、未完工工地清场损失、订单拒绝、自然终局与未决时钟、同父分叉及换边、实际编码特征相等、旧证据重新导出边界、不同原始录制但等价已执行历史查重、真实不同步幅、外部续打不一致、等实际扣款多重集、篡改后重新封存、错误版本/席位/拍号/来源和族冲突。另有对 Git 固定版本和配置/环境拒绝策略的非破坏性单元测试，替换 refs 等负例只用 mock，不创建或调用替换对象。该适配器回归不需要 Torch、不拟合、不打开封存测试集或真实私有素材。真实 live-v1 联合转换档、正式 PER+XS 教师来源与整局、合法菜单及训练闭环的证据仍未核准或未验证。
