# 岸堡堵港五阶段二维观察室复盘导出

[导出工具](../tools/sim_coast_view.py) · [单元测试](../tests/test_sim_coast_view.py) · [连续海战基准](sim-coast-chain.md) · [二维观察室](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/viewer.md)

本工具将 [`tools/sim_coast_chain.py`](../tools/sim_coast_chain.py) 的五阶段连续海战基准直接接入现有 [`sim.viewer`](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/viewer/__init__.py) 离线 HTML 页面，仅使用仓库公开合成规则（`sim/reference.json`）与 Python 3.11+ 标准库，不新增前端，不依赖冻结私有数据、外部脚本、网络或浏览器。

> 所有单位参数与策略均为**离线研究代理（未经实机校准）**；导出页面仅用于复盘模拟过程，不代表实机平衡或强度结论。生成的 `.html` 属于本地离线产物，**不要提交到仓库**。

## 实现方式与边界

- **复用已有接口**：直接调用 `setup_world`、`build_policies`、`ChainReferee`（来自 `tools.sim_coast_chain`）以及 `viewer.frame`、`viewer.marked`、`viewer.save`（来自 `sim.viewer`），不改写模拟内核，也不改动观察室前端代码。
- **保留真实下令节奏**：按 `ChainConfig.interval_s` 与 `hz` 的原始控制节拍推进单 `World`；`--every N` 仅调节常规帧采样步幅，不影响控制周期。导出全过程的 `initial_checksum`、`final_checksum`、`trace_sha256` 与 `ChainReferee.summarize()` 摘要与标准 `run_chain()` 逐字段一致。
- **仅自研矢量渲染与独占写入**：HTML 由 `sim.viewer.render()` 与独占写入 生成（内置 SVG 地图/单位符号、`connect-src 'none'` 与脚本 SHA-256 CSP），并使用独占创建（`'x'`），目标 `.html` 已存在或后缀非 `.html` 时直接报错且不覆盖原文件。
- **单席隔离**：传入 `--seat <席位>` 时，仅录制该席视图，不写入裁判层、不生成额外裁判关键帧、不附带 `markers` 或 `winners`，`stop` 固定为 `"sample"`。

## 中文时间标记与可观察要素

裁判视角导出仅在**实际触发的仿真拍**写入中文时间标记；若触发拍落在常规采样之间，自动补采一帧仅含 `views["ref"]` 的关键帧（单席视角切换时由现有前端自动隐藏）。未触发的阶段（含反事实变体、提前截断无事件或仅封口尚未阻塞）不虚构标记，也不遗留无事件额外帧。同拍命中多项事件时自动合并标题与说明，满足 `sim.viewer.marked()` 的长度与递增校验。

| 阶段 | 中文标记 | 触发拍来源（与 `run_chain` 一致） | 观察室可见内容 |
|---|---|---|---|
| 1. `shore_lure` | `岸堡诱船开火` | `stages.shore_lure.start_s`（岸堡首次开火且造成伤害） | 城堡射界诱敌、先锋战船交火与 `战损`/`总损失` |
| 2. `channel_contest` | `舰队抢占航道` | `stages.channel_contest.start_s`（防守方至少两舰抵航道且独控） | 中部航道推进、双方 `兵力`/`战船` 趋势曲线 |
| 3. `port_blockade` | `泊位占满封港`、`完工排队阻塞` | `stages.port_blockade.start_s`（双泊位占满）与 `blockade.first_stall_s`（完工船被敌军占满泊位堵住，另列其他原因的等待时间） | 两艘战船占满天然港湾双泊位；点选主船坞可见 `排队中` 与右侧 `队列` 计数 |
| 4. `release_or_switch` | `主港解封放行` / `换口建备用坞`、`备用港首舰出港` | `release.first_sealed_release_s`、`release.alt_dock_built_s`、`release.first_alt_launch_s` | 喷火船破封放行滞留船，或村民在备用湾建成新船坞并出船 |
| 5. `shore_bombard` | `炮舰岸轰命中` | `stages.shore_bombard.start_s`（炮舰首次命中岸上目标且对建筑造成伤害） | 炮舰防区外岸轰、沿岸箭塔/民居掉血摧毁与统计页 `总损失` |

## 可复算小示例

以下命令在仓库根目录离线单进程运行，输出至未跟踪的本地目录（例如 `build/viewer/`），命令执行完毕会在标准输出打印可与 `tools.sim_coast_chain` 直接比对的 JSON 摘要：

```bash
# 1. 标准五阶段完整复盘（seed=41，每 2 秒常规帧 + 真实触发关键帧）
python3 -E -S -B -m tools.sim_coast_view --variant baseline --seed 41 --every 2 --output build/viewer/coast-baseline-41.html

# 2. 水平镜像复盘（地形与出发侧镜像，阶段触发拍与标记完全一致）
python3 -E -S -B -m tools.sim_coast_view --variant baseline --seed 41 --reverse --every 2 --output build/viewer/coast-baseline-41-mirror.html

# 3. 换口变体复盘（同时展示备用坞建成、备用港出船与主港解封）
python3 -E -S -B -m tools.sim_coast_view --variant port_switch --seed 41 --every 2 --output build/viewer/coast-switch-41.html

# 4. 提前截断无事件示例（2 秒内无阶段触发：0 标记、无额外关键帧）
python3 -E -S -B -m tools.sim_coast_view --variant baseline --seed 41 --limit-s 2 --output build/viewer/coast-empty-41.html

# 5. 单席隔离导出（仅席位 2，无裁判层/标记，默认打开统计页）
python3 -E -S -B -m tools.sim_coast_view --variant baseline --seed 41 --seat 2 --every 2 --stats --output build/viewer/coast-seat2-41.html
```

以上 5 组小示例在本机 `sim/reference.json`（指纹 `f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4`）下的实测摘要：

| 示例 | 帧数 | 标记数 | 末拍 | 触发阶段数 | `initial_checksum` 前 12 位 | `final_checksum` 前 12 位 | `trace_sha256` 前 12 位 | HTML 字节 |
|---|---:|---:|---:|---:|---|---|---|---:|
| `baseline` (`seed=41`, `every=2`) | 130 | 6 | 1000 | 5 | `b5f07256bc84` | `6aa051599a23` | `4f85713e7221` | 1,672,423 |
| `baseline` 镜像 (`--reverse`, `every=2`) | 130 | 6 | 1000 | 5 | `164e930d2f22` | `b3de8750daf7` | `25c6bd4ed426` | 1,673,791 |
| `port_switch` (`seed=41`, `every=2`) | 129 | 8 | 1000 | 5 | `b5f07256bc84` | `f4d66ebf930c` | `cf127623032c` | 1,768,387 |
| 提前截断 (`--limit-s 2`) | 3 | 0 | 8 | 0 | `6f7a0ebca707` | `14a14006011a` | `14e59ecb97d8` | 100,576 |
| 单席隔离 (`--seat 2`, `every=2`, `--stats`) | 126 | 0 | 1000 | 5 | `b5f07256bc84` | `6aa051599a23` | `4f85713e7221` | 471,093 |

## 本地验证

```bash
# 观察室专项测试（对比 run_chain 初末与事件、反事实、镜像、截断无事件、单席隔离、独占写入）
python3 -E -S -B -m unittest tests.test_sim_coast_view -v

# 既有连续海战与观察室回归单测
python3 -E -S -B -m unittest tests.test_sim_coast_chain -v
python3 -E -S -B -m unittest sim.tests.test_viewer -v
```

## 已知局限

- 仅覆盖 `tools/sim_coast_chain.py` 的 6 种公开合成变体与 `sim.viewer.v1` 既有统计维度（兵力、战船、采集、战损、总损失、队列等）；未在前端新增自定义泊位高亮图层或独立统计表，封港泊位占用与完工队列通过点击主船坞与对应时间标记核查。
- 若启用极小 `--interval-s` 与过长 `--limit-s` 导致帧数据超过 `sim.viewer.MAX_BYTES`（64 MiB），导出会按既有上限拒绝并提示调大 `--every` 或缩短时长。
