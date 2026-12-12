# HarnessSUPER

私有研究原型 · 在同一次代码优化任务中，执行团队可以请求支援，研究团队可以试改工作流，运行时负责对照、继承和回滚。

[英文论文 · 主稿](paper/HarnessSUPER.pdf) · [上层策略演进](research/reports/evolution.html) · [四分支归因](research/reports/cross.html) · [框架与运行说明](research/meta-evolution.md)

[真实 CPU 轨迹](research/reports/cpu.html) · [H200 归档中的机制采用](research/reports/gate-up.html) · [单行修改记录](research/reports/point.html) · [搜索与整队切换记录](research/reports/switch.html) · [早期中文稿存档](paper/HarnessSUPER.zh.pdf)

![研究层审批变更，工作层执行，评测器与账本独立](paper/figures/overview.svg)

## 从这里运行

Linux / WSL，Python 3.11+，CPU 内核需要 GCC。默认路径只用标准库，不读密钥，不调用模型，不联网。每次新运行指定空目录。

```bash
python3 -m harness_super run runs/first --task cpu --panel auto --calls 36
python3 -m harness_super inspect runs/first
python3 -m harness_super.report runs/first
python3 -m harness_super export runs/first --kind learn
```

用浏览器打开本地的 `runs/first/report.html`。可展开干预查看两个版本、实际差异、各臂曲线、失败原因和源码。原始证据保存在 `journal.sqlite`，终局数据在 `result.json`。CPU 上通过复核后保存 `best.c`。入选候选若变慢，报告保留真实降幅，交付文件退回初始实现。若终验不通过则标记 incomplete，不导出通过标识。

| 任务 | 生成与验收 | 使用范围 |
|---|---|---|
| `cpu` | 参数生成 C GEMM，GCC 编译，FP64 参考值、尾块、非有限值检查，九组计时 | 单线程、热缓存，80×128×96 |
| `triton` | CUDA 上 Triton FP32 GEMM，搜索 tile、warps、stages，FP64 对照及 CUDA Event | 需兼容的 PyTorch、Triton 和 NVIDIA GPU。本机未实测 |
| `archive` | 为 M=8、128、1024 分别选择已准入源码，查表计算几何平均时延，导出分派清单 | 读取私有 H200 账本，不重跑 GPU。回放起点是最早合格实现 |
| `sql` | 生成 SQLite 半连接查询，用独立 Python 集合算法核验全部结果 | 32 种代码与索引路径，计时含完整读取，不含建库建索引 |

```bash
python3 -m harness_super run runs/replay --task archive --archive ../baseline/experiment --seed 11
python3 -m harness_super run runs/query --task sql --start greedy
python3 -m harness_super run runs/device --task triton --gpu-s 180 --wall-s 300
```

## 两种修改怎样生效

不传 `--agenda` 时由上层自主决定。传入实验清单后，只在 `at` 指定的常规搜索步数到达时提出该编辑，仍须经过授权、预算和效果检查。未到达的条目保存在结果的 `unreached`。清单可省略 base，此时运行时在提案时绑定当前版本。单点修改必须提供旧值或原行。预设、整图和搜索替换也会计算实际字段差异。

```bash
# 在 lab 的评分函数第 2 行试改新颖性权重，只开放排序函数
python3 -m harness_super run runs/line --task sql --start lab --calls 28 \
    --edits point --grants evolution --agenda examples/point.json

# 在同一任务中试验 MCTS 换成模拟退火，再试验整队替换
python3 -m harness_super run runs/switches --task cpu --start mcts --calls 58 \
    --edits swap --agenda examples/switch.json

# 让团队自主选，只允许修改搜索与记忆，另加载一条研究资产
python3 -m harness_super run runs/open --task sql --start greedy --panel auto \
    --recipes examples/recipes.json --grants search memory

python3 -m harness_super preset lab
python3 -m harness_super studies
```

| 可授权范围 | 运行时实际读写的内容 |
|---|---|
| `team` | 增删提议节点。新增节点涉及的其他字段也要授权 |
| `topology` | 每个节点读取哪个上游草案，-1 表示从当前最优解出发。禁止环 |
| `schedule` | 节点的提议次数，每节点 1–16 个，模型和 TPE 限 1 个 |
| `search` | 局部变异、随机、领域先验、重组、贪心、退火、UCT、Optuna TPE、模型或已注册插件 |
| `memory` | 决策窗口 2–512，保留最优锚点。全局账本不被删改 |
| `feedback` | 模型提示、失败后重提、撤回一个参数或复查 |
| `evolution` | 合成交互项、受限算术表达式、带原行校验的 Python 评分函数 |
| `evaluation` | 工作者内部的中位数或噪声惩罚估计。外部正确性、采样与验收不可写 |

`--edits both` 为默认。省略 `--grants` 开放表内范围，显式空列表冻结修改。受限函数只能读取数字特征和任务参数，支持有界算术、赋值与条件分支。解释器检查每条路径，拒绝循环、导入和任意调用。模型不能指定可执行文件或导入新模块。程序上限为 6 个节点和每节点一条入边。所有批准的版本都有内容指纹、回退目标和原始证据。

## 谁决定是否改

- `--panel council` 是默认配置。[诊断与领域模块](harness_super/council.py)读取工作层请求、覆盖率与失败证据，设计者构造候选团队和评分代码，审计者检查无效实验及重复失败。[研究团队](harness_super/meta.py)将过去结果按症状加权，通过 Beta 抽样与经验均值给候选排序，让继续优化参与比较。候选收益是启发式估计。
- `--panel solo` 用一个提议者。提供模型时由它生成方案，无模型时只提领域先验。`--panel auto` 根据近期确认、移交与失败记录抽样选择组织方式。上层可改变出场团队、介入节奏、评估步数与重复数。可信运行时不参与自我修改。
- `--mode adaptive` 在同一检查点比较原机制、新机制、只移交新首步后继续原机制。新机制须同时胜过两个参照才能试用。复核从新检查点出发，各走三步。失败撤回机制，保留先前继承的有效历史。继承固定取第一次重复，不挑最好的种子。`--mode pair` 去掉移交臂。`--mode fixed` 只执行初始工作流。
- `--mode cross` 再把原机制的首个候选交给新机制，检查新机制能否从两种起点继续取得进展。两个首步各实测一次，每次重复消耗 `4h−2` 次评估。[四分支公式和反例](research/crossover.md)描述这一额外检验会错过哪些改动。
- [实验规则](harness_super/trials.py)用平均对数进展或终点差。阈值、正向重复多数、终点退化、有效性和相同提案序列均会影响结果。局部效果只适用于该起点。延迟复核仅覆盖下一段，尚不能证明长期收益。

## 研究团队怎样改进自己

上层也有独立的[可执行策略](harness_super/research_policy.py)。它能改团队路由、停滞触发条件、覆盖检查、冷却时间、成本权重、试验步数上限及提案排序代码。下层授权、任务验收、资源计数和上层晋级标准由运行时控制。下面的例子只需要 SQLite 和 Python。

```bash
python3 -m harness_super research-policy
python3 -m harness_super run runs/source --task sql --mode cross --calls 36
python3 -m harness_super evolve-meta runs/lab --task sql --mode cross --experience runs/source \
    --screen 1 --holdout 2 --calls 28 --generations 2 --budget 590
python3 -m harness_super.audit_meta runs/lab
python3 -m harness_super.meta_report runs/lab
python3 -m harness_super run runs/use --task sql --mode cross --policy runs/lab/policy.json
```

每一代提出两种方案，分别修改介入时机和资源分配。筛选阶段选出一个，再用独立搜索种子比较它、现任策略和从不干预的工作流。必须同时战胜两个参照才能晋级。失败时保留原策略，下一代可以根据旧决策反推一个只改成本权重的实验。`--experience` 读取兼容日志中的干预结果，`--policy` 加载上层规则。两者可以分别使用。重复相同的 `evolve-meta` 命令可复用已完成的分支，改变设计请换目录。

上例的 590 次仅包含两代筛选与验证及其公共前缀。来源任务和最后的复用各自计费。当前上层演进离线运行，使用程序化团队，只对总评估次数设硬上限。留出种子仍使用同一任务和硬件。参见[一次零调用的决策回放](research/reports/replay.json)和[两代完整报告](research/reports/evolution.html)。

## 延续和扩展

```bash
# 断电或中断后恢复原预算。已完成时只重新导出
python3 -m harness_super resume runs/first
# 从检查点继承任务、工作策略和历史，另开预算。上层规则另用 --policy 指定
python3 -m harness_super run runs/branch --fork runs/first --calls 24
# 重启任务，仅带上层经验，不带候选代码或终验成绩
python3 -m harness_super run runs/next --learn runs/first --seed 23 --calls 36
# 显式注册一个新的可信策略并用于 SQL
python3 -m examples.plug_in --out runs/custom
```

续跑须匹配任务、引擎、环境与插件版本。归档任务需再给 `--archive`。分叉只接受已结算的检查点。以 [Task 协议](harness_super/contracts.py)接新任务，调用 `run(task, directory, Options(...))`。第三方优化器可通过 [注册接口](harness_super/plugins.py)把历史映射到下一提案。注册的是受信任进程内代码，须由维护者审核。当前未集成完整 ForgeKernel 或 Claude Code，适配外部工具时应将它们的私有状态、子调用和实际资源开销纳入日志。

[研究卡片](harness_super/assets/studies.json)记录出处与边界，[配方](harness_super/assets/recipes.json)绑定可执行机制、信念和假设。按 [示例](examples/recipes.json)用数据文件新增卡片及提案，可限制适用任务、症状和最少记录数。论文经验需要通过本地比较，来源本身不赋予上线权限。

### 可选模型与费用

默认模型调用数为零。独立模型服务只能通过本机 127.0.0.1 的 `/v1/chat/completions` 提供结构化 JSON，需确认服务自身不会转发数据。按 [示例](examples/model.json)填写本地模型、端口和每百万输入输出 token 单价。示例单价为零。工作、设计、复审分别可用不同配置。只提供工作模型时，设计者复用它。复审者可否决提案，不能绕过比较。

```bash
python3 -m harness_super run runs/model --task cpu --start model --tokens 60000 \
    --model examples/model.json --designer-model examples/model.json \
    --critic-model examples/model.json --dollars 2 --calls 36
```

`--calls` 硬计数包含初始、无效、分支和两次终验。模型调用前保守预留，用响应 usage 结算，缺失则按预留计。预算不足时放弃调用，受影响的工作分支不能作为胜负证据。GPU 和墙钟上限在动作间检查，单次动作可能越限，见 `overruns`。异常断电时未完成动作的墙钟与 GPU 时间可能缺失。模型单价、总时长和卡时分别记录，未折算成统一费用。

## 验证与研究材料

```bash
python3 -m unittest discover -v
# 当前工作区的 .venv 已装可选依赖。新环境可用 python3 -m venv .venv
.venv/bin/python -m pip install -e '.[search,paper,dev]'
.venv/bin/python -m unittest discover -v
.venv/bin/harness-super run runs/tpe --task sql --mode fixed --start tpe --allow-tpe
.venv/bin/python paper/build.py --audit runs/pilot
python3 paper/evolution_figure.py --audit runs/v2-final-meta
```

[实验结果及已知限制](research/handoff.md) · [公开工作和源码核对](research/evidence.md) · [Humming 口径](research/humming.md) · [分节提纲和主张对照](paper/outline.md) · [阅读笔记](paper/reading.md) · [论文源稿](paper/main.typ)

先导实验对应本地提交 `aa9a975`，前一版修改权限与搜索器对应 `553aae6`。旧日志可以查看，跨引擎版本不能直接续跑。英文稿附录 A 单独记录四分支与上层演进的工程验证。要在最新引擎重跑先导配置，可执行 `python3 -m experiments.pilot --out runs/recheck --archive ../baseline/experiment`。各次运行独立，时间测量会变动。只重建英文稿使用 `.venv/bin/python paper/build.py`。归档、报告和所有研究结果均限本地使用。
