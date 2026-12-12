# 论文阅读记录

**核心疑问**　一次换策略带来的收益，多少能通过把首份代码交给原团队保留下来？只有两条完整轨迹时，后续仍然领先也可能由起点差异造成。下表按这个问题组织十二篇已发表会议论文。中栏根据正式全文的实验、讨论和局限归纳，右栏是对本项目的推论。[写作样本与结构笔记](templates/README.md)另列。

## 已发表论文

| 论文、会议 | 文中可定位的证据与边界 | 研究缺口或应做的控制 |
|---|---|---|
| [MI-SMBO](https://cdn.aaai.org/ojs/9354/9354-13-12882-1-2-20201228.pdf) · AAAI 2015 | 算法 2 只替换初始化数据，随后调用原优化器。图 2 的 CASH 实验中，到 50 次评估仍有排名优势。图 5–6 的低维情形收益更偏向小预算。 | 初始化就能造成持久差距。应在同等剩余预算下，给两种后续策略同一份首个候选。 |
| [DACBench](https://www.ijcai.org/proceedings/2021/230) · IJCAI 2021 | §5.3–5.5 区分随机性、实例差异和动态调整的价值。图 5 的 Luby 与 SGD-DL 对动态调节的敏感性不同。 | 固定策略要包括强先验。相对随机策略获胜不足以证明干预有必要。 |
| [BOHB](https://proceedings.mlr.press/v80/falkner18a/falkner18a.pdf) · ICML 2018 | §4 用模型选候选，再分配逐级增大的评估预算。§6 把用户设错预算列为后续问题。 | 在独立子样本上追踪短程淘汰者，估算错过长期收益的比例及复验成本。 |
| [Learning to Optimize Tensor Programs](https://proceedings.neurips.cc/paper/2018/file/8b5700012be65c9da25f49408d959ca0-Paper.pdf) · NeurIPS 2018 | §4、§6.2 和图 8 比较代价模型迁移与从头学习，讨论表示方式与源目标任务距离。 | 迁移模型、参数和可执行代码是不同处理。首个候选移交时不能顺带复制新策略的私有学习状态。 |
| [Ansor](https://www.usenix.org/system/files/osdi20-zheng.pdf) · OSDI 2020 | §7.4 表 3 并列搜索测量数与墙钟时间。§9 说明静态形状和稠密算子的限制。 | 评估数相同仍可能有编译和调度成本差。报告时间与评估数，并限定形状外推。 |
| [Automated Design of Agentic Systems](https://proceedings.iclr.cc/paper_files/paper/2025/file/36b7acf6f6010652b3f2a433774a66fe-Paper-Conference.pdf) · ICLR 2025 | §3 迭代积累候选代码与评分。§6 讨论执行风险，附录 A.2 明确提出多步交互与引入现有组件。 | 多步条件下要记录候选的来源、状态继承和生效时间。把修改权限和验收权限分离。 |
| [AFlow](https://proceedings.iclr.cc/paper_files/paper/2025/file/5492ecbce4439401798dcd2c90be94cd-Paper-Conference.pdf) · ICLR 2025 | §5.2 图 5 和附录 B 对比有无预制操作。去掉预制操作后仍演化出类似集成的结构。 | 提供好组件会改变发现速度。固定组件库比较搜索器，再固定搜索器比较组件库。 |
| [G-Designer](https://proceedings.mlr.press/v267/zhang25cu.html) · ICML 2025 | §5.4 表 3 消融任务节点和初始拓扑等，另对比锚点拓扑本身与自适应设计。 | 这是对“好起点能解释多少”的直接先例。运行途中修改拓扑还需控制其首份产物是否可移交。 |
| [MASS](https://proceedings.iclr.cc/paper_files/paper/2026/file/1ab4e0e8f35078109bc78d7b465d306f-Paper-Conference.pdf) · ICLR 2026 | §3、图 7 先优化局部提示再优化拓扑和整体提示。附录 B 讨论连接冗余及复杂空间中的搜索效率。 | 相邻阶段的得分差同时包含前一阶段遗留的好提示与结构变化。可用固定提示的连边对照。 |
| [GEPA](https://proceedings.iclr.cc/paper_files/paper/2026/file/0e9e708b6f48e14fd0ac29e167413f76-Paper-Conference.pdf) · ICLR 2026 | §5 已把反思搜索用于 AMD NPU 和 CUDA。附录第 26 页讨论组合操作在两种基模上表现不同，可能与调用时机和预算分配有关。 | 对照首轮反馈完全相同的后续搜索。按谱系多样性和预算分层，检验组合操作何时起效。 |
| [KernelBench](https://proceedings.mlr.press/v267/ouyang25a.html) · ICML 2025 | §3.3 联合考虑正确性和加速门槛，§4.4 比较硬件，§5.1 对比重复采样和迭代，§6.2 讨论其他编程抽象和加速器。 | 要按未见形状和设备检查。现有硬件上单个成功样例只能支持局部结论。 |
| [KernelFoundry](https://proceedings.mlr.press/v306/wiedemann26a.html) · ICML 2026 | §3.5 让提示与代码共同变化。附录 F.4 表 10 中提示更新频率的优劣随算子变化。§6 指出跨形状泛化和验证风险。 | 若新提示仅在首轮产出好代码，直接移交可能已足够。总表之外保留算子级反例。 |

## 另外核对的相邻工作

- 已发表的 [Kostovska 等，PPSN 2022](https://doi.org/10.1007/978-3-031-14714-2_4) 已用运行轨迹决定是否切换优化器。[作者版第 4 页和第 12 页](https://arxiv.org/pdf/2204.09483) 讨论不同求解器的状态继承及改进方向。因此，切换与热启动都已有先例。
- [Simple Baselines 的 NeurIPS 2026 官方海报页](https://neurips.cc/virtual/2026/poster/149355)列出四类任务。[早期稿 v1](https://arxiv.org/abs/2602.16805v1)涉及三类任务，本文引用[扩展稿 v2](https://arxiv.org/abs/2602.16805v2)的评估级联讨论，注意版本差异。
- [BOXBOX §4](https://arxiv.org/html/2611.09218v3)、[CHILL-Harness 的配对效应学习](https://arxiv.org/html/2607.25825v1)、[Meta² §3](https://arxiv.org/html/2611.05139v1) 和 [CIG §3](https://arxiv.org/html/2610.05039v1) 均以预印本版本核对，不计入上表。主动热更新、同检查点比较、学习克制干预和关联证据都不能单列为本文首创。详见[源码与方法证据](../research/evidence.md)。

## 对归因主张的约束

三条分支可以把总差值分成“首个候选交给原策略后保留的差值”和“持有该候选时继续用新策略的差值”。后者以新策略的首个候选为条件。若候选与后续策略存在交互，改变分解次序就可能改变结论。用旧策略的首个候选喂给新策略可补全四格对照。若接收者还得到工具状态、隐含记忆或额外预算，应改称整组资源移交并列清单。此处属于实验设计建议。

