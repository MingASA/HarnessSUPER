# 从论文结论到可检验的机制

[研究卡片](../harness_super/assets/studies.json)与[参考文献](../paper/references.bib)使用同一组键。卡片记录作者报告、迁移风险和可检索用途。下表最右栏给出研究建议，具体运行是否采用需要查当次干预记录。源码链接固定在本轮阅读的提交，与论文发表时的代码可能不同。没有确认对应实现的记录将 `code` 置空。下列核查仅涉及阅读源码，未复现原论文得分。

## 先界定问题

假设一个外层提议的策略在第一步就找到优质代码。这个结果可以来自一个可直接移交给旧策略的候选，也可以来自需要继续运行新策略才能发挥的能力。即使同起点分支胜出，也难以区分这两项。可从一个检查点预先指定首个候选，把同一份候选及其测量反馈交给两种后续策略，并保留原策略独立运行的分支。若预算允许，交换双方首个候选，检查候选与策略的交互。严禁根据后续得分回头挑首个候选。提议、编译、验证和分支成本应分别记账。

## 源码核查与迁移设计

| 原工作 | 可复核的实现细节 | 建议检验 |
|---|---|---|
| [AFlow](https://arxiv.org/abs/2410.10762v4) | [`scripts/optimizer.py`](https://github.com/FoundationAgents/AFlow/blob/3f457218fc716093fe53f6df8a5d5e6379d66346/scripts/optimizer.py#L120-L196) 从高分轮次抽取父工作流，结合历史修改和日志提案，检查重复并更新经验。 | 保持任务候选空间固定，比较工作流父节点采样与直接局部变异。 |
| [GEPA](https://arxiv.org/abs/2507.19457v2) | [`src/gepa/proposer/reflective_mutation/reflective_mutation.py`](https://github.com/gepa-ai/gepa/blob/a1c0d0339aaac1b547448c3b7f0aa7eab63ecc47/src/gepa/proposer/reflective_mutation/reflective_mutation.py#L665-L713) 保留同一小批实例上父子候选的逐例分数。 | 记录哪类形状受益。验证平均收益是否掩盖部分形状的退化。 |
| [Meta-Harness](https://arxiv.org/abs/2603.28052v1) | 文本分类示例 [`reference_examples/text_classification/meta_harness.py`](https://github.com/stanford-iris-lab/meta-harness/blob/430235011563837090d9c608f8ab4a72dc053de4/reference_examples/text_classification/meta_harness.py#L385-L401) 把验证期间的提案与最终测试分开，已完成测试的同名运行不能继续搜索。 | 对照仅有摘要和按需追溯原始证据两种诊断方式，报告额外调用成本。 |
| [AutoSaddler](https://arxiv.org/abs/2608.23041v1) | [`src/autosaddler/v1/core/engine.py`](https://github.com/microsoft/AutoSaddler/blob/bb0217ae9743e5e1bc3428458fd2d75be3f67894/src/autosaddler/v1/core/engine.py#L524-L560) 的 v1 反思路径先要求子样本总分严格提高，再启动完整评估。此处不概括 v2。 | 检验短程筛选会漏掉多少起步慢、长程有效的策略。 |
| [Hyperagents](https://arxiv.org/abs/2603.19461v2) | [`generate_loop.py`](https://github.com/facebookresearch/HyperAgents/blob/59a68f672dfb92c74aeb7e61535d776fb36e172d/generate_loop.py#L1006-L1019) 可在固定父节点选择与可编辑选择过程之间切换。 | 冻结执行者和起始知识，独立测量改进者在未来任务上的选案质量。 |
| [Evolving Agent Teams](https://arxiv.org/abs/2610.36848v1) | [`agent_team/launch_team.sh`](https://github.com/caoshiyi/EAT/blob/6c564358487ec65f5bb65181d49bffaff9bc2e01/agent_team/launch_team.sh#L25-L105) 读取团队配置，在阶段内并行启动智能体，等待该阶段结束。 | 按相同总成本比较增加角色、增加通信与只移交阶段产物。 |
| [ForgeKernel](https://arxiv.org/abs/2611.04998v1) | [`scripts/self_evolve.py`](https://github.com/OpenBMB/ForgeKernel/blob/b2c8ae8510e02c28576808910a6b8827721ab7dc/scripts/self_evolve.py#L50-L120) 从同次测量的比率跨度及下限估算噪声。收益足够时才将最佳实现升级为下一代参考。 | 保留初始参考与当前最佳两套坐标，单独重新计时。启发式噪声门槛没有给出统计置信度。 |
| [Simple Baselines](https://arxiv.org/abs/2602.16805v2) | [`baselines/solve_prob_sequential.py`](https://github.com/YonatanGideoni/code_evo_simple_baselines/blob/93435c5afb15217c4e3f38da3d432e1018156fa7/baselines/solve_prob_sequential.py#L31-L41) 将上一代档案传给下一代。论文另讨论独立抽样和评测级联。 | 固定提示、知识和空间再换搜索器。短评选出的胜者用新样本重测。 |

## 只采用方法证据的近邻

| 原工作 | 与研究问题的交叠 | 尚需单独验证 |
|---|---|---|
| [G-Designer](https://arxiv.org/abs/2410.11782v3) §4 | 将任务节点与智能体特征共同编码，预测通信图。 | 信息确实有用，还是只增加了总推理量。 |
| [MASS](https://arxiv.org/abs/2502.02533v2) §3 | 局部提示、拓扑、全局提示分阶段优化。 | 优质局部提示的移交能否解释拓扑切换后的增益。 |
| [BOXBOX](https://arxiv.org/abs/2611.09218v3) §4.2–4.3 | 执行者可请求复查，运行时保留上下文，启用失败可回退。 | 在启用成功后，原策略拿到同一产物能否追平。 |
| [Meta²](https://arxiv.org/abs/2611.05139v1) §3.1–3.3 | 对照无改进者、当前改进者和获得特权反馈的改进者，提炼干预与克制的知识。 | 训练期特权信息要与部署期信号分离，终局对照很难定位某次干预的价值。 |
| [CIG](https://arxiv.org/abs/2610.05039v1) §3.2–3.3 | 关联证据、假设、干预和结果，保留拒绝理由。作者明确限定了因果解释范围。 | 记录可证伪假设，再用匹配分支排除替代机制。 |
| [CHILL-Harness](https://arxiv.org/abs/2607.25825v1) 式 (1) 后的配对学习目标 | 从同一上下文恢复工作流，按证据可靠性学习相对优势。 | 同起点对照已有先例。首个候选的移交价值与持续策略价值能否拆分，需要另一组对照。 |

## 更新一条研究资产

先固定论文版本和实现提交，提取适用条件、可观察信号、允许改动、最廉价的竞争解释和反证指标。给候选实现分配独立版本，在相同任务、测量规程和预算下验证。运行证据应写入带版本的经验记录，保持原始论文卡片可追溯。负结果与证据不足分开存储，避免在不同设备、规模或预算下直接沿用结论。

