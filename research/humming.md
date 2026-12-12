# Humming 归档能验证什么

本地 `../baseline/experiment` 保存了 H200 上的 ForgeKernel 历史实验。此处把它用作**预算受限的离线分派问题**。HarnessSUPER 每次选择三个已有实现，分别处理 M ∈ {8, 128, 1024}。短程分支可以精确重放，也可以复核一次策略变更是否在相同查询预算下更快地找到了好的分派。历史数据无法推断一个从未生成的 kernel 会有多快，更无法证明新系统能复现原团队的研发过程。

## 复现入口

在项目根目录执行以下代码。缺少私有数据时，`python3 -m unittest discover -s tests -p test_archive.py` 只使用合成账本。

```bash
python3 - <<'PY'
from pathlib import Path
from harness_super.archive import make_archive
root = Path("../baseline/experiment")
for directory in (root, root/"parallel/down-w4a8", root/"parallel/gate-up-w4a16"):
    task = make_archive(str(directory))
    observation = task.evaluate(task.initial, seed=0)
    print(task.variant, len(task.space["m8"]), round(observation.latency_us, 3))
PY
```

| H200 历史分支 | 全部送测源码 | 同时满足三个形状准入的源码 | 最早合格源码的时延几何均值 (µs) |
|---|---:|---:|---:|
| Gate-Up W4A8 | 150 | 53 | 406.467 |
| Down W4A8 | 100 | 32 | 283.282 |
| Gate-Up W4A16 | 139 | 21 | 483.516 |

各目录的 `results/candidate_shapes.csv` 已由原实验的 `summarize.py` 按源码去重并重建送测顺序。主目录对应 Gate-Up W4A8，子目录由 `experiment_variant.json` 标识。回放按纠正后的轮次聚合，要求三个 M 的归档号、复测归档号和测量标识一致。每个 M 均须通过精度检查，最大 1−cosine 在 [0, 10⁻⁴] 内，正确性与计时各有三组输入，设备条件可接受，时延为正且有限，无计时排除或失败复查记录。以 Gate-Up W4A8 为例，150 个中 86 个只做了冒烟测试，54 个在三个 M 上通过，后者中有一个因 GPU 争用排除。缺测和错误应分开统计。

初始值 0 对应最早合格源码。其余索引按归档号的固定散列排列，避免通过索引泄漏历史进度或名次。每次查询返回三条所选历史设备时延中位数的几何均值，单位 µs。它适合等权的相对比较，无法估计实际流量下的平均请求耗时。输出的 JSON 分派记录保留源码与复测归档号，凭分支、协议版本和原表摘要定位。重查同一分派只会得到同一条记录。更换搜索种子可以测策略对采样顺序的敏感性，不能增加计时样本量。分别计查询次数和真机成本，历史查询的新增 GPU 秒数为零。

## 三项影响系统设计的观察

1. **预算计数应跟随送测行为。** 原实验 `README.md` 的补账记录显示，动态生成完整源码的探针曾绕过候选计数。两个 Gate-Up 分支已超出原定 100 轮。前 30、50、70、100 轮属于同一轨迹，不能当成四次独立实验。未来真机执行应把源码指纹、准入、编译失败、复查和剖析分开记账，并在启动设备作业前预留成本。
2. **分布外验收可能推翻优化方向。** `results/native_r007_weight_scale_shift.json` 中一次 M=128 压力测试把权重指数码平移 3，候选的 1−cosine 升至约 0.344，Humming 约为 1.41×10⁻⁶。该例指向权重分布依赖。回放准入只继承冻结输入分布上的结论。若目标包含平移分布，需要独立验收并重建候选池，不能只对被抽查的个别候选扣分。
3. **局部加速与跨形状可用性需分报。** 对 `results/gate_final_v1/comparison_first_three.csv` 中三次配对的逐 M 中位加速比取几何均值，最终 W4A8 单一源码在三个目标 M 上为 1.438×，全部 15 个 M 为 1.146×，M≥2048 的四个形状均慢于原版。W4A16 在三个目标 M 上为 1.132×，另有四个大 M 因锁索引越界被拦截，无法计算全域加速比。后续实验可把形状覆盖率、最差退化和失败原因设为独立验收项。

这些复验表不参与分派搜索。上述加速比均来自历史协议，与回放中相对最早合格源码的变化不可混报。独立计时、端到端切换成本、跨实现缓存兼容性、分派器实现与未见形状的正确性仍需真机验证。
