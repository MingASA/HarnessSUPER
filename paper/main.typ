#set document(title: "HarnessSUPER. When Should a Code Optimizer Change Its Search Policy?")
#let ink = rgb("#193247")
#let accent = rgb("#007B71")
#let rust = rgb("#B74517")
#let rule = rgb("#b6c9ce")
#let pale = rgb("#eef6f5")
#let sans = "DejaVu Sans"
#let body = "DejaVu Serif"
#let ui(content, size: 9pt, fill: ink, weight: "regular") = text(font: sans, size: size, weight: weight, fill: fill, content)
#set page(paper: "a4", margin: (left: 25mm, right: 25mm, top: 24mm, bottom: 22mm),
  header: [
    #ui([HarnessSUPER], fill: accent, weight: "bold") #h(1fr) #ui([Adaptive agents for long-horizon code optimization], size: 8.2pt)
    #v(-3pt)
    #line(length: 100%, stroke: 0.5pt + rule)
  ],
  footer: [
    #line(length: 100%, stroke: 0.5pt + rule)
    #v(-3pt)
    #ui([Private research draft   ·   December 2026], size: 8pt) #h(1fr) #context ui([#counter(page).display("1") / #counter(page).final().first()], size: 8pt)
  ])
#set text(lang: "en", font: body, size: 10.4pt, fill: rgb("#162b38"))
#set par(leading: 0.54em, spacing: 0.82em, justify: true, first-line-indent: 0pt)
#show strong: it => ui(it.body, size: 10pt, weight: "bold")
#show raw: set text(font: "DejaVu Sans Mono", size: 9pt)
#show heading: set text(font: sans, fill: ink, weight: "bold")
#show heading.where(level: 1): set text(size: 16pt)
#show heading.where(level: 2): set text(size: 12pt, fill: accent)
#show heading.where(level: 1): set block(above: 1.25em, below: 0.85em)
#show heading.where(level: 2): set block(above: 1.05em, below: 0.72em)
#set heading(numbering: "1.1")
#let legend(n, txt) = block(above: 0.55em, below: 1em)[#set par(leading: 0.48em)
 #ui([Table #n. ], fill: accent, weight: "bold")#text(size: 9.1pt, fill: ink, txt)]
#let chart(id, num, caption, wide: 100%, height: 7cm) = block(breakable: false, above: 1.2em, below: 1.1em)[
  #align(center, if id in sys.inputs {box(width: wide, height: height, fill: pale)} else {image("figures/" + id + ".svg", width: wide)})
  #v(2pt)
  #set par(leading: 0.6em)
  #ui([Figure #num.  ], fill: accent, weight: "bold")#text(size: 9.1pt, fill: ink, caption)
]
#let gridtable(cols, ..items) = block(breakable: false, above: 1em, below: 1em)[
  #set text(size: 9.2pt)
  #set par(leading: 0.54em, justify: false)
  #table(columns: cols, stroke: (x, y) => (bottom: 0.45pt + rule),
    fill: (x, y) => if y == 0 {pale},
    inset: (x: 5pt, y: 5.5pt),
    ..items.pos())
]
#let th(t) = ui(t, weight: "bold", fill: accent)
#let note(t) = block(fill: pale, stroke: (left: 2pt + accent), inset: 9pt, above: 1em, below: 1em, width: 100%)[
  #set par(leading: 0.6em)
  #text(size: 10pt, t)
]
#ui([HarnessSUPER], size: 22pt, fill: accent, weight: "bold")
#v(1pt)
#ui([When Should a Code Optimizer Change Its Search Policy?], size: 14.3pt, weight: "bold")
#v(4pt)
#note([*Abstract.* A new search policy can earn credit for a single good proposal even when the incumbent could exploit that proposal equally well. We introduce HarnessSUPER, a prototype that lets code optimization agents request changes to their own workflow. A research team evaluates a proposed change from a shared checkpoint. A third branch gives the incumbent the challenger’s first candidate and measurement, isolating the value of continuing with the challenger conditional on that first step. We compare five methods over 90 cold starts on CPU matrix multiplication and three offline GPU dispatch tasks, with 36 evaluations per run. In 18 trials the three-branch method transferred four candidates and provisionally adopted two policies. A fixed strategy achieved the highest median speedup on each replay task. The pilot demonstrates how to separate two deployment decisions and exposes the cost of obtaining that evidence.])

= Introduction

Suppose a kernel optimizer stalls. A specialist suggests changing the loop order, finds a faster kernel, and recommends taking over the search. The code is easy to test. The recommendation is harder to assess. What would the original optimizer do with the same kernel and the same remaining budget?

#chart("motivation", 1, [An earlier private H200 study compared Gate-Up kernels against Humming. Each point is the median of three paired speedups at input size $M$. Shading marks the tuned sizes. Four W4A16 cases were blocked by an out-of-bounds risk and have no measurement.],wide: 92%)

Even the value of a kernel depends on where it runs. In this earlier ForgeKernel experiment, the W4A8 implementation achieved a geometric mean speedup of 1.438× on three tuned sizes and 1.146× over all 15 sizes. It lost on every size at or above 2,048. Adopting the process that produced it requires a separate test.

We study how workers can request help, how to credit a change during an ongoing search, and whether a team can learn when to decline a request. Our pilot addresses the first two questions. Learning when to intervene remains an open empirical problem.

#pagebreak()
= A working harness as an editable program

A *working harness* maps a history of evaluated programs to the next action. Its workers can be optimizers, deterministic procedures, or language models. A research team proposes changes to the harness and chooses a local comparison. The runtime controls admission, records costs, and checks final outputs independently of both teams.

#chart("overview", 2, [A worker can request help at a checkpoint. The research layer proposes a change, and the runtime tests the resulting policy before adopting it. The journal links measured outcomes to policy versions and the decisions that used them.])

== From a single worker to a team

A worker specifies a search operator, an optional upstream worker, and a draft count. It starts from the incumbent solution or a draft supplied by its parent. Workers may share unmeasured drafts. A common ranking function selects the next candidate to evaluate using features such as historical gain, rarity, failure risk, and distance from the incumbent. The prototype permits one to six workers, each with at most one incoming edge from an earlier worker.

Consider a worker that mutates one parameter at a time. The research team can add a random explorer, then pass its draft to a worker that recombines it with a past solution. It can also synthesize a new ranking expression. The synthesizer estimates log gains for pairs of parameter values, shrinks sparse estimates toward zero, and adds up to five interactions with the largest absolute weights. This expands the space of rankings while leaving the task’s parameterization fixed.

== Point edits and replacements

After the pilot, we introduced eight permissions covering team membership, topology, scheduling, search, memory, feedback, ranking, and internal evaluation. A point edit must match a prior field value or a complete line of a restricted Python scoring function. A replacement can change a search operator or an entire team. The runtime checks every resulting difference against the permissions and applies the same experimental gate to both forms of change.

#note([A change to the rarity coefficient can redirect measurement toward unusual drafts. An internal noise penalty can change which solution guides the next step. Neither edit can alter raw observations, correctness checks, or the final acceptance rule.])

#pagebreak()
= Studying the search while it runs

== Requests and competing explanations

Two steps without progress could indicate a local optimum, noisy measurements, or an exhausted search space. Workers report their requests, the length of the stall, recent measurement noise, unchanged parameters, and up to five event identifiers. The runtime considers a review on failure, proposal exhaustion, a worker request, a stall, or a coverage gap. Ordinary work continues during a cooldown. The research team can decline to run an experiment.

#gridtable((22%, 39%, 39%),
 th([Role]), th([Evidence]), th([Decision]),
 [Diagnostician], [Coverage over eight recent events. Failure details fetched on demand.], [Record a diagnosis and an alternative, such as tool failure.],
 [Domain expert], [Untested loop orders, tiles, or shared dispatch choices.], [Propose a concrete solution the incumbent could reuse.],
 [Designer], [Coverage gaps, domain advice, and prior failed interventions.], [Compose workers, redirect a draft, or change a ranker.],
 [Reviewer], [Remaining budget, recent reversals, and measurement noise.], [Veto repeated failures or require more comparisons.],
)
#legend(1,[The research team shares a case record. The pilot implemented these roles as decision procedures and made no language model calls.])

== From evidence to interventions

Each of 14 research records links a finding to its source and scope. A recipe ties records to a hypothesis, a proposer, a prior weight, and an executable change. For example, ForgeKernel’s use of hardware knowledge @forgekernel and evidence for simple baselines @simple motivate testing a domain hint. Work on workflow search @aflow, communication graphs @gdesigner, and staged prompt and topology optimization @mass motivates changing how workers exchange drafts. These mappings encode our interpretations of prior work. Each still needs a test on the current task.

== Learning from unsuccessful changes

For action $a$, the team sets a prior $p_a$ using the recipe and domain advice. Among the last 100 interventions, a matching action receives weight $w_i = 1$ for the same symptom and $0.4$ otherwise. The pilot assigns reward $r_i$ of 1 for retention, 0.35 for transfer, and 0 for rejection or reversal. It updates a Beta distribution with fractional counts.
$ alpha_a = 5p_a + sum_i w_i r_i, quad beta_a = 5(1-p_a) + sum_i w_i (1-r_i). $

The team mixes the distribution’s mean with one random draw in a 70:30 ratio and subtracts 0.012 per extra worker. It challenges the incumbent only if the highest bid exceeds the score for continuing,
$ C = 0.24 + 0.24f + 0.05d + min(0.18, g). $
Here $f$ is the fraction of remaining calls required for a trial and confirmation, $d$ counts rejections and reversals in the last four decisions, and $g$ is the mean log gain of up to three recent ordinary steps. These weights are design choices. Only selected proposals yield outcomes, so the resulting scores have no calibrated probability interpretation.

The journal records hypotheses, versions, measurements and decisions. A compatible run can reuse decision records without importing the previous best solution. This separates learning about interventions from starting with better code.

#pagebreak()
= A transfer control for online changes

Before comparing an incumbent $H_0$ and challenger $H_1$, the runtime records the checkpoint, budget, horizon $h$, seed streams, scoring rule, and which repeat to inherit. Control $A$ runs $H_0$. Treatment $B$ runs $H_1$. Transfer $T$ takes the first observation from $B$ and continues with $H_0$. Branches use matched seeds within each step, execute in randomized order, and read only their own histories thereafter.

#chart("branches", 3, [The treatment and transfer branches share one physical measurement of the challenger’s first candidate. A repeat of length $h$ costs $3h-1$ calls. The transfer includes the candidate and its feedback. The challenger’s decision rules stay in the treatment branch.],wide: 97%)

== Two quantities for two decisions

Let $L_0$ be the best valid latency at the checkpoint and $L_(j,t)$ the best valid latency seen by branch $j$ through step $t$, including the checkpoint. We score mean log progress or, under high noise, use the final log gain alone.
$ S_j = 1/h sum_(t=1)^h ln(L_0 / L_(j,t)), quad
 S_B - S_A = underbrace(S_T - S_A, "transfer") + underbrace(S_B - S_T, "continuation") . $

This identity holds for either score. Transfer includes any gains the incumbent subsequently extracts from the first candidate. Continuation measures the value of keeping the challenger given its own first action. Their sum quantifies the local difference. Neither term estimates performance across tasks or under a different first action.

== Promotion and reversal

A challenger must beat both comparators. Otherwise the runtime chooses transfer if it beats control, and control in all other cases. A win requires mean and median score gaps above the margin, a strict majority of positive gaps, no invalid candidate in the winning arm, and no endpoint regression beyond tolerance. Identical proposal paths across all repeats cannot win.

For each valid observation, divide the median absolute deviation by median latency. Let $q$ be the median ratio among the last five events. The pilot sets the margin to $max(0.01, 2q)$. For $q > 0.04$, it uses three two-step repeats and endpoint scores. Otherwise $h = 3$ if at least 30 calls remain and $h = 2$ below that. Two reversals in six decisions increase the default two repeats to three.

Only the winning branch’s first repeat enters the working history. From this updated checkpoint a promoted policy faces a three-step endpoint comparison against the incumbent. A loss restores the old policy with the inherited progress. The rule offers no statistical guarantee.

#pagebreak()
= Pilot study

At commit `aa9a975` we froze the engine to measure policy adoption, candidate transfer and how much of the search budget these decisions consume.

*CPU matrix multiplication.* We generate single-threaded FP32 C kernels for $(M, N, K) = (80, 128, 96)$ using two loop orders and five tile sizes per axis. GCC compiles each candidate with `-O3 -march=native`. We compare its output with an FP64 reference on the target and two irregular shapes. We report the median of nine samples of four repetitions each. Tests inject nonfinite values and errors in partial tiles. The checker rejects both.

*Offline GPU dispatch.* We query an H200 archive with 53 eligible implementations for Gate-Up W4A8, 32 for Down W4A8 and 21 for Gate-Up W4A16. A dispatch plan selects one implementation per $M in \{8,128,1024\}$. Its latency is the geometric mean of the three recorded median latencies. The earliest eligible implementation supplies the baseline. Eligibility requires passing accuracy and timing checks on all three shapes. Replay omits dispatch overhead and any new GPU measurements.

#chart("outcomes", 4, [Final speedups across 90 cold starts. The horizontal axis gives baseline latency divided by selected latency at final verification. Higher is better. Each dot represents one seed. Ticks and labels give medians. Scales vary across panels.],wide: 96%)

*Policies.* Local mutates one parameter. Random samples the full space. Expert tests prescribed loop orders and tiles on CPU, or alternates between shared and shape-specific choices in replay. Adaptive and Pair both start from Local. Adaptive runs all three branches. Pair runs only $A$ and $B$.

*Budget.* Each run spends 36 calls. One evaluates the initial program and two verify the baseline and final selection. Ordinary search, trials and confirmation share 33 calls. CPU verification uses fresh inputs. Replay retrieves stored measurements. We shuffle the five methods per seed and reset memory between runs. CPU seeds are 7, 11 and 19. Replay adds 23 and 29. Replay seeds affect only search.

#pagebreak()
== Fixed policies remain competitive

On the three archive tasks in Figure 4, median speedups for Adaptive were 2.645×, 5.219× and 3.912×. The best fixed policies achieved 3.129× (Expert), 5.391× (Local) and 4.010× (Expert), respectively. These ratios use a different baseline from the comparison with Humming in Figure 1.

On CPU, Adaptive achieved a higher median speedup than Expert (9.841× versus 9.757×) yet produced a slower final program on *every paired seed* (Table 2). Median latencies were 44.19 and 43.24 µs, respectively. Remeasuring the baseline in each run changed the numerator of the ratio. These few noisy observations cannot resolve small differences in performance.

#chart("attribution", 5, [Interventions summed over seeds within each workload. Probes count local trials. Bar lengths use a common count scale. Each row covers the same seeds as its corresponding panel in Figure 4.],wide: 96%)

#gridtable((31%, 21%, 24%, 24%),
 th([Workload]), th([vs. Local]), th([vs. Expert]), th([vs. Pair]),
 [CPU GEMM], [1 / 0 / 2], [0 / 0 / 3], [1 / 0 / 2],
 [Gate-Up W4A8], [1 / 0 / 4], [1 / 0 / 4], [3 / 1 / 1],
 [Down W4A8], [0 / 1 / 4], [2 / 0 / 3], [2 / 1 / 2],
 [Gate-Up W4A16], [2 / 0 / 3], [0 / 0 / 5], [5 / 0 / 0],
)
#legend(2,[Seeds on which Adaptive achieved lower / equal / higher final latency than each comparator, paired by workload and seed. Ties require exact equality.])

== How much does intervention cost?

Adaptive launched 18 trials, transferred four candidates, and promoted two policies. It reversed one promotion. Pair launched 27 trials and reversed ten of 11 promotions. Each method retained one new policy after confirmation.

Each method spent 648 calls, with 594 left after initial and final evaluations. Local trials and delayed checks consumed 257 of these calls (43.3%) for Adaptive and 354 (59.6%) for Pair. Each Pair trial was cheaper, but Pair ran more trials and incurred more follow-up checks. The two methods visited different states and faced different opportunities for intervention. The reversal counts alone cannot establish the effect of adding a transfer control.

#pagebreak()
== Two outcomes for the same recommendation

At seed 11, a coverage gap prompted the same proposal on two tasks. The team recommended replacing Local with Expert. The recorded scores illustrate why this proposal led to different decisions.

#gridtable((33%, 10%, 14%, 14%, 14%, 15%),
  th([Task and repeat]), th([$S_A$]), th([$S_B$]), th([$S_T$]), th([$S_B-S_T$]), th([Margin]),
  [CPU  1], [0], [0.1075], [0.1033], [0.0041], [0.0773],
  [CPU  2], [0], [0.0981], [0.0981], [0], [0.0773],
  [Gate-Up W4A8  1], [0], [0.0105], [0], [0.0105], [0.0100],
  [Gate-Up W4A8  2], [0], [0.0184], [0], [0.0184], [0.0100],
)
#legend(3,[Mean log gains over three steps on CPU and two on Gate-Up W4A8. We compute differences before rounding. Both examples come from Adaptive.])

On CPU, Expert’s first step reduced latency from 50.42 to 45.47 µs. Its remaining steps reached 45.19 µs. Local retained almost the entire gain after transfer. In the second repeat, continuing with Expert added nothing. The system transferred the candidate.

On Gate-Up W4A8, the first proposal left the best latency unchanged. Only Expert found a better dispatch plan on the next step. At confirmation, Expert reached 153.70~µs against Local’s 162.74~µs. The system kept Expert.

*Concentration of proposals.* The team tested the hand-crafted domain recipe in 16 of 18 Adaptive trials and 11 of 27 Pair trials. It accounted for all four Adaptive transfers and both promotions. This makes the pilot informative about whether to retain domain advice. It tells us little about the value of synthesizing a ranker or changing team structure. A direct comparison would freeze the proposal and checkpoint before varying the decision rule.

== Controlled checks of the decision rule

Suppose the incumbent always returns 100 and a challenger returns 50, 100, 100. Both $B$ and $T$ finish at 50 by keeping their best solution. Pair promotes the challenger and Adaptive transfers its first candidate. If the challenger instead returns 50, 25, 25, both methods promote it. A failed first candidate blocks both $B$ and $T$. These synthetic tests check the implementation and are excluded from the pilot.

= Related work

*Proposing changes.* Meta-Harness uses prior code, scores and traces @metaharness. AutoSaddler diagnoses failures and screens targeted patches @autosaddler. GEPA combines reflection with selection, including in hardware code generation @gepa. KernelFoundry coevolves prompts and kernels @kernelfoundry. Such joint search makes it useful to distinguish the value of a program from that of the policy that found it.

*Timing changes.* Evolving Agent Teams reorganizes after a plateau @teams. BOXBOX supports worker requests for review while preserving context @boxbox. Meta² learns when to change or abstain @meta2. Hyperagents exposes the improvement process itself to revision @hyperagents. We constrain that revision to a bounded research policy.

*Attributing gains.* CIG links evidence, hypotheses, interventions and outcomes @cig. CHILL-Harness compares trajectories restored from shared contexts @chill. Earlier work shows that initialization alone can yield persistent gains in optimization @mismbo. Our transfer branch tests whether a lead survives giving the incumbent the challenger’s initial observation.

#pagebreak()
= Beyond the pilot

We implemented two further tests after freezing the pilot. Appendix A traces one use of both tests. Their effects on optimization quality across tasks remain open.

== Does the first action determine the continuation advantage?

A fourth branch $R$ starts with the incumbent’s first observation and continues with the challenger. Crossing both first actions with both continuations requires #box[$4h-2$] measurements per repeat because each first observation serves two branches. The interaction contrast is
$ I = (S_B - S_T) - (S_R - S_A). $

A positive value means the challenger has a larger continuation advantage after its own first action. This could reflect complementarity, unequal remaining opportunities, or noise. The optional crossover rule requires $B$ to beat both $T$ and $A$, and $R$ to beat $A$. It may reject a useful combination that works only when the challenger starts.

== Can the research team learn when to intervene?

A versioned research policy controls review triggers, choice of a single proposer or a panel, proposal scoring, cost sensitivity, trial length and cooldowns. An offline tournament derives two challengers from earlier reviews. One changes when to intervene. The other revises the ranking function and allocation of effort.

For each seed, all contestants start from a shared checkpoint after a short run with a fixed working policy. The tournament ranks challengers by mean log improvement in final latency over the incumbent. The finalist must then beat both the incumbent and a no-intervention control on separate seeds. Identical final programs count as ties. The budget charges the common prefix once and every continuation in full. Reuse requires explicit activation. The evaluator and meters remain fixed.

The working layer also supports greedy search, Monte Carlo tree search over parameter prefixes and simulated annealing on log latency. Each rebuilds state from visible history, so memory truncation can change search behavior. A second code task generates SQLite query plans with an independent Python oracle. Transfer across domains remains untested.

== Limits and next experiments

Longer studies should reserve unseen operators and devices, audit randomly sampled decisions to abstain, and measure missed gains alongside reversals. Equal call counts leave real costs unequal. Time limits are checked at operation boundaries and can overrun. A live study should report elapsed time, device seconds, model charges and worst-case slowdowns on unseen inputs. The pilot used neither online language models nor live GPU optimization.

#note([*Reproducibility.* The draft includes `pilot.csv` with 90 runs and `pilot_evidence.json` with call counts, proposal outcomes and both case histories. Replaying the protocol at `aa9a975` requires the private H200 archive. CPU timings depend on machine load.])

= Conclusion

A team can keep better code while declining to change how it searches. HarnessSUPER makes both choices observable during optimization. The main open question is when the evidence needed to separate them is worth the search budget it consumes.

#pagebreak()
#heading(numbering:none)[References]
#set text(size: 9.1pt, lang:"en")
#set par(leading: 0.54em, spacing: 0.8em, justify:false)
#bibliography("references.bib", title:none,style:"ieee")

#pagebreak()
#set text(size: 10.4pt)
#set par(leading: 0.54em, spacing: 0.82em, justify:true)
#heading(numbering:none)[Appendix A. Revising the research policy]

We exercised the post-pilot system on the same private Gate-Up W4A8 archive. This worked example asks whether a researcher that intervenes less often adds value beyond simply leaving the worker alone. It uses the four-branch protocol in Section 7. All latencies come from the archive.

#heading(level:2,numbering:none)[Turning an observed decision into a proposed edit]

Write $C(w) = c + w f$ for the score of continuing ordinary work, with $w$ the cost weight and $f$ the fraction of remaining calls needed to test a change. At a recorded review, the best proposal has bid $u$. Holding that bid and the other terms fixed, the decision changes at
$ w^* = w + (u - C(w))/f . $

The system considers feasible crossings from the surviving researcher’s screening reviews. It moves 0.01 beyond a crossing, clips to $[0,1]$, and chooses the smallest available change that reverses a recorded decision. In the first screening run, review 14 proposed domain advice with $u = 0.6985$ and $f=0.72$. The second timing proposal changed only $w$.

#chart("boundary", 6, [The same recorded bid would lose at the proposed weight. Predicting this change in decision supplies a hypothesis. Testing its value requires new forks.], wide: 96%)

#heading(level:2,numbering:none)[Why keep a no-intervention control?]

Each round used one screening seed and two fresh validation seeds. Timing and allocation proposals tied on both screens. A fixed ordering advanced timing. Screening used four continuations and validation used three per seed. Each continuation spent 28 calls after a shared five-call prefix. The total was #box[$2(5+4 dot 28+2(5+3 dot 28)) = 590$] calls. A separate 36-call run supplied one prior intervention outcome.

#let validation = json("meta_evidence.json").rounds.enumerate().map(((i, r)) =>
  r.holdout.map(c => (
    [#(i+1)], [#str(c.seed)],
    ..("incumbent", "fixed", r.finalist).map(k => [#calc.round(c.arms.at(k).final_us, digits:2)])
  )).flatten()
).flatten()
#gridtable((12%, 24%, 20%, 24%, 20%),
 th([Round]), th([Seed]), th([Incumbent]), th([No intervention]), th([Finalist]), ..validation)
#legend(4,[Final dispatch latency in µs on held-out search seeds. Lower is better. Every tie here corresponds to the same dispatch plan.])

In round one the finalist beat the incumbent by a geometric mean factor of 1.143 but returned the same plans as the uninterrupted worker. In round two it tied each control once. Adoption requires a strict majority of wins against each control, mean and median log gains above $ln(1.01)$ and no paired slowdown over 1%. Both proposals failed. These seeds test decisions within one archive. They provide no independent evidence of transfer to new hardware.
