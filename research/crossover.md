# When does a new search policy help after the first action?

A challenger may supply a valuable first candidate and then exploit a region that only this candidate unlocks. The three-arm comparison measures the value of continuing with the challenger after that candidate. The optional four-arm comparison also asks whether it can improve on a first candidate supplied by the incumbent. This is a local test of dependence on the starting action.

## Run the protocol

From the project root, choose a fresh private run directory. This example schedules explicit changes in a small SQLite task so the comparison does not depend on a spontaneous request for help.

```bash
python3 -m harness_super run runs/cross-sql --task sql --mode cross --start mcts --agenda examples/switch.json --calls 80
python3 -m harness_super export runs/cross-sql --kind pair
python3 -m unittest tests.test_cross
```

The unit tests use controlled outcomes. Their numerical values illustrate the decision rule and carry no hardware performance claim.

## Four paths from one checkpoint

Write A for the incumbent policy and B for the challenger. Each repetition forks the same branch history. One step consists of proposing and evaluating a single candidate. Each policy can incorporate every earlier observation on its own path.

| Journal arm | Step 1 | Steps 2 through h | Score |
|---|---|---|---|
| `old` | A | A | S(AA) |
| `reverse` | A | B | S(AB) |
| `transfer` | B | A | S(BA) |
| `new` | B | B | S(BB) |

The engine evaluates A and B once each at step 1. Each result, including its validity and timing samples, supplies two paths with exactly the same first observation. Subsequent evaluations are separate. Every step uses a common seed across arms and a separately randomized execution order. The history at the switch contains the observed candidate and its outcome. A continuation reconstructs its search state from that history.

A repetition costs **2 + 4(h − 1) = 4h − 2** evaluations. At horizon three, ten calls buy four paths. The extra cost over a three-arm trial is two calls per repetition. The local plan sets both `cross` and `bridge` to true. A later confirmation runs only A and B from the same updated checkpoint with both flags disabled, costing twice its own horizon.

## Read the effects

Let L₀ be the best valid latency at the checkpoint and Lₜ the best valid latency through step t. The endpoint score is log(L₀ / Lₕ). The area score averages log(L₀ / Lₜ) across all h steps. Both use natural logarithms. Higher scores indicate more progress. Each contrast below is computed **within one repetition**.

| Journal field | Difference | Interpretation |
|---|---|---|
| `total` | S(BB) − S(AA) | Replace the whole policy |
| `first` | S(BA) − S(AA) | Change the first action and continue with A |
| `first_if_new` | S(BB) − S(AB) | Change the first action and continue with B |
| `after_old` | S(AB) − S(AA) | Switch to B after A starts |
| `after_new` or `residual` | S(BB) − S(BA) | Continue with B after B starts |
| `interaction` | `after_new` − `after_old` | Dependence of the continuation advantage on which policy starts |

Two arithmetic checks are available for every row.

```text
total       = first + after_new = first_if_new + after_old
interaction = first_if_new − first
```

A positive interaction means the new continuation looks better after its own first action than after the incumbent's. It can arise from complementary choices, from different remaining improvement opportunities, or from measurement noise. The two first actions sample only a small part of the possible starting states.

## Decide what to keep

For a proposed arm to pass a comparison, its paired mean and median score differences must exceed the plan margin. More than half the differences must be positive. Every repetition must finish with latency at most (1 + margin) times the comparator's latency. A failed candidate in the proposed arm blocks that comparison. At least one repetition must use a different configuration path from the comparator.

1. Tentatively promote B only if `new` beats both `old` and `transfer`, and `reverse` beats `old`. This requires support for both conditional continuation effects and the complete policy change.
2. Otherwise inherit `transfer` when it beats `old`. The live policy remains A.
3. Otherwise inherit `old`. The reverse path supplies diagnostic evidence only.

For example, take endpoint latencies of 90, 90, 70 and 35 µs in table order. The advantage after B starts is log(70 / 35) = log 2. After A starts it is zero. With a margin of 0.01 and valid distinct paths, the four-arm rule keeps the transfer path and retains A. The same local trial without the reverse path would have promoted B. This conservative choice can miss a useful complementary pair of actions. Whether that tradeoff helps under a fixed total budget requires comparison across entire runs.

## Audit a repetition

A local `pair` record includes `step_seeds`, `order`, and the physical `calls` count. The per-arm `ids`, `paths`, `curves`, `invalid`, and `scores` expose the underlying comparisons. Check that the first event IDs match within each shared pair and that the number of distinct measurement IDs equals `calls`. The plan's local call budget sums across repetitions. Only the precommitted repetition supplies history for inheritance.

Four paths sharing observations are dependent. A shared invalid first action appears in two arm counters while consuming just one call. Randomized order reduces systematic timing bias but cannot eliminate interference from compilation caches, concurrent workloads, or a stateful external model. The rule is a deployment heuristic. A study of long-run value should compare equal total budgets, include the calls consumed by confirmation, and report the frequency of missed beneficial interactions.
