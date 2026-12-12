"""Ask-only categorical optimizers. One proposal consumes no task evaluations.

Each call replays the supplied branch history, including observations obtained
by other policies. A truncated history deliberately restarts the optimizer.
"""

from collections import Counter
from itertools import product
from math import exp, inf, log, prod, sqrt
from random import Random

SEARCH_OPS = {"greedy", "anneal", "mcts"}


def _neighbors(point, domains):
    for i, values in enumerate(domains):
        for v in values:
            if v != point[i]:
                yield (*point[:i], v, *point[i + 1 :])


def _greedy(domain, records, base, seen, rng):
    """Defer a move until the entire one-coordinate neighborhood has been tested."""
    anchor = champion = None
    best = inf
    tried, pending = set(), set()
    for point, us in records:
        tried.add(point)
        pending.discard(point)
        if us is not None and us < best:
            champion, best = point, us
            # An off-policy improvement outside this sweep starts a new sweep.
            if anchor is not None and sum(x != y for x, y in zip(anchor, point)) > 1:
                pending.clear()
        if not pending and champion != anchor:
            anchor = champion
            pending = set(_neighbors(anchor, domain)) - tried
    if base not in seen or anchor is None:
        pending = set(_neighbors(base, domain)) - seen
    return rng.choice(sorted(pending)) if pending else None


def _anneal(domain, records, base, seen, rng):
    """Metropolis replay on log latency, treating prior proposals as warm-start moves.

    Stable uniforms depend on the transition, not today's proposal seed. Changing
    that seed never redraws yesterday's acceptance decision. This is an optimizer
    with off-policy history and no repeats, not a sampler of an equilibrium law.
    """
    current, energy = None, inf
    temperature = 0.30
    for i, (point, us) in enumerate(records):
        if current is None:
            if us is not None:
                current, energy = point, log(us)
            continue
        if us is not None:
            delta = log(us) - energy
            draw = Random(repr((i, current, point))).random()
            if delta <= 0 or draw < exp(-delta / temperature):
                current, energy = point, log(us)
        temperature = max(0.01, 0.95 * temperature)
    candidates = [
        p for p in _neighbors(current if current is not None else base, domain) if p not in seen
    ]
    if base in candidates:
        return base
    return rng.choice(candidates) if candidates else None


def _mcts(domain, records, base, seen, rng):
    """One UCT descent. Real evaluations provide the next call's rollout returns."""
    best = min((us for _, us in records if us is not None), default=1.0)
    visits, rewards, occupied = Counter(), Counter(), Counter()
    distinct = set()
    # Backpropagate through every prefix. A retest contributes evidence, but
    # consumes no additional leaf of this finite search space.
    for point, us in records:
        reward = best / us if us is not None else 0.0
        for i in range(len(point) + 1):
            prefix = point[:i]
            visits[prefix] += 1
            rewards[prefix] += reward
            occupied[prefix] += int(point not in distinct)
        distinct.add(point)

    prefix = ()
    capacity = prod(map(len, domain))
    for depth, values in enumerate(domain):
        capacity //= len(values)
        children = [prefix + (v,) for v in values if occupied[prefix + (v,)] < capacity]
        untried = [child for child in children if not visits[child]]
        if untried:
            # Expand one edge, using a linked worker's draft as a tie-breaker.
            hint = base[: depth + 1]
            edge = hint if base not in seen and hint in untried else rng.choice(untried)
            return edge + tuple(rng.choice(v) for v in domain[depth + 1 :])
        bonus = 2 * log(visits[prefix])
        prefix = max(
            children, key=lambda c: (rewards[c] / visits[c] + sqrt(bonus / visits[c]), rng.random())
        )
    return prefix


def choose(
    op: str, space: dict[str, list[int]], history: list[dict], base: dict[str, int], seed: int
) -> dict[str, int]:
    """Return an unseen configuration or a copy of base if all leaves were tried.

    Requires valid categorical configs and positive latencies on valid rows.
    'base' may also be an unmeasured upstream draft. It receives no reward.
    """
    if op not in SEARCH_OPS:
        raise ValueError(f"unknown search operation {op!r}")
    keys = sorted(space)
    # Repeated labels identify one leaf, including for UCT capacity checks.
    domain = [list(dict.fromkeys(space[k])) for k in keys]
    if not all(domain):
        raise ValueError("empty search dimension")

    def point(config):
        return tuple(config[k] for k in keys)

    records = [(point(h["config"]), h["us"] if h["valid"] else None) for h in history]
    seen = {x for x, _ in records}
    if len(seen) == prod(map(len, domain)):
        return base.copy()
    rng = Random(seed)
    policy = {"greedy": _greedy, "anneal": _anneal, "mcts": _mcts}[op]
    candidate = policy(domain, records, point(base), seen, rng)
    if candidate is None:
        # Local optimum or no valid neighbor. A lazy product needs at most
        # len(seen)+1 probes even when the Cartesian space itself is enormous.
        shuffled = [rng.sample(axis, len(axis)) for axis in domain]
        candidate = next(p for p in product(*shuffled) if p not in seen)
    return dict(zip(keys, candidate))
