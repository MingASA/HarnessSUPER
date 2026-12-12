"""Run from the project root with python3 -m examples.plug_in --out runs/maximin."""

import argparse
import json
from itertools import product
from random import Random

from harness_super import Options, run
from harness_super.plugins import register
from harness_super.sql_task import make_sql


def maximin(task, history, base, seed):
    """Maximize minimum Hamming distance to earlier designs on a small discrete grid."""
    rng = Random(seed)
    space = task["space"]
    keys = sorted(space)
    tried = [tuple(row["config"][k] for k in keys) for row in history]
    anchor = tuple(base[k] for k in keys)

    def distance(x, y):
        return sum(a != b for a, b in zip(x, y))

    def score(x):
        separation = min((distance(x, y) for y in tried), default=0)
        # At equal coverage, prefer a design closer to the upstream draft.
        return separation, -distance(x, anchor), rng.random()

    # Enumerate the 32 SQL designs cheaply. The host measures just one.
    winner = max(product(*(space[k] for k in keys)), key=score)
    return dict(zip(keys, winner))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    register("maximin", maximin, version="1.0")
    program = {
        "nodes": [{"op": "plugin:maximin", "parent": -1, "count": 1}],
        "window": 32,
        "prompt": "",
        "score": 0,
    }
    result = run(make_sql(), args.out, Options(program=program, mode="fixed", calls=12))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
