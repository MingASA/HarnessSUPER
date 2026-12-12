"""Extract the post-pilot worked example and draw its decision boundary.

Run python3 paper/evolution_figure.py to render the frozen evidence. With
--audit PATH, also compare the extract with the local tournament exports.
The full journal check is python3 -m harness_super.audit_meta PATH.
"""

import argparse
import json
from pathlib import Path

from figures import INK, PAPER, RUST, TEAL, Figure


def extract(root):
    design = json.loads((root / "design.json").read_text())
    result = json.loads((root / "result.json").read_text())
    compact = []
    for g in result["generations"]:
        winner = g["finalist"]
        compact.append(
            dict(
                proposal=g["proposals"][winner],
                finalist=winner,
                selection=json.loads(
                    (root / f"round-{g['generation']}" / "finalist.json").read_text()
                ),
                holdout=[
                    dict(
                        seed=c["seed"],
                        arms={
                            name: {k: arm[k] for k in ("final_us", "artifact")}
                            for name, arm in c["arms"].items()
                        },
                    )
                    for c in g["holdout"]
                ],
                gates=g["tests"],
                verdict=g["verdict"],
                after=g["after"],
            )
        )
    return dict(manifest=design, calls=result["usage"]["calls"], rounds=compact)


def diagram(data):
    f = Figure(107, "Replaying the cost of intervening at a recorded review")
    pivot = data["rounds"][1]["proposal"]["reason"]["replay"]
    prior = data["manifest"]["initial"]["price_weight"]
    new = pivot["weight"]
    boundary = pivot["threshold"]
    lo, hi = 0.18, 0.54

    def x(weight):
        return 4 + 440 * (weight - lo) / (hi - lo)

    a, b, c = x(prior), x(boundary), x(new)
    f.box(4, 40, b - 4, 27, TEAL, 0.10)
    f.box(b, 40, 444 - b, 27, RUST, 0.10)
    f.text(3, 12, f"Current weight  {prior:.2f}", color=TEAL, bold=True)
    f.text(3, 26, f"Continue score  {pivot['keep']:.4f}", size=9)
    f.text(445, 12, f"Proposed weight  {new:.6f}", "end", RUST, 9.5, True)
    f.text(445, 26, f"Continue score  {pivot['predicted_keep']:.4f}", "end", size=9)
    for pos, color in ((a, TEAL), (c, RUST)):
        f.line(pos, 31, pos, 53, color, 1.2)
        f.dot(pos, 53, 3.2, color)
    f.line(b, 38, b, 82, INK, 1.15)
    f.text(200, 57, "Run a trial", "middle", TEAL, 10, True)
    f.text(399, 57, "Continue", "middle", RUST, 10, True)
    f.text(4, 81, "Increasing intervention cost weight  →", size=8.9)
    f.text(b, 96, f"Decision boundary  {boundary:.6f}", "middle", INK, 9.2, True)
    f.save(PAPER / "figures" / "boundary.svg")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path)
    args = p.parse_args()
    data = json.loads((PAPER / "meta_evidence.json").read_text())
    if args.audit and extract(args.audit) != data:
        raise ValueError("Post-pilot example does not match tournament exports")
    diagram(data)
