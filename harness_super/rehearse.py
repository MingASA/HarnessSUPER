"""Replay a research ranker or cost weight up to the first changed decision.

Bids, posterior draws, reviewer input and actual intervention prices stay fixed.
This estimates where an experiment becomes necessary, never its outcome.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from .journal import events, manifest, read
from .research_policy import ResearchPolicy


def _choice(bids, policy, keep):
    scored = [(policy.scorer(b["features"], {}), b) for b in bids]
    value, top = max(scored, key=lambda pair: pair[0])
    return dict(
        bid=value,
        keep=keep,
        decision="challenge" if value > keep else "continue",
        action=top["id"] if value > keep else None,
        program=top["version"] if value > keep else None,
    )


def rehearse(directory, payload):
    candidate = ResearchPolicy.load(payload)
    with closing(read(directory)) as db:
        info = manifest(db)
        options = info["options"]
        original = ResearchPolicy.load(options.get("policy"), options["panel"])
        if original.version != info.get("policy_version"):
            raise ValueError("the journal needs a matching versioned research policy")
        if options.get("agenda") is not None or options.get("critic_model"):
            raise ValueError("an agenda or a model veto requires live forks")
        edits = sorted(k for k, v in asdict(original).items() if getattr(candidate, k) != v)
        if set(edits) - {"rank", "price_weight"}:
            raise ValueError(
                "changes to review timing, organization or trial length need live forks"
            )
        if next(events(db, "finish"), {}).get("data", {}).get("status") != "complete":
            raise ValueError("use a complete journal")
        rows = []
        changed = None
        for event in events(db, "review"):
            r = event["data"]
            if not r["bids"]:
                continue
            if r["policy_version"] != original.version:
                raise ValueError("policy changed during the run")
            bids = r["bids"]
            fractions = {b["features"]["budget_fraction"] for b in bids}
            if len(fractions) != 1:
                raise ValueError("inconsistent trial prices")
            for bid in bids:
                reconstructed = original.scorer(bid["features"], {})
                if not math.isclose(reconstructed, bid["utility"], abs_tol=1e-12):
                    raise ValueError("original bid cannot be reproduced")
            fraction = fractions.pop()
            old = _choice(bids, original, r["keep"])
            new = _choice(
                bids,
                candidate,
                r["keep"] + (candidate.price_weight - original.price_weight) * fraction,
            )
            keys = ("decision", "action", "program")
            observed = (r["decision"], None, None)
            if r["decision"] == "challenge":
                observed = ("challenge", r["selected"]["id"], r["selected"]["version"])
            if tuple(old[k] for k in keys) != observed:
                raise ValueError("logged action cannot be explained by the recorded bids")
            rows.append(dict(review=event["id"], checkpoint=r["checkpoint"], old=old, new=new))
            if any(old[k] != new[k] for k in keys):
                changed = event["id"]
                break
    return dict(
        original=original.version,
        candidate=candidate.version,
        changed_fields=edits,
        first_change=changed,
        reviews=rows,
        new_calls=0,
        outcome="unmeasured" if rows else "no priced decisions",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("policy", type=Path, help="research policy JSON or a proposals.json")
    parser.add_argument("--proposal", help="select a candidate from proposals.json")
    args = parser.parse_args()
    try:
        payload = json.loads(args.policy.read_text())
        if args.proposal:
            item = payload["proposals"][args.proposal]
            payload = item["policy"]
            if item["version"] != ResearchPolicy.load(payload).version:
                raise ValueError("changed proposal version")
        print(json.dumps(rehearse(args.run, payload), indent=2))
    except (ValueError, KeyError, OSError, TypeError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
