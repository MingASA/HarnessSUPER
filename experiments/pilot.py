"""Run from repository root with python3 -m experiments.pilot. All five modes are cold starts."""

import argparse
import csv
import random
from contextlib import closing
from pathlib import Path

from harness_super import Options, run
from harness_super.archive import make_archive
from harness_super.journal import events, read
from harness_super.kernels import CPU

MODES = ["local", "random", "expert", "adaptive", "pair"]
FIELDS = "task seed mode calls baseline_us final_us speedup probes adopts grafts rollbacks wall_s".split()


def pilot(out, archive, calls, targets):
    tasks = {"cpu": CPU}
    if archive:
        for key, folder in (
            ("gate8", "."),
            ("down8", "parallel/down-w4a8"),
            ("gate16", "parallel/gate-up-w4a16"),
        ):
            tasks[key] = lambda path=archive / folder: make_archive(path)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "pilot.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for name in targets or tasks:
            task = tasks[name]()
            for seed in [7, 11, 19] if name == "cpu" else [7, 11, 19, 23, 29]:
                modes = MODES.copy()
                random.Random(seed).shuffle(modes)
                for mode in modes:
                    folder = out / f"{name}-{seed}-{mode}"
                    options = Options(
                        seed=seed,
                        calls=calls,
                        mode=mode if mode in ("adaptive", "pair") else "fixed",
                        start=mode if mode in MODES[:3] else "local",
                    )
                    result = run(task, folder, options, resume=(folder / "journal.sqlite").exists())
                    if result["status"] != "complete" or result["usage"]["calls"] != calls:
                        raise RuntimeError(f"Incomplete or unmatched budget in {folder}")
                    with closing(read(folder)) as db:
                        decisions = [r["data"]["record"]["result"] for r in events(db, "learn")]
                        probes = sum(r["data"]["phase"] == "local" for r in events(db, "precommit"))
                        adopts = sum(1 for _ in events(db, "promote"))
                    row = dict(
                        task=name,
                        seed=seed,
                        mode=mode,
                        calls=calls,
                        probes=probes,
                        adopts=adopts,
                        grafts=decisions.count("graft"),
                        rollbacks=decisions.count("rollback"),
                        wall_s=result["usage"]["wall_s"],
                    )
                    row.update({k: result[k] for k in ("baseline_us", "final_us", "speedup")})
                    writer.writerow(row)
                    f.flush()
                    print(folder, round(row["speedup"], 3), decisions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--calls", type=int, default=36)
    parser.add_argument("--tasks", nargs="+")
    args = parser.parse_args()
    pilot(args.out, args.archive, args.calls, args.tasks)
