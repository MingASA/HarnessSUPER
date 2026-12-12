"""Private CLI. Deliberately no automatic model or network configuration."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .archive import make_archive
from .edits import SCOPES
from .journal import events, manifest, read, snapshot
from .kernels import make_task
from .meta import STUDIES
from .runtime import Options, run
from .working import best, digest, encode, preset


def show(directory, kind=None, checkpoint=None):
    with closing(read(directory)) as db:
        if kind:
            for event in events(db, None if kind == "all" else kind):
                print(encode(event))
            return
        info = manifest(db)
        state = snapshot(db, checkpoint)
        print(info["task"], info["options"]["mode"], "seed", info["options"]["seed"])
        if checkpoint is None:
            for row in events(db):
                e, data = row["type"], row["data"]
                if e == "review":
                    print(
                        f"#{row['id']} {data['diagnosis']['primary']} →",
                        data.get("selected", {}).get("id", data.get("reason")),
                    )
                if e == "learn":
                    r = data["record"]
                    print(f"#{row['id']} {r['id']} → {r['result']}", encode(r["local"]))
                if e == "finish":
                    print(data["status"], data.get("reason", ""), encode(data["usage"]))
                    if data.get("speedup"):
                        print(f"Selected / initial speed ratio {data['speedup']:.3f}×")
        print("Checkpoint", state["checkpoint"], "program", digest(state["program"]))
        print(encode(state["program"]))
        if state["history"]:
            print("Search incumbent", encode(best(state["history"])))


def main():
    p = argparse.ArgumentParser(prog="harness-super")
    sub = p.add_subparsers(dest="command", required=True)
    for action in ("run", "resume", "inspect", "export"):
        q = sub.add_parser(action)
        q.add_argument("directory", type=Path)
        if action == "export":
            q.add_argument("--kind", default="all")
        elif action == "inspect":
            q.add_argument("--checkpoint", type=int)
        else:
            q.add_argument("--archive", help="private Humming experiment directory")
            if action == "run":
                q.add_argument("--task", choices=["cpu", "triton", "archive", "sql"], default="cpu")
                q.add_argument("--mode", choices=["fixed", "pair", "adaptive"], default="adaptive")
                q.add_argument(
                    "--start",
                    default="local",
                    help="local, expert, portfolio, lab, random, greedy, anneal, mcts, tpe or model",
                )
                q.add_argument("--program", type=Path, help="JSON working policy")
                q.add_argument("--recipes", type=Path, help="additional JSON research recipes")
                q.add_argument("--calls", type=int, default=36)
                q.add_argument("--seed", type=int, default=7)
                q.add_argument("--wall-s", type=float)
                q.add_argument("--gpu-s", type=float)
                q.add_argument("--tokens", type=int, default=0)
                q.add_argument("--dollars", type=float)
                q.add_argument("--model", type=Path, help="loopback model JSON")
                q.add_argument(
                    "--designer-model",
                    type=Path,
                    help="optional distinct loopback model for meta design",
                )
                q.add_argument("--panel", choices=["council", "solo", "auto"], default="council")
                q.add_argument(
                    "--agenda", type=Path, help="test explicit edits at ordinary-step boundaries"
                )
                q.add_argument(
                    "--grants", nargs="*", choices=sorted(SCOPES), help="writable mechanism scopes"
                )
                q.add_argument("--critic-model", type=Path, help="independent loopback reviewer")
                q.add_argument("--edits", choices=["point", "swap", "both"], default="both")
                q.add_argument("--allow-tpe", action="store_true")
                g = q.add_mutually_exclusive_group()
                g.add_argument("--learn", type=Path, help="transfer only prior meta experience")
                g.add_argument(
                    "--fork", type=Path, help="inherit full checkpoint into a new budget"
                )
                q.add_argument(
                    "--checkpoint", type=int, help="fork or learn from this checkpoint ID"
                )
    sub.add_parser("studies")
    sub.add_parser("preset").add_argument("name")
    a = p.parse_args()
    try:
        if a.command == "studies":
            for s in STUDIES.values():
                print(s["id"], s["finding"], s["caveat"], s["url"])
            return
        if a.command == "preset":
            print(json.dumps(preset(a.name), indent=2))
            return
        if a.command in ("inspect", "export"):
            return show(a.directory, getattr(a, "kind", None), getattr(a, "checkpoint", None))
        if a.command == "resume":
            with closing(read(a.directory)) as db:
                name = manifest(db)["task"]
        else:
            name = a.task
        if name == "archive":
            if not a.archive:
                p.error("archive requires --archive PATH")
            task = make_archive(a.archive)
        elif name == "sql":
            from .sql_task import make_sql

            task = make_sql()
        else:
            task = make_task(name)
        if a.command == "resume":
            result = run(task, a.directory, resume=True)
        else:
            if a.checkpoint and not (a.learn or a.fork):
                p.error("--checkpoint needs --learn or --fork")

            def load(path):
                return json.loads(path.read_text()) if path else None

            options = Options(
                seed=a.seed,
                calls=a.calls,
                mode=a.mode,
                start=a.start,
                wall_s=a.wall_s,
                gpu_s=a.gpu_s,
                tokens=a.tokens,
                dollars=a.dollars,
                allow_tpe=a.allow_tpe,
                model=load(a.model),
                program=load(a.program),
                recipes=load(a.recipes),
                grants=a.grants,
                panel=a.panel,
                edits=a.edits,
                agenda=load(a.agenda),
                designer_model=load(a.designer_model),
                critic_model=load(a.critic_model),
            )
            result = run(
                task, a.directory, options, learn=a.learn, fork=a.fork, checkpoint=a.checkpoint
            )
        show(a.directory)
        if result["status"] != "complete":
            raise SystemExit(2)
    except (ValueError, RuntimeError, OSError, sqlite3.Error, KeyError, TypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
