"""Build the private draft and optionally render a PNG for every page.

Run .venv/bin/python paper/build.py [--preview .work/pages] from the repo root.
The English edition needs only DejaVu fonts. Use --zh for the archived Chinese
edition with SimSun and Microsoft YaHei. The manuscript, BibTeX file, saved
SVGs and meta_evidence.json are sufficient for rebuilding the PDF. Use
--audit runs/pilot to check all 90 pilot rows against the frozen journals.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
from collections import Counter
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import typst
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent


def evidence(runs):
    """Extract the physical query counts and Table 3 from the frozen pilot."""
    data = (HERE / "pilot.csv").read_bytes()
    counts = {mode: Counter() for mode in ("adaptive", "pair")}
    actions = {mode: {} for mode in counts}
    cases = {}
    engines, seen = set(), set()
    for row in csv.DictReader(data.decode("utf-8-sig").splitlines()):
        run = f"{row['task']}-{row['seed']}-{row['mode']}"
        if run in seen:
            raise ValueError(f"Duplicated pilot row {run}")
        seen.add(run)
        path = (runs / run / "journal.sqlite").resolve()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            statements = db.execute("SELECT kind,payload FROM events ORDER BY id")
            events = [(kind, json.loads(data)) for kind, data in statements]
        calls = [x["phase"] for kind, x in events if kind == "admit"]
        (start,) = [x for kind, x in events if kind == "start"]
        (finish,) = [x for kind, x in events if kind == "finish"]
        engines.add(start["engine"])
        fixed = row["mode"] not in counts
        options = start["options"]
        outcomes = [x["record"]["result"] for kind, x in events if kind == "learn"]
        fields = {
            "probes": sum(k == "precommit" and x["phase"] == "local" for k, x in events),
            "adopts": sum(k == "promote" for k, _ in events),
            "rollbacks": outcomes.count("rollback"),
            "grafts": outcomes.count("graft"),
            "wall_s": finish["usage"]["wall_s"],
            **{k: finish[k] for k in ("baseline_us", "final_us", "speedup")},
        }
        if (
            finish["status"] != "complete"
            or not len(calls) == int(row["calls"]) == finish["usage"]["calls"] == 36
            or options["seed"] != int(row["seed"])
            or options["mode"] != ("fixed" if fixed else row["mode"])
            or options["start"] != (row["mode"] if fixed else "local")
            or any(float(row[k]) != v for k, v in fields.items())
        ):
            raise ValueError(f"Pilot row disagrees with its journal in {run}")
        if fixed:
            continue
        counts[row["mode"]].update("branch" if type(p) is int else p for p in calls)
        for kind, event in events:
            if kind == "learn":
                record = event["record"]
                mode = actions[row["mode"]]
                mode.setdefault(record["id"], Counter())[record["result"]] += 1
        if run in ("cpu-11-adaptive", "gate8-11-adaptive"):
            cases[run] = {
                "plans": [x["plan"] for kind, x in events if kind == "precommit"],
                "pairs": [
                    {k: x[k] for k in ("trial", "repeat", "scores", "curves", "ids")}
                    for kind, x in events
                    if kind == "pair"
                ],
                "decisions": [
                    {k: x["record"][k] for k in ("id", "problem", "result")}
                    for kind, x in events
                    if kind == "learn"
                ],
            }
    if len(seen) != 90 or engines != {"92d3910b7c5170856a34"}:
        raise ValueError("Expected the frozen pilot engine aa9a975")
    return {
        "pilot_sha256": hashlib.sha256(data).hexdigest(),
        "engine": engines.pop(),
        "calls": counts,
        "actions": actions,
        "examples": cases,
    }


def build(preview=None, fonts=None, zh=False):
    incoming = [
        name
        for name in ("overview", "branches")
        if not (HERE / "figures" / f"{name}.svg").is_file()
    ]
    if incoming and preview is None:
        raise FileNotFoundError(f"Missing diagrams: {incoming}")
    with TemporaryDirectory() as tmp:
        # WSL machines may have thousands of unrelated Windows fonts.
        root = Path(
            fonts
            or os.getenv(
                "HS_PAPER_FONTS",
                "/mnt/c/Windows/Fonts" if zh else "/usr/share/fonts/truetype/dejavu",
            )
        )
        paths = []
        if zh and (root / "simsun.ttc").is_file() and (root / "msyh.ttc").is_file():
            for filename in ("simsun.ttc", "msyh.ttc", "msyhbd.ttc"):
                if (root / filename).is_file():
                    (Path(tmp) / filename).symlink_to((root / filename).resolve())
            paths.append(tmp)
        elif root.is_dir():
            paths.append(str(root))
        kwargs = dict(
            input=str(HERE / ("main.zh.typ" if zh else "main.typ")),
            root=str(HERE),
            font_paths=paths,
            sys_inputs={name: "pending" for name in incoming},
        )
        pdf, warnings = typst.compile_with_warnings(**kwargs, format="pdf")
        for warning in warnings:
            print(warning)
            if "unknown font" in str(warning).lower():
                required = "SimSun, Microsoft YaHei and DejaVu" if zh else "DejaVu"
                raise RuntimeError(f"Supply {required} fonts with --fonts.")
        reader = PdfReader(BytesIO(pdf))
        if not zh:
            cjk = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uff01-\uff60]")
            for i, page in enumerate(reader.pages, 1):
                if cjk.search(page.extract_text()):
                    raise RuntimeError(f"Unexpected CJK text in English edition on page {i}")
        filename = "HarnessSUPER.zh.pdf" if zh else "HarnessSUPER.pdf"
        path = (preview / "preview.pdf") if incoming else (HERE / filename)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(pdf)
        print(path, len(reader.pages), "pages")
        if preview:
            preview.mkdir(exist_ok=True, parents=True)
            pages = typst.compile(**kwargs, format="png", ppi=102)
            for index, page in enumerate([pages] if isinstance(pages, bytes) else pages, 1):
                (preview / f"page-{index}.png").write_bytes(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--zh", action="store_true", help="Build the archived Chinese edition")
    parser.add_argument("--fonts", type=Path)
    parser.add_argument("--audit", type=Path, help="Verify the evidence against original journals")
    args = parser.parse_args()
    if args.audit and evidence(args.audit) != json.loads(
        (HERE / "pilot_evidence.json").read_text()
    ):
        raise ValueError("Pilot evidence mismatch")
    build(args.preview, args.fonts, args.zh)
