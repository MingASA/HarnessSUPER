"""Build the private draft and optionally render a PNG for every page.

Run .venv/bin/python paper/build.py [--preview .work/pages] from the repo root.
The inputs are the manuscript, BibTeX file and saved SVGs. Rebuilding this PDF
does not need access to the original H200 ledger or to external services.
"""

import argparse
import csv
import hashlib
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import typst
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent


def evidence(runs):
    """Extract the physical query counts and Table 3 from the frozen pilot."""
    data = (HERE / "pilot.csv").read_bytes()
    counts = {mode: Counter() for mode in ("adaptive", "pair")}
    cases = {}
    engines = set()
    for row in csv.DictReader(data.decode("utf-8-sig").splitlines()):
        if row["mode"] not in counts:
            continue
        run = f"{row['task']}-{row['seed']}-{row['mode']}"
        path = (runs / run / "journal.sqlite").resolve()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            statements = db.execute("SELECT kind,payload FROM events ORDER BY id")
            events = [(kind, json.loads(data)) for kind, data in statements]
        calls = [x["phase"] for kind, x in events if kind == "admit"]
        if len(calls) != int(row["calls"]):
            raise ValueError(f"Unexpected query count in {run}")
        counts[row["mode"]].update("branch" if type(p) is int else p for p in calls)
        engines.update(x["engine"] for kind, x in events if kind == "start")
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
    if engines != {"92d3910b7c5170856a34"}:
        raise ValueError("Expected the frozen pilot engine aa9a975")
    return {
        "pilot_sha256": hashlib.sha256(data).hexdigest(),
        "engine": engines.pop(),
        "calls": counts,
        "examples": cases,
    }


def build(preview=None, fonts=None):
    incoming = [
        name
        for name in ("overview", "branches")
        if not (HERE / "figures" / f"{name}.svg").is_file()
    ]
    if incoming and preview is None:
        raise FileNotFoundError(f"Missing diagrams: {incoming}")
    with TemporaryDirectory() as tmp:
        # WSL machines may have thousands of unrelated Windows fonts.
        root = Path(fonts or os.getenv("HS_PAPER_FONTS", "/mnt/c/Windows/Fonts"))
        paths = []
        if (root / "simsun.ttc").is_file() and (root / "msyh.ttc").is_file():
            for filename in ("simsun.ttc", "msyh.ttc", "msyhbd.ttc"):
                if (root / filename).is_file():
                    (Path(tmp) / filename).symlink_to((root / filename).resolve())
            paths.append(tmp)
        elif root.is_dir():
            paths.append(str(root))
        kwargs = dict(
            input=str(HERE / "main.typ"),
            root=str(HERE),
            font_paths=paths,
            sys_inputs={name: "pending" for name in incoming},
        )
        pdf, warnings = typst.compile_with_warnings(**kwargs, format="pdf")
        for warning in warnings:
            print(warning)
            if "unknown font" in str(warning).lower():
                raise RuntimeError("Supply SimSun, Microsoft YaHei and DejaVu fonts with --fonts.")
        path = (preview / "preview.pdf") if incoming else (HERE / "HarnessSUPER.pdf")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(pdf)
        print(path, len(PdfReader(path).pages), "pages")
        if preview:
            preview.mkdir(exist_ok=True, parents=True)
            pages = typst.compile(**kwargs, format="png", ppi=102)
            for index, page in enumerate([pages] if isinstance(pages, bytes) else pages, 1):
                (preview / f"page-{index}.png").write_bytes(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--fonts", type=Path)
    parser.add_argument("--audit", type=Path, help="Verify the evidence against original journals")
    args = parser.parse_args()
    if args.audit and evidence(args.audit) != json.loads(
        (HERE / "pilot_evidence.json").read_text()
    ):
        raise ValueError("Pilot evidence mismatch")
    build(args.preview, args.fonts)
