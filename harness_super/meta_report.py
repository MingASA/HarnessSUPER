"""Build a private, self-contained HTML report from a completed research-policy tournament."""

from __future__ import annotations

import argparse
import json
import math
from difflib import unified_diff
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from .evolution import compare
from .report import details, table, text

_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Research policy history · HarnessSUPER</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f3;color:#143238;font:15px/1.6 system-ui,sans-serif;
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
header,main{max-width:1130px;padding:0 24px;margin:auto}
nav{background:#102d35;color:white}header,.line{display:flex;align-items:center;gap:8px 20px;flex-wrap:wrap}
header{padding-block:16px}header strong{margin-right:auto;font-size:18px}
header i,header a{color:#9cebd4;font-style:normal}header a{font-size:14px}
main{padding-block:32px 68px}a,summary{color:#006c59;text-decoration:none;font-weight:600;cursor:pointer}
a:hover,summary:hover{text-decoration:underline}h1,h2,h3,p{margin:.55em 0}
h1{font-size:clamp(28px,4vw,42px);letter-spacing:-.035em;line-height:1.1}
h2{font-size:23px;letter-spacing:-.02em}h3{font-size:17px}
small,.note,footer{font-size:13px;color:#4e666c}
.kicker{font-size:12px;letter-spacing:.1em;text-transform:uppercase;font-weight:700;color:#007461}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,222px),1fr));gap:14px;margin:18px 0}
.card,section,article{background:white;border:1px solid #d7e2df;border-radius:14px;padding:18px 20px}
.card b{display:block;font-size:26px;letter-spacing:-.03em}.card:first-child{background:#12343a;color:#93eed4}
.card:first-child small{color:#d2e7e4}section,footer{margin-top:18px}article{background:#f8fbfa;padding:14px 18px}
.warn,.summary{background:#fef2e5;border-left:4px solid #c97943;padding:10px 16px}
.summary{background:#e9f6f1;border-left-color:#00826a}
.scroll{overflow-x:auto;margin:14px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
td,th{padding:9px 12px;text-align:right;border-bottom:1px solid #d9e4e1}
td:first-child,th:first-child{text-align:left}th{font-size:12px;color:#476169;background:#eff5f3}
tr:hover{background:#f6faf8}.badge{display:inline-block;padding:2px 9px;border-radius:6px;
font-size:12px;text-transform:uppercase;font-weight:700;letter-spacing:.035em}
.good{background:#dbf6ec;color:#006553}.bad{background:#fce5d9;color:#914019}.tie{background:#ebebf9;color:#494681}
summary{padding:6px 0}details{margin:4px 0}code,pre{font:13px/1.5 ui-monospace,Consolas,monospace}
pre{background:#102b32;color:#d9efe8;border-radius:9px;padding:16px;white-space:pre-wrap;max-height:480px;overflow:auto}
pre span{display:block}.del{color:#ffc5ab}.add{color:#97f1d1}
.bar{display:flex;overflow:hidden;border-radius:10px;height:13px;margin:15px 0 8px}
.bar span{background:#00816c}.bar span:first-child{background:#b77d2c}.bar span:last-child{background:#5b5eb4}
:target{scroll-margin-top:20px}section:target{border-color:#79b9ab}
@media(max-width:650px){main,header,section,.card,article{padding-inline:13px}header strong{width:100%}}
</style><body><nav><header><strong>Harness<i>SUPER</i></strong><a href="#history">History</a>
<a href="#costs">Costs</a><a href="#policies">Final policy</a></header></nav><main id="top">
<div class="kicker">Private research · Policy evolution</div><h1>Should the research policy change?</h1>"""

_REFS = ("incumbent", "fixed")


def _tag(label, kind):
    return f'<span class="badge {kind}">{text(label)}</span>'


def _proposal(name, entry, parent, finalist):
    policy = entry["policy"]
    reason = entry["reason"]
    marker = _tag("Finalist", "good") if name == finalist else _tag("Screened out", "tie")
    parts = [
        f"<article><h3>{text(name)}　{marker}</h3><code>{text(entry['version'])}</code>",
        f"<p>{text(reason.get('hypothesis', ''))}</p>",
    ]
    edits = []
    for field in sorted((policy.keys() | parent.keys()) - {"rank"}):
        old, new = parent.get(field), policy.get(field)
        if old != new:
            edits.append(
                f"<tr><td>{text(field)}</td><td>{text(old)}</td><td><b>{text(new)}</b></td></tr>"
            )
    if edits:
        parts.append(table("Field Previous Proposed", edits))
    if parent["rank"] != policy["rank"]:
        changes = unified_diff(
            parent["rank"].splitlines(),
            policy["rank"].splitlines(),
            fromfile="incumbent",
            tofile=name,
            lineterm="",
        )
        code = []
        for line in changes:
            kind = "add" if line.startswith("+") else "del" if line.startswith("-") else ""
            code.append(f'<span class="{kind}">{text(line)}</span>')
        parts.append(
            "<details open><summary>Ranking code changes</summary><pre>"
            + "".join(code)
            + "</pre></details>"
        )
    else:
        parts.append('<p class="note">Ranking code unchanged.</p>')
    if "outcomes" in reason:
        counts = ", ".join(f"{text(k)} {text(v)}" for k, v in reason["outcomes"].items())
        parts.append('<p class="note">Prior outcomes · ' + (counts or "none") + "</p>")
    parts.append(details("Proposal rationale and evidence", reason))
    return "".join(parts) + "</article>"


def _cases(cases):
    """Lead with the endpoint, then allow inspection of full hashes and intervention traces."""
    rows = []
    for case in cases:
        for name, arm in [("shared prefix", case["prefix"]), *case["arms"].items()]:
            events = ", ".join(f"{text(e['id'])} → {text(e['result'])}" for e in arm["outcomes"])
            rows.append(
                f"<tr><td>{int(case['seed'])}</td><td>{text(name)}</td>"
                f"<td>{arm['final_us']:.3f}</td><td><code>{text(arm['artifact'][:12])}</code></td>"
                f"<td>{int(arm['usage']['calls'])}</td><td>{events or '—'}</td></tr>"
            )
    return (
        "<details><summary>Endpoints, artifact IDs and working-policy outcomes</summary>"
        + table("Seed Arm µs SHA-256 Calls Outcomes", rows)
        + details("Full evidence, execution order and resource use", cases)
        + "</details>"
    )


def _validation(g, margin):
    held = g["holdout"]
    winner = g["finalist"]
    threshold = math.log1p(margin)
    evidence = []
    tests = []
    matched = []
    for ref in _REFS:
        test = g["tests"][ref]
        gaps = test["log_gaps"]
        ties = 0
        for c, gap in zip(held, gaps, strict=True):
            a, b = c["arms"][winner], c["arms"][ref]
            tie = a["artifact"] == b["artifact"]
            ties += int(tie)
            tag = (
                _tag("Same artifact", "tie")
                if tie
                else _tag("Different", "good" if gap > 0 else "bad")
            )
            evidence.append(
                f"<tr><td>{int(c['seed'])}</td><td>{ref}</td><td>{a['final_us']:.3f}</td>"
                f"<td>{b['final_us']:.3f}</td><td>{gap:+.5f}</td><td>{tag}</td></tr>"
            )
        passed = _tag("Pass", "good") if test["passed"] else _tag("Fail", "bad")
        if ties == len(held):
            matched.append("the incumbent" if ref == "incumbent" else "fixed search")
        tests.append(
            f"<tr><td>{ref}</td><td>{math.exp(test['mean_log']):.4f}×</td>"
            f"<td>{test['mean_log']:+.5f}</td><td>{median(gaps):+.5f}</td><td>{min(gaps):+.5f}</td>"
            f"<td>{sum(x > 0 for x in gaps)}/{len(gaps)}</td><td>{ties}</td><td>{passed}</td></tr>"
        )
    failed = [ref for ref in _REFS if not g["tests"][ref]["passed"]]
    if matched:
        conclusion = (
            f"The incumbent stays. The finalist returned the same artifact as {' and '.join(matched)} "
            "on every validation seed, leaving no evidence of an advantage in that comparison."
        )
    elif failed:
        conclusion = f"The incumbent stays. The finalist missed the adoption threshold against {' and '.join(failed)}."
    else:
        conclusion = "The finalist cleared both comparisons and becomes the incumbent."
    return (
        f'<h3>Held-out validation · {text(winner)}</h3><p class="summary">{conclusion}</p>'
        + table(
            "Reference Geomean Mean&nbsp;log Median&nbsp;log Worst&nbsp;log Wins Ties Decision",
            tests,
        )
        + f"<p>Both comparisons must pass. For a {margin:.2%} margin, the mean and median log gaps must exceed {threshold:.5f}. "
        f"Over half of cases must improve and no gap may fall below {-threshold:.5f}.</p>"
        + table(
            "Seed Reference Finalist&nbsp;(µs) Reference&nbsp;(µs) Log&nbsp;gap Identity", evidence
        )
        + '<p class="note">Gap = ln(reference latency / finalist latency). A positive gap favors the finalist. '
        "Identical selected artifacts score zero even if timing differs. Geomean is exp(mean log gap). "
        "The adoption rule does not establish statistical significance.</p>" + _cases(held)
    )


def _generation(g, parent, margin):
    n = int(g["generation"])
    winner = g["finalist"]
    screening = g["screen"]
    scores = {name: compare(screening, name, "incumbent", 0)["mean_log"] for name in g["proposals"]}
    rows = [
        f"<tr><td>{text(name)}</td><td>{score:+.5f}</td><td>{math.exp(score):.4f}×</td></tr>"
        for name, score in scores.items()
    ]
    tie = sum(v == scores[winner] for v in scores.values()) > 1
    output = [
        f'<section id="g{n}"><div class="kicker">Generation {n}</div>',
        "<h2>What changed in the research policy?</h2>",
        "<p>These proposals change how the research team reviews the working policy. "
        "Each diff uses the incumbent at the start of this generation.</p>",
        '<div class="grid">',
    ]
    output.extend(_proposal(name, p, parent, winner) for name, p in g["proposals"].items())
    output.extend(
        [
            "</div><h3>Screening · discovery seeds only</h3>",
            table("Proposal Mean&nbsp;log&nbsp;gap&nbsp;vs&nbsp;incumbent Geomean", rows),
        ]
    )
    lead = (
        "The top screening scores tied. The first proposal among the tied leaders advanced."
        if tie
        else "The highest mean log gap determined the finalist."
    )
    output.extend(
        [
            f"<p>{lead} Screening selected <b>{text(winner)}</b>. Only fresh validation seeds can authorize adoption.</p>",
            _cases(screening),
            _validation(g, margin),
            "</section>",
        ]
    )
    return "".join(output)


def _costs(result, manifest):
    design = manifest["design"]
    total = result["usage"]
    prefix = 0
    stages = []
    rows = []
    for key, label in (("screen", "Screening"), ("holdout", "Validation")):
        cases = [case for g in result["generations"] for case in g[key]]
        shared = [c["prefix"]["usage"] for c in cases]
        forks = [a["usage"] for c in cases for a in c["arms"].values()]
        base = sum(int(u["calls"]) for u in shared)
        calls = sum(int(u["calls"]) for u in forks)
        elapsed = sum(u["wall_s"] for u in shared + forks)
        prefix += base
        stages.append(calls)
        rows.append(
            f"<tr><td>{label}</td><td>{len(cases)}</td><td>{base}</td>"
            f"<td>{calls}</td><td>{base + calls}</td><td>{elapsed:.3f}</td></tr>"
        )
    billed = prefix + sum(stages)
    chart = "".join(f'<span style="flex:{n}"></span>' for n in [prefix, *stages])
    data = [
        '<section id="costs"><h2>Where the budget went</h2>',
        f"<p>Each seed pays for a shared prefix once ({int(design['prefix'])} calls), then {int(design['calls'])} calls per fork. "
        "Branches reuse the settled checkpoint. Their internal comparisons and endpoint checks count toward the fork allowance.</p>",
        f'<div class="bar">{chart}</div><p class="note">Shared prefixes {prefix}　·　Screening forks {stages[0]}　·　Validation forks {stages[1]}</p>',
        table("Stage Seeds Prefix&nbsp;calls Fork&nbsp;calls Total&nbsp;calls Wall&nbsp;(s)", rows),
        f"<p><b>{billed} calls</b> across all stages. The design reserved {int(manifest['required'])} calls "
        f"under a cap of {int(design['budget'])}.</p>",
        f'<p class="note">Summed run time {total["wall_s"]:.3f} s　·　GPU {total["gpu_s"]:.3f} s　·　'
        f"Model calls {int(total['models'])}　·　Tokens {int(total['tokens'])}　·　USD {total['dollars']:.6f}</p>",
    ]
    if billed != total["calls"] or billed != manifest["required"]:
        data.append(
            '<p class="warn">Recorded calls and the design do not reconcile. Check the arm ledger before using this report.</p>'
        )
    return "".join(data) + "</section>"


def render(manifest, result):
    design = manifest["design"]
    generations = result["generations"]
    usage = result["usage"]
    task = manifest["task"]
    adopted = sum(g["verdict"] == "adopt" for g in generations)
    out = [
        _PAGE,
        f"<p>Master seed {int(design['seed'])}　·　Working start <b>{text(design['start'])}</b>　·　"
        f"Intervention protocol <b>{text(design['mode'])}</b></p>",
    ]
    if task.startswith("forge-humming-"):
        out.append(
            '<p class="warn"><b>Offline H200 archive replay.</b> Each lookup combines historical shape timings. '
            "Held-out seeds vary search decisions over the same archive. No new GPU measurements were made.</p>"
        )
    out.append('<div class="grid">')
    for label, value, caption in [
        ("Policy changes", f"{adopted} / {len(generations)}", "Generations adopted"),
        (
            "Validation seeds",
            sum(len(g["holdout"]) for g in generations),
            "Paired against two controls",
        ),
        ("Evaluation calls", f"{usage['calls']} / {design['budget']}", "Including shared prefixes"),
        ("Final policy", result["version"][:10], "Version prefix"),
    ]:
        out.append(
            f'<div class="card"><small>{label}</small><b>{text(value)}</b><small>{caption}</small></div>'
        )
    out.append(
        '</div><section id="history"><h2>Policy history</h2><p>The incumbent runs the current research policy. '
        "The fixed control continues the same working search without research interventions. "
        "Each finalist must clear both controls on the same held-out seeds.</p>"
    )
    timeline = []
    for g in generations:
        i = int(g["generation"])
        name = g["finalist"]
        tag = _tag(g["verdict"], "good" if g["verdict"] == "adopt" else "bad")
        ratios = "".join(f"<td>{math.exp(g['tests'][ref]['mean_log']):.4f}×</td>" for ref in _REFS)
        timeline.append(
            f'<tr><td><a href="#g{i}">Generation {i} ↘</a></td><td><code>{text(g["before"][:10])}</code></td>'
            f"<td>{text(name)} · <code>{text(g['proposals'][name]['version'][:10])}</code></td>"
            f"{ratios}"
            f"<td>{tag}</td><td><code>{text(g['after'][:10])}</code></td></tr>"
        )
    out.append(
        table(
            "Round Incumbent Finalist vs&nbsp;incumbent vs&nbsp;fixed Verdict Active&nbsp;policy",
            timeline,
        )
    )
    out.append(
        '<p class="note">Ratios compare reference and finalist endpoint latencies on held-out seeds. Above 1× favors the finalist.</p>'
    )
    out.append(details("Starting evidence and precommitted design", manifest) + "</section>")
    parent = manifest["initial"]
    for g in generations:
        out.append(_generation(g, parent, design["margin"]))
        if g["verdict"] == "adopt":
            parent = g["proposals"][g["finalist"]]["policy"]
    out.extend(
        [
            _costs(result, manifest),
            '<section id="policies"><h2>Active research policy</h2>',
            f"<code>{text(result['version'])}</code><pre>{text(result['policy']['rank'])}</pre>",
            details("All active policy fields", result["policy"]),
            f'<p class="note">Task fingerprint　<code>{text(task)}</code></p></section>',
            '<footer>Private experiment · Contains recorded policy code and evaluation data.　<a href="#top">Back to top ↑</a></footer></main></body></html>',
        ]
    )
    return "".join(out)


def generate(directory):
    root = Path(directory)
    manifest = json.loads((root / "design.json").read_text(encoding="utf-8"))
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    html = render(manifest, result)
    with NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False) as tmp:
        tmp.write(html)
    return Path(tmp.name).replace(root / "report.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(generate(parser.parse_args().directory))


if __name__ == "__main__":
    main()
