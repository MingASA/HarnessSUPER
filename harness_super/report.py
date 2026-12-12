"""Standalone, script-free private report rendered from a read-only journal."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from contextlib import closing
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

from .journal import events, read, snapshot

_HEAD = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>HarnessSUPER · 运行报告</title><style>
*{box-sizing:border-box}body{margin:0;color:#153036;background:#f1f5f3;font:15px/1.65 system-ui,sans-serif;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
main,nav{max-width:1136px;margin:auto;padding:0 22px}main{padding-block:28px 68px}
header{background:#153036;color:white}nav,.key,.bar{display:flex;align-items:center;flex-wrap:wrap;gap:8px 18px}
nav{padding-block:14px}nav a{color:#c7e8df;font-size:14px}nav b{font-size:19px;margin-right:auto}nav i{color:#75e6c9;font-style:normal}
a{color:#00695a;text-decoration:none}a:hover{text-decoration:underline}
h1,h2,h3,p{margin:.5em 0}h1{font-size:clamp(24px,4vw,36px);line-height:1.3}h2{font-size:20px}h3{font-size:16px}
small,.note,footer,.key{color:#50656b;font-size:13px}
.tag{padding:3px 10px;border-radius:6px;background:#e7f4ef;color:#007863;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px}
section,.card,.case{background:white;border:1px solid #d8e3e0;border-radius:14px;padding:18px 22px}
section,.grid,footer{margin-top:18px}.card strong{display:block;font-size:28px}
.card:first-child{background:#153036;color:#9cebd4}.card:first-child small{color:#cde2dd}
.warn{border-left:4px solid #ce7250;background:#fff5ee;padding:9px 14px}
.bar{height:10px;border-radius:5px;overflow:hidden;margin:14px 0 8px;gap:0;align-items:stretch}
.main{--c:#007863}.fork{--c:#ce7250}.test{--c:#5753b6}.miss{--c:#908b86}
.bar span,.key b{background:var(--c)}.key b{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
svg{display:block;min-width:600px;width:100%}svg text{font-size:13px;fill:#50656b}
circle{fill:var(--c);stroke:white;stroke-width:1.3}svg a:hover circle,svg a:focus circle{stroke:#112728;stroke-width:3}
details{margin:.4em 0}summary{cursor:pointer;color:#15574c;font-weight:600;padding:6px 0}
.case{padding:10px 16px;margin:12px 0;background:#fcfefd}.case[open]>summary{border-bottom:1px solid #d8e3e0}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
td,th{text-align:left;padding:9px 10px;white-space:nowrap;border-bottom:1px solid #d8e3e0;vertical-align:top}
th{font-size:12px;color:#50656b;background:#f0f6f4}td a{font-weight:600}
td details,td summary{margin:0;padding:0}td details{max-width:370px;white-space:normal}tr:hover{background:#f6faf8}tr:target{background:#fff0be}
tr:target,.src:target{scroll-margin-top:24px}.src{display:none}.src:target{display:block}
code,pre{font:13px/1.5 ui-monospace,Consolas,monospace;overflow-wrap:anywhere}
pre{background:#102b32;color:#daefe8;border-radius:9px;padding:16px;white-space:pre-wrap;overflow:auto;max-height:480px}
input{accent-color:#007863}label{cursor:pointer;margin-right:14px;white-space:nowrap}
#kept:checked~div tbody tr:not(.main):not(:target),#other:checked~div tbody tr:not(.fork):not(:target),
#failed:checked~div tbody tr:not(.bad):not(:target){display:none}
@media(max-width:660px){section,main,nav,.card{padding-inline:12px}.grid{grid-template-columns:1fr 1fr}.card strong{font-size:22px}}
</style><body><header><nav><b>Harness<i>SUPER</i></b><a href="#trend">搜索轨迹</a><a href="#reviews">干预与学习</a><a href="#ledger">测量账本</a><a href="#code">代码与版本</a></nav></header><main id="top">"""
_OUTCOME = {
    "graft": "沿用旧机制，接收新首步",
    "reject": "保留旧机制",
    "rollback": "回滚机制",
    "retain": "保留新机制",
    "censored": "证据不全，跳过学习",
}
_ARM = {
    "new": "新机制",
    "old": "旧机制",
    "transfer": "移交首步",
    "reverse": "反向移交",
    "baseline": "复核初始",
    "selected": "复核候选",
    "active": "常规搜索",
    "censored": "证据不全",
}
_LABEL = {"main": "进入主线", "fork": "未进入主线", "test": "末次复核", "miss": "已记账，缺测"}
_ISSUE = {
    "plateau": "进展停滞",
    "coverage": "部分参数未探索",
    "invalid": "验证失败",
    "worker": "工作层求助",
}


def text(x):
    return escape(str(x))


def details(label, obj):
    data = text(json.dumps(obj, ensure_ascii=False, indent=2))
    return f"<details><summary>{text(label)}</summary><pre>{data}</pre></details>"


def link(i):
    return f'<a href="#e{int(i)}">#{int(i)}</a>'


def table(head, rows):
    cols = "".join(f"<th>{x}</th>" for x in head.split())
    return (
        f'<div class="scroll"><table><thead><tr>{cols}</tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
    )


def chart(points, inherited):
    """Retrospective best on retained path. Count every admission, even if abandoned."""
    values = [v for _, _, _, v in points if v]
    if inherited:
        values.append(inherited)
    if not values or not points:
        return "<p>暂无有效计时。</p>"
    lo, hi = math.log(min(values)), math.log(max(values))
    pad = max((hi - lo) * 0.08, 0.02)
    lo, hi = lo - pad, hi + pad
    size = len(points)

    def y(v):
        return round(222 - (math.log(v) - lo) * 200 / (hi - lo), 1)

    def x(i):
        return round(80 + 882 * (i - 1) / max(size - 1, 1), 1)

    out = [
        '<div class="scroll"><svg viewBox="0 0 990 260" role="group" aria-label="时延与测量次数">'
    ]
    for j in range(5):
        v = math.exp(lo + (hi - lo) * j / 4)
        out.append(
            f'<path d="M80 {y(v)}H962" stroke="#dde8e4"/><text x="70" y="{y(v) + 4}" text-anchor="end">{v:.4g}</text>'
        )
    tick = max(2, math.ceil(size / 8))
    for i in sorted({1, size, *range(tick, size, tick)}):
        out.append(f'<text x="{x(i)}" y="249" text-anchor="middle">{i}</text>')
    path = f"M80 {y(inherited)}" if inherited else ""
    current = inherited
    marks = []
    for index, eid, category, v in points:
        if v and category == "main" and (current is None or v < current):
            path += f"H{x(index)}V{y(v)}" if path else f"M{x(index)} {y(v)}"
            current = v
        if v:
            marks.append(
                f'<a href="#e{eid}"><title>第 {index} 次 · {_LABEL[category]} · {v:.4f} µs · #{eid}</title>'
                f'<circle class="{category}" cx="{x(index)}" cy="{y(v)}" r="5"/></a>'
            )
    if path:
        out.append(f'<path d="{path}H{x(size)}" fill="none" stroke="#007863" stroke-width="2.5"/>')
    return "".join(out + marks) + "</svg></div>"


def trial(number, plan, rows, winner):
    bridge = plan["bridge"]
    cross = plan.get("cross", False)
    metric = "平均对数改进" if plan["metric"] == "area" else "终点对数改进"
    body = [
        f"<h3>实验 #{number} · {metric} · 每臂 {plan['horizon']} 步</h3>",
        f'<p class="note">预设门槛 {plan["margin"]:.4f}　处理结果为{text(_ARM.get(winner, "待定"))}。总差为正表示新机制得分更高，对数差不等于整次任务的加速比。</p>',
    ]
    arms = ["old", "new"]
    differences = ["total"]
    if bridge:
        arms.append("transfer")
        if cross:
            arms.append("reverse")
            body.append(
                "<p>移交臂从新机制首步出发，由旧机制继续。反向移交臂从旧机制首步出发，由新机制继续。"
                "相同编号表示共享一次测量，账本只计一次。</p>"
            )
        else:
            differences += ["first", "residual"]
            body.append(
                "<p>总差 = 首步项 + 剩余项。移交臂共享新机制的第一次测量，之后由旧机制继续。首步项比较移交与旧机制，剩余项比较新机制与移交。</p>"
            )
    labels = (
        "重复 旧机制 新机制 "
        + ("移交臂 " if bridge else "")
        + ("反向移交臂 " if cross else "")
        + "总差"
        + (" 首步项 剩余项" if bridge and not cross else "")
    )
    pairs = []
    for r in rows:
        cells = [f"<td>{r['repeat'] + 1}</td>"]
        for arm in arms:
            links = " ".join(link(e) for e in r["ids"][arm])
            cells.append(f"<td>{r['scores'][arm]:+.4f}<br>{links}</td>")
        cells.extend(f"<td><b>{r[k]:+.4f}</b></td>" for k in differences)
        pairs.append("<tr>" + "".join(cells) + "</tr>")
    body.append(table(labels, pairs))
    if cross:
        body.append(
            "<h3>更换首步之后，新机制还能带来收益吗？</h3>"
            "<p>首步项固定后续机制，只换首步。比较后续收益时，固定首步，只换后续机制。"
            "交互项等于新首步后的收益减去旧首步后的收益。正值表示后续机制更受益于新首步。</p>"
        )
        effects = []
        for r in rows:
            values = [
                r["first"],
                r["first_if_new"],
                r["after_old"],
                r["after_new"],
                r["interaction"],
            ]
            cells = "".join(f"<td>{v:+.4f}</td>" for v in values)
            effects.append(f"<tr><td>{r['repeat'] + 1}</td>{cells}</tr>")
        body.append(
            table(
                "重复 首步项·旧机制继续 首步项·新机制继续 旧首步后收益 新首步后收益（剩余项） 交互项",
                effects,
            )
        )
        body.append(
            "<p>总差可沿两条路径分解。旧机制继续时的首步项加上新首步后收益，"
            "或新机制继续时的首步项加上旧首步后收益，均得到总差。</p>"
            '<p class="note">试用新机制需要总差、旧首步后收益、新首步后收益三项分别过关。'
            "每项的均值与中位数都要超过门槛，严格过半的重复为正，"
            "每次终点退化均在容许范围内，获胜臂的测量全部有效，且比较双方至少一次走了不同路径。"
            "若新机制未通过，但移交臂对旧机制的比较通过，可接收首步并沿用旧机制。"
            "交互项用于解释，不能单独决定试用。</p>"
        )
    body.append(details("逐步时延曲线、随机种子与执行次序", rows))
    return "".join(body)


def reviews(kinds):
    learned = {d["review"]: {"record": d} for d in kinds["promote"].values()}
    learned.update({d["record"]["review"]: d for d in kinds["learn"].values()})
    pairs = defaultdict(list)
    for r in kinds["pair"].values():
        pairs[r["trial"]].append(r)
    out = ['<section id="reviews"><h2>干预与学习</h2>']
    if not kinds["review"]:
        out.append("<p>本次运行没有触发研究层评议。</p>")
    for i, review in kinds["review"].items():
        diagnosis = review["diagnosis"]
        issue = diagnosis["primary"]
        label = text(_ISSUE.get(issue, issue))
        entry = learned.get(i, {})
        record = entry.get("record", {})
        decision = review.get("decision") == "challenge"
        result = _OUTCOME.get(record.get("result"), "待完成" if decision else "继续搜索")
        opened = " open" if decision else ""
        out.append(
            f'<details class="case"{opened}><summary>#{i}　{label}　<span class="tag">{result}</span></summary>'
        )
        out.append("<p>工作层证据　" + "　".join(link(e) for e in diagnosis["evidence"]) + "</p>")
        if "policy_version" in review:
            out.append(
                details("本次评议的研究策略版本", {"policy_version": review["policy_version"]})
            )
        if decision:
            chosen = review["selected"]
            out.append(
                f"<p><b>{text(chosen['id'])}</b>　{text(chosen['hypothesis'])}</p>"
                f'<p class="note">参考机制　{text(" / ".join(chosen["sources"]))}</p>'
            )
            if "patch" in chosen:
                patch = chosen["patch"]
                mode = "单点修改" if patch["mode"] == "point" else "整体或算法切换"
                scopes = ", ".join(sorted({x["scope"] for x in patch["changes"]}))
                out.append(f"<p>{mode}　·　{text(scopes)}　·　{text(review.get('panel', ''))}</p>")
                out.append(details("查看变更前后与回滚版本", patch))
            for key in ("local", "delayed"):
                if key not in record:
                    continue
                verdict = record[key]
                t = int(verdict["trial"])
                pre = kinds["precommit"][t]
                if key == "delayed":
                    out.append("<h3>后续检查</h3>")
                out.append(trial(t, pre["plan"], pairs[t], verdict["winner"]))
                if key == "local":
                    out.append(details("原机制与候选机制", {"old": pre["old"], "new": pre["new"]}))
            if "next_review_after" in entry and review.get("panel") != "agenda":
                out.append(
                    f"<p>下次评议前至少执行 {int(entry['next_review_after'])} 步常规搜索。　经验指纹 <code>{text(entry['meta'])}</code></p>"
                )
        else:
            out.append("<p>" + text(review.get("reason", "")) + "</p>")
        out.append(details("诊断、候选报价与审查意见", review) + "</details>")
    return "".join(out) + "</section>"


def ledger(kinds, sources, state):
    accepted = {x["event"] for x in state["history"]}
    readings = {d["ticket"]: (i, d) for i, d in kinds["measurement"].items()}
    rows, points = [], []
    counts = Counter()
    inherited = []

    def row(index, i, entry, obs, category):
        label = "继承" if category == "prior" else _LABEL[category]
        role = _ARM.get(entry.get("arm", ""), "初始测量" if category != "prior" else "历史记录")
        phase = entry.get("phase")
        if type(phase) is int:
            role += f" · 实验 #{phase}"
        config = "　".join(f"{k}={v}" for k, v in entry["config"].items())
        value = "缺测"
        source = "—"
        if obs:
            value = f"{obs['us']:.3f}" if obs["valid"] else "无效"
            srcid = sources[obs["artifact"]][0]
            source = f'<a href="#src{srcid}">查看</a>'
        evidence = details(config, dict(admission=entry, measurement=obs))
        failed = " bad" if not obs or not obs["valid"] else ""
        return (
            f'<tr id="e{i}" class="{category}{failed}"><td>{index}</td><td>#{i}</td>'
            f"<td>{label}</td><td>{role}</td><td><b>{value}</b></td>"
            f"<td>{evidence}</td><td>{source}</td></tr>"
        )

    for i, obs in kinds["inherited"].items():
        if obs["valid"]:
            inherited.append(obs["us"])
        rows.append(row("—", i, {"config": obs["config"]}, obs, "prior"))
    for j, (ticket, entry) in enumerate(kinds["admit"].items(), start=1):
        i, obs = readings.get(ticket, (ticket, None))
        category = (
            "miss"
            if not obs
            else "test"
            if entry["phase"] == "final"
            else "main"
            if i in accepted
            else "fork"
        )
        counts[category] += 1
        points.append((j, i, category, obs and obs["us"]))
        rows.append(row(j, i, entry, obs, category))
    overview = ['<section id="trend"><h2>每次调用带来了什么</h2><div class="bar">']
    for k in _LABEL:
        overview.append(f'<span class="{k}" style="flex:{counts[k]}"></span>')
    overview.append(
        '</div><div class="key">'
        + "".join(
            f'<span><b class="{k}"></b>{v} {counts[k]}</span>'
            for k, v in _LABEL.items()
            if counts[k]
        )
        + "</div>"
    )
    overview.append(chart(points, min(inherited, default=None)))
    overview.append(
        '<p class="note">横轴为本次运行的调用次序，纵轴为时延（µs，对数刻度），越低越好。阶梯线按最终检查点回看主线最低时延，分支取舍发生在实验结束后。点击计时点查看证据。无效和缺测调用仍占预算。</p></section>'
    )
    audit = [
        '<section id="ledger"><h2>测量账本</h2><p class="note">展开配置查看实际样本、分支、输入种子与提议记录。锚点指向的记录会保留显示。</p>'
    ]
    for choice, label in [
        ("all", "全部"),
        ("kept", "主线"),
        ("other", "未进入主线"),
        ("failed", "无效或缺测"),
    ]:
        audit.append(
            f'<input type="radio" name="filter" id="{choice}" {"checked" if choice == "all" else ""}><label for="{choice}">{label}</label>'
        )
    audit.append(table("调用 事件 去向 来源 时延/µs 配置与证据 产物", rows) + "</section>")
    return "".join(overview), "".join(audit)


def render(db):
    """Render escaped text. All anchors use integer event or local source IDs."""
    state = snapshot(db)
    kinds = defaultdict(dict)
    for e in events(db):
        kinds[e["type"]][e["id"]] = e["data"]
    info = next(iter(kinds["start"].values()))
    opt = info["options"]
    end = next(iter(kinds["finish"].values()), {})
    meter = json.loads(db.execute("SELECT body FROM meter WHERE id=1").fetchone()[0])
    sources = {
        h: (i, src)
        for i, (h, src) in enumerate(db.execute("SELECT hash,source FROM artifacts ORDER BY hash"))
    }
    name = info["task"]
    status = {"complete": "已完成", "incomplete": "未完成"}.get(end.get("status"), "尚未结束")
    speed = f"{end['speedup']:.3f}×" if "speedup" in end else "—"
    subtitle = f"{text(name.upper())}　/　{text(opt['mode'])} · {text(opt['start'])}　/　种子 {text(opt['seed'])}"
    data = [
        _HEAD,
        f"<small>运行报告　/　{status}　/　检查点 #{int(state['checkpoint'])}</small><h1>{subtitle}</h1>",
        '<div class="grid">',
    ]
    for label, value, unit in [
        ("候选相对初始方案", speed, "末次复核"),
        ("评测调用", f"{meter['calls']} / {opt['calls']}", "包含分支与复核"),
        ("研究层评议", len(kinds["review"]), f"{len(kinds['precommit'])} 次分支实验"),
        ("运行耗时", f"{meter['wall_s']:.2f} s", f"GPU 占用 {meter['gpu_s']:.3f} s"),
    ]:
        data.append(
            f'<div class="card"><small>{label}</small><strong>{text(value)}</strong><small>{unit}</small></div>'
        )
    data += [
        "</div>",
        f'<p class="note">模型调用 {int(meter["models"])} 次　·　{int(meter["tokens"])} tokens　·　计费 {meter["dollars"]:.6f} USD</p>',
    ]
    if name == "archive":
        data.append(
            '<p class="warn">H200 历史分派回放。三种形状的时延取几何平均，复核仅重新查表。没有新增 GPU 测量，也没有独立计时样本。</p>'
        )
    if end.get("overruns") or end.get("reason"):
        data.append(
            '<p class="warn">'
            + text(end.get("reason", "预算超限"))
            + " "
            + text(end.get("overruns", {}))
            + "</p>"
        )
    if end.get("comparison"):
        c = end["comparison"]
        data.append(
            f"<p>复核初始 {link(c['baseline']['event'])}　{c['baseline']['us']:.3f} µs　→　"
            f"复核候选 {link(c['selected']['event'])}　{c['selected']['us']:.3f} µs　·　"
            f"最终导出 {link(end['chosen']['event'])}。"
        )
        if end.get("same_program"):
            data.append("两者源码相同，比值按 1 计。")
        data.append("该比值衡量代码或分派方案的变化，无法单独归因于研究层。</p>")
    overview, audit = ledger(kinds, sources, state)
    data.extend([overview, reviews(kinds), audit, '<section id="code"><h2>代码与版本</h2>'])
    if end.get("chosen"):
        target = sources[end["chosen"]["artifact"]][0]
        data.append(f'<a href="#src{target}">查看最终导出产物 ↗</a>')
    for h, (n, src) in sources.items():
        data.append(
            f'<article class="src" id="src{n}"><p>SHA-256　<code>{text(h)}</code></p>'
            f'<pre>{text(src) if src else "该次评测未保存源码。"}</pre><a href="#ledger">返回测量账本</a></article>'
        )
    data.append(
        details("当前工作机制与历史版本", {k: state[k] for k in ("versions", "program", "pending")})
    )
    data.append(details("累计经验", state["credit"]))
    if "policy" in opt:
        label = "研究策略配置" if opt["policy"] is not None else "研究策略配置（使用默认值）"
        data.append(details(label, {"policy": opt["policy"]}))
    data.append(details("环境与运行选项", info) + "</section>")
    data.append(
        '<footer>本地生成 · 包含实验数据和源码，请保留在私有环境中。　<a href="#top">回到顶部 ↑</a></footer></main></body></html>'
    )
    return "".join(data)


def generate(directory):
    root = Path(directory)
    with closing(read(root)) as db:
        db.execute("BEGIN")
        html = render(db)
    target = root / "report.html"
    with NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False) as f:
        f.write(html)
    Path(f.name).replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(generate(parser.parse_args().directory))


if __name__ == "__main__":
    main()
