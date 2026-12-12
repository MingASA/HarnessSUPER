"""Rebuild three manuscript figures with Python's standard library.

Run python3 paper/figures.py after producing pilot.csv. Only the original
motivation plot can be reconstructed without access to the private ledger.
"""

import argparse
import csv
import math
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

PAPER = Path(__file__).resolve().parent
COMPARISON = PAPER.parents[1] / "baseline/experiment/results/gate_final_v1/comparison_first_three.csv"
TASKS = {"cpu": "CPU GEMM", "gate8": "Gate-Up W4A8", "down8": "Down W4A8",
         "gate16": "Gate-Up W4A16"}
MODES = ("local", "random", "expert", "adaptive", "pair")
INK, TEAL, RUST = "#193247", "#007B71", "#B74517"
WIDTH = 450  # 1 unit is 1.008 points when placed at 16 cm.


class Figure:
    def __init__(self, height, title):
        self.root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                               width="16cm", height=f"{16*height/WIDTH:.4f}cm",
                               viewBox=f"0 0 {WIDTH} {height}")
        ET.SubElement(self.root, "title").text = title

    def add(self, tag, **attrs):
        values = {k.replace("_", "-"): f"{v:.4f}" if isinstance(v, float) else str(v)
                  for k, v in attrs.items()}
        return ET.SubElement(self.root, tag, values)

    def text(self, x, y, label, align="start", color=INK, size=9.5, bold=False):
        self.add("text", x=x, y=y, fill=color, font_family="DejaVu Serif",
                 font_weight="bold" if bold else "normal", font_size=size,
                 text_anchor=align).text = str(label)

    def line(self, x, y, u, v, color=INK, width=0.65, opacity=1.0):
        self.add("line", x1=x, y1=y, x2=u, y2=v, stroke=color, stroke_width=width,
                 opacity=opacity)

    def dot(self, x, y, radius=2, color=TEAL):
        self.add("circle", cx=x, cy=y, r=radius, fill=color)

    def box(self, x, y, width, height, color=INK, opacity=1.0):
        self.add("rect", x=x, y=y, width=width, height=height, fill=color, opacity=opacity)

    def save(self, path):
        ET.indent(self.root)
        ET.ElementTree(self.root).write(path, encoding="utf-8", xml_declaration=True)


# Rounded per-shape paired speedups from the historical H200 study. Missing
# values are blocked shapes, never zeroes. These values do not enter pilot.csv.
SNAPSHOT = {
    "w4a8": [1.07606795, 1.16562082, 1.55460084, 1.62659436, 1.58605788, 1.61143845,
             1.60822413, 1.63752297, 1.64598918, 1.65039633, 1.11648822, 0.66379565,
             0.59790286, 0.61392292, 0.49146465],
    "w4a16": [0.92235428, 0.84792783, 0.93038763, 1.05185625, 1.10844193, 1.09456276,
              1.11583076, 1.11095961, 1.10269536, 1.19645976, 1.24200092,
              None, None, None, None],
}
SHAPES = [2**i for i in range(15)]
TUNED = {8, 128, 1024}


def historical(path):
    if not path.exists():
        print("Private comparison table absent. Using the stored H200 figure values.")
        return SNAPSHOT
    pairs = {}
    with path.open(newline="", encoding="utf-8-sig") as src:
        for row in csv.DictReader(src):
            key = row["variant"], int(row["m"])
            value = float(row["paired_speedup"]) if row["paired_speedup"] else None
            if (key in pairs or (row["optimized_shape"] == "True") != (key[1] in TUNED)
                    or int(row["valid_pairs"]) != (0 if value is None else 3)
                    or int(row["unsafe_candidate_repeats"]) != (3 if value is None else 0)):
                raise ValueError(f"Unexpected H200 record {key}")
            pairs[key] = value
    if set(pairs) != {(v, m) for v in SNAPSHOT for m in SHAPES}:
        raise ValueError("Unexpected H200 comparison coverage")
    data = {v: [pairs[v, m] for m in SHAPES] for v in SNAPSHOT}
    for name, values in data.items():
        if [round(x, 8) if x is not None else None for x in values] != SNAPSHOT[name]:
            raise ValueError(f"Historical data changed for {name}. Check the figure snapshot.")
    return data


def motivation(data):
    f = Figure(213, "Historical H200 speedups by Gate-Up shape")
    f.text(3, 13, "Speedup over Humming (×)", size=11, bold=True)
    f.line(193, 10, 209, 10, TEAL, 1.6)
    f.dot(201, 10, 2.5)
    f.text(214, 13, "W4A8")
    f.line(265, 10, 281, 10, RUST, 1.6)
    f.box(271, 8, 4, 4, RUST)
    f.text(286, 13, "W4A16")
    f.box(352, 4, 11, 11, INK, 0.12)
    f.text(368, 13, "Tuned M")
    xs = [32 + i * 28.55 for i in range(15)]

    def y(speedup):
        return 133 - (speedup - 0.4) * 76

    for x, m in zip(xs, SHAPES):
        if m in TUNED:
            f.box(x-8, 23, 16, 111, INK, 0.1)
        f.text(x, 147, m, "middle", size=9, bold=m in TUNED)
    f.text(4, 147, "M", bold=True)
    for tick in (0.5, 1.0, 1.5):
        f.line(25, y(tick), 445, y(tick), opacity=0.85 if tick == 1 else 0.2)
        f.text(20, y(tick)+3, tick, "end")
    for row, (name, values) in enumerate(data.items()):
        color = TEAL if name == "w4a8" else RUST
        for i, (x, speed) in enumerate(zip(xs, values)):
            if speed is None:
                continue
            if i and values[i-1] is not None:
                f.line(xs[i-1], y(values[i-1]), x, y(speed), color, 1.65)
            if name == "w4a8":
                f.dot(x, y(speed), 2.6)
            else:
                f.box(x-2.2, y(speed)-2.2, 4.4, 4.4, color)
        valid = [s for s in values if s is not None]
        tuned = [s for s, m in zip(values, SHAPES) if m in TUNED]
        full = f"{statistics.geometric_mean(valid):.3f}×" if len(valid) == len(SHAPES) else "Unavailable"
        h = 187 + row * 16
        f.text(5, h, name.upper(), color=color, bold=True)
        f.text(150, h, f"{statistics.geometric_mean(tuned):.3f}×", "middle")
        f.text(252, h, full, "middle")
        f.text(378, h, f"{sum(x < 1 for x in valid)} of {len(valid)} valid", "middle")
    f.text(388, 58, "W4A16 blocked", "middle", RUST, bold=True)
    f.text(388, 72, "M ≥ 2048", "middle", RUST)
    f.line(344, 78, 433, 78, RUST)
    f.line(3, 156, 447, 156, opacity=0.55)
    f.text(5, 169, "Geometric mean", bold=True)
    for x, label in ((150, "Tuned M"), (252, "All 15 shapes"), (378, "Slower shapes")):
        f.text(x, 169, label, "middle", bold=True)
    f.line(3, 175, 447, 175, opacity=0.2)
    return f


def read_pilot(path):
    data = {(task, mode): {} for task in TASKS for mode in MODES}
    with path.open(newline="", encoding="utf-8-sig") as src:
        for row in csv.DictReader(src):
            key = row["task"], row["mode"]
            seed, value = int(row["seed"]), float(row["speedup"])
            if key not in data or seed in data[key] or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Unexpected pilot row {key}, seed {seed}")
            data[key][seed] = row
    for task in TASKS:
        seeds = set(data[task, MODES[0]])
        if not seeds or any(set(data[task, mode]) != seeds for mode in MODES):
            raise ValueError(f"Incomplete or unpaired pilot rows for {task}")
    return data


def ticks(values):
    """Pick readable tick labels, allowing a different range in every panel."""
    low, high = min(values), max(values)
    if high-low < 0.05:
        low, high = low-0.025, high+0.025
    target = (high-low) / (3 if high >= 10 and high-low < 1 else 4)
    scale = 10 ** math.floor(math.log10(target))
    step = next(x*scale for x in (1, 2, 2.5, 5, 10) if x*scale >= target)
    start, end = math.floor(low / step), math.ceil(high / step)
    return [i * step for i in range(start, end+1)]


def seeds(f, xs, center):
    """Separate overlapping seed marks vertically without moving their x values."""
    groups = []
    for x in sorted(xs):
        if not groups or x - groups[-1][-1] > 4.2:
            groups.append([])
        groups[-1].append(x)
    for group in groups:
        gap = min(4.2, 13 / len(group))
        for i, x in enumerate(group):
            f.dot(x, center + gap * (i - (len(group)-1)/2), gap * 0.45)


def outcomes(data):
    f = Figure(291, "Per-seed pilot speedups and medians")
    f.text(3, 13, "Speedup (initial / final latency)", size=11, bold=True)
    f.dot(267, 9.5)
    f.text(275, 13, "One seed")
    f.line(356, 3, 356, 16, RUST, 1.9)
    f.text(364, 13, "Median")
    for index, (task, title) in enumerate(TASKS.items()):
        x, y = 3 + 230 * (index % 2), 24 + 135 * (index // 2)
        series = [[float(r["speedup"]) for r in data[task, mode].values()] for mode in MODES]
        axis = ticks([v for row in series for v in row])
        f.line(x, y, x+214, y, opacity=0.55)
        f.text(x, y+13, title, size=10.5, bold=True)
        f.text(x+214, y+13, f"n = {len(series[0])}", "end")

        def place(value):
            return x + 53 + 124 * (value-axis[0]) / (axis[-1]-axis[0])

        for tick in axis:
            f.line(place(tick), y+20, place(tick), y+108, opacity=0.18)
            f.text(place(tick), y+121, f"{tick:g}", "middle", size=9)
        for j, (mode, values) in enumerate(zip(MODES, series)):
            h = y+28 + j*18
            f.text(x, h+3, mode.title())
            f.line(x+53, h, x+177, h, opacity=0.12)
            mid = statistics.median(values)
            f.line(place(mid), h-7, place(mid), h+7, RUST, 1.8)
            seeds(f, [place(v) for v in values], h)
            f.text(x+214, h+3, f"{mid:.3f}", "end", RUST)
    return f


def attribution(data):
    f = Figure(215, "Intervention counts by task, aggregated over seeds")
    columns = {"probes": "Probes", "adopts": "Promotions",
               "grafts": "Transfers", "rollbacks": "Reversions"}
    counts = {}
    for task in TASKS:
        for mode in ("adaptive", "pair"):
            rows = data[task, mode].values()
            for field in columns:
                counts[task, mode, field] = sum(int(r[field]) for r in rows)
    peak = max(1, max(counts.values()))
    f.text(3, 12, "Task", bold=True)
    f.text(96, 12, "Policy", bold=True)
    for j, label in enumerate(columns.values()):
        f.text(185 + 74*j, 12, label, "middle", bold=True)
    for i, (task, label) in enumerate(TASKS.items()):
        y = 19 + i * 41
        f.line(3, y, 447, y, opacity=0.55 if i == 0 else 0.23)
        f.text(3, y+16, label, bold=True)
        n = len(data[task, "adaptive"])
        f.text(3, y+31, f"{n} seed" + ("s" if n != 1 else ""))
        for k, mode in enumerate(("adaptive", "pair")):
            h = y + 13 + k * 16
            color = TEAL if k == 0 else RUST
            f.text(96, h+3, mode.title(), color=color)
            for j, field in enumerate(columns):
                count = counts[task, mode, field]
                x = 156 + j*74
                f.box(x, h-3, 40, 6, INK, 0.065)
                if count:
                    f.box(x, h-3, 40*count/peak, 6, color)
                f.text(x+59, h+3, count, "end")
    f.line(3, 183, 447, 183, opacity=0.55)
    f.text(3, 196, "Promotions include decisions later reversed.")
    f.text(3, 209, "A transfer keeps only the first candidate and leaves the previous policy in place.")
    return f


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PAPER / "pilot.csv")
    parser.add_argument("--comparison", type=Path, default=COMPARISON)
    parser.add_argument("--out", type=Path, default=PAPER / "figures")
    args = parser.parse_args()
    pilot = read_pilot(args.pilot)
    figures = {"motivation": motivation(historical(args.comparison)),
               "outcomes": outcomes(pilot), "attribution": attribution(pilot)}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.save(args.out / f"{name}.svg")
