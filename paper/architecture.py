"""Draw the two method figures using the manuscript plotting primitives."""

from math import atan2, cos, sin
from figures import Figure, INK, TEAL, RUST, PAPER


def arrow(f, x, y, u, v, c=INK):
    f.line(x, y, u, v, c, 1.1)
    a = atan2(v - y, u - x)
    for angle in (a + 0.55, a - 0.55):
        f.line(u, v, u - 4 * cos(angle), v - 4 * sin(angle), c, 1.1)


def panel(f, x, y, w, label, sub, c):
    f.box(x, y, w, 42, c, 0.065)
    f.box(x, y, w, 1.7, c)
    f.text(x + w / 2, y + 17, label, "middle", c, 10, True)
    f.text(x + w / 2, y + 32, sub, "middle", INK, 8.6)


def overview():
    f = Figure(211, "HarnessSUPER research and execution loop")
    f.text(2, 12, "Research layer", bold=True, size=11.4)
    f.text(446, 12, "Route to a single proposer or a council", "end")
    panel(f, 2, 22, 132, "Diagnosis", "symptoms + evidence IDs", TEAL)
    panel(f, 158, 22, 133, "Mechanism design", "prior studies + new code", TEAL)
    panel(f, 315, 22, 132, "Review", "scope + cost + test plan", TEAL)
    for x in [134, 291]:
        arrow(f, x, 43, x + 22, 43, TEAL)
    f.line(325,103,325,87,TEAL)
    f.line(325,87,63,87,TEAL)
    arrow(f,63,87,63,65,TEAL)
    f.text(190,81,"Request help at checkpoint","middle",TEAL)
    arrow(f, 434, 64, 434, 101, RUST)
    f.text(426, 86, "Point edit or swap", "end", RUST)
    panel(f, 315, 103, 132, "Working policy", "workers + shared drafts", INK)
    panel(f, 158, 103, 133, "Task adapter", "generate kernel or query", INK)
    panel(f, 2, 103, 132, "External checks", "correctness + timing", INK)
    for x in [134, 291]:
        arrow(f, x+24, 124, x+2, 124)
    arrow(f,383,160,383,146)
    f.line(383, 160, 276, 160)
    f.line(173, 160, 68, 160)
    f.line(68,160,68,145)
    f.text(225, 163, "Observed outcome", "middle")
    f.box(2, 176, 445, 32, INK, 0.065)
    f.text(10, 196, "Private journal", bold=True)
    f.text(439, 196, "Costs   /   snapshots   /   branches   /   credit   /   reversions", "end")
    arrow(f, 30, 145, 30, 175)
    return f


def branches():
    f = Figure(180, "Three continuations from the same state")
    f.text(14, 13, "Shared start", bold=True)
    f.text(153, 13, "First action", "middle", bold=True)
    f.text(284, 13, "Continuation", "middle", bold=True)
    f.text(441, 13, "Arm", "end", bold=True)
    f.line(3, 21, 447, 21, opacity=0.35)
    f.box(4, 61, 70, 45, INK, 0.08)
    f.text(39, 80, "State S", "middle", bold=True)
    f.text(39, 94, "budget B", "middle", size=8.8)
    for y, label, c, policy in [
        (42, "Control", INK, "Old"),
        (84, "Transfer", RUST, "Old"),
        (126, "Treatment", TEAL, "New"),
    ]:
        f.box(217, y - 13, 133, 26, c, 0.08)
        f.text(283.5, y + 3, policy + " policy, steps 2…H", "middle", c, 9)
        f.text(441, y + 3, label, "end", c, 9.7, True)
        arrow(f, 350, y, 365, y, c)
    f.line(74, 84, 88, 84)
    for y, src, c in [(42, "Old draft", INK), (105, "New draft", TEAL)]:
        f.line(88, 84, 88, y, c)
        arrow(f, 88, y, 109, y, c)
        f.box(110, y - 13, 84, 26, c, 0.075)
        f.text(152, y + 3, src, "middle", c, 9.7, True)
    arrow(f, 194, 42, 216, 42)
    f.line(194, 105, 204, 105, TEAL)
    f.dot(204, 105, 2)
    for y, c in [(84, RUST), (126, TEAL)]:
        f.line(204, 105, 204, y, c)
        arrow(f, 204, y, 216, y, c)
    f.line(3, 150, 447, 150, opacity=0.35)
    f.text(3, 167, "First effect = Transfer − Control", color=RUST, bold=True)
    f.text(446, 167, "Residual = Treatment − Transfer", "end", TEAL, bold=True)
    return f


if __name__ == "__main__":
    for name, fig in (("overview", overview()), ("branches", branches())):
        fig.save(PAPER / "figures" / (name + ".svg"))
