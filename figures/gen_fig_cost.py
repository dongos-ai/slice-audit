"""Plot the cost of certifying an order and the savings from using it.

Run python figures/gen_fig_cost.py from the repository root for plain-text
numbers. Add --render for PNG and PDF (Matplotlib 3.10.3). This reads the
summary checked independently by verify_shift.py. To check the purchases
one batch at a time, run python -B -S scripts/batch_certificate.py.
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "results" / "shift.json"


def read_costs():
    summary = json.loads(REPORT.read_bytes())
    bills, economics = summary["primary"]["paid"], summary["economics"]
    cost, floor = economics["fee"], economics["floor"]
    saved = bills["robust"] - bills["trained"]
    lo, hi = summary["retrospective"]["common"]
    if not (0 < floor <= cost and lo <= saved <= hi):
        raise ValueError("Observed answer counts violate the reported bounds")
    if saved != economics["gross"] or saved - cost != economics["net"]:
        raise ValueError("The bills disagree with the cost summary")
    return cost, floor, saved, hi, summary["primary"]["runs"]


def render(cost, floor, saved, hi, runs):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ink, muted, rule = "#112D37", "#415B67", "#C7D5D7"
    blue, orange, paper = "#0072B2", "#D55E00", "#FAFBF9"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(9.6, 4.05), facecolor=paper)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 960), ylim=(405, 0))
    ax.set_axis_off()

    def text(x, y, s, size=11, color=ink, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            ha=align,
            va="center",
            color=color,
        )

    def x(value):
        return 25 + 910 * value / 2_000_000

    def line(x1, y1, x2, y2, color=rule, width=0.65):
        ax.plot([x1, x2], [y1, y2], color=color, lw=width, solid_capstyle="butt")

    text(25, 32, "Could the search earn back its cost?", 17, bold=True)
    text(935, 32, "Unit  /  one scored answer", 10.5, muted, True, "right")
    line(25, 58, 935, 58)
    rows = (
        (
            115,
            "Extra answers to prove the training order and its bill",
            cost,
            floor,
            "Lower bound",
            orange,
        ),
        (
            273,
            f"Answers saved against Robust on {runs} smaller runs",
            saved,
            hi,
            "Upper bound",
            blue,
        ),
    )
    for y, title, value, bound, label, color in rows:
        text(25, y - 29, title, 12, bold=True)
        text(935, y - 29, f"{value:,}", 14, ink, True, "right")
        ax.add_patch(Rectangle((25, y - 4), 910, 24, color="#E6ECED", lw=0))
        ax.add_patch(Rectangle((25, y - 4), x(value) - 25, 24, color=color, lw=0))
        line(x(bound), y - 10, x(bound), y + 31, ink, 1.6)
        text(x(bound), y + 48, f"{label}  {bound:,}", 10.5, muted, True, "center")

    left, right = x(hi), x(floor)
    for edge in (left, right):
        line(edge, 194, edge, 212, muted, 1)
    line(left, 203, 287, 203, muted, 1)
    line(673, 203, right, 203, muted, 1)
    text(480, 203, f"Gap of at least {floor - hi:,} answers", 12.5, ink, True, "center")

    line(25, 353, 935, 353)
    for value, tick in (
        (0, "0"),
        (500_000, "500k"),
        (1_000_000, "1M"),
        (1_500_000, "1.5M"),
        (2_000_000, "2M"),
    ):
        line(x(value), 353, x(value), 361, muted)
        align = "left" if value == 0 else "right" if value == 2_000_000 else "center"
        text(x(value), 378, tick, 10, muted, False, align)
    fig.savefig(HERE / "cost.png", dpi=300)
    fig.savefig(HERE / "cost.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    cost, floor, saved, hi, runs = read_costs()
    print(f"Training cost      {cost:>10,}   lower bound {floor:,}")
    print(f"Savings vs Robust  {saved:>10,}   upper bound {hi:,}")
    print(f"Net extra answers  {cost - saved:>10,}   at least {floor - hi:,}")
    if args.render:
        render(cost, floor, saved, hi, runs)


if __name__ == "__main__":
    main()
