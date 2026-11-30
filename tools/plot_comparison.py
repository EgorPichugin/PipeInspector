"""Rebuild the numerical Lateral 3 comparison and its two figures. Requires matplotlib."""

import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "lateral3"
REFERENCE = ROOT / "demo" / "lateral3" / "reference.csv"
TOLERANCE = 3.0
FAMILIES = {
    "displaced_joint": "Displaced joint",
    "roots": "Roots",
    "structural_damage": "Structural damage",
}
INK = "#192e3d"
SOFT = "#425965"
GRID = "#dbe4e4"
TEAL = "#08685f"
LIGHT = "#e8f5f2"
WARM = "#a95525"
LIGHT_WARM = "#f3d5ba"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def match_points(references, candidates):
    """Match each reference to the nearest unused same-family peak within ±3 s."""
    matches = []
    used = set()
    for observation in references:
        if observation["kind"] != "point":
            continue
        when = float(observation["start_s"])
        eligible = [
            event for event in candidates
            if event["type"] == observation["type"] and event["id"] not in used
            and abs(float(event["time_s"]) - when) <= TOLERANCE
        ]
        event = min(eligible, key=lambda row: abs(float(row["time_s"]) - when), default=None)
        if event:
            used.add(event["id"])
        matches.append({
            "type": observation["type"],
            "code": observation["code"],
            "reference_m": observation["start_m"],
            "reference_s": observation["start_s"],
            "candidate_id": event["id"] if event else "",
            "candidate_s": event["time_s"] if event else "",
            "delta_s": f"{float(event['time_s']) - when:.2f}" if event else "",
        })
    return matches


def union_length(spans, start, end):
    """Measure covered seconds inside the engineer interval, counting overlaps once."""
    last_end = start
    covered = 0.0
    for left, right in sorted(spans):
        covered += max(0, min(right, end) - max(left, start, last_end))
        last_end = max(last_end, right)
    return covered


def canvas(height, title, subtitle):
    fig = plt.figure(figsize=(9, height), facecolor="white")
    fig.text(.055, .949, title, fontsize=21, fontweight="bold", color=INK, va="top")
    fig.text(.056, .875, subtitle, fontsize=11.5, va="top", color=SOFT)
    return fig


def point_figure(matches):
    fig = canvas(5.75, "Engineer observations and model peaks",
                 "Lateral 3  /  Time difference from the reference photograph, in seconds")
    # A shared y coordinate keeps the reference table aligned with the time-offset plot.
    bottom, height = .16, .55
    table = fig.add_axes([.055, bottom, .47, height])
    plot = fig.add_axes([.56, bottom, .385, height])
    for ax in (table, plot):
        ax.set_ylim(len(matches) - .45, -.55)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    table.axis("off")
    table.set_xlim(0, 1)
    heading = dict(fontsize=10.4, color=SOFT, fontweight="bold", va="bottom")
    for x, label in [(0, "Engineer observation"), (.57, "Distance"), (.82, "Photo time")]:
        table.text(x, 1.06, label, transform=table.transAxes, **heading)
    plot.text(0, 1.06, "Model peak minus photo time", transform=plot.transAxes, **heading)
    plot.set_xlim(-3.1, 3.1)
    plot.set_yticks([])
    plot.set_xticks([-3, -2, -1, 0, 1, 2, 3], ["−3", "−2", "−1", "0", "+1", "+2", "+3"])
    plot.tick_params(axis="x", pad=6, colors=SOFT, labelsize=10.5)
    plot.axvspan(-TOLERANCE, TOLERANCE, color=LIGHT, zorder=0)
    plot.axvline(0, color=TEAL, linewidth=1)
    for tick in (-2, -1, 1, 2):
        plot.axvline(tick, color=GRID, linewidth=.7)
    for i, item in enumerate(matches):
        table.axhline(i + .45, color=GRID, linewidth=.65)
        plot.axhline(i + .45, color="white", linewidth=1)
        observation_label = "Fracture (FCJ)" if item["code"] == "FCJ" else FAMILIES[item["type"]]
        for x, label in [(0, observation_label), (.57, item["reference_m"] + " m"),
                         (.82, item["reference_s"] + " s")]:
            table.text(x, i, label, color=INK, va="center", fontsize=11)
        if not item["candidate_id"]:
            plot.text(0, i, "No match", color=WARM, ha="center", va="center")
            continue
        delta = float(item["delta_s"])
        plot.plot([0, delta], [i, i], color=TEAL, linewidth=2, solid_capstyle="round")
        plot.scatter(delta, i, s=43, color=TEAL, edgecolor="white", linewidth=.6, zorder=3)
        align = "right" if delta > 2.15 else "left"
        shift = -6 if align == "right" else 6
        plot.annotate(f"{delta:+.2f}", (delta, i), xytext=(shift, 0),
                      textcoords="offset points", ha=align, va="center", fontsize=10.4,
                      color=INK, fontweight="bold",
                      bbox=dict(facecolor=LIGHT, edgecolor="none", pad=.1, alpha=.97))
    fig.text(.055, .048, "Shading marks the ±3 s window. FCJ is compared with the model’s structural-damage class.",
             color=SOFT, fontsize=10)
    fig.savefig(EXAMPLE / "point-comparison.png", dpi=180)
    plt.close(fig)


def workload_figure(references, candidates, matches):
    fig = canvas(5.55, "What still needs review?",
                 "Lateral 3  /  Candidate counts for point defects and time coverage for deposits")
    totals = Counter(event["type"] for event in candidates if event["type"] in FAMILIES)
    matched = Counter(item["type"] for item in matches if item["candidate_id"])
    y = .738
    fig.text(.055, y, "Point candidates", fontsize=14, fontweight="bold", color=INK)
    for x, color, text in [(.455, TEAL, "Paired with reference"), (.72, LIGHT_WARM, "Additional candidate")]:
        fig.add_artist(Rectangle((x, y + .002), .018, .018, transform=fig.transFigure,
                                 facecolor=color, edgecolor="none"))
        fig.text(x + .025, y, text, color=SOFT, fontsize=9.7)
    bars = fig.add_axes([.29, .47, .64, .207])
    for i, (kind, name) in enumerate(FAMILIES.items()):
        n = matched[kind]
        extra = totals[kind] - n
        bars.text(-.25, i, name, ha="right", va="center", color=INK, fontsize=11)
        bars.barh(i, n, height=.63, color=TEAL)
        bars.barh(i, extra, left=n, height=.63, color=LIGHT_WARM)
        if n:
            bars.text(n / 2, i, str(n), ha="center", va="center", color="white", fontweight="bold")
        if extra:
            bars.text(n + extra / 2, i, str(extra), ha="center", va="center", color=INK, fontweight="bold")
    bars.set_xlim(0, max(totals.values()) + 1)
    bars.set_ylim(2.5, -.5)
    bars.axis("off")

    interval = next(row for row in references if row["kind"] == "interval")
    start, end = float(interval["start_s"]), float(interval["end_s"])
    spans = [(float(e["start_s"]), float(e["end_s"])) for e in candidates
             if e["type"] in ("settled_deposits", "hardened_deposits")]
    covered = union_length(spans, start, end)
    fig.text(.055, .379, "Settled deposits", fontsize=14, fontweight="bold", color=INK)
    fig.text(.955, .379, f"{covered:.1f} of {end - start:.1f} seconds covered ({covered / (end - start):.1%})",
             fontsize=11, ha="right", color=TEAL, fontweight="bold")
    axis = fig.add_axes([.25, .177, .68, .132])
    axis.set_xlim(-1, max(end, *(right for _, right in spans)) + 1)
    axis.set_ylim(-.48, 1.52)
    axis.spines[:].set_visible(False)
    axis.set_yticks([1, 0], ["Engineer interval", "Pipeline spans"])
    axis.set_xticks([0, 20, 40, 60, 80, 100])
    axis.tick_params(axis="both", colors=INK, length=0, labelsize=10.5)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=.7)
    axis.barh(1, end - start, left=start, color=INK, height=.38)
    for left, right in spans:
        if left == right:
            axis.plot(left, 0, marker="D", markersize=5, color=TEAL)
        else:
            axis.barh(0, right - left, left=left, color=TEAL, height=.38)
    axis.set_xlabel("Time in video (s)", color=SOFT, fontsize=10, labelpad=4)
    fig.text(.055, .032, "The diamond is a single sampled frame. Only overlap with the engineer’s interval counts toward coverage.",
             color=SOFT, fontsize=9.8)
    fig.savefig(EXAMPLE / "review-workload.png", dpi=180)
    plt.close(fig)


def main():
    references = read_rows(REFERENCE)
    candidates = read_rows(EXAMPLE / "run" / "findings.csv")
    matches = match_points(references, candidates)
    with (EXAMPLE / "point-comparison.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=matches[0].keys())
        writer.writeheader()
        writer.writerows(matches)
    point_figure(matches)
    workload_figure(references, candidates, matches)


if __name__ == "__main__":
    main()
