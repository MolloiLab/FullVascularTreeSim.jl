#!/usr/bin/env python3
"""Quick static dashboard for a completed right-leg medium run."""

from __future__ import annotations

import csv
import math
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm


def f(row: dict[str, str], key: str, default: float = math.nan) -> float:
    try:
        return float(row[key])
    except Exception:
        return default


def parse_summary(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("- "):
            continue
        text = line[2:]
        if ": " in text:
            key, value = text.split(": ", 1)
            values[key.strip()] = value.strip()
    return values


def load_progress(path: Path):
    rounds = []
    added = []
    p95_mm = []
    max_mm = []
    unfilled = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            rounds.append(int(float(row["round"])))
            added.append(float(row["total_added"]))
            p95_mm.append(10.0 * float(row["global_p95_cm"]))
            max_mm.append(10.0 * float(row["global_max_cm"]))
            unfilled.append(float(row["branch_cap_unfilled"]))
    return np.array(rounds), np.array(added), np.array(p95_mm), np.array(max_mm), np.array(unfilled)


def load_roots(path: Path):
    rows = []
    with path.open(newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh), start=1):
            rows.append((f"seed{i}", int(float(row["terminal_count"])), f(row, "root_max_diameter_mm")))
    rows.sort(key=lambda item: item[1], reverse=True)
    return rows


def load_diameter_order(path: Path):
    orders = []
    counts = []
    med = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            orders.append(int(float(row["strahler_order"])))
            counts.append(int(float(row["segment_count"])))
            med.append(f(row, "median_diameter_um"))
    return np.array(orders), np.array(counts), np.array(med)


def sample_hemodynamic(path: Path, seed: int = 7):
    rng = random.Random(seed)
    large = []
    large_d = []
    sample = []
    sample_d = []
    terminals = []
    terminal_d = []
    total = 0

    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            total += 1
            d = f(row, "equiv_diameter_um")
            x1 = f(row, "x1_cm")
            y1 = f(row, "y1_cm")
            z1 = f(row, "z1_cm")
            x2 = f(row, "x2_cm")
            y2 = f(row, "y2_cm")
            z2 = f(row, "z2_cm")
            if not all(math.isfinite(v) for v in (d, x1, y1, z1, x2, y2, z2)):
                continue
            seg = ((x1, y1, z1), (x2, y2, z2))
            if d >= 500.0:
                large.append(seg)
                large_d.append(d)
            elif rng.random() < 0.012:
                sample.append(seg)
                sample_d.append(d)
            if d <= 30.0 and rng.random() < 0.018:
                terminals.append((x2, y2, z2))
                terminal_d.append(d)

    segments = sample + large
    diameters = np.array(sample_d + large_d, dtype=float)
    terminal_points = np.array(terminals, dtype=float) if terminals else np.zeros((0, 3))
    return segments, diameters, terminal_points, total, len(large), len(sample)


def line_collection(segments, diameters, axes: tuple[int, int]):
    lines = [[(a[axes[0]], a[axes[1]]), (b[axes[0]], b[axes[1]])] for a, b in segments]
    lc = LineCollection(
        lines,
        array=diameters,
        cmap="viridis",
        norm=LogNorm(vmin=max(20.0, float(np.nanmin(diameters))), vmax=float(np.nanmax(diameters))),
        linewidths=np.clip(np.log10(diameters / 20.0 + 1.0), 0.18, 2.4),
        alpha=0.58,
    )
    return lc


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: visualize_medium_run.py OUT_DIR OUTPUT_PNG", file=sys.stderr)
        return 2
    out_dir = Path(sys.argv[1])
    output_png = Path(sys.argv[2])
    summary = parse_summary(out_dir / "summary.md")

    hemo = out_dir / "xcat_right_leg_corrected_20um_hemodynamic_segments.csv"
    progress = out_dir / "growth_progress.csv"
    roots_csv = out_dir / "xcat_right_leg_corrected_20um_root_territory_audit.csv"
    diam_csv = out_dir / "xcat_right_leg_corrected_20um_diameter_order_audit.csv"

    segments, diameters, terminals, total_rows, n_large, n_sample = sample_hemodynamic(hemo)
    rounds, added, p95_mm, max_mm, unfilled = load_progress(progress)
    roots = load_roots(roots_csv)
    orders, counts, med = load_diameter_order(diam_csv)

    fig = plt.figure(figsize=(18, 13), dpi=160)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.08, 1.0, 0.85], hspace=0.28, wspace=0.24)
    fig.suptitle(
        "Right-leg 20um medium run: geometry and coverage diagnostics",
        fontsize=18,
        fontweight="bold",
        y=0.985,
    )

    projections = [((0, 2), "X-Z projection", "x cm", "z cm"),
                   ((1, 2), "Y-Z projection", "y cm", "z cm"),
                   ((0, 1), "X-Y projection", "x cm", "y cm")]
    for col, (axes, title, xlabel, ylabel) in enumerate(projections):
        ax = fig.add_subplot(gs[0, col])
        lc = line_collection(segments, diameters, axes)
        ax.add_collection(lc)
        if len(terminals):
            ax.scatter(terminals[:, axes[0]], terminals[:, axes[1]], s=0.06, c="#111827", alpha=0.08, rasterized=True)
        ax.autoscale()
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, lw=0.25, alpha=0.25)
    cax = fig.add_axes([0.92, 0.682, 0.012, 0.19])
    fig.colorbar(lc, cax=cax, label="equiv diameter (um)")

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(added / 1000.0, p95_mm, color="#2563eb", lw=2.0, label="p95")
    ax.plot(added / 1000.0, max_mm, color="#dc2626", lw=1.6, label="max")
    ax.axhline(1.455, color="#111827", lw=1.0, ls="--", label="auto target 1.455 mm")
    ax.set_title("Coverage distance over growth")
    ax.set_xlabel("added branches (thousands)")
    ax.set_ylabel("distance (mm)")
    ax.grid(True, lw=0.3, alpha=0.35)
    ax.legend(frameon=False, fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    top = roots[:12]
    labels = [r[0] for r in top]
    vals = [r[1] for r in top]
    ax.barh(labels[::-1], vals[::-1], color="#0f766e")
    ax.set_title("Largest root territories")
    ax.set_xlabel("terminal count")
    ax.grid(True, axis="x", lw=0.3, alpha=0.35)

    ax = fig.add_subplot(gs[1, 2])
    ax.bar(orders, counts, color="#7c3aed", alpha=0.78, label="segment count")
    ax.set_yscale("log")
    ax.set_xlabel("Strahler order")
    ax.set_ylabel("segments (log)")
    ax2 = ax.twinx()
    ax2.plot(orders, med, color="#f97316", marker="o", lw=1.8, label="median diameter")
    ax2.set_ylabel("median diameter (um)")
    ax.set_title("Diameter/order audit")
    ax.grid(True, axis="y", lw=0.3, alpha=0.35)

    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")
    rows = [
        ("Finished", summary.get("Finished", "")),
        ("Added predicted branches", summary.get("Added predicted branches", "")),
        ("Target / unused cap", f"{summary.get('Target added routed-growth branches', '')} / {summary.get('Unused branch cap at finish', '129040')}"),
        ("Coverage", f"p50 {summary.get('Coverage p50 before fixed-vein export', '')}; p95 {summary.get('Coverage p95 before fixed-vein export', '')}; max {summary.get('Coverage max before fixed-vein export', '')}"),
        ("Supply radius target", summary.get("Effective supply radius", "")),
        ("Graph connectivity", f"{summary.get('Route graph largest component', '')}; unclaimed {summary.get('Unclaimed growth targets after reachability filtering', '')}"),
        ("Segments", f"{summary.get('Total segments exported', '')}; grown {summary.get('Predicted/grown segments exported', '')}"),
        ("Route repair", summary.get("Post-growth route repairs", "")),
        ("Geometry sample", f"{len(segments):,} plotted segments from {total_rows:,} hemodynamic rows ({n_large:,} large + {n_sample:,} sampled small); {len(terminals):,} terminal-end samples"),
    ]
    table = ax.table(cellText=rows, colLabels=["metric", "value"], loc="center", cellLoc="left", colLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.45)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#e5e7eb")
        if r == 0:
            cell.set_facecolor("#f3f4f6")
            cell.set_text_props(weight="bold")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight")
    print(output_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
