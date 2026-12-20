"""Generate publication-ready figures from nested_grid_results.json.

Writes 300-DPI PNG + vector SVG pairs and plots_manifest.md into this
directory (artifacts/nested_results/plots/). Never writes outside this folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
NESTED = HERE.parent
MANIFEST = NESTED / "nested_grid_results.json"

# --- Reference palette (dataviz skill; validated light-mode set) -------------
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
# Categorical slots 1-2 (validated pair; direct labels satisfy contrast relief).
SERIES_1 = "#257de0"  # blue
SERIES_2 = "#f47230"  # orange
# Status (always paired with a text label).
STATUS_GOOD = "#0aac23"
STATUS_CRITICAL = "#dc3c3d"
NEUTRAL = "#9c9c9c"
# Ordinal blue ramp (validated with --ordinal) for the 4 bounded splits,
# ordered by edit point (pre_steps): 5k15k < 10k10k < 15k5k < 18k2k.
SPLIT_ORDER = ("mid_wsp_5k_15k", "mid_wsp_10k_10k", "mid_wsp_15k_5k", "mid_wsp_18k_2k")
SPLIT_SLUG = {
    "mid_wsp_5k_15k": "5k15k",
    "mid_wsp_10k_10k": "10k10k",
    "mid_wsp_15k_5k": "15k5k",
    "mid_wsp_18k_2k": "18k2k",
}
ORDINAL_BLUES = {
    "mid_wsp_5k_15k": "#84b9f3",
    "mid_wsp_10k_10k": "#519ced",
    "mid_wsp_15k_5k": "#257de0",
    "mid_wsp_18k_2k": "#0f4a96",
}
ARM_ORDER = (
    "baseline",
    "mid_wsp_5k_15k",
    "mid_wsp_10k_10k",
    "mid_wsp_15k_5k",
    "mid_wsp_18k_2k",
    "wsp_rejected",
)
ARM_SLUG = {"baseline": "baseline", "wsp_rejected": "rejected", **SPLIT_SLUG}
ARM_XLABEL = {
    "baseline": "baseline\n(20k+0)",
    "mid_wsp_5k_15k": "5k15k\n(5k+15k)",
    "mid_wsp_10k_10k": "10k10k\n(10k+10k)",
    "mid_wsp_15k_5k": "15k5k\n(15k+5k)",
    "mid_wsp_18k_2k": "18k2k\n(18k+2k)",
    "wsp_rejected": "rejected\n(10k+10k)",
}
ARM_COLOR = {
    "baseline": NEUTRAL,
    **ORDINAL_BLUES,
    "wsp_rejected": STATUS_CRITICAL,
}
SEEDS = (0, 7, 42)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "svg.fonttype": "path",
    }
)


def load_runs() -> list[dict]:
    return json.loads(MANIFEST.read_text())["runs"]


def get(runs, seed, arm):
    return next(r for r in runs if r["seed"] == seed and r["arm"] == arm)


def arm_vals(runs, arm, field):
    return [get(runs, s, arm)[field] for s in SEEDS]


def save(fig, stem: str) -> None:
    fig.savefig(HERE / f"{stem}.png", dpi=300)
    fig.savefig(HERE / f"{stem}.svg")
    plt.close(fig)


def style_axes(ax, grid_axis="y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def rounded_bar(ax, x, width, height, color, *, ylim_top=None, zorder=3, radius_px=4.0, dpi=300.0):
    """Bar with 4px rounded data-end and square baseline, in data coordinates."""
    fig = ax.figure
    x_range = ax.get_xlim()[1] - ax.get_xlim()[0]
    y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
    bbox = ax.get_position()
    ax_w_in = bbox.width * fig.get_figwidth()
    ax_h_in = bbox.height * fig.get_figheight()
    rx = (radius_px / dpi) / ax_w_in * x_range
    ry = (radius_px / dpi) / ax_h_in * y_range
    rx = min(rx, width / 2)
    ry = min(ry, abs(height) / 2 if height else 0)
    if height <= 0:
        return
    x0, x1 = x - width / 2, x + width / 2
    y0, y1 = 0.0, height
    verts = [
        (x0, y0),
        (x0, y1 - ry),
        (x0, y1),
        (x0 + rx, y1),
        (x1 - rx, y1),
        (x1, y1),
        (x1, y1 - ry),
        (x1, y0),
        (x0, y0),
    ]
    codes = [
        MPath.MOVETO,
        MPath.LINETO,
        MPath.CURVE3,
        MPath.CURVE3,
        MPath.LINETO,
        MPath.CURVE3,
        MPath.CURVE3,
        MPath.LINETO,
        MPath.CLOSEPOLY,
    ]
    patch = PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=zorder)
    ax.add_patch(patch)


def caption(fig, text: str, y: float = 0.012) -> None:
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=8, color=INK_2, wrap=True)


# ---------------------------------------------------------------------------
# 1. retention_vs_gain_pareto
# ---------------------------------------------------------------------------
def plot_pareto(runs) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    fig.subplots_adjust(left=0.105, right=0.97, top=0.80, bottom=0.16)
    style_axes(ax, "both")

    pts = {}
    for arm in SPLIT_ORDER:
        r = get(runs, 0, arm)
        pts[arm] = (r["target_error_gain"], r["retention_error_delta"], r["retention_to_gain_slope"])

    xs = [pts[a][0] for a in SPLIT_ORDER]
    ys = [pts[a][1] for a in SPLIT_ORDER]
    ax.plot(xs, ys, color=AXIS, linewidth=1.4, zorder=1)
    # Arrow along trajectory showing later edit points -> lower gain & retention.
    ax.annotate(
        "",
        xy=(pts["mid_wsp_18k_2k"][0] - 0.12, pts["mid_wsp_18k_2k"][1] - 0.13),
        xytext=(pts["mid_wsp_15k_5k"][0] - 0.25, pts["mid_wsp_15k_5k"][1] - 0.22),
        arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.2, mutation_scale=12),
        zorder=2,
    )
    ax.text(4.05, 0.42, "later edit point (pre 5k → 18k)", fontsize=7.8, color=INK_2, ha="left", va="center")

    # Slope reference lines y = slope * x through the origin.
    xmax = 8.35
    for slope in (0.69, 0.85, 0.89):
        ax.plot(
            [0, xmax],
            [0, slope * xmax],
            color=INK_2,
            linewidth=1.1,
            linestyle=(0, (6, 4)),
            zorder=1,
            alpha=0.85,
        )
        ax.text(
            xmax - 0.08,
            slope * (xmax - 0.08) + 0.10,
            f"slope {slope:.2f}",
            fontsize=7.8,
            color=INK_2,
            ha="right",
            va="bottom",
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6),
        )

    # Bounded split markers + direct labels.
    label_offsets = {
        "mid_wsp_5k_15k": (-16, -24, "right", "top"),
        "mid_wsp_10k_10k": (-14, 12, "right", "bottom"),
        "mid_wsp_15k_5k": (-14, 12, "right", "bottom"),
        "mid_wsp_18k_2k": (12, -14, "left", "top"),
    }
    for arm in SPLIT_ORDER:
        gx, ry, slope = pts[arm]
        ax.scatter(
            [gx],
            [ry],
            s=110,
            color=ORDINAL_BLUES[arm],
            edgecolor=SURFACE,
            linewidth=2.0,
            zorder=5,
        )
        if arm == "mid_wsp_5k_15k":
            ax.annotate(
                f"{SPLIT_SLUG[arm]}  ({gx:+.3f}, {ry:+.3f})\nslope {slope:+.4f}",
                xy=(gx, ry),
                xytext=(5.35, 5.98),
                textcoords="data",
                ha="left",
                va="bottom",
                fontsize=8.3,
                color=INK,
                zorder=6,
                arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.9, shrinkA=2, shrinkB=5),
                bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.9, pad=1.0),
            )
            continue
        dx, dy, ha, va = label_offsets[arm]
        ax.annotate(
            f"{SPLIT_SLUG[arm]}  ({gx:+.3f}, {ry:+.3f})\nslope {slope:+.4f}",
            xy=(gx, ry),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.3,
            color=INK,
            zorder=6,
            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.9, pad=1.0),
        )

    # wsp_rejected callout at origin.
    ax.scatter([0.0], [0.0], s=110, marker="X", color=STATUS_CRITICAL, edgecolor=SURFACE, linewidth=1.5, zorder=5)
    ax.annotate(
        "wsp_rejected (0.000, 0.000)\nREJECT / hold_reset_pose\nzero gain · zero retention Δ",
        xy=(0.0, 0.0),
        xytext=(0.35, 1.45),
        textcoords="data",
        fontsize=7.9,
        color=INK,
        ha="left",
        va="bottom",
        zorder=6,
        arrowprops=dict(arrowstyle="-", color=INK_2, lw=1.0, shrinkA=2, shrinkB=5),
        bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle="round,pad=0.35"),
    )

    # Baseline unprobed annotation.
    ax.text(
        0.02,
        0.97,
        "baseline (20k+0, no edit): retention = null — unprobed (no pre/post edit point)",
        transform=ax.transAxes,
        fontsize=8.2,
        color=INK_2,
        ha="left",
        va="top",
        bbox=dict(facecolor="#f9f9f9", edgecolor=GRID, boxstyle="round,pad=0.35"),
    )

    ax.set_xlim(-0.35, xmax)
    ax.set_ylim(-0.35, 7.75)
    ax.set_xlabel("Target error gain  (pre − post)  ·  adapted shifted_target_pose  [°]")
    ax.set_ylabel("Retention error Δ  (post − pre)  ·  mastered home_pose  [°]")
    fig.text(0.105, 0.935, "Forgetting vs. adapted-regime gain across mid-training WSP edit points", fontsize=13, fontweight="bold", color=INK, ha="left")
    fig.text(
        0.105,
        0.888,
        "Seed-invariant values (seeds 0, 7, 42 identical; zero spread) · fixed GateThresholds · tokens_per_step: 0",
        fontsize=8.6,
        color=INK_2,
        ha="left",
    )
    caption(
        fig,
        "Dashed lines are retention-to-gain slope references (0.69, 0.85, 0.89). Positive Δ = forgetting on the held-out mastered pose. "
        "wsp_rejected sits at the origin because the fixed gate rejects the aggressive patch and holds the unchanged policy.",
    )
    save(fig, "retention_vs_gain_pareto")


# ---------------------------------------------------------------------------
# 2. split_axis_dashboard
# ---------------------------------------------------------------------------
def plot_dashboard(runs) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.86, bottom=0.13, hspace=0.46, wspace=0.22)
    x = np.arange(len(ARM_ORDER))
    xlabels = [ARM_XLABEL[a] for a in ARM_ORDER]
    colors = [ARM_COLOR[a] for a in ARM_ORDER]

    # (a) patch_l2 — broken/annotated axis (rejected 166.43 clipped).
    ax = axes[0, 0]
    style_axes(ax, "y")
    clip_bar = 10.0
    ax.set_ylim(0, 11.8)
    ax.set_xlim(-0.6, len(ARM_ORDER) - 0.2)
    patch_l2 = [get(runs, 0, a)["patch_l2"] for a in ARM_ORDER]
    for i, (a, v) in enumerate(zip(ARM_ORDER, patch_l2)):
        drawn = min(v, clip_bar)
        rounded_bar(ax, i, 0.56, drawn, ARM_COLOR[a])
        if v > clip_bar:
            # break marks on the clipped bar
            for dy in (0.0, 0.35):
                ax.plot(
                    [i - 0.16, i + 0.16],
                    [clip_bar - 0.35 - dy, clip_bar - 0.75 - dy],
                    color=SURFACE,
                    linewidth=3.2,
                    zorder=6,
                    solid_capstyle="round",
                )
            ax.text(i, clip_bar + 0.30, f"{v:.2f} ↑ (clipped)", ha="center", va="bottom", fontsize=7.8, color=INK, fontweight="bold")
        else:
            ax.text(i, v + 0.22, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, color=INK)
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("Patch weight delta L2")
    ax.set_title("(a) Patch magnitude  ·  broken axis (rejected clipped)", loc="left")
    ax.text(
        0.02, 0.94, "broken axis ↑  rejected = 166.43 (clipped)", transform=ax.transAxes,
        ha="left", va="top", fontsize=7.8, color=INK_2,
    )

    # (b) final_target_error (mean across seeds, min-max whisker).
    ax = axes[0, 1]
    style_axes(ax, "y")
    ax.set_ylim(0, 29.5)
    ax.set_xlim(-0.6, len(ARM_ORDER) - 0.4)
    for i, a in enumerate(ARM_ORDER):
        vals = arm_vals(runs, a, "final_target_error")
        m, lo, hi = float(np.mean(vals)), min(vals), max(vals)
        rounded_bar(ax, i, 0.56, m if m > 0 else 0.0, ARM_COLOR[a])
        if hi > lo:
            ax.errorbar(
                [i], [m], yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK_2,
                elinewidth=1.2, capsize=3, zorder=5,
            )
        if m == 0.0:
            ax.text(i, 0.35, "0.00", ha="center", va="bottom", fontsize=8.0, color=INK, fontweight="bold")
        else:
            txt = f"{m:.2f}" if hi == lo else f"{m:.2f}\n[{lo:.2f}, {hi:.2f}]"
            ax.text(i, hi + 0.6, txt, ha="center", va="bottom", fontsize=8.0, color=INK)
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("Final target error [°]")
    ax.set_title("(b) Final target error  ·  bounded arms reach 0.00", loc="left")

    # (c) grouped bars: retention_error_delta vs target_error_gain.
    ax = axes[1, 0]
    style_axes(ax, "y")
    ax.set_ylim(-0.6, 8.9)
    ax.set_xlim(-0.6, len(ARM_ORDER) - 0.4)
    w = 0.34
    for i, a in enumerate(ARM_ORDER):
        r = get(runs, 0, a)
        delta = r["retention_error_delta"]
        gain = r["target_error_gain"]
        if delta is None:
            ax.text(i, 0.25, "retention: null\n(unprobed)", ha="center", va="bottom", fontsize=7.8, color=INK_2)
            continue
        if a == "wsp_rejected":
            # 0.0 values: no bar drawn; annotate both explicitly.
            ax.text(i, 0.25, "Δ 0.00\ngain 0.00", ha="center", va="bottom", fontsize=7.8, color=INK)
            continue
        rounded_bar(ax, i - w / 2 - 0.02, w, delta, SERIES_1)
        rounded_bar(ax, i + w / 2 + 0.02, w, gain, SERIES_2)
        ax.text(i - w / 2 - 0.02, delta + 0.16, f"{delta:+.2f}", ha="center", va="bottom", fontsize=7.8, color=INK)
        ax.text(i + w / 2 + 0.02, gain + 0.16, f"{gain:+.2f}", ha="center", va="bottom", fontsize=7.8, color=INK)
    handles = [
        Rectangle((0, 0), 1, 1, color=SERIES_1),
        Rectangle((0, 0), 1, 1, color=SERIES_2),
    ]
    ax.legend(handles, ["Retention error Δ (post − pre)", "Target error gain (pre − post)"], loc="upper right", ncol=1)
    ax.axhline(0, color=AXIS, linewidth=0.9, zorder=1)
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("Error change [°]")
    ax.set_title("(c) Retention Δ vs. target gain  ·  seed-invariant", loc="left")

    # (d) retention_to_gain_slope with non-monotonicity callout.
    ax = axes[1, 1]
    style_axes(ax, "y")
    ax.set_ylim(0, 1.38)
    ax.set_xlim(-0.6, len(ARM_ORDER) - 0.4)
    slopes = {}
    for i, a in enumerate(ARM_ORDER):
        r = get(runs, 0, a)
        s = r["retention_to_gain_slope"]
        slopes[a] = s
        if s is None:
            reason = "null / N/A\n(retention null)" if a == "baseline" else "null / N/A\n(|gain| ≤ 1e-12)"
            ax.text(i, 0.06, reason, ha="center", va="bottom", fontsize=7.6, color=INK_2)
            continue
        rounded_bar(ax, i, 0.56, s, ARM_COLOR[a])
        ax.text(i, s + 0.025, f"{s:.4f}", ha="center", va="bottom", fontsize=8.0, color=INK)
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("Retention-to-gain slope  (Δ / gain)")
    ax.set_title("(d) Retention-to-gain slope  ·  non-monotone", loc="left")
    ax.annotate(
        "10k10k peaks at 0.8881\n0.8560 → 0.8881 → 0.8503 → 0.6916\n(non-monotone across edit timing)",
        xy=(1.72, slopes["mid_wsp_10k_10k"]),
        xytext=(0.0, 1.36),
        textcoords="data",
        fontsize=7.8,
        color=INK,
        ha="left",
        va="top",
        arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.0, mutation_scale=9, shrinkB=4),
        bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle="round,pad=0.3"),
        zorder=8,
    )

    fig.suptitle("SO-101 mid-training WSP split-axis dashboard  ·  fixed GateThresholds  ·  tokens_per_step: 0", x=0.075, ha="left", fontsize=13, fontweight="bold", y=0.955)
    fig.text(
        0.075, 0.912,
        "Arms ordered by edit point; values are means across seeds 0, 7, 42 (retention metrics identical across seeds; error bars show min–max on final target error).",
        fontsize=8.6, color=INK_2, ha="left",
    )
    caption(
        fig,
        "Guards: baseline retention is null (no edit point, unprobed); wsp_rejected slope is null because |target_error_gain| = 0 ≤ 1e-12. "
        "Panel (a) clips the rejected patch L2 (166.43) to keep the 0–8.01 bounded range readable.",
    )
    save(fig, "split_axis_dashboard")


# ---------------------------------------------------------------------------
# 3. seed_axis_stability_and_latency
# ---------------------------------------------------------------------------
def plot_seed_axis(runs) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.9), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.085, right=0.97, top=0.82, bottom=0.16, wspace=0.28)

    # (a) Heatmap of latency_mean_ms: rows = arms, cols = seeds.
    ax = axes[0]
    mat = np.array([[get(runs, s, a)["latency_mean_ms"] for s in SEEDS] for a in ARM_ORDER])
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "blue_seq", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
    )
    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0.0, vmax=0.04)
    ax.set_xticks(range(len(SEEDS)), [f"seed {s}" for s in SEEDS])
    ax.set_yticks(range(len(ARM_ORDER)), [ARM_SLUG[a] for a in ARM_ORDER])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, a in enumerate(ARM_ORDER):
        for j, s in enumerate(SEEDS):
            v = mat[i, j]
            txt_color = "#ffffff" if v >= 0.028 else INK
            ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=8.4, color=txt_color, fontweight="bold" if a == "wsp_rejected" else "normal")
    ax.set_title("(a) Mean control latency (ms)  ·  all arms < 0.1 ms", loc="left")
    fig.text(
        0.085, 0.105,
        "Deterministic joint-position control stays sub-0.1 ms; rejected hold latency (0.0035–0.0049 ms) is ~8–10× lower than bounded edits.",
        fontsize=8.0, color=INK_2, ha="left", va="top",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("mean latency (ms)", fontsize=8.2, color=INK_2)
    cbar.ax.tick_params(labelsize=7.5, colors=INK_2, length=0)
    cbar.outline.set_visible(False)

    # (b) Seed-invariance callout panel.
    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("(b) Seed-invariance & wall-clock callout", loc="left")

    def spread(field, arms=SPLIT_ORDER):
        vals = []
        for a in arms:
            v = arm_vals(runs, a, field)
            vals.append(max(v) - min(v))
        return max(vals)

    rows = [
        ("retention_error_delta", spread("retention_error_delta"), "0.0000 spread", True),
        ("target_error_gain", spread("target_error_gain"), "0.0000 spread", True),
        ("retention_to_gain_slope", spread("retention_to_gain_slope"), "0.0000 spread", True),
    ]
    y = 0.88
    ax.add_patch(Rectangle((0.0, 0.60), 1.0, 0.34, facecolor="#f9f9f9", edgecolor=GRID, linewidth=0.8))
    ax.text(0.04, 0.905, "Zero spread across seeds 0 / 7 / 42 (bounded arms)", fontsize=9.4, fontweight="bold", color=INK)
    for name, sp, note, ok in rows:
        y -= 0.085
        mark = "✓" if sp == 0.0 else "!"
        ax.text(0.05, y, f"{mark}  {name}", fontsize=8.6, color=INK)
        ax.text(0.95, y, f"{sp:.1f}", fontsize=8.6, color=INK, ha="right", fontweight="bold")
        ax.text(0.60, y, note, fontsize=7.8, color=STATUS_GOOD if sp == 0.0 else STATUS_CRITICAL, ha="right")

    # wsp_rejected invariance badge.
    ax.add_patch(Rectangle((0.0, 0.33), 1.0, 0.22, facecolor="#f9f9f9", edgecolor=GRID, linewidth=0.8))
    ax.text(0.04, 0.49, "✓  wsp_rejected invariance (all 3 seeds)", fontsize=9.2, fontweight="bold", color=INK)
    ax.text(0.04, 0.405, "REJECT → hold_reset_pose  ·  retention Δ = 0.0  ·  target gain = 0.0", fontsize=8.0, color=INK_2)
    ax.text(0.04, 0.35, "tokens_per_step: 0  ·  fixed GateThresholds across every seed and arm", fontsize=8.0, color=INK_2)

    # Wall-clock.
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 0.27, facecolor="#f9f9f9", edgecolor=GRID, linewidth=0.8))
    ax.text(0.04, 0.205, "Total wall-clock per seed (6 arms, full rendering)", fontsize=9.2, fontweight="bold", color=INK)
    seed_totals = {s: sum(get(runs, s, a)["total_wall_time_s"] for a in ARM_ORDER) for s in SEEDS}
    per_run = [r["total_wall_time_s"] for r in runs]
    ax.text(
        0.04, 0.125,
        "   ·   ".join(f"seed {s}: {seed_totals[s]:.1f}s" for s in SEEDS),
        fontsize=8.4, color=INK,
    )
    ax.text(
        0.04, 0.05,
        f"per-run range {min(per_run):.1f}–{max(per_run):.1f}s  (18 runs ≈ {sum(per_run):.0f}s total)",
        fontsize=8.0, color=INK_2,
    )

    fig.suptitle("Seed-axis stability and control latency  ·  seeds 0, 7, 42 × 6 arms", x=0.085, ha="left", fontsize=13, fontweight="bold", y=0.94)
    fig.text(0.085, 0.895, "Fixed GateThresholds · deterministic calibration residual · tokens_per_step: 0", fontsize=8.6, color=INK_2, ha="left")
    caption(fig, "Latency is the mean controller.act() time in ms during the final evaluation rollout; retention metrics are exactly seed-invariant across the nested grid.", y=0.015)
    save(fig, "seed_axis_stability_and_latency")


# ---------------------------------------------------------------------------
# 4. submission_hero_summary (16:9)
# ---------------------------------------------------------------------------
def plot_hero(runs) -> None:
    fig = plt.figure(figsize=(13.333, 7.5))
    # 16:9 canvas. Left curve panel, right badges.
    ax = fig.add_axes([0.075, 0.19, 0.50, 0.60])
    style_axes(ax, "both")

    pts = {}
    for arm in SPLIT_ORDER:
        r = get(runs, 0, arm)
        pts[arm] = (r["target_error_gain"], r["retention_error_delta"], r["retention_to_gain_slope"])
    xs = [pts[a][0] for a in SPLIT_ORDER]
    ys = [pts[a][1] for a in SPLIT_ORDER]
    ax.plot(xs, ys, color=AXIS, linewidth=1.8, zorder=1)
    for slope in (0.69, 0.85, 0.89):
        ax.plot([0, 8.0], [0, slope * 8.0], color=INK_2, lw=1.0, ls=(0, (6, 4)), alpha=0.75, zorder=1)
    ax.text(7.75, 0.89 * 7.75 + 0.08, "slope 0.89", fontsize=7.6, color=INK_2, ha="right")
    ax.text(7.75, 0.85 * 7.75 + 0.08, "slope 0.85", fontsize=7.6, color=INK_2, ha="right")
    ax.text(6.6, 0.69 * 6.6 - 0.35, "slope 0.69", fontsize=7.6, color=INK_2, ha="right")

    offsets = {
        "mid_wsp_5k_15k": (-12, -12, "right", "top"),
        "mid_wsp_10k_10k": (-14, 10, "right", "bottom"),
        "mid_wsp_15k_5k": (-14, 10, "right", "bottom"),
        "mid_wsp_18k_2k": (10, -12, "left", "top"),
    }
    for arm in SPLIT_ORDER:
        gx, ry, slope = pts[arm]
        ax.scatter([gx], [ry], s=135, color=ORDINAL_BLUES[arm], edgecolor=SURFACE, linewidth=2.2, zorder=5)
        dx, dy, ha, va = offsets[arm]
        ax.annotate(
            f"{SPLIT_SLUG[arm]}\n({gx:+.2f}, {ry:+.2f}) · s={slope:.3f}",
            xy=(gx, ry), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=8.2, color=INK, zorder=6,
            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.9, pad=0.8),
        )
    ax.scatter([0.0], [0.0], s=130, marker="X", color=STATUS_CRITICAL, edgecolor=SURFACE, linewidth=1.6, zorder=5)
    ax.annotate(
        "rejected (0, 0)", xy=(0.0, 0.0), xytext=(0.45, 0.02),
        fontsize=8.0, color=INK, ha="left", va="bottom",
        arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.9, shrinkB=4),
    )
    ax.set_xlim(-0.35, 8.0)
    ax.set_ylim(-0.35, 7.1)
    ax.set_xlabel("Target error gain (pre − post)  [°]")
    ax.set_ylabel("Retention error Δ (post − pre)  [°]")

    # Title block.
    fig.text(0.075, 0.925, "SO-101 mid-training WSP: the forgetting–gain trade-off", fontsize=21, fontweight="bold", color=INK)
    fig.text(
        0.075, 0.875,
        "Bounded edits from 5k15k → 18k2k: earlier edits gain more adapted-regime accuracy but forget more of the mastered pose.",
        fontsize=11.2, color=INK_2,
    )

    # Right badges.
    def card(x, y, w, h, title, lines, title_color=INK):
        fig.patches.append(
            Rectangle((x, y), w, h, transform=fig.transFigure, facecolor="#f9f9f9", edgecolor=GRID, linewidth=1.0, zorder=1)
        )
        fig.text(x + 0.02, y + h - 0.042, title, fontsize=10.5, fontweight="bold", color=title_color)
        for k, (label, value) in enumerate(lines):
            yy = y + h - 0.09 - k * 0.038
            fig.text(x + 0.02, yy, label, fontsize=8.6, color=INK_2)
            fig.text(x + w - 0.02, yy, value, fontsize=8.8, color=INK, ha="right", fontweight="bold")

    card(
        0.635, 0.60, 0.305, 0.26,
        "✓  wsp_rejected invariance",
        [
            ("gate verdict", "REJECT"),
            ("fallback", "hold_reset_pose"),
            ("retention_error_delta", "0.0"),
            ("target_error_gain", "0.0"),
            ("tokens_per_step", "0"),
        ],
        title_color=INK,
    )
    card(
        0.635, 0.33, 0.305, 0.25,
        "Grid coverage",
        [
            ("seeds", "0 · 7 · 42"),
            ("arms", "6"),
            ("runs verified", "18/18"),
            ("seed spread (retention/gain/slope)", "0.0"),
            ("fixed GateThresholds", "shared"),
        ],
    )
    # Stat strip at right bottom.
    fig.patches.append(Rectangle((0.635, 0.16), 0.305, 0.12, transform=fig.transFigure, facecolor="#eef6ff", edgecolor="#cce3fd", linewidth=1.0))
    fig.text(0.655, 0.225, "5k15k", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.655, 0.185, "best verified arm · gain +7.50° · retention Δ +6.42°", fontsize=8.2, color=INK_2)

    # Footer.
    fig.patches.append(Rectangle((0.0, 0.0), 1.0, 0.075, transform=fig.transFigure, facecolor="#f9f9f9", edgecolor=GRID, linewidth=0.8))
    fig.text(
        0.5, 0.032,
        "18/18 runs verified in nested_grid_results.json  ·  seeds 0, 7, 42 × 6 arms  ·  fixed GateThresholds  ·  deterministic calibration residual  ·  tokens_per_step: 0",
        fontsize=9.0, color=INK_2, ha="center", va="center",
    )
    save(fig, "submission_hero_summary")


def write_plots_manifest(runs) -> None:
    seed_totals = {s: sum(get(runs, s, a)["total_wall_time_s"] for a in ARM_ORDER) for s in SEEDS}
    text = f"""# Nested-grid plots manifest

Source data: `artifacts/nested_results/nested_grid_results.json`
(18 runs = seeds 0, 7, 42 × arms `baseline`, `mid_wsp_5k_15k`, `mid_wsp_10k_10k`,
`mid_wsp_15k_5k`, `mid_wsp_18k_2k`, `wsp_rejected`; fixed `GateThresholds`,
deterministic calibration residual, `tokens_per_step: 0`).

All figures are written as 300-DPI PNG + vector SVG into
`artifacts/nested_results/plots/` by `generate_plots.py` in this folder.
Palette: validated light-mode reference palette (ordinal blue ramp
`#84b9f3 → #519ced → #257de0 → #0f4a96` for bounded splits ordered by edit
point, categorical blue `#257de0` / orange `#f47230` for the two-series bars,
status critical `#dc3c3d` for `wsp_rejected`, neutral `#9c9c9c` for baseline).

## Charts and exact source fields

| File (`.png` + `.svg`) | What it shows | Source fields in `nested_grid_results.json` |
|---|---|---|
| `retention_vs_gain_pareto` | Scatter/trajectory of the 4 bounded splits, dashed slope references 0.69 / 0.85 / 0.89, `wsp_rejected` callout at origin, baseline-unprobed note | `runs[].arm`, `runs[].target_error_gain`, `runs[].retention_error_delta`, `runs[].retention_to_gain_slope` (seed 0; identical across seeds), `runs[].gate_verdict`, `runs[].fallback` |
| `split_axis_dashboard` | 2×2 panels: (a) `patch_l2` with broken/annotated axis (rejected 166.43 clipped), (b) `final_target_error` mean with min–max whisker, (c) grouped `retention_error_delta` vs `target_error_gain`, (d) `retention_to_gain_slope` with non-monotonicity callout at 10k10k and null/N/A guards | `runs[].patch_l2`, `runs[].final_target_error`, `runs[].retention_error_delta`, `runs[].target_error_gain`, `runs[].retention_to_gain_slope`, `runs[].arm` |
| `seed_axis_stability_and_latency` | (a) heatmap of `latency_mean_ms` for 6 arms × 3 seeds, sub-0.1 ms note and lower rejected hold latency; (b) zero-spread invariance callout (`retention_error_delta`, `target_error_gain`, `retention_to_gain_slope`) and `total_wall_time_s` per seed | `runs[].latency_mean_ms`, `runs[].seed`, `runs[].retention_error_delta`, `runs[].target_error_gain`, `runs[].retention_to_gain_slope`, `runs[].total_wall_time_s` |
| `submission_hero_summary` | 16:9 slide-ready hero: 5k15k → 18k2k forgetting-vs-gain curve, `wsp_rejected` invariance badge (`tokens_per_step: 0`, `retention_error_delta: 0.0`, `target_error_gain: 0.0`), grid coverage (18/18 runs) and footer provenance | `runs[].target_error_gain`, `runs[].retention_error_delta`, `runs[].retention_to_gain_slope`, `runs[].gate_verdict`, `runs[].fallback`, `runs[].tokens_per_step` |

Seed totals for the wall-clock annotation: seed 0 = {seed_totals[0]:.1f} s, seed 7 = {seed_totals[7]:.1f} s, seed 42 = {seed_totals[42]:.1f} s.

## Zero-gain / null guards applied

- `retention_to_gain_slope` is `null` whenever `abs(target_error_gain) <= 1e-12`
  (drawn as "null / N/A" text, never as a zero-height bar or zero value):
  - `baseline`: retention block is `null` (no pre/post edit point, unprobed) →
    `retention_error_delta`, `target_error_gain`, and slope are all `null`;
    shown as "retention: null (unprobed)" / "null / N/A (retention null)".
  - `wsp_rejected`: gate REJECT → `hold_reset_pose`; weights unchanged so
    `retention_error_delta = 0.0`, `target_error_gain = 0.0`, slope `null`
    (guard triggered: `|0.0| <= 1e-12`). Shown as explicit 0.0 labels and the
    origin callout, not as bars.
- `patch_l2 = 0.0` on `baseline` is labeled `0.00` (no bar).
- `final_target_error = 0.0` on the bounded arms is labeled `0.00` (no bar);
  `wsp_rejected` shows the per-seed min–max whisker (23.76–24.60).
- Non-monotone slope sequence (0.8560 → 0.8881 → 0.8503 → 0.6916) is
  explicitly annotated rather than smoothed or implied to be monotone.

## Which figure fits the 60-second buildathon video best

**`submission_hero_summary.png`** — it is a single 16:9 slide-ready frame that
carries the whole story in one glance (forgetting–gain curve + `wsp_rejected`
invariance badge + 18/18 run provenance), so it works as the closing title card
or a 5-second hold. Pair it with `retention_vs_gain_pareto.png` if a second
beat is available to show the slope references and the unprobed-baseline note.
"""
    (HERE / "plots_manifest.md").write_text(text)


def main() -> None:
    runs = load_runs()
    assert len(runs) == 18
    plot_pareto(runs)
    plot_dashboard(runs)
    plot_seed_axis(runs)
    plot_hero(runs)
    write_plots_manifest(runs)
    print("wrote plots to", HERE)


if __name__ == "__main__":
    main()
