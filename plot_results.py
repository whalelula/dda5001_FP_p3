"""Generate publication-quality figures for the Part III GRPO report.

Reads the exported ``analysis.json`` and ``run/`` artifacts in the same
directory and saves vector PDF figures into ``figures/``.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "run"
FIG_DIR = ROOT / "figures"

# Consistent academic palette
NAVY = "#1E3A8A"
BLUE = "#2563EB"
TEAL = "#0F766E"
GREEN = "#15803D"
RED = "#B91C1C"
AMBER = "#D97706"
SLATE = "#475569"
LIGHT_GRAY = "#E2E8F0"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def parse_train_log(log_path: Path) -> dict[int, dict[str, float]]:
    """Parse step-level scalar metrics from verl's train.log."""
    metrics: dict[int, dict[str, float]] = {}
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = re.search(r"step:(\d+)\s+-\s+(.*)", line)
        if not match:
            continue
        step = int(match.group(1))
        row: dict[str, float] = {}
        for item in match.group(2).split(" - "):
            if ":" not in item:
                continue
            key, raw = item.split(":", 1)
            raw = raw.strip()
            m_num = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw)
            if m_num:
                try:
                    row[key.strip()] = float(m_num.group(0))
                except ValueError:
                    pass
        metrics[step] = row
    return metrics


def load_rollout_groups(run_dir: Path) -> dict[int, list[float]]:
    groups: dict[int, list[float]] = {}
    for path in sorted(
        (run_dir / "train" / "rollouts").glob("*.jsonl"),
        key=lambda p: int(p.stem),
    ):
        step = int(path.stem)
        scores = [
            float(json.loads(line)["score"])
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        groups[step] = scores
    return groups


def classify_group(scores: list[float]) -> str:
    if all(s == 1.0 for s in scores):
        return "all_correct"
    if all(s == 0.0 for s in scores):
        return "all_wrong"
    return "mixed"


def make_training_signal_figure(
    groups: dict[int, list[float]],
    log_metrics: dict[int, dict[str, float]],
    out_path: Path,
) -> None:
    """Figure 1: Group signal composition, compute waste, and per-step grad norm."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.35), gridspec_kw={"width_ratios": [1.05, 1.35]}
    )

    cats = ["mixed", "all_correct", "all_wrong"]
    labels = ["Mixed\n(0 < c < 4)", "All-Correct\n(c = 4)", "All-Wrong\n(c = 0)"]
    colors = [BLUE, GREEN, RED]

    steps_by_cat: dict[str, list[int]] = {c: [] for c in cats}
    for step, scores in sorted(groups.items()):
        steps_by_cat[classify_group(scores)].append(step)

    n_total = len(groups)
    pcts = [len(steps_by_cat[c]) / n_total * 100.0 for c in cats]
    mean_secs = [
        mean(log_metrics[s]["timing_s/step"] for s in steps_by_cat[c]) for c in cats
    ]
    mean_lens = [
        mean(log_metrics[s]["response_length/mean"] for s in steps_by_cat[c]) for c in cats
    ]

    x = np.arange(len(cats))
    width = 0.36
    bars1 = ax1.bar(
        x - width / 2, pcts, width, color=colors, alpha=0.88, edgecolor="white", label="Share of 128 steps (%)"
    )
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    bars2 = ax1_r.bar(
        x + width / 2,
        mean_secs,
        width,
        color=SLATE,
        alpha=0.38,
        edgecolor=SLATE,
        linewidth=0.8,
        hatch="//",
        label="Mean step time (s)",
    )

    for b, c, p in zip(bars1, cats, pcts):
        cnt = len(steps_by_cat[c])
        ax1.text(
            b.get_x() + b.get_width() / 2 - 0.04,
            p + 1.5,
            f"{cnt}\n({p:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color="#1E293B",
        )
    for b, sec, mlen in zip(bars2, mean_secs, mean_lens):
        ax1_r.text(
            b.get_x() + b.get_width() / 2 + 0.04,
            sec + 2.5,
            f"{sec:.0f}s\n({mlen/1000:.1f}k tok)",
            ha="center",
            va="bottom",
            fontsize=5.9,
            color="#334155",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Fraction of Steps (%)")
    ax1.set_ylim(0, 78)
    ax1_r.set_ylabel("Mean Step Time (s)", color=SLATE)
    ax1_r.set_ylim(0, 145)
    ax1_r.tick_params(axis="y", colors=SLATE)
    ax1.grid(axis="y", linestyle="--")
    ax1.set_title("(a) Group Share, Step Cost & Length")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=6.0,
        columnspacing=0.8,
        handlelength=1.4,
    )

    # Panel (b): Per-step actor grad_norm colored by group type
    max_gn = max(log_metrics[s]["actor/grad_norm"] for s in steps_by_cat["mixed"])
    for cat, color, lbl in [
        ("mixed", BLUE, "Mixed (n=68, mean=0.120)"),
        ("all_correct", GREEN, "All-Correct (n=43, mean=4e-5)"),
        ("all_wrong", RED, "All-Wrong (n=17, mean=2e-5)"),
    ]:
        st = steps_by_cat[cat]
        gn = [log_metrics[s]["actor/grad_norm"] for s in st]
        if cat == "mixed":
            ax2.vlines(st, 0, gn, color=color, alpha=0.45, linewidth=0.9)
            ax2.scatter(st, gn, color=color, s=11, zorder=4, label=lbl)
        else:
            ax2.scatter(st, gn, color=color, s=10, marker="s", zorder=3, alpha=0.85, label=lbl)

    # Annotate inspected steps cleanly with white halo
    ax2.annotate(
        "Step 4 (dsr-7181)\n[1,1,0,0]",
        xy=(4, log_metrics[4]["actor/grad_norm"]),
        xytext=(7, 0.365),
        fontsize=6.2,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.88},
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.7},
    )
    ax2.annotate(
        "Step 1 (all-correct)\n& Step 3 (all-wrong)",
        xy=(3, 0.006),
        xytext=(14, 0.195),
        fontsize=6.0,
        color=RED,
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.88},
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 0.7},
    )

    ax2.set_xlabel("GRPO Training Step (1–128)")
    ax2.set_ylabel("Actor Gradient Norm")
    ax2.set_xlim(-2, 131)
    ax2.set_ylim(-0.02, max(0.46, max_gn * 1.24))
    ax2.grid(True, linestyle="--")
    ax2.set_title("(b) Policy Gradient Signal per Step")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.2)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_eval_tradeoff_figure(analysis: dict, out_path: Path) -> None:
    """Figure 2: pass@k vs 5-run baseline variability, and workload time/token trade-off."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.25, 2.25), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]}
    )

    ks = [1, 4, 8]
    x_pos = np.array([0, 1, 2])

    for ax, bm, title, ylim in [
        (ax1, "math500", "(a) MATH-500 (n=500)", (85.5, 95.4)),
        (ax2, "aime", "(b) Pooled AIME (n=90)", (27.5, 49.0)),
    ]:
        bm_data = analysis["benchmarks"][bm]
        rep = bm_data["original_five_inference_runs"]
        means = [rep[f"pass@{k}"]["mean"] * 100 for k in ks]
        sds = [rep[f"pass@{k}"]["sample_sd"] * 100 for k in ks]
        mins = [min(rep[f"pass@{k}"]["per_run"]) * 100 for k in ks]
        maxs = [max(rep[f"pass@{k}"]["per_run"]) * 100 for k in ks]

        orig = [bm_data["original"][f"pass@{k}"] * 100 for k in ks]
        grpo = [bm_data["grpo"][f"pass@{k}"] * 100 for k in ks]

        # 5-run min-max band and mean±SD
        ax.fill_between(x_pos, mins, maxs, color="#CBD5E1", alpha=0.55, label="Orig 5-run min–max")
        ax.errorbar(
            x_pos,
            means,
            yerr=sds,
            fmt="none",
            ecolor=SLATE,
            elinewidth=1.0,
            capsize=2.8,
            zorder=3,
            label="Orig 5-run mean ± SD",
        )
        ax.plot(x_pos, orig, "o--", color=SLATE, markersize=4.2, lw=1.2, label="Original (paired s=42)")
        ax.plot(x_pos, grpo, "s-", color=BLUE, markersize=4.5, lw=1.5, label="GRPO (paired s=42)")

        for xi, o, g in zip(x_pos, orig, grpo):
            delta = g - o
            sign = "+" if delta > 0 else ""
            dy = 0.55 if bm == "math500" else 1.25
            ax.text(
                xi,
                max(o, g, maxs[xi]) + dy,
                f"{sign}{delta:.2f}pp",
                ha="center",
                va="bottom",
                fontsize=6.2,
                color=NAVY,
                fontweight="bold",
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(["pass@1", "pass@4", "pass@8"])
        ax.set_xlim(-0.38, 2.38)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--")
        ax.set_title(title)

    ax1.set_ylabel("Pass Rate (%)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.8)

    # Panel (c): Total wall-clock time (hours) vs workload size N
    t_train = analysis["training"]["training_seconds"]
    m_cost = analysis["benchmarks"]["math500"]["inference_cost"]
    a_cost = analysis["benchmarks"]["aime"]["inference_cost"]
    m_orig_per_q = m_cost["original_k8"]["generation_seconds"] / 500.0
    m_grpo_per_q = m_cost["grpo_k1"]["generation_seconds"] / 500.0
    a_orig_per_q = a_cost["original_k8"]["generation_seconds"] / 90.0
    a_grpo_per_q = a_cost["grpo_k1"]["generation_seconds"] / 90.0

    N = np.logspace(1.3, 4.7, 200)  # 20 to ~50,000 queries
    ax3.plot(N, (N * m_orig_per_q) / 3600.0, "--", color=SLATE, lw=1.3, label="Orig k=8 (MATH-500)")
    ax3.plot(N, (t_train + N * m_grpo_per_q) / 3600.0, "-", color=BLUE, lw=1.5, label="GRPO k=1 + train (MATH)")
    ax3.plot(N, (N * a_orig_per_q) / 3600.0, "--", color=AMBER, lw=1.3, label="Orig k=8 (AIME)")
    ax3.plot(N, (t_train + N * a_grpo_per_q) / 3600.0, "-", color=RED, lw=1.5, label="GRPO k=1 + train (AIME)")

    # Break-even markers
    n_be_m = t_train / (m_orig_per_q - m_grpo_per_q)
    n_be_a = t_train / (a_orig_per_q - a_grpo_per_q)
    ax3.scatter([n_be_m], [(n_be_m * m_orig_per_q) / 3600.0], color=BLUE, s=22, zorder=5)
    ax3.scatter([n_be_a], [(n_be_a * a_orig_per_q) / 3600.0], color=RED, s=22, zorder=5)
    ax3.annotate(
        f"MATH BE\nN≈{n_be_m:,.0f}",
        xy=(n_be_m, (n_be_m * m_orig_per_q) / 3600.0),
        xytext=(n_be_m * 1.45, 0.9),
        fontsize=6.0,
        color=NAVY,
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.65},
    )
    ax3.annotate(
        f"AIME BE\nN≈{n_be_a:,.0f}",
        xy=(n_be_a, (n_be_a * a_orig_per_q) / 3600.0),
        xytext=(35, 16),
        fontsize=6.0,
        color=RED,
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 0.65},
    )

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlabel("Workload Size N (questions)")
    ax3.set_ylabel("Total Compute Time (hours)")
    ax3.set_title("(c) Amortized Compute vs. Workload")
    ax3.grid(True, which="major", linestyle="--")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.8)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_appendix_figure(run_dir: Path, out_path: Path) -> None:
    """Appendix Figure: Per-question correct-draw shift distribution & AIME per-year pass@k."""
    def load_counts(arm: str):
        by_bm: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        trunc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for line in (run_dir / arm / "rollouts.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by_bm[r["benchmark"]][r["id"]] += int(r["correct"])
            trunc[r["benchmark"]][1] += 1
            if r["finish_reason"] == "length":
                trunc[r["benchmark"]][0] += 1
        return by_bm, trunc

    orig_c, orig_tr = load_counts("original")
    grpo_c, grpo_tr = load_counts("grpo")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.2), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel (a): Non-zero shift histogram (grpo_c - orig_c)
    deltas_m = Counter(grpo_c["math500"][q] - orig_c["math500"][q] for q in orig_c["math500"])
    deltas_a = Counter()
    for bm in ("aime24", "aime25", "aime26"):
        for q in orig_c[bm]:
            deltas_a[grpo_c[bm][q] - orig_c[bm][q]] += 1

    xs = np.array([-4, -3, -2, -1, 1, 2, 3, 4])
    ym = [deltas_m[d] for d in xs]
    ya = [deltas_a[d] for d in xs]
    w = 0.38
    ax1.bar(xs - w / 2, ym, w, color=BLUE, alpha=0.85, label="MATH-500 (421 unchanged)")
    ax1.bar(xs + w / 2, ya, w, color=AMBER, alpha=0.88, label="Pooled AIME (63 unchanged)")
    ax1.axvline(0, color=SLATE, linestyle=":", linewidth=0.9)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{d:+d}" for d in xs])
    ax1.set_xlabel("Change in Passing Draws per Question (GRPO − Orig)")
    ax1.set_ylabel("Number of Questions")
    ax1.set_title("(a) Symmetric Non-Zero Draw-Count Shifts (k = 8)")
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    # Panel (b): Truncation rates by benchmark
    bms = ["math500", "aime24", "aime25", "aime26"]
    bm_labels = ["MATH-500", "AIME 24", "AIME 25", "AIME 26"]
    o_tr = [orig_tr[b][0] / orig_tr[b][1] * 100 for b in bms]
    g_tr = [grpo_tr[b][0] / grpo_tr[b][1] * 100 for b in bms]
    xp = np.arange(len(bms))
    b1 = ax2.bar(xp - 0.19, o_tr, 0.36, color=SLATE, alpha=0.75, label="Original (paired)")
    b2 = ax2.bar(xp + 0.19, g_tr, 0.36, color=BLUE, alpha=0.88, label="GRPO")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.2,
            )
    ax2.set_xticks(xp)
    ax2.set_xticklabels(bm_labels)
    ax2.set_ylabel("Truncated Rollouts at 4,096 tok (%)")
    ax2.set_ylim(0, 96)
    ax2.grid(axis="y", linestyle="--")
    ax2.set_title("(b) 4,096-Token Limit Truncation Rate")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.2)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_style()
    FIG_DIR.mkdir(exist_ok=True)
    analysis = json.loads((ROOT / "analysis.json").read_text(encoding="utf-8"))
    groups = load_rollout_groups(RUN_DIR)
    log_metrics = parse_train_log(RUN_DIR / "train" / "train.log")

    make_training_signal_figure(groups, log_metrics, FIG_DIR / "fig_training_signal.pdf")
    make_eval_tradeoff_figure(analysis, FIG_DIR / "fig_eval_tradeoff.pdf")
    make_appendix_figure(RUN_DIR, FIG_DIR / "fig_appendix_shifts.pdf")
    print("Saved figures to", FIG_DIR)


if __name__ == "__main__":
    main()
