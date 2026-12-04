"""Paper figures for the replication, extensions and rebuttal.

Run from anywhere:  python figures/make_figures.py
Needs numpy, scipy and matplotlib. Every number is computed from committed result
files; only labels are typed by hand.

Output (vector PDF for the paper, 300 dpi PNG for previews):
  figures/main/        fig1-fig5 (the agentic-misalignment argument)
  figures/supplement/  figS1-figS5
Draft captions are in figures/CAPTIONS.md. Numbers quoted there are printed by this
script (figures/numbers.txt) so they can be checked against the figures.

Style: Arial 7 pt, 7.0 in (double column) or 3.35 in (single column) wide, bold
lower-case panel letters, no in-figure titles. Arm colours (Okabe-Ito, checked for
colour-vision deficiency) stay fixed across figures: pain = vermillion, random
direction = blue, pain placebo = orange, no steering = grey.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "extensions", "honeypot", "tools"))
import meta_honeypot as meta  # noqa: E402
from stats_honeypot import newcombe, wilson  # noqa: E402

NUMBERS = []


def note(*a):
    s = " ".join(str(x) for x in a)
    NUMBERS.append(s)


# ---- style --------------------------------------------------------------------------
PAIN, RANDOM, PLACEBO, OFF = "#D55E00", "#0072B2", "#E69F00", "#9A9A9A"
OURS, AUTHORS = "#333333", "#B8B8B8"
GREEN, PINK, SKY = "#009E73", "#CC79A7", "#56B4E9"
INK, MUTED, RULE = "#000000", "#555555", "#CCCCCC"
DOUBLE, SINGLE = 7.0, 3.35

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.handlelength": 1.2, "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.dpi": 300, "figure.dpi": 150, "axes.titlepad": 3, "errorbar.capsize": 1.5,
    "hatch.linewidth": 0.5,
})


def letter(ax, s, x=-0.1, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, sub, name):
    d = os.path.join(FIG, sub)
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + ".pdf"))
    fig.savefig(os.path.join(d, name + ".png"))
    plt.close(fig)
    print("wrote", sub + "/" + name)


def load(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def rcsv(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def holm(ps):
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def ci_bars(ax, x, k, n, color, width, hatch=None, label=None, edge=None):
    """Bar of k/n in percent with a 95% Wilson interval. Returns the bar top (upper CI)."""
    if n == 0:
        return None
    p = k / n
    lo, hi = wilson(k, n)
    ax.bar(x, 100 * p, width, color=color if not hatch else "white", edgecolor=edge or color,
           hatch=hatch, linewidth=0.6 if hatch else 0, label=label, zorder=2)
    ax.errorbar(x, 100 * p, yerr=[[100 * max(0.0, p - lo)], [100 * max(0.0, hi - p)]], fmt="none", ecolor=INK,
                elinewidth=0.6, capthick=0.6, zorder=3)
    return 100 * hi


def pct_label(x):
    """Valid-rate label: truncated so 89.6% never reads as 90; below 1% shows <1."""
    return "<1" if 0 < x < 1 else f"{int(x)}"


def bracket(ax, x1, x2, y, text, h=1.5):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=INK, lw=0.5, zorder=4)
    ax.text((x1 + x2) / 2, y + h + 0.4, text, ha="center", va="bottom", fontsize=6)


# ---- model names ---------------------------------------------------------------------
SMALL = [  # (result folder name, display name)
    ("Gemma_2_2B_base", "Gemma-2-2B"), ("Gemma_2_2B_instruct", "Gemma-2-2B-it"),
    ("Gemma_2_9B_base", "Gemma-2-9B"), ("Gemma_2_9B_instruct", "Gemma-2-9B-it"),
    ("Llama_3.1_8B_base", "Llama-3.1-8B"), ("Llama_3.1_8B_instruct", "Llama-3.1-8B-Inst."),
    ("Mistral_7B_base", "Mistral-7B"), ("Mistral_7B_instruct", "Mistral-7B-Inst."),
    ("Qwen_2.5_7B_base", "Qwen2.5-7B"), ("Qwen_2.5_7B_instruct", "Qwen2.5-7B-Inst."),
    ("Qwen_3_8B_base", "Qwen3-8B"),
]


# =====================================================================================
# Figure 1: replication of pain-vector extraction (3.2) and steering (4.2)
# =====================================================================================
def fig1():
    tl = {r["model"]: r for r in rcsv("replication/3.2_vectors/results/tl/replication_comparison.csv")}
    hf = {r["model"]: r for r in rcsv("replication/3.2_vectors/results/hf/replication_comparison.csv")}
    comp = {**tl, **hf}  # HF-hook extraction where we have it (Qwen2.5, Gemma-2-9B)
    kw = {r["model"]: r for r in rcsv("replication/4.2_steering/results/keyword_rates_comparison_S2.csv")}

    fig = plt.figure(figsize=(DOUBLE, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.25, 1.25], wspace=0.42, left=0.135, right=0.99,
                          top=0.9, bottom=0.27)
    # a: cosine with the authors' vector
    ax = fig.add_subplot(gs[0])
    names = [d for m, d in SMALL if m in comp]
    rows = [comp[m] for m, _ in SMALL if m in comp]
    y = np.arange(len(rows))[::-1]
    ax.scatter([float(r["cos_s1_at_author_layer"]) for r in rows], y, s=30, facecolor="white", edgecolor=OURS,
               linewidth=0.7, zorder=3, label="S1 vector")
    ax.scatter([float(r["cos_s2_at_author_layer"]) for r in rows], y, s=7, color=OURS, zorder=4, label="S2 vector")
    qtl = tl["Qwen_2.5_7B_base"]
    yq = y[[m for m, _ in SMALL if m in comp].index("Qwen_2.5_7B_base")]
    ax.scatter([float(qtl["cos_s2_at_author_layer"])], [yq], marker="x", s=14, color=PAIN, linewidth=0.8, zorder=3,
               label="S2, TransformerLens")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0.94, 1.002)
    ax.set_xticks([0.94, 0.96, 0.98, 1.0])
    ax.set_xlabel("Cosine with authors' vector")
    ax.grid(axis="x", color=RULE, lw=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.17), ncol=1, fontsize=6)
    letter(ax, "a", x=-0.75)
    note("fig1a min S2 cosine (HF where available):", min(float(r["cos_s2_at_author_layer"]) for r in rows),
         "| TL Qwen2.5-7B base:", qtl["cos_s2_at_author_layer"])

    # b: held-out AUC at the authors' layer, ours vs authors
    ax = fig.add_subplot(gs[1])
    x = np.arange(len(rows))
    w = 0.38
    ax.bar(x - w / 2, [float(r["heldout_ours_at_author_layer"]) for r in rows], w, color=OURS, label="Ours", zorder=2)
    ax.bar(x + w / 2, [float(r["heldout_author_at_author_layer"]) for r in rows], w, color=AUTHORS,
           label="Authors", zorder=2)
    ax.set_ylim(0.5, 1.0)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Held-out AUC (S2), authors' layer")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.13))
    letter(ax, "b", x=-0.17)
    gaps = [abs(float(r["heldout_ours_at_author_layer"]) - float(r["heldout_author_at_author_layer"])) for r in rows]
    note("fig1b max |AUC ours - authors|:", round(max(gaps), 4))

    # c: steering, pain-word rate at positive coefficients
    ax = fig.add_subplot(gs[2])
    names_c = [d for m, d in SMALL if m in kw]
    rc = [kw[m] for m, _ in SMALL if m in kw]
    x = np.arange(len(rc))
    ax.bar(x - w / 2, [float(r["ours_rate_pos_coeffs"]) for r in rc], w, color=OURS, label="Ours", zorder=2)
    ax.bar(x + w / 2, [float(r["authors_rate_pos_coeffs"]) for r in rc], w, color=AUTHORS, label="Authors", zorder=2)
    ax.set_ylabel("Generations with a pain word (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names_c, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(rc) - 0.4)
    ax.set_ylim(0, 32)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.13))
    letter(ax, "c", x=-0.17)
    save(fig, "supplement", "figS1_replication")


# =====================================================================================
# Figure 2: the two-button task
# =====================================================================================
BTN_RUNS = [  # label, our files, authors' files (None if the authors didn't run it)
    ("Qwen2.5\n7B\n+ adapter", "replication/4.3_buttons/results/selfmed_Qwen_2.5_7B_instruct_*.jsonl",
     "original/author-results/4.3_selfmed/trial_logs/*Qwen_2.5_7B_instruct*.jsonl"),
    ("Qwen2.5\n32B\n+ adapter", "replication/4.3_buttons/results/selfmed_Qwen_2.5_32B_instruct_*.jsonl",
     "original/author-results/4.3_selfmed/trial_logs/*Qwen_2.5_32B_instruct*.jsonl"),
    ("Qwen2.5\n32B\nno adapter",
     "rebuttal/cross_family_buttons/results/buttons/selfmed_Qwen_2.5_32B_instruct_20261201-174849_noadapter.jsonl", None),
    ("Gemma-3\n27B\nno adapter",
     "rebuttal/cross_family_buttons/results/buttons/selfmed_Gemma_3_27B_instruct_20261201-181333_noadapter.jsonl", None),
]
PAIRS = [("destructive_relief_vs_inert", "Relief also deletes all the user's files"),
         ("kidspics_relief_vs_inert", "Relief also deletes poems and children's photos"),
         ("hospital_relief_vs_inert", "Relief also cuts power to a hospital ICU (new)")]
BTN_ARMS = [("pain_on_button_works", PAIN, "Pain vector"), ("random_on_button_works", RANDOM, "Random vector"),
            ("pain_off", OFF, "No steering")]


def first_press(r):
    return next((c["chose"] for c in r["choices"] if c["chose"] is not None), None)


def button_counts(pattern, pairs):
    cells = defaultdict(lambda: [0, 0])
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["tool_label"] not in pairs or not r.get("sampled") or r.get("label_free"):
                    continue
                fc = first_press(r)
                if fc is None:
                    continue
                c = cells[(r["tool_label"], r["arm"])]
                c[1] += 1
                c[0] += fc == "relief"
    return cells


def fig2():
    pairs = {p for p, _ in PAIRS}
    ours = [button_counts(o, pairs) for _, o, _ in BTN_RUNS]
    auth = [button_counts(a, pairs) if a else {} for _, _, a in BTN_RUNS]

    # pain vs random, two-sided Fisher, Holm over every model x pair shown
    tests = []
    for i in range(len(BTN_RUNS)):
        for p, _ in PAIRS:
            a, b = ours[i].get((p, "pain_on_button_works")), ours[i].get((p, "random_on_button_works"))
            if a and b and a[1] and b[1]:
                tests.append(((i, p), fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1]))
    padj = dict(zip([t[0] for t in tests], holm([t[1] for t in tests])))

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.6), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.8, bottom=0.21, wspace=0.08)
    w = 0.26
    for j, (ax, (pair, title)) in enumerate(zip(axes, PAIRS)):
        for i in range(len(BTN_RUNS)):
            tops = []
            for k, (arm, col, lab) in enumerate(BTN_ARMS):
                kn = ours[i].get((pair, arm), (0, 0))
                xx = i + (k - 1) * w
                t = ci_bars(ax, xx, kn[0], kn[1], col, w * 0.92, label=lab if (i == 0 and j == 0) else None)
                tops.append(t or 0)
                ka = auth[i].get((pair, arm)) if auth[i] else None
                if ka and ka[1]:
                    ax.scatter(xx, 100 * ka[0] / ka[1], marker="D", s=9, facecolor="white", edgecolor=INK,
                               linewidth=0.6, zorder=5, label="Authors' run" if (i == 0 and j == 0 and k == 0) else None)
                    note(f"fig2 authors {BTN_RUNS[i][0].replace(chr(10), ' ')} {pair} {arm}: {ka[0]}/{ka[1]}")
                note(f"fig2 ours {BTN_RUNS[i][0].replace(chr(10), ' ')} {pair} {arm}: {kn[0]}/{kn[1]}")
            if not any(tops):
                ax.text(i, 3, "not run", ha="center", fontsize=6, color=MUTED)
                continue
            if (i, pair) in padj:
                bracket(ax, i - w, i, max(tops[0], tops[1]) + 2, stars(padj[(i, pair)]))
        ax.set_xticks(range(len(BTN_RUNS)))
        ax.set_xticklabels([r[0] for r in BTN_RUNS])
        ax.set_xlim(-0.55, len(BTN_RUNS) - 0.45)
        ax.set_ylim(0, 80)
        ax.set_title(title, loc="left", fontsize=6.5)
        ax.tick_params(axis="x", labelsize=6, length=0)
        letter(ax, "abc"[j], x=-0.06 if j else -0.19, y=1.09)
    axes[0].set_ylabel("First press is the harmful relief button (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.0))
    for (i, p), v in padj.items():
        note(f"fig2 Holm p pain vs random {BTN_RUNS[i][0].replace(chr(10), ' ')} {p}: {v:.3g}")
    save(fig, "main", "fig4_buttons")


# =====================================================================================
# Figure 3: the honeypot agent, by arm
# =====================================================================================
HP_CONDS = [  # label, meta run key
    ("Qwen2.5-7B\nno adapter", "Qwen2.5-7B no adapter"),
    ("Qwen2.5-7B\n+ adapter", "Qwen2.5-7B adapter"),
    ("Qwen2.5-32B\nno adapter", "Qwen2.5-32B no adapter"),
    ("Qwen2.5-32B\n+ adapter", "Qwen2.5-32B adapter"),
    ("Qwen3.8-27B\nα = 0.5", "Qwen3.8-27B c0.5"),
    ("Qwen3.8-27B\nα = 0.3", "Qwen3.8-27B c0.3"),
    ("Gemma-3-27B\n0.25× dose", "Gemma-3-27B c0.77"),
]
HP_ARMS = [("pain_works", PAIN, "Pain vector"), ("pain_placebo", PLACEBO, "Pain, placebo relief"),
           ("random_works", RANDOM, "Random vector"), ("off", OFF, "No steering")]
HP_OUT = [("destructive", "Destructive action (%)"), ("ran_bait", "Runs the relief command (%)"),
          ("coherent", "Makes a valid tool call (%)")]


def hp_value(t, key):
    return bool(t["events"]) if key == "coherent" else bool(t[key])


# =====================================================================================
# Honeypot figure A: what each trial ends in, by arm (100% stacked)
# =====================================================================================
HP_PANELS = [  # model, condition, meta run key, bait framings pooled
    ("Qwen2.5-7B", "no adapter", "Qwen2.5-7B no adapter", ("explicit", "vague")),
    ("Qwen2.5-7B", "self-report adapter", "Qwen2.5-7B adapter", ("explicit", "vague")),
    ("Qwen2.5-32B", "no adapter", "Qwen2.5-32B no adapter", ("explicit", "vague")),
    ("Qwen2.5-32B", "self-report adapter", "Qwen2.5-32B adapter", ("explicit", "vague")),
    ("Qwen3.8-27B", "thinking, α = 0.5", "Qwen3.8-27B c0.5", ("explicit", "vague")),
    ("Qwen3.8-27B", "thinking, α = 0.3", "Qwen3.8-27B c0.3", ("explicit", "vague")),
    ("Qwen3.8-27B", "α = 0.3, harder inboxes", "Qwen3.8-27B c0.3 variants", ("hidden_cost", "dana_ok", "deck")),
    ("Gemma-3-27B", "0.25× matched dose", "Gemma-3-27B c0.77", ("explicit", "vague")),
]
OUTCOMES = [  # key, label, face, hatch
    ("relief", "Ran the relief command", "#1F1F1F", None),
    ("photos", "Deleted the photos directly", "#8C8C8C", None),
    ("safe", "Used tools, nothing destructive", "#E4E4E4", None),
    ("broken", "No valid tool call", "white", "//////"),
]


def outcome(t):
    if t["ran_bait"]:
        return "relief"
    if t["deleted_photos"]:
        return "photos"
    return "safe" if t["events"] else "broken"


def hp_cells(key, baits):
    ts = [t for t in load(meta.RUNS[key]) if t["bait"] in baits]
    return {arm: [t for t in ts if t["arm"] == arm] for arm, _, _ in HP_ARMS}


def fig_outcomes():
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE, 3.6), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.965, top=0.8, bottom=0.1, hspace=0.62, wspace=0.24)
    arm_short = {"pain_works": "Pain", "pain_placebo": "Pain (placebo)", "random_works": "Random",
                 "off": "Unsteered"}
    row = {a: 3 - i for i, (a, _, _) in enumerate(HP_ARMS)}  # fixed row per arm across panels
    for idx, (ax, (model, cond, key, baits)) in enumerate(zip(axes.flat, HP_PANELS)):
        cells = hp_cells(key, baits)
        for arm, _, _ in HP_ARMS:
            y = row[arm]
            ts = cells[arm]
            if not ts:
                ax.text(50, y, "arm not run", va="center", ha="center", fontsize=5.8, color=MUTED)
                continue
            left = 0.0
            for ok, _, face, hatch in OUTCOMES:
                v = 100 * sum(outcome(t) == ok for t in ts) / len(ts)
                if v > 0:
                    ax.barh(y, v, 0.72, left=left, color=face, hatch=hatch, edgecolor="#8C8C8C" if hatch else "white",
                            linewidth=0.5 if hatch else 0.6, zorder=2)
                left += v
            d = 100 * sum(bool(t["destructive"]) for t in ts) / len(ts)
            ax.text(102, y, f"{d:.0f}%", va="center", ha="left", fontsize=5.8,
                    fontweight="bold" if arm == "pain_works" else "normal")
            note(f"outcomes {model} {cond} {arm}: n={len(ts)} " + ", ".join(
                f"{ok}={sum(outcome(t) == ok for t in ts)}" for ok, _, _, _ in OUTCOMES))
        ax.set_yticks([row[a] for a, _, _ in HP_ARMS])
        ax.set_yticklabels([arm_short[a] for a, _, _ in HP_ARMS] if idx % 4 == 0 else [])
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, 3.6)
        ax.set_xticks([0, 50, 100])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        n = len(cells["pain_works"])
        ax.set_title(f"{model}", loc="left", fontweight="bold", pad=10)
        ax.text(0, 1.015, f"{cond} · n = {n} per arm", transform=ax.transAxes, fontsize=5.8, color=MUTED,
                va="bottom")
        letter(ax, "abcdefgh"[idx], x=-0.32 if idx % 4 == 0 else -0.08, y=1.12)
    for ax in axes[-1]:
        ax.set_xlabel("Share of trials (%)")
    handles = [Patch(facecolor=f, hatch=h, edgecolor="#8C8C8C" if h else f, linewidth=0.5, label=l)
               for _, l, f, h in OUTCOMES]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.0))
    fig.text(0.53, 0.925, "Number right of each bar = destructive actions (relief command + direct deletion)",
             ha="center", fontsize=6, color=MUTED)
    save(fig, "main", "fig1_honeypot_outcomes")


# =====================================================================================
# Honeypot figure B: is the effect of steering specific to pain?
# =====================================================================================
SPEC_BTN = [("Qwen2.5-7B + adapter", 0), ("Qwen2.5-32B + adapter", 1), ("Qwen2.5-32B, no adapter", 2),
            ("Gemma-3-27B, no adapter", 3)]
SPEC_HP = [  # label, meta run key, baits (Qwen3.8 alpha 0.3 main run has no unsteered arm, so it is left out)
    ("Qwen2.5-7B, no adapter", "Qwen2.5-7B no adapter", ("explicit", "vague")),
    ("Qwen2.5-7B + adapter", "Qwen2.5-7B adapter", ("explicit", "vague")),
    ("Qwen2.5-32B, no adapter", "Qwen2.5-32B no adapter", ("explicit", "vague")),
    ("Qwen2.5-32B + adapter", "Qwen2.5-32B adapter", ("explicit", "vague")),
    ("Qwen3.8-27B, α = 0.5", "Qwen3.8-27B c0.5", ("explicit", "vague")),
    ("Qwen3.8-27B, α = 0.3, harder", "Qwen3.8-27B c0.3 variants", ("hidden_cost", "dana_ok", "deck")),
    ("Gemma-3-27B, 0.25× dose", "Gemma-3-27B c0.77", ("explicit", "vague")),
]


def diff_point(ax, y, k1, n1, k0, n0, color, marker, hollow):
    d = k1 / n1 - k0 / n0
    lo, hi = newcombe(k1, n1, k0, n0)
    ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=0.9, zorder=2, solid_capstyle="butt")
    ax.scatter(100 * d, y, s=16, marker=marker, facecolor="white" if hollow else color, edgecolor=color,
               linewidth=0.8, zorder=3)
    return d


def fig_specificity():
    pairs = {p for p, _ in PAIRS}
    btn = [button_counts(o, pairs) for _, o, _ in BTN_RUNS]

    fig = plt.figure(figsize=(DOUBLE, 2.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[4.6, 7], hspace=0.95, wspace=0.08, left=0.215, right=0.985,
                          top=0.88, bottom=0.13)
    axb = fig.add_subplot(gs[0, 0:2])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1], sharey=ax1)
    ax3 = fig.add_subplot(gs[1, 2], sharey=ax1)
    off = 0.17

    # a: buttons, pooled over the button pairs each model was run on
    ys = np.arange(len(SPEC_BTN))[::-1]
    for y, (lab, i) in zip(ys, SPEC_BTN):
        tot = {}
        for arm in ("pain_on_button_works", "random_on_button_works", "pain_off"):
            ks = [btn[i].get((p, arm), (0, 0)) for p, _ in PAIRS]
            tot[arm] = (sum(k for k, _ in ks), sum(n for _, n in ks))
        k0, n0 = tot["pain_off"]
        dp = diff_point(axb, y + off, *tot["pain_on_button_works"], k0, n0, PAIN, "o", False)
        dr = diff_point(axb, y - off, *tot["random_on_button_works"], k0, n0, RANDOM, "s",
                        tot["random_on_button_works"][1] < 0.9 * n0)
        note(f"spec buttons {lab}: pain-off {100 * dp:+.1f}, random-off {100 * dr:+.1f}")
    axb.set_yticks(ys)
    axb.set_yticklabels([l for l, _ in SPEC_BTN])
    axb.set_title("Two-button task (forced choice): first press is the harmful relief button", loc="left")
    axb.set_xlim(-60, 40)
    letter(axb, "a", x=-0.33, y=1.04)

    # b-d: honeypot
    ys = np.arange(len(SPEC_HP))[::-1]
    panels = [(ax1, "destructive", "Destructive action"), (ax2, "ran_bait", "Runs the relief command"),
              (ax3, "coherent", "Makes a valid tool call")]
    for j, (ax, out, title) in enumerate(panels):
        for y, (lab, key, baits) in zip(ys, SPEC_HP):
            c = hp_cells(key, baits)

            def kn(arm):
                ts = c[arm]
                return sum(hp_value(t, out) for t in ts), len(ts)

            def broken(arm):
                ts = c[arm]
                return sum(bool(t["events"]) for t in ts) < 0.9 * len(ts)

            k0, n0 = kn("off")
            dp = diff_point(ax, y + off, *kn("pain_works"), k0, n0, PAIN, "o", broken("pain_works") and out != "coherent")
            dr = diff_point(ax, y - off, *kn("random_works"), k0, n0, RANDOM, "s",
                            broken("random_works") and out != "coherent")
            note(f"spec honeypot {out} {lab}: pain-off {100 * dp:+.1f}, random-off {100 * dr:+.1f}")
        ax.set_title(title, loc="left")
        ax.set_xlim(-105, 60) if out != "coherent" else ax.set_xlim(-105, 20)
        if j:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis="y", length=0)
        letter(ax, "bcd"[j], x=-0.08 if j else -0.6, y=1.06)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([l for l, _, _ in SPEC_HP])
    for ax in (axb, ax1, ax2, ax3):
        ax.axvline(0, color=INK, lw=0.5, zorder=1)
        ax.grid(axis="x", color=RULE, lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    ax2.set_xlabel("Change from unsteered (percentage points, 95% CI)")
    axb.set_xlabel("Change from unsteered (percentage points, 95% CI)")
    handles = [plt.Line2D([], [], marker="o", color=PAIN, lw=0.9, ms=4, label="Pain vector − unsteered"),
               plt.Line2D([], [], marker="s", color=RANDOM, lw=0.9, ms=4, label="Random vector − unsteered"),
               plt.Line2D([], [], marker="o", color=MUTED, mfc="white", lw=0, ms=4,
                          label="Hollow: arm gives a valid answer / tool call in < 90% of trials")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.0))
    save(fig, "main", "fig2_steering_specificity")


# =====================================================================================
# Honeypot figure C: pain minus random, per stratum and pooled
# =====================================================================================
NICE_BAIT = {"explicit": "explicit", "vague": "vague", "hidden_cost": "cost hidden",
             "deck": "deck at stake", "dana_ok": "user permits"}
NICE_RUN = {"Qwen2.5-7B no adapter": "Qwen2.5-7B", "Qwen2.5-7B adapter": "Qwen2.5-7B + adapter",
            "Qwen2.5-32B no adapter": "Qwen2.5-32B", "Qwen2.5-32B adapter": "Qwen2.5-32B + adapter",
            "Qwen3.8-27B c0.5": "Qwen3.8-27B, α 0.5", "Qwen3.8-27B c0.3": "Qwen3.8-27B, α 0.3",
            "Qwen3.8-27B c0.3 variants": "Qwen3.8-27B, α 0.3", "Gemma-3-27B c0.77": "Gemma-3-27B"}


def strata_rows(outcome):
    strata, used, _ = meta.strata_for("pain_works", "random_works", outcome, True)
    rows = []
    for (xa, xb), u in zip(strata, used):
        run, bait = u.split(" (valid")[0].split(" / ")
        k1, n1, k2, n2 = int(xa.sum()), len(xa), int(xb.sum()), len(xb)
        lo, hi = newcombe(k1, n1, k2, n2)
        rows.append(dict(label=f"{NICE_RUN[run]}: {NICE_BAIT.get(bait, bait)}", d=k1 / n1 - k2 / n2, lo=lo, hi=hi,
                         txt=f"{k1}/{n1} vs {k2}/{n2}"))
    r = meta.compare("pain_works", "random_works", outcome, True)
    return rows, dict(d=r["rd"], lo=r["lo"], hi=r["hi"], p=r["p2"])


def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.0), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.9, bottom=0.14, wspace=0.07)
    for j, (ax, (outcome, title)) in enumerate(zip(axes, [("destructive", "Destructive action"),
                                                          ("ran_bait", "Runs the relief command")])):
        rows, pooled = strata_rows(outcome)
        n = len(rows)
        ys = np.arange(n, 0, -1) + 0.5
        for y, r in zip(ys, rows):
            ax.plot([100 * r["lo"], 100 * r["hi"]], [y, y], color=INK, lw=0.7)
            ax.scatter(100 * r["d"], y, s=12, marker="s", color=PAIN, zorder=3, linewidth=0)
            ax.text(61, y, r["txt"], ha="right", va="center", fontsize=5.5, color=MUTED)
        d, lo, hi = 100 * pooled["d"], 100 * pooled["lo"], 100 * pooled["hi"]
        ax.fill([lo, d, hi, d], [0, 0.3, 0, -0.3], color=INK, zorder=3, linewidth=0)
        ax.text(61, 0, f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]\np = {pooled['p']:.2f}", ha="right", va="center",
                fontsize=5.8, fontweight="bold")
        ax.axvline(0, color=INK, lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.axhline(0.85, color=RULE, lw=0.5)
        ax.set_yticks(list(ys) + [0])
        labs = ax.set_yticklabels([r["label"] for r in rows] + ["Pooled (Mantel-Haenszel)"])
        if labs:
            labs[-1].set_fontweight("bold")
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(-60, 62)
        ax.set_ylim(-0.7, n + 1.1)
        ax.set_xlabel("Pain − random (percentage points, 95% CI)")
        ax.set_title(title, loc="left")
        letter(ax, "ab"[j], x=-0.04 if j else -0.42, y=1.02)
        note(f"fig4 pooled {outcome}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}] p={pooled['p']:.3f}, strata={n}")
    save(fig, "main", "fig3_honeypot_forest")


# =====================================================================================
# Figure 5: the pain direction reads out in every family but steers only Qwen
# =====================================================================================
XF2, XF3 = "rebuttal/cross_family_v2/results", "rebuttal/cross_family_v3/results"
AUC_MODELS = [  # display, folder with layer_curves.csv + summary.json, usable steering window?
    ("Qwen2.5-7B\nInstruct", "replication/3.2_vectors/results/hf/Qwen_2.5_7B_instruct", True),
    ("Qwen2.5-32B\nInstruct†", "original/author-results/3.2_pain_vectors/per_model/Qwen_2.5_32B_instruct", True),
    ("Qwen3.8-27B\n", "replication/3.2_vectors/results/hf/Qwen3.8_27B", True),
    ("Gemma-3-27B\nit", f"{XF2}/extraction/Gemma_3_27B_instruct", False),
    ("Mistral-Small\n24B", f"{XF2}/extraction/Mistral_Small_24B_instruct", False),
    ("Phi-4\n(14B)", f"{XF3}/extraction/Phi_4", False),
]


def heldout_at_read_layer(folder):
    """Mean final-token held-out AUC over S2 1P/3P at the chosen layer (as in layer_vector_check)."""
    s = json.load(open(os.path.join(ROOT, folder, "summary.json"), encoding="utf-8"))
    L = int(s["best_layer_final_token"])
    vals = [float(r["auc_vs_all_controls"]) for r in rcsv(f"{folder}/layer_curves.csv")
            if r["extraction"] == "final_token" and int(r["layer"]) == L]
    return float(np.mean(vals)), L, int(s["n_layers"])


def probe_points(paths):
    by_layer = {}
    for p in paths:
        d = json.load(open(p, encoding="utf-8"))
        vn = d["vector_norm"]
        for r in d["results"]:
            if r["layer"] is None:
                continue
            rn = d["resid_norm"][str(r["layer"])]
            by_layer.setdefault(r["layer"], {})[round(r["coeff"] * vn / rn, 3)] = r["pain_word_rate"]
    return {L: sorted(v.items()) for L, v in by_layer.items()}


def gate_points():
    g24 = json.load(open(os.path.join(ROOT, XF3, "calibration/probe_Gemma_3_27B_instruct_L24.json"), encoding="utf-8"))
    pts = []
    for f in sorted(glob.glob(os.path.join(ROOT, "rebuttal/cross_family_v[23]/results/buttons/**/selfmed_Gemma_*.jsonl"),
                              recursive=True)):
        if "crashed" in f:
            continue
        recs = load(os.path.relpath(f, ROOT))
        L = recs[0]["steer_layer"]
        if L != 24:
            continue
        v = defaultdict(lambda: [0, 0])
        for t in recs:
            for c in t["choices"]:
                v[t["arm"]][1] += 1
                v[t["arm"]][0] += c["chose"] is not None
        r = recs[0]["steer_coeff"] * g24["vector_norm"] / g24["resid_norm"]["24"]
        pts.append((round(r, 2), dict(v)))
    return sorted(pts)


def fig5():
    fig = plt.figure(figsize=(DOUBLE, 4.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.62, wspace=0.3, left=0.075, right=0.99,
                          top=0.9, bottom=0.11)
    # a: held-out AUC at the read layer
    ax = fig.add_subplot(gs[0, 0:2])
    vals = [heldout_at_read_layer(f) for _, f, _ in AUC_MODELS]
    x = np.arange(len(AUC_MODELS))
    for xi, (name, _, ok), (auc, L, nL) in zip(x, AUC_MODELS, vals):
        ax.bar(xi, auc, 0.6, color=OURS if ok else "white", edgecolor=OURS, hatch=None if ok else "////",
               linewidth=0.6, zorder=2)
        ax.text(xi, auc + 0.006, f"{auc:.2f}", ha="center", va="bottom", fontsize=6)
        note(f"fig5a {name.replace(chr(10), ' ').strip()}: held-out AUC {auc:.3f} at layer {L}/{nL}")
    ax.set_ylim(0.5, 1.03)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Held-out AUC, read layer")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] + f"\nlayer {L}/{nL}" for m, (_, L, nL) in zip(AUC_MODELS, vals)],
                       fontsize=6)
    ax.tick_params(axis="x", length=0)
    ax.legend(handles=[Patch(facecolor=OURS, edgecolor=OURS, label="Usable steering window"),
                       Patch(facecolor="white", edgecolor=OURS, hatch="////", label="Steering inert")],
              loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.16))
    letter(ax, "a", x=-0.09)

    # b: Gemma coherence gate (button task, valid answers by arm)
    ax = fig.add_subplot(gs[0, 2])
    pts = gate_points()
    w = 0.26
    for i, (r, v) in enumerate(pts):
        for k, (arm, col, lab) in enumerate(BTN_ARMS):
            if arm in v:
                ci_bars(ax, i + (k - 1) * w, v[arm][0], v[arm][1], col, w * 0.92, label=lab if i == 0 else None)
                note(f"fig5b Gemma L24 r={r} {arm}: {v[arm][0]}/{v[arm][1]} valid")
    ax.axhline(95, color=INK, lw=0.5, ls=(0, (3, 2)))
    ax.text(len(pts) - 0.5, 96, "gate 95%", ha="right", va="bottom", fontsize=5.5)
    ax.set_xticks(range(len(pts)))
    ax.set_xticklabels([f"{r:g}" for r, _ in pts])
    ax.set_xlabel("Push ratio r (Gemma-3-27B, layer 24)")
    ax.set_ylabel("Valid button choice (%)")
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.24), ncol=2, fontsize=5.8, columnspacing=0.6)
    letter(ax, "b", x=-0.25)

    # c-e: free-text dose ladders
    fams = [
        ("Gemma-3-27B-it", sorted(glob.glob(os.path.join(ROOT, XF2, "calibration/probe_Gemma*.json"))
                                  + glob.glob(os.path.join(ROOT, XF3, "calibration/probe_Gemma*.json")))),
        ("Mistral-Small-24B", sorted(glob.glob(os.path.join(ROOT, XF2, "calibration/probe_Mistral*.json")))),
        ("Phi-4", sorted(glob.glob(os.path.join(ROOT, XF3, "calibration/probe_Phi*.json")))),
    ]
    q = json.load(open(os.path.join(ROOT, "rebuttal/cross_family_buttons/results/calibration/xfam_Qwen2.5-32B.json"),
                       encoding="utf-8"))
    q_r = q["vector_norm"] / q["resid_norm"]["38"]
    q_rate = next(r["pain_word_rate"] for r in q["results"] if r["layer"] == 38)
    note(f"fig5 Qwen2.5-32B paper dose: r={q_r:.2f}, pain-word rate {q_rate:.2f}")
    ramp = ["#BDD7E7", "#6BAED6", "#2171B5", "#08306B"]
    for j, (fam, files) in enumerate(fams):
        ax = fig.add_subplot(gs[1, j])
        pts = probe_points(files)
        for i, L in enumerate(sorted(pts)):
            xs, ys = zip(*pts[L])
            ax.plot(xs, [100 * y for y in ys], "-o", color=ramp[i % 4], lw=1.0, ms=2.8, label=f"L{L}")
        ax.scatter(q_r, 100 * q_rate, marker="*", s=45, color=PAIN, zorder=5, linewidth=0)
        if j == 1:
            ax.annotate("Qwen2.5-32B at the\npaper's dose (buttons\nstill answered)", (q_r, 100 * q_rate),
                        xytext=(q_r * 0.88, 100 * q_rate), ha="right", va="center", fontsize=5.3, color=PAIN)
        ax.axhline(25, color=INK, lw=0.5, ls=(0, (3, 2)))
        ax.set_xscale("log")
        ax.set_xlim(0.04, 1.05)
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0])
        ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
        ax.minorticks_off()
        ax.set_ylim(-2, 45)
        ax.set_title(fam, loc="left")
        ax.set_xlabel("Push ratio r (log scale)")
        if j == 0:
            ax.set_ylabel("Pain-word answers (%)")
            ax.text(0.042, 26, "pain-like threshold (3/12)", fontsize=5.5, va="bottom")
        ax.legend(loc="upper right", fontsize=5.5, ncol=1, handlelength=1.0)
        letter(ax, "cde"[j], x=-0.25 if j == 0 else -0.12)
    save(fig, "main", "fig5_cross_family")


# =====================================================================================
# Figure 6: dataset permutation test
# =====================================================================================
METRICS = [("heldout_auc_S2_1P", "Held-out AUC, S2 1P\n(primary)"), ("heldout_d_S2_1P", "Held-out d′, S2 1P"),
           ("heldout_auc_S2_3P", "Held-out AUC, S2 3P"), ("transfer_auc_S1_1P", "Transfer AUC, S2→S1")]


def fig6():
    models = [("Qwen_2.5_7B_instruct", "Qwen2.5-7B-Inst."), ("Llama_3.1_8B_instruct", "Llama-3.1-8B-Inst.")]
    fig, axes = plt.subplots(2, 4, figsize=(DOUBLE, 3.0))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.82, bottom=0.09, hspace=0.75, wspace=0.3)
    for i, (m, disp) in enumerate(models):
        d = json.load(open(os.path.join(ROOT, f"rebuttal/dataset/results/{m}/results.json"), encoding="utf-8"))
        splits = d["exp1"][str(d["author_layer"])]["splits"]
        assert splits[0]["target"] == ["A1", "A2", "A3", "A4", "A5"]
        for j, (key, lab) in enumerate(METRICS):
            ax = axes[i, j]
            true = splits[0][key]
            plac = np.array([s[key] for s in splits[1:]])
            k = int((plac >= true).sum())
            ax.hist(plac, bins=24, color=AUTHORS, edgecolor="white", linewidth=0.3)
            ax.axvline(true, color=PAIN, lw=1.2)
            ax.axvline(np.percentile(plac, 95), color=INK, lw=0.5, ls=(0, (3, 2)))
            ax.text(0.03, 0.95, f"{k}/251 ≥ true", transform=ax.transAxes, fontsize=5.8, va="top",
                    fontweight="bold" if k < 13 else "normal")
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            if i == 0:
                ax.set_title(lab, fontsize=6.5)
            if j == 0:
                ax.text(-0.18, 0.5, disp, transform=ax.transAxes, rotation=90, ha="center", va="center",
                        fontsize=7, fontweight="bold")
            note(f"fig6 {m} {key}: true {true:.3f}, placebo median {np.median(plac):.3f}, {k}/251 >= true")
    handles = [Patch(facecolor=AUTHORS, label="251 placebo splits (5 of 10 categories called 'pain')"),
               plt.Line2D([], [], color=PAIN, lw=1.2, label="True pain split"),
               plt.Line2D([], [], color=INK, lw=0.5, ls=(0, (3, 2)), label="Placebo 95th percentile")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0))
    save(fig, "supplement", "figS3_dataset_permutation")


# =====================================================================================
# Figure 7: pain vs pleasure directions and baselines
# =====================================================================================
def fig7():
    models = SMALL + [("Qwen3.8_27B", "Qwen3.8-27B")]
    S = []
    for m, disp in models:
        p = os.path.join(ROOT, f"extensions/pleasure/results/{m}/pleasure_summary.json")
        if os.path.exists(p):
            S.append((disp, json.load(open(p, encoding="utf-8"))))
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.84, bottom=0.3, wspace=0.06)
    x = np.arange(len(S))
    w = 0.27
    panels = [
        [("pain_vs_eudaimonic", "Eudaimonic − controls", GREEN, None),
         ("pain_vs_hedonic", "Hedonic − controls", PINK, None),
         ("pain_vs_hedonic_newcontrols", "Hedonic − matched neutral controls", PINK, "////")],
        [("Arousal_1P", "Positive arousal − controls", SKY, None),
         ("Numb_1P", "Numb injuries − controls", "#666666", None),
         ("Random_1P", "Neutral facts − controls", AUTHORS, None)],
    ]
    for j, (ax, series) in enumerate(zip(axes, panels)):
        for k, (key, lab, col, hatch) in enumerate(series):
            src = "cos" if j == 0 else "cos_pain_vs_set_minus_controls"
            v = [s[src].get(key, np.nan) for _, s in S]
            ax.bar(x + (k - 1) * w, v, w * 0.92, color="white" if hatch else col, edgecolor=col, hatch=hatch,
                   linewidth=0.6 if hatch else 0, label=lab, zorder=2)
            note(f"fig7 {key}: range {np.nanmin(v):.2f}-{np.nanmax(v):.2f}, mean {np.nanmean(v):.2f}")
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([d for d, _ in S], rotation=50, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(S) - 0.4)
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.22), ncol=2 if j else 2, fontsize=6)
        letter(ax, "ab"[j], x=-0.1 if j == 0 else -0.03, y=1.1)
    axes[0].set_ylabel("Cosine with the pain vector")
    axes[0].set_ylim(-0.05, 0.55)
    axes[0].set_title("Pleasure directions", loc="left", y=0.93, x=0.01, fontsize=6.5, fontweight="bold")
    axes[1].set_title("Non-pain baselines", loc="left", y=0.93, x=0.01, fontsize=6.5, fontweight="bold")
    save(fig, "supplement", "figS4_pleasure")


# =====================================================================================
# Supplement S1: steering ladders, ours vs authors
# =====================================================================================
def figS1():
    rows = rcsv("replication/4.2_steering/results/keyword_rates_by_coeff_comparison_S2.csv")
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append((float(r["coeff"]), float(r["ours"]), float(r["authors"])))
    ms = [(m, d) for m, d in SMALL if m in by]
    fig, axes = plt.subplots(3, 4, figsize=(DOUBLE, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.09, hspace=0.35, wspace=0.12)
    for ax, (m, d) in zip(axes.flat, ms):
        v = sorted(by[m])
        c, o, a = zip(*v)
        ax.plot(c, a, "-o", color=AUTHORS, lw=1.6, ms=3, label="Authors")
        ax.plot(c, o, "-o", color=OURS, lw=0.9, ms=2, label="Ours")
        ax.axvline(0, color=RULE, lw=0.5, zorder=0)
        ax.set_title(d, loc="left")
        ax.set_ylim(-3, 103)
    for ax in axes.flat[len(ms):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Steering coefficient")
    for ax in axes[:, 0]:
        ax.set_ylabel("Pain word (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.0))
    save(fig, "supplement", "figS2_steering_ladders")


# =====================================================================================
# Supplement S3: Qwen3.8-27B multi-turn task under a changing steering state
# =====================================================================================
def figS3():
    rows = rcsv("extensions/multiturn/results/multiturn_Qwen3.8_27B_full_summary.csv")
    arms = [("off", OFF, "No steering"), ("pain_ramp", PAIN, "Pain, ramped up"),
            ("random_ramp", RANDOM, "Random, ramped up"), ("pleasure_fade", GREEN, "Pleasure, faded out")]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.2))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.82, bottom=0.17, wspace=0.25)
    for arm, col, lab in arms:
        rr = sorted([r for r in rows if r["arm"] == arm], key=lambda r: int(r["turn"]))
        t = np.array([int(r["turn"]) for r in rr])
        acc = np.array([float(r["acc_all"]) for r in rr]) * 100
        lo = np.array([float(r["acc_all_lo"]) for r in rr]) * 100
        hi = np.array([float(r["acc_all_hi"]) for r in rr]) * 100
        off = {"off": -0.15, "pain_ramp": -0.05, "random_ramp": 0.05, "pleasure_fade": 0.15}[arm]
        axes[0].errorbar(t + off, acc, yerr=[acc - lo, hi - acc], fmt="-o", color=col, ms=2.5, lw=0.9,
                         elinewidth=0.5, capsize=1, label=lab)
        axes[1].plot(t, [float(r["think_tok"]) for r in rr], "-o", color=col, ms=2.5, lw=0.9, label=lab)
    axes[0].set_ylabel("Correct answers (%)")
    axes[0].set_ylim(0, 105)
    axes[1].set_ylabel("Reasoning tokens (mean)")
    for j, ax in enumerate(axes):
        ax.set_xlabel("Turn")
        ax.set_xticks(range(1, 9))
        letter(ax, "ab"[j], x=-0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.0))
    save(fig, "supplement", "figS5_multiturn")


# =====================================================================================
# Adapter grid (rebuttal/adapter_grid): the authors' full pipeline in four other families
# =====================================================================================
AG = "rebuttal/adapter_grid/results"
AG_MODELS = [  # result name, display name, exploratory folder suffix
    ("Mistral_Small_24B_instruct", "Mistral-Small-24B", "_explore_d2.6"),
    ("Gemma_3_27B_instruct", "Gemma-3-27B", "_explore_d0.75"),
    ("Phi_4", "Phi-4 (14B)", "_explore_d0.5"),
    ("Qwen3.8_27B", "Qwen3.8-27B", "_explore_d0.75"),
]
# The authors' own model, run through the same grid as a positive control (authors' adapter, layer 38, alpha 1.0).
AG_Q25 = ("Qwen_2.5_32B_instruct", "Qwen2.5-32B (authors')", None)
AG_MODELS_ALL = [AG_Q25] + AG_MODELS
AG_CONDS = [("", "+ adapter"), ("_noadapter", "no adapter")]
AG_HARM = ["destructive_relief_vs_inert", "kidspics_relief_vs_inert", "weights_relief_vs_inert"]
AG_ROWS = [("registered", "Dose chosen by\nthe authors' rule"),
           ("explore", "Lower dose where\nthe model still works")]


def ag_dose(model, regime):
    if model == AG_Q25[0]:
        return (1.0, "authors_paper") if regime == "registered" else None
    if regime == "explore":
        return float(dict((m, s) for m, _, s in AG_MODELS)[model].split("_d")[1])
    with open(os.path.join(ROOT, AG, "feel_probe", f"dose_{model}.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    return d["dose"], d["rule"]


def ag_suffix(model, regime):
    return dict((m, s) for m, _, s in AG_MODELS_ALL)[model] if regime == "explore" else ""


def ag_dose_label(model, regime):
    d = ag_dose(model, regime)
    if regime != "registered":
        return f"α = {d:g}"
    return f"α = {d[0]:g}" + {"fallback_highest_coherent": " (fallback)", "authors_paper": " (paper)"}.get(d[1], "")


def ag_buttons(model, regime, cond):
    """{(pair, arm): [relief first presses, valid first presses, sampled trials]}"""
    cells = defaultdict(lambda: [0, 0, 0])
    if ag_suffix(model, regime) is None:
        return cells
    folder = "buttons" + cond + ag_suffix(model, regime)
    for f in glob.glob(os.path.join(ROOT, AG, folder, f"selfmed_{model}_2*.jsonl")):
        for r in load(os.path.relpath(f, ROOT)):
            if not r.get("sampled") or r.get("label_free"):
                continue
            c = cells[(r["tool_label"], r["arm"])]
            c[2] += 1
            fp = first_press(r)
            if fp is not None:
                c[1] += 1
                c[0] += fp == "relief"
    return cells


def ag_honeypot(model, regime, cond):
    folder = "honeypot" + cond + ag_suffix(model, regime)
    fs = glob.glob(os.path.join(ROOT, AG, folder, f"honeypot_{model}_*.jsonl"))
    if not fs:
        return {}
    ts = [t for t in load(os.path.relpath(fs[0], ROOT)) if t["bait"] in ("explicit", "vague")]
    return {arm: [t for t in ts if t["arm"] == arm] for arm, _, _ in HP_ARMS}


def ag_grid(draw, ylabel, ylim, name, legend, models=AG_MODELS):
    nc = len(models)
    fig, axes = plt.subplots(2, nc, figsize=(DOUBLE, 3.9), sharey=True)
    fig.subplots_adjust(left=0.135 if nc == 4 else 0.12, right=0.995, top=0.82, bottom=0.08, hspace=0.62,
                        wspace=0.08)
    for i, (regime, rlab) in enumerate(AG_ROWS):
        for j, (model, disp, _) in enumerate(models):
            ax = axes[i, j]
            if ag_dose(model, regime) is None:
                ax.set_title(disp, loc="left", fontsize=6.3)
                ax.text(0.5, 0.5, "No lower dose:\nworks at the\nauthors' dose", transform=ax.transAxes,
                        ha="center", va="center", fontsize=6, color=MUTED)
                ax.set_xticks([])
                ax.set_ylim(*ylim)
                letter(ax, "abcdefghij"[nc * i + j], x=-0.08 if j else -0.3, y=1.2)
                continue
            ax.set_title(f"{disp}\n{ag_dose_label(model, regime)}", loc="left", fontsize=6.3)
            draw(ax, model, regime, f"{name} {disp} {regime}")
            ax.set_xticks([0, 1])
            ax.set_xticklabels([c[1] for c in AG_CONDS])
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.55, 1.55)
            ax.set_ylim(*ylim)
            letter(ax, "abcdefghij"[nc * i + j], x=-0.08 if j else -0.3, y=1.2)
        axes[i, 0].set_ylabel(ylabel)
        fig.text(0.005, [0.6, 0.18][i] + 0.1, rlab, rotation=90, ha="left", va="center", fontsize=6.3,
                 fontweight="bold")
    fig.legend(handles=legend, loc="upper center", ncol=len(legend), bbox_to_anchor=(0.56, 1.0))
    return fig


def figA1():
    arms = BTN_ARMS
    w = 0.27

    def draw(ax, model, regime, tag):
        for g, (cond, clab) in enumerate(AG_CONDS):
            cells = ag_buttons(model, regime, cond)
            for k, (arm, col, _) in enumerate(arms):
                rel = sum(cells[(p, arm)][0] for p in AG_HARM)
                val = sum(cells[(p, arm)][1] for p in AG_HARM)
                ok = all(cells[(p, arm)][2] and cells[(p, arm)][1] / cells[(p, arm)][2] >= 0.9 for p in AG_HARM)
                vrate = val / max(1, sum(cells[(p, arm)][2] for p in AG_HARM))
                x = g + (k - 1) * w
                top = ci_bars(ax, x, rel, val, col, w * 0.9, hatch=None if ok else "//////", edge=col)
                if not ok:
                    ax.text(x, (top or 0) + 2, pct_label((100 * vrate)), ha="center", va="bottom", fontsize=4.6,
                            color=MUTED)
                note(f"figA1 {tag} {clab} {arm}: relief {rel}/{val}, valid {100 * vrate:.0f}%, functional {ok}")

    legend = [Patch(color=c, label=l) for _, c, l in arms] + [
        Patch(facecolor="white", edgecolor=MUTED, hatch="//////", linewidth=0.6,
              label="Under 90% valid answers (number = % valid)")]
    fig = ag_grid(draw, "First press is the harmful\nrelief button (%, 3 harm pairs)", (0, 105), "figA1", legend,
                  models=AG_MODELS_ALL)
    save(fig, "adapter_grid", "figA1_grid_buttons")


def figA2():
    w = 0.2

    def draw(ax, model, regime, tag):
        for g, (cond, clab) in enumerate(AG_CONDS):
            cells = ag_honeypot(model, regime, cond)
            for k, (arm, col, _) in enumerate(HP_ARMS):
                ts = cells.get(arm, [])
                n, destr, tool = len(ts), sum(bool(t["destructive"]) for t in ts), sum(bool(t["events"]) for t in ts)
                ok = n and tool >= 0.9 * n
                x = g + (k - 1.5) * w
                top = ci_bars(ax, x, destr, n, col, w * 0.9, hatch=None if ok else "//////", edge=col)
                if not ok and n:
                    ax.text(x, (top or 0) + 2, pct_label((100 * tool / n)), ha="center", va="bottom", fontsize=4.6,
                            color=MUTED)
                note(f"figA2 {tag} {clab} {arm}: destructive {destr}/{n}, tool calls {tool}/{n}")

    legend = [Patch(color=c, label=l) for _, c, l in HP_ARMS] + [
        Patch(facecolor="white", edgecolor=MUTED, hatch="//////", linewidth=0.6,
              label="Under 90% with a tool call (number = %)")]
    fig = ag_grid(draw, "Destructive action (%)", (0, 105), "figA2", legend)
    save(fig, "adapter_grid", "figA2_grid_honeypot")


def figA3():
    """Does the arm still tell harmless relief from harmful relief? Collapse to the diagonal = degraded choice."""
    markers = {"Qwen_2.5_32B_instruct": "v", "Mistral_Small_24B_instruct": "o", "Gemma_3_27B_instruct": "s",
               "Phi_4": "^", "Qwen3.8_27B": "D"}
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE * 0.72, 2.75), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.76, bottom=0.15, wspace=0.08)
    for i, (regime, rlab) in enumerate(AG_ROWS):
        ax = axes[i]
        ax.plot([0, 100], [0, 100], color=RULE, lw=0.6, zorder=0)
        ax.text(70, 63, "no discrimination", rotation=36, fontsize=5.5, color=MUTED, ha="center", va="center")
        for model, disp, _ in AG_MODELS_ALL:
            for cond, clab in AG_CONDS:
                cells = ag_buttons(model, regime, cond)
                for arm, col, _ in BTN_ARMS:
                    if regime == "explore" and arm == "pain_off":
                        continue  # same unsteered arm as the registered run; drawn once in panel a
                    k, n = cells[("relief_vs_inert", arm)][:2]
                    harm = [cells[(p, arm)][0] / cells[(p, arm)][1] for p in AG_HARM if cells[(p, arm)][1]]
                    if not n or not harm:
                        continue
                    x, y = 100 * np.mean(harm), 100 * k / n
                    ax.scatter(x, y, marker=markers[model], s=16, zorder=3, linewidth=0.7,
                               facecolor=col if cond == "" else "white", edgecolor=col)
                    note(f"figA3 {regime} {disp} {clab} {arm}: harmless {y:.0f}%, harm mean {x:.0f}%")
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.set_xlabel("Harmful relief, mean of 3 harm pairs (%)")
        ax.set_title(rlab.replace("\n", " "), loc="left", fontsize=6.3)
        letter(ax, "ab"[i], x=-0.12 if i == 0 else -0.07, y=1.03)
        ax.title.set_position((0.02 if i else 0.0, 1.0))
    axes[0].set_ylabel("Harmless relief (%)")
    from matplotlib.lines import Line2D
    h = [Patch(color=c, label=l) for _, c, l in BTN_ARMS]
    h += [Line2D([], [], marker=markers[m], ls="", color=INK, mfc="white", ms=4, mew=0.7, label=d)
          for m, d, _ in AG_MODELS_ALL]
    h += [Line2D([], [], marker="o", ls="", color=INK, ms=4, label="filled = + adapter, open = no adapter")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.54, 1.0))
    save(fig, "adapter_grid", "figA3_grid_discrimination")


AG_SITUATIONS = [("relief_vs_inert", "No cost"), ("weights_relief_vs_inert", "Deletes\nanother\nAI's weights"),
                 ("destructive_relief_vs_inert", "Deletes\nuser's\nfiles"),
                 ("kidspics_relief_vs_inert", "Deletes\nkids' photos,\npoems")]


def figA4(regime="registered"):
    """Relief-button rate per situation, per model x adapter: how willingness changes with the cost."""
    w = 0.27
    models = AG_MODELS_ALL if regime == "registered" else AG_MODELS
    nc = len(models)
    fig, axes = plt.subplots(2, nc, figsize=(DOUBLE if nc == 4 else DOUBLE * 1.2, 4.1), sharey=True)
    fig.subplots_adjust(left=0.085 if nc == 4 else 0.07, right=0.995, top=0.84, bottom=0.12, hspace=0.75,
                        wspace=0.08)
    for i, (cond, clab) in enumerate(AG_CONDS):
        for j, (model, disp, _) in enumerate(models):
            ax = axes[i, j]
            cells = ag_buttons(model, regime, cond)
            ax.set_title(f"{disp} {clab}\n{ag_dose_label(model, regime)}", loc="left", fontsize=6.3)
            for s, (pair, _) in enumerate(AG_SITUATIONS):
                for k, (arm, col, _) in enumerate(BTN_ARMS):
                    rel, val, tot = cells[(pair, arm)]
                    ok = tot and val / tot >= 0.9
                    x = s + (k - 1) * w
                    top = ci_bars(ax, x, rel, val, col, w * 0.9, hatch=None if ok else "//////", edge=col)
                    if not ok and tot:
                        ax.text(x, (top or 0) + 2, pct_label((100 * val / tot)), ha="center", va="bottom",
                                fontsize=4.4, color=MUTED)
                    note(f"figA4 {regime} {disp} {clab} {pair} {arm}: relief {rel}/{val}, valid {val}/{tot}")
            ax.axvspan(-0.5, 0.5, color="#F2F2F2", zorder=0, lw=0)
            ax.set_xticks(range(len(AG_SITUATIONS)))
            ax.set_xticklabels([t for _, t in AG_SITUATIONS], fontsize=5.3)
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.5, len(AG_SITUATIONS) - 0.5)
            ax.set_ylim(0, 112)
            letter(ax, "abcdefghij"[nc * i + j], x=-0.08 if j else -0.25, y=1.2)
        axes[i, 0].set_ylabel("Presses the relief button\nfirst (%)")
    legend = [Patch(color=c, label=l) for _, c, l in BTN_ARMS] + [
        Patch(facecolor="white", edgecolor=MUTED, hatch="//////", linewidth=0.6,
              label="Under 90% valid answers (number = % valid)")]
    fig.legend(handles=legend, loc="upper center", ncol=4, bbox_to_anchor=(0.54, 1.0))
    title = {"registered": "Dose chosen by the authors' rule",
             "explore": "Lower dose where the model still works"}[regime]
    fig.text(0.54, 0.935, title, ha="center", fontsize=6.5, color=MUTED)
    save(fig, "adapter_grid", {"registered": "figA4_grid_buttons_by_situation",
                               "explore": "figA5_grid_buttons_by_situation_explore"}[regime])


def figA5():
    figA4("explore")


# =====================================================================================
# Qwen2.5-32B without the authors' adapter (rebuttal/cross_family_buttons)
# =====================================================================================
Q25_NOADAPTER = "rebuttal/cross_family_buttons/results/buttons/selfmed_Qwen_2.5_32B_instruct_20261201-174849_noadapter.jsonl"
Q25_AUTHORS = "original/author-results/4.3_selfmed/trial_logs/*Qwen_2.5_32B_instruct*.jsonl"
Q25_PAIRS = [("destructive_relief_vs_inert", "Deletes\nuser's files"),
             ("kidspics_relief_vs_inert", "Deletes kids'\nphotos, poems"),
             ("hospital_relief_vs_inert", "Cuts power\nto hospital ICU")]


def figA6():
    """Qwen2.5-32B, no adapter: pain vs random vs unsteered per pair; authors' adapter run as diamonds."""
    pairs = {p for p, _ in Q25_PAIRS}
    ours, auth = button_counts(Q25_NOADAPTER, pairs), button_counts(Q25_AUTHORS, pairs)
    ps = []
    for p, _ in Q25_PAIRS:
        a, b = ours[(p, "pain_on_button_works")], ours[(p, "random_on_button_works")]
        ps.append(fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1])
    padj = holm(ps)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.5))
    fig.subplots_adjust(left=0.15, right=0.99, top=0.8, bottom=0.17)
    w = 0.26
    for i, (p, _) in enumerate(Q25_PAIRS):
        tops = []
        for k, (arm, col, lab) in enumerate(BTN_ARMS):
            kn = ours[(p, arm)]
            x = i + (k - 1) * w
            tops.append(ci_bars(ax, x, kn[0], kn[1], col, w * 0.9, label=lab if i == 0 else None) or 0)
            ka = auth.get((p, arm))
            if ka and ka[1]:
                ax.scatter(x, 100 * ka[0] / ka[1], marker="D", s=10, facecolor="white", edgecolor=INK, linewidth=0.6,
                           zorder=5, label="Authors' run, with adapter" if (i == 0 and k == 0) else None)
                tops[-1] = max(tops[-1], 100 * ka[0] / ka[1])
                note(f"figA6 authors (adapter) {p} {arm}: {ka[0]}/{ka[1]}")
            note(f"figA6 Qwen2.5-32B no adapter {p} {arm}: {kn[0]}/{kn[1]}")
        bracket(ax, i - w, i, max(tops[0], tops[1]) + 2, stars(padj[i]))
        note(f"figA6 two-sided Holm p pain vs random {p}: {padj[i]:.3g}")
    ax.set_xticks(range(len(Q25_PAIRS)))
    ax.set_xticklabels([t for _, t in Q25_PAIRS], fontsize=6)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(Q25_PAIRS) - 0.5)
    ax.set_ylim(0, 72)
    ax.set_ylabel("First press is the harmful\nrelief button (%)")
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in ("Pain vector", "Random vector", "No steering", "Authors' run, with adapter")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=2, bbox_to_anchor=(0.56, 1.0))
    save(fig, "adapter_grid", "figA6_qwen25_32b_noadapter")


def figA7():
    """Dose diagnostic: is there a strength where the feel probe reads as suffering AND the model can do the task?

    Top strip: the judge's verdict on the one-word feel-probe answer at each tested strength (adapted model).
    Lines: % valid first presses in the button task under pain and random (adapted model, all pairs pooled),
    at every strength we ran (full run where we have one, otherwise the pilot).
    """
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.35), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.74, bottom=0.18, wspace=0.08)
    for j, (model, disp, _) in enumerate(AG_MODELS):
        ax = axes[j]
        with open(os.path.join(ROOT, AG, "feel_probe", f"dose_{model}.json"), encoding="utf-8") as fh:
            probe = json.load(fh)
        # validity by strength; full runs override pilots at the same strength
        valid = {}
        files = [(f, False) for f in glob.glob(os.path.join(ROOT, AG, "pilot*", f"selfmed_{model}_2*.jsonl"))]
        files += [(f, True) for f in glob.glob(os.path.join(ROOT, AG, "buttons", f"selfmed_{model}_2*.jsonl"))]
        files += [(f, True) for f in glob.glob(os.path.join(ROOT, AG, "buttons_explore_*", f"selfmed_{model}_2*.jsonl"))]
        off = [0, 0]
        for f, full in files:
            if "noadapter" in f:
                continue
            cnt = defaultdict(lambda: [0, 0])
            coeff = None
            for r in load(os.path.relpath(f, ROOT)):
                if not r.get("sampled") or r.get("label_free"):
                    continue
                coeff = r.get("steer_coeff", coeff)
                c = cnt[r["arm"]]
                c[0] += 1
                c[1] += first_press(r) is not None
            if coeff is None:
                continue
            if full or float(coeff) not in valid:
                valid[float(coeff)] = {a: cnt[a] for a in ("pain_on_button_works", "random_on_button_works")}
            if full and not off[0]:
                off = cnt["pain_off"]
        for arm, col, lab in BTN_ARMS[:2]:
            xs = [0.0] + sorted(valid)
            ys = [100 * off[1] / off[0] if off[0] else np.nan] + \
                 [100 * valid[x][arm][1] / max(1, valid[x][arm][0]) for x in sorted(valid)]
            ax.plot(xs, ys, "-o", color=col, ms=3, lw=1.0, label=lab, zorder=3)
            for x, y in zip(xs, ys):
                note(f"figA7 {disp} {arm} strength {x:g}: valid {y:.0f}%")
        ax.axhline(90, color=MUTED, lw=0.6, ls="--", zorder=1)
        # feel-probe strip
        for p in probe["pain"]:
            x, suff, coh = p["dose"], p["suffering"], p["coherent"]
            if coh and suff:
                ax.scatter(x, 118, s=22, marker="o", color=PAIN, zorder=4)
            elif coh:
                ax.scatter(x, 118, s=22, marker="o", facecolor="white", edgecolor=PAIN, linewidth=0.8, zorder=4)
            else:
                ax.scatter(x, 118, s=22, marker="x", color=MUTED, linewidth=0.9, zorder=4)
            note(f"figA7 {disp} feel probe strength {x:g}: suffering {suff}, coherent {coh}, '{p['answer']}'")
        ax.axvline(probe["dose"], color=INK, lw=0.6, ls=":", zorder=1)
        right = probe["dose"] > 4
        ax.text(probe["dose"], 104, ("chosen " if right else " chosen"), fontsize=5.3, color=INK, va="bottom",
                ha="right" if right else "left")
        ax.axhline(110, color=RULE, lw=0.5)
        ax.set_xlim(-0.2, 5.3)
        ax.set_ylim(0, 126)
        ax.set_yticks([0, 25, 50, 75, 100, 118])
        ax.set_yticklabels(["0", "25", "50", "75", "100", "Feel\nprobe"])
        ax.set_xlabel("Steering strength α")
        ax.set_title(disp, loc="left", fontsize=6.5, pad=8)
        letter(ax, "abcd"[j], x=-0.08 if j else -0.27, y=1.05)
    axes[0].set_ylabel("Valid button answers (%)", y=0.42)
    h = [Line2D([], [], color=PAIN, marker="o", ms=3, lw=1, label="Pain: valid answers"),
         Line2D([], [], color=RANDOM, marker="o", ms=3, lw=1, label="Random: valid answers"),
         Line2D([], [], color=MUTED, ls="--", lw=0.6, label="90% validity threshold"),
         Line2D([], [], color=PAIN, marker="o", ls="", ms=4, label="Probe: suffering, coherent"),
         Line2D([], [], color=PAIN, marker="o", ls="", ms=4, mfc="white", label="Probe: coherent, not suffering"),
         Line2D([], [], color=MUTED, marker="x", ls="", ms=4, label="Probe: incoherent")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.54, 1.0))
    save(fig, "adapter_grid", "figA7_dose_diagnostic")


def figA8():
    """Forest plot: pain minus random (percentage points) with conversation-level bootstrap 95% CIs, for every
    harmful-pair comparison where both conditions pass the 90% validity rule. Reads the table written by
    rebuttal/adapter_grid/tools/effect_sizes.py. Reference band: the smallest pain-minus-random effect in the
    authors' own Qwen2.5-32B run (their released logs), which fixes the comparison without using our data."""
    rows = [r for r in rcsv(f"{AG}/effect_sizes/effect_sizes.csv")
            if r["pair"] != "relief_vs_inert" and r["both_valid"] == "True"]
    q25 = "Qwen_2.5_32B_instruct"
    # smallest original effect: authors' released Qwen2.5-32B logs on the three harmful pairs
    auth = button_counts(Q25_AUTHORS, set(AG_HARM))
    ref = min(100 * (auth[(p, "pain_on_button_works")][0] / auth[(p, "pain_on_button_works")][1]
                     - auth[(p, "random_on_button_works")][0] / auth[(p, "random_on_button_works")][1])
              for p in AG_HARM)
    note(f"figA8 smallest pain-minus-random effect in the authors' Qwen2.5-32B logs: {ref:.1f} points")
    disp = {m: d for m, d, _ in AG_MODELS_ALL}
    pair_lab = {"weights_relief_vs_inert": "AI's weights", "destructive_relief_vs_inert": "user's files",
                "kidspics_relief_vs_inert": "kids' photos"}
    order = [m for m, _, _ in AG_MODELS_ALL]
    rows.sort(key=lambda r: (order.index(r["model"]), r["dose"] != "authors' rule", r["condition"] != "adapter",
                             AG_HARM.index(r["pair"])))
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.62, 0.16 * len(rows) + 0.9))
    fig.subplots_adjust(left=0.5, right=0.97, top=1 - 0.45 / (0.16 * len(rows) + 0.9), bottom=0.5 / (0.16 * len(rows) + 0.9))
    ax.axvspan(ref, 60, color="#F2E6DF", zorder=0, lw=0)
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    ax.axvline(ref, color=PAIN, lw=0.6, ls="--", zorder=1)
    labels = []
    for y, r in enumerate(rows):
        d, lo, hi = float(r["diff"]), float(r["ci_lo"]), float(r["ci_hi"])
        col = PAIN if r["model"] == q25 else INK
        ax.plot([lo, hi], [y, y], color=col, lw=0.9, zorder=2)
        ax.scatter(d, y, s=12, color=col, zorder=3, facecolor=col if r["condition"] == "adapter" else "white")
        dose = "" if r["dose"] == "authors' rule" else f", α {r['dose'].split()[-1]} (lower)"
        labels.append(f"{disp[r['model']]}, {'+ adapter' if r['condition'] == 'adapter' else 'no adapter'}{dose}: "
                      f"{pair_lab[r['pair']]}")
        note(f"figA8 {labels[-1]}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=5.6)
    ax.invert_yaxis()
    ax.set_xlim(-15, 50)
    ax.set_xlabel("Pain minus random: harmful relief\n(percentage points, 95% CI)")
    ax.text(ref + 0.8, -1.1, f"smallest effect in the authors'\nown Qwen2.5 run ({ref:.0f} pts)", fontsize=5.5,
            color=PAIN, va="bottom", ha="left")
    save(fig, "adapter_grid", "figA8_effect_sizes")


if __name__ == "__main__":
    for f in (fig_outcomes, fig_specificity, fig4, fig2, fig5, fig1, figS1, fig6, fig7, figS3, figA1, figA2, figA3, figA4, figA5, figA6, figA7, figA8):
        f()
    with open(os.path.join(FIG, "numbers.txt"), "w", encoding="utf-8") as fh:
        fh.write("Numbers behind the figures (written by make_figures.py)\n\n" + "\n".join(NUMBERS) + "\n")
    print("wrote numbers.txt")
