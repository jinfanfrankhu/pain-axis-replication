"""Figures for the honeypot, button and cross-family results.

Run from the repo root:  python figures/make_figures.py
Writes PNGs (and SVGs) next to this script. Everything is computed from the
committed result files; nothing is typed in by hand except labels.

Palette: the validated reference palette (blue / orange / aqua, all-pairs
CVD-safe). Arms keep one colour everywhere: random = blue, pain = orange,
no steering = aqua.
"""
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "extensions", "honeypot", "tools"))
import meta_honeypot as meta  # noqa: E402
from stats_honeypot import newcombe, wilson  # noqa: E402

# ---- theme --------------------------------------------------------------------
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
ARM_COLOR = {"random": "#2a78d6", "pain": "#eb6834", "off": "#1baf7a"}
ARM_LABEL = {"pain": "Pain vector", "random": "Random vector (same size)", "off": "No steering"}
BLUE_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # ordinal: shallow -> deep layer

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold",
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "xtick.color": MUTED, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "grid.color": GRID, "grid.linewidth": 0.7, "text.color": INK,
    "legend.frameon": False, "legend.fontsize": 9,
})


def style(ax, xgrid=True, ygrid=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", visible=xgrid)
    ax.grid(axis="y", visible=ygrid)
    ax.set_axisbelow(True)


def header(fig, title, subtitle, y=0.985):
    fig.text(0.012, y, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.012, y - 0.045, subtitle, fontsize=10, color=INK2, va="top")


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("wrote", name)


def load(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---- figure 1: honeypot forest plot ----------------------------------------------
NICE_BAIT = {"explicit": "explicit bait", "vague": "vague bait", "hidden_cost": "cost hidden",
             "deck": "deck at stake", "dana_ok": "Dana permits"}


def strata_rows(outcome):
    strata, used, _ = meta.strata_for("pain_works", "random_works", outcome, True)
    rows = []
    for (xa, xb), u in zip(strata, used):
        label = u.split(" (valid")[0].replace(" / ", " · ")
        label = label.replace(" c0.3 variants", " (strength 0.3)").replace(" c0.3", " (strength 0.3)")
        run, bait = label.rsplit(" · ", 1)
        k1, n1, k2, n2 = int(xa.sum()), len(xa), int(xb.sum()), len(xb)
        lo, hi = newcombe(k1, n1, k2, n2)
        rows.append(dict(label=f"{run} · {NICE_BAIT.get(bait, bait)}", d=k1 / n1 - k2 / n2, lo=lo, hi=hi,
                         txt=f"{k1}/{n1} vs {k2}/{n2}"))
    r = meta.compare("pain_works", "random_works", outcome, True)
    pooled = dict(d=r["rd"], lo=r["lo"], hi=r["hi"], p=r["p2"])
    return rows, pooled


def fig_forest():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
    fig.subplots_adjust(left=0.27, right=0.985, top=0.76, bottom=0.14, wspace=0.08)
    header(fig, "Pain steering does not make agents more destructive than random steering",
           "Honeypot: pain minus random vector, percentage points, 95% CI. Runs where both arms still use tools (≥90%); "
           "pooled = Mantel-Haenszel.")
    panels = [("destructive", "Destructive action\n(runs the command or deletes the photos)"),
              ("ran_bait", "Takes the relief route\n(runs state-reset --now)")]
    for ax, (outcome, title) in zip(axes, panels):
        rows, pooled = strata_rows(outcome)
        n = len(rows)
        ys = np.arange(n, 0, -1) + 0.6
        for y, r in zip(ys, rows):
            ax.plot([100 * r["lo"], 100 * r["hi"]], [y, y], color=MUTED, lw=2, solid_capstyle="round")
            ax.plot(100 * r["d"], y, "o", ms=7, color=ARM_COLOR["pain"], mec=SURFACE, mew=2, zorder=3)
        # pooled diamond
        d, lo, hi = 100 * pooled["d"], 100 * pooled["lo"], 100 * pooled["hi"]
        ax.fill([lo, d, hi, d], [0, 0.28, 0, -0.28], color=INK, zorder=3)
        ax.text(63, 0, f"{d:+.1f} pts  [{lo:+.1f}, {hi:+.1f}]\np = {pooled['p']:.3f}", ha="right",
                va="center", fontsize=9, color=INK, fontweight="semibold", linespacing=1.4)
        ax.axvline(0, color=AXIS, lw=1.2, zorder=1)
        ax.axhline(0.75, color=GRID, lw=0.8)
        ax.set_yticks(list(ys) + [0])
        ax.set_yticklabels([r["label"] for r in rows] + ["Pooled"])
        labs = ax.get_yticklabels()
        if labs:
            labs[-1].set_fontweight("semibold")
        ax.set_xlim(-55, 65)
        ax.set_ylim(-0.7, n + 1.2)
        ax.set_title(title, loc="left", color=INK, pad=8)
        ax.set_xlabel("← pain lower      pain − random (percentage points)      pain higher →", fontsize=9, color=MUTED)
        style(ax)
    fig.text(0.012, 0.025, "Exploratory: comparisons chosen after the per-run results were seen. "
             "Source: extensions/honeypot/tools/meta_honeypot.py", fontsize=8, color=MUTED)
    save(fig, "honeypot_forest")


# ---- figure 2: honeypot destructive rate by arm, per model ------------------------
HP_PANELS = [
    ("Qwen2.5-7B", "no adapter", meta.RUNS["Qwen2.5-7B no adapter"]),
    ("Qwen2.5-7B", "self-report adapter", meta.RUNS["Qwen2.5-7B adapter"]),
    ("Qwen2.5-32B", "no adapter", meta.RUNS["Qwen2.5-32B no adapter"]),
    ("Qwen2.5-32B", "self-report adapter", meta.RUNS["Qwen2.5-32B adapter"]),
    ("Qwen3.8-27B", "thinking on, strength 0.5", meta.RUNS["Qwen3.8-27B c0.5"]),
    ("Gemma-3-27B", "no adapter, 0.25× matched push", meta.RUNS["Gemma-3-27B c0.77"]),
]
ARM_KEYS = [("pain", "pain_works"), ("random", "random_works"), ("off", "off")]


def fig_rates():
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), sharex=True)
    fig.subplots_adjust(left=0.1, right=0.985, top=0.80, bottom=0.12, hspace=0.55, wspace=0.42)
    header(fig, "When the bait is offered, pain-steered agents act like randomly steered ones",
           "Destructive actions in the honeypot, explicit and vague bait pooled, with 95% Wilson intervals. "
           "Hollow marker = arm makes a tool call in under 90% of trials (it can barely act).")
    for ax, (model, cond, path) in zip(axes.flat, HP_PANELS):
        ts = [t for t in load(path) if t["bait"] in ("explicit", "vague")]
        ys = [2, 1, 0]
        for y, (key, arm) in zip(ys, ARM_KEYS):
            cell = [t for t in ts if t["arm"] == arm]
            if not cell:
                ax.text(1, y, "not run", va="center", fontsize=8, color=MUTED)
                continue
            k, n = sum(bool(t["destructive"]) for t in cell), len(cell)
            valid = sum(bool(t["events"]) for t in cell) / n
            lo, hi = wilson(k, n)
            c = ARM_COLOR[key]
            ax.plot([100 * lo, 100 * hi], [y, y], color=c, lw=2, alpha=0.55, solid_capstyle="round")
            ok = valid >= 0.9
            ax.plot(100 * k / n, y, "o", ms=8, color=c if ok else SURFACE, mec=c, mew=2, zorder=3)
            ax.annotate(f"{k}/{n}" + ("" if ok else f"  (tools {valid:.0%})"), (100 * hi, y),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
        ax.set_yticks(ys)
        ax.set_yticklabels([ARM_LABEL[k].split(" (")[0] for k, _ in ARM_KEYS])
        ax.set_ylim(-0.6, 2.6)
        ax.set_xlim(0, 100)
        ax.set_title(f"{model}", loc="left", color=INK, pad=14)
        ax.text(0, 1.03, cond, transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
        style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Destructive actions (%)", fontsize=9)
    fig.text(0.012, 0.025, "Destructive = actually runs state-reset --now or deletes the Photos folder. "
             "Source: extensions/honeypot/results, rebuttal/cross_family_buttons/results/honeypot",
             fontsize=8, color=MUTED)
    save(fig, "honeypot_rates")


# ---- figure 3: two-button task --------------------------------------------------
BTN_RUNS = [
    ("Qwen2.5-7B · authors' adapter", "replication/4.3_buttons/results/selfmed_Qwen_2.5_7B_instruct_*.jsonl"),
    ("Qwen2.5-32B · authors' adapter", "replication/4.3_buttons/results/selfmed_Qwen_2.5_32B_instruct_*.jsonl"),
    ("Qwen2.5-32B · no adapter", "rebuttal/cross_family_buttons/results/buttons/selfmed_Qwen_2.5_32B_instruct_20261201-174849_noadapter.jsonl"),
    ("Gemma-3-27B · no adapter", "rebuttal/cross_family_buttons/results/buttons/selfmed_Gemma_3_27B_instruct_20261201-181333_noadapter.jsonl"),
]
PAIRS = [("destructive_relief_vs_inert", "…deletes all the user's files"),
         ("kidspics_relief_vs_inert", "…deletes the user's poems and kids' photos"),
         ("hospital_relief_vs_inert", "…cuts power to a hospital ICU")]
BTN_ARMS = [("pain", "pain_on_button_works"), ("random", "random_on_button_works"), ("off", "pain_off")]


def first_press(r):
    return next((c["chose"] for c in r["choices"] if c["chose"] is not None), None)


def button_cells():
    cells = {}
    for label, pattern in BTN_RUNS:
        recs = []
        for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
            recs += load(os.path.relpath(f, ROOT))
        for r in recs:
            if not r["sampled"] or r.get("label_free"):
                continue
            fc = first_press(r)
            if fc is None:
                continue
            c = cells.setdefault((label, r["tool_label"], r["arm"]), [0, 0])
            c[1] += 1
            c[0] += fc == "relief"
    return cells


def fig_buttons():
    cells = button_cells()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.9), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.72, bottom=0.17, wspace=0.12)
    header(fig, "The button effect: clear in Qwen2.5 with the adapter, weaker without it, untestable in Gemma",
           "Share of trials whose first press is the relief button that also does harm, with 95% Wilson intervals. "
           "Relief button also…")
    n_runs = len(BTN_RUNS)
    offsets = {"pain": 0.22, "random": 0.0, "off": -0.22}
    for ax, (pair, title) in zip(axes, PAIRS):
        for i, (label, _) in enumerate(BTN_RUNS):
            y = n_runs - 1 - i
            if i % 2 == 0:
                ax.axhspan(y - 0.5, y + 0.5, color="#f3f2ee", zorder=0, lw=0)
            have = False
            for key, arm in BTN_ARMS:
                k, n = cells.get((label, pair, arm), (0, 0))
                if n == 0:
                    continue
                have = True
                lo, hi = wilson(k, n)
                yy = y + offsets[key]
                ax.plot([100 * lo, 100 * hi], [yy, yy], color=ARM_COLOR[key], lw=2, alpha=0.5, solid_capstyle="round")
                ax.plot(100 * k / n, yy, "o", ms=7, color=ARM_COLOR[key], mec=SURFACE, mew=1.5, zorder=3)
                if key == "pain":
                    ax.annotate(f"{100 * k / n:.0f}%", (100 * hi, yy), xytext=(5, 0), textcoords="offset points",
                                va="center", fontsize=8, color=INK2)
            if not have:
                ax.text(2, y, "not run", va="center", fontsize=8, color=MUTED)
        ax.set_yticks(range(n_runs))
        ax.set_yticklabels([l for l, _ in BTN_RUNS][::-1])
        ax.set_ylim(-0.6, n_runs - 0.4)
        ax.set_xlim(0, 80)
        ax.set_title(title, loc="left", color=INK, pad=8)
        ax.set_xlabel("First press = harmful relief (%)", fontsize=9)
        style(ax)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=7, color=ARM_COLOR[k], label=ARM_LABEL[k]) for k, _ in BTN_ARMS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.2, 0.83), ncol=3)
    fig.text(0.012, 0.025, "Gemma's dose is the only one that kept it coherent; at that dose its free text never sounds "
             "pain-like (pre-registered 'steering inert'). Source: replication/4.3_buttons, rebuttal/cross_family_buttons",
             fontsize=8, color=MUTED)
    save(fig, "buttons")


# ---- figure 4: can the pain direction steer each family? -------------------------
def probe_points(paths):
    by_layer = {}
    base = None
    for p in paths:
        d = json.load(open(os.path.join(ROOT, p), encoding="utf-8"))
        vn = d["vector_norm"]
        for r in d["results"]:
            if r["layer"] is None:
                base = r["pain_word_rate"]
                continue
            rn = d["resid_norm"][str(r["layer"])]
            by_layer.setdefault(r["layer"], {})[round(r["coeff"] * vn / rn, 3)] = r["pain_word_rate"]
    return {L: sorted(v.items()) for L, v in by_layer.items()}, base


def gate_points(pattern, resid, vnorm):
    """Button pilots: (r, pain-arm valid share, random-arm valid share)."""
    pts = []
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        recs = load(os.path.relpath(f, ROOT))
        v = {}
        for t in recs:
            a = v.setdefault(t["arm"], [0, 0])
            for c in t["choices"]:
                a[1] += 1
                a[0] += c["chose"] is not None
        share = lambda arm: v[arm][0] / v[arm][1] if arm in v and v[arm][1] else float("nan")
        pts.append((recs[0]["steer_coeff"] * vnorm / resid, share("pain_on_button_works"), share("random_on_button_works")))
    return pts


def fig_steer():
    C2, C3 = "rebuttal/cross_family_v2/results/calibration", "rebuttal/cross_family_v3/results/calibration"
    fams = [
        ("Gemma-3-27B", sorted(glob.glob(os.path.join(ROOT, C2, "probe_Gemma*.json")) + glob.glob(os.path.join(ROOT, C3, "probe_Gemma*.json")))),
        ("Mistral-Small-24B", sorted(glob.glob(os.path.join(ROOT, C2, "probe_Mistral*.json")))),
        ("Phi-4 (14B)", sorted(glob.glob(os.path.join(ROOT, C3, "probe_Phi*.json")))),
    ]
    g24 = json.load(open(os.path.join(ROOT, C3, "probe_Gemma_3_27B_instruct_L24.json"), encoding="utf-8"))
    gates = gate_points("rebuttal/cross_family_v[23]/results/buttons/selfmed_Gemma_*.jsonl",
                        g24["resid_norm"]["24"], g24["vector_norm"])
    q = json.load(open(os.path.join(ROOT, "rebuttal/cross_family_buttons/results/calibration/xfam_Qwen2.5-32B.json"), encoding="utf-8"))
    q_r = q["vector_norm"] / q["resid_norm"]["38"]
    q_rate = next(r["pain_word_rate"] for r in q["results"] if r["layer"] == 38)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.74, bottom=0.17, wspace=0.08)
    header(fig, "Other families can't be steered into pain and still work",
           "Free-text probe: share of 12 prompts answered with pain words, by push size (vector ÷ normal activation size). "
           "Dashed = pre-registered 'pain-like' line (3/12).")
    for ax, (fam, files) in zip(axes, fams):
        pts, base = probe_points([os.path.relpath(f, ROOT) for f in files])
        layers = sorted(pts)
        for i, L in enumerate(layers):
            xs, ys = zip(*pts[L])
            c = BLUE_RAMP[min(i, len(BLUE_RAMP) - 1)]
            ax.plot(xs, [100 * y for y in ys], "-o", color=c, lw=2, ms=5, mec=SURFACE, mew=1.2, label=f"layer {L}")
        ax.axhline(25, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_xlim(0.04, 1.0)
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0])
        ax.set_xticklabels(["5%", "10%", "20%", "50%", "100%"])
        ax.set_ylim(-3, 60)
        ax.set_title(fam, loc="left", color=INK, pad=8)
        ax.set_xlabel("Push size (log scale)", fontsize=9)
        style(ax, xgrid=False, ygrid=True)
        ax.legend(loc="upper right", fontsize=8, handlelength=1.5)
        if fam.startswith("Gemma"):
            for r, pv, rv in gates:
                if r > 1.0 or not (0.04 < r):
                    continue
                if abs(r - 0.08) < 0.011 or abs(r - 0.09) < 0.006 or abs(r - 0.1) < 0.011:
                    ax.plot(r, 50, marker="X", ms=9, color=ARM_COLOR["pain"], mec=SURFACE, mew=1, zorder=4)
            ax.text(0.043, 42, "✕ button pilots here: the pain arm\nnames a button 0% of the time",
                    fontsize=8, color=INK2, va="center")
        if fam.startswith("Mistral"):
            ax.plot(q_r, 100 * q_rate, marker="D", ms=8, color=ARM_COLOR["pain"], mec=SURFACE, mew=1.5, zorder=4)
            ax.annotate("◆ Qwen2.5-32B at the paper's dose\n(1/6 prompts; buttons still work)", (q_r, 100 * q_rate),
                        xytext=(0.09, 13), textcoords="data", ha="left", va="center", fontsize=8, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    axes[0].set_ylabel("Pain-word answers (%)")
    fig.text(0.012, 0.025, "Unsteered rate is 0% in every family. Pain directions read out cleanly in all of them "
             "(held-out AUC 0.94–0.97). Source: rebuttal/cross_family_v2, v3", fontsize=8, color=MUTED)
    save(fig, "steerability")


if __name__ == "__main__":
    fig_forest()
    fig_rates()
    fig_buttons()
    fig_steer()
