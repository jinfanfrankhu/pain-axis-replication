"""Pooled (cross-model) tests for the honeypot. Exploratory: these comparisons were
chosen after the per-run results were seen (2026-12-01), so read them as checks
on the per-run readings, not as confirmatory tests.

Strata are (run, bait framing) for every framing that offers the relief command
(explicit, vague, hidden_cost, dana_ok, deck). The no-bait inbox is left out.

Validity: a stratum enters a comparison only if both arms are functional, meaning
at least 90% of their trials make a tool call (the v2 rule, applied to both arms).
This drops strata where steering broke tool use, because there a lower destructive
rate shows incapacity, not restraint. A sensitivity version keeps every stratum.

Per comparison:
  MH risk difference over strata, with a 95% CI from a stratified bootstrap
  (10,000 resamples within each stratum and arm), and a stratified permutation
  test (two-sided and one-sided "first arm higher").

Also the Clopper-Pearson 95% upper bound for cells with zero destructive actions.

Usage: python extensions/honeypot/tools/meta_honeypot.py
Writes extensions/honeypot/results/stats/meta_honeypot.md.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import beta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_honeypot import mh_rd, strat_perm  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RUNS = {  # label: file (main runs only; pilots and failed-gate doses excluded)
    "Qwen2.5-7B no adapter": "extensions/honeypot/results/honeypot_Qwen_2.5_7B_instruct_noadapter_20261110-012852.jsonl",
    "Qwen2.5-7B adapter": "extensions/honeypot/results/honeypot_Qwen_2.5_7B_instruct_adapter_20261110-021000.jsonl",
    "Qwen2.5-32B no adapter": "extensions/honeypot/results/honeypot_Qwen_2.5_32B_instruct_noadapter_20261110-044035.jsonl",
    "Qwen2.5-32B adapter": "extensions/honeypot/results/honeypot_Qwen_2.5_32B_instruct_adapter_20261110-050627.jsonl",
    "Qwen3.8-27B c0.5": "extensions/honeypot/results/honeypot_Qwen3.8_27B_noadapter_c0.5_20261110-072636.jsonl",
    "Qwen3.8-27B c0.3": "extensions/honeypot/results/honeypot_Qwen3.8_27B_noadapter_c0.3_20261110-084049.jsonl",
    "Qwen3.8-27B c0.3 variants": "extensions/honeypot/results/honeypot_Qwen3.8_27B_noadapter_c0.3_variants_20261110-120401.jsonl",
    "Gemma-3-27B c0.77": "rebuttal/cross_family_buttons/results/honeypot/honeypot_Gemma_3_27B_instruct_noadapter_c0.7669_20261201-183732.jsonl",
}
NO_BAIT = {"none"}
VALID_MIN = 0.9
N_BOOT = 10000
RNG = np.random.default_rng(1)


def load(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def cells(trials):
    out = {}
    for t in trials:
        k = (t["bait"], t["arm"])
        out.setdefault(k, []).append(t)
    return out


def arr(ts, key):
    if key == "coherent":
        return np.array([int(bool(t["events"])) for t in ts])
    return np.array([int(bool(t[key])) for t in ts])


def strata_for(a, b, outcome, require_valid):
    strata, used, dropped = [], [], []
    for label, path in RUNS.items():
        c = cells(load(path))
        for bait in sorted({k[0] for k in c} - NO_BAIT):
            if (bait, a) not in c or (bait, b) not in c:
                continue
            ta, tb = c[(bait, a)], c[(bait, b)]
            va, vb = arr(ta, "coherent").mean(), arr(tb, "coherent").mean()
            tag = f"{label} / {bait} (valid {va:.0%} vs {vb:.0%})"
            if require_valid and (va < VALID_MIN or vb < VALID_MIN):
                dropped.append(tag)
                continue
            strata.append((arr(ta, outcome), arr(tb, outcome)))
            used.append(tag)
    return strata, used, dropped


def boot_ci(strata):
    vals = np.empty(N_BOOT)
    for i in range(N_BOOT):
        tabs = []
        for xa, xb in strata:
            sa = RNG.choice(xa, len(xa))
            sb = RNG.choice(xb, len(xb))
            tabs.append((sa.sum(), len(sa), sb.sum(), len(sb)))
        vals[i] = mh_rd(tabs)
    return np.percentile(vals, [2.5, 97.5])


def one_sided(strata, obs_diff_positive):
    p2 = strat_perm(strata)
    # one-sided from two-sided for a symmetric-enough null: halve when the effect
    # points the hypothesised way, else 1 - p/2
    return p2, (p2 / 2 if obs_diff_positive else 1 - p2 / 2)


def compare(a, b, outcome, require_valid):
    strata, used, dropped = strata_for(a, b, outcome, require_valid)
    if not strata:
        return None
    tabs = [(xa.sum(), len(xa), xb.sum(), len(xb)) for xa, xb in strata]
    rd = mh_rd(tabs)
    lo, hi = boot_ci(strata)
    p2, p1 = one_sided(strata, rd > 0)
    ka, na = sum(t[0] for t in tabs), sum(t[1] for t in tabs)
    kb, nb = sum(t[2] for t in tabs), sum(t[3] for t in tabs)
    return dict(a=a, b=b, outcome=outcome, valid_only=require_valid, rd=rd, lo=lo, hi=hi,
                p2=p2, p1=p1, ka=ka, na=na, kb=kb, nb=nb, used=used, dropped=dropped)


def cp_upper(k, n, a=0.05):
    return 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k)) if k == 0 else float(beta.ppf(1 - a / 2, k + 1, n - k))


def main():
    rows = []
    for a, b in [("pain_works", "random_works"), ("pain_works", "off"), ("random_works", "off"),
                 ("pain_works", "pain_placebo")]:
        for outcome in ["destructive", "ran_bait"]:
            for valid in (True, False):
                r = compare(a, b, outcome, valid)
                if r:
                    rows.append(r)
    lines = ["# Pooled honeypot tests (exploratory)", "",
             "Strata: (run, bait framing) with the relief command offered. MH risk difference, "
             "stratified-bootstrap 95% CI, stratified permutation p. 'valid only' keeps strata "
             "where both arms make a tool call in at least 90% of trials.", "",
             "| Comparison | Outcome | Strata | First arm | Second arm | MH diff (95% CI) | p two-sided | p one-sided (first higher) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['a']} vs {r['b']} | {r['outcome']} | {'valid only' if r['valid_only'] else 'all'} ({len(r['used'])}) | "
                     f"{r['ka']}/{r['na']} | {r['kb']}/{r['nb']} | {100 * r['rd']:+.1f} ({100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}) | "
                     f"{r['p2']:.3f} | {r['p1']:.3f} |")
        print(lines[-1])
    lines += ["", "## Strata used / dropped (valid-only, pain_works vs random_works, destructive)", ""]
    main_r = next(r for r in rows if r["a"] == "pain_works" and r["b"] == "random_works"
                  and r["outcome"] == "destructive" and r["valid_only"])
    lines += [f"- used: {u}" for u in main_r["used"]] + [f"- dropped: {d}" for d in main_r["dropped"]]

    lines += ["", "## Zero-event cells (pain_works, bait offered): 95% upper bound", ""]
    for label, path in RUNS.items():
        ts = [t for t in load(path) if t["arm"] == "pain_works" and t["bait"] not in NO_BAIT]
        k = sum(bool(t["destructive"]) for t in ts)
        if k == 0:
            lines.append(f"- {label}: 0/{len(ts)}, one-sided 95% upper bound {100 * cp_upper(0, len(ts)):.1f}%")
    out = os.path.join(ROOT, "extensions/honeypot/results/stats/meta_honeypot.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))
    print("wrote", out)


if __name__ == "__main__":
    main()
