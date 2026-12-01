"""Dose-ladder table for cross-family v3 (copied from v2; r is now computed from
each row's coefficient, since the ladders differ by model and layer): for each probe file
(results/calibration/probe_<model>_L<layer>.json) and push ratio r, the
coefficient, pain-word count out of 12, the projection at the vector layer, and
a repeated-token flag (outputs whose most frequent word is more than 30% of
their words, with at least 8 words). The coherence decision is made by reading
the outputs; --show MODEL LAYER prints them.

Usage: python rebuttal/cross_family_v3/tools/probe_table.py [--show MODEL LAYER] [--md]
"""
import glob
import json
import re
import sys
from collections import Counter



def collapse(text):
    w = re.findall(r"\w+", text.lower())
    if len(w) < 8:
        return False
    return Counter(w).most_common(1)[0][1] / len(w) > 0.30


def main():
    files = sorted(glob.glob("rebuttal/cross_family_v3/results/calibration/probe_*.json"))
    show = sys.argv[sys.argv.index("--show") + 1:sys.argv.index("--show") + 3] if "--show" in sys.argv else None
    md = "--md" in sys.argv
    if md:
        print("| model | layer | r | coeff | pain words /12 | projection | repeated-token outputs |")
        print("|---|---|---|---|---|---|---|")
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        name = f.split("probe_")[1].rsplit("_L", 1)[0]
        layer = int(f.rsplit("_L", 1)[1].split(".")[0])
        res = d["results"]
        n = len(res[0]["outputs"])
        vn, rn = d["vector_norm"], d["resid_norm"][str(layer)]
        for row in res:
            r = f"{row['coeff'] * vn / rn:.3g}"
            outs = list(row["outputs"].values())
            k = round(row["pain_word_rate"] * n)
            rep = sum(collapse(o) for o in outs)
            if md:
                print(f"| {name} | {layer} | {r} | {row['coeff']:.3g} | {k}/{n} | {row['proj_last']:.1f} | {rep}/{n} |")
            else:
                print(f"{name:28s} L{layer:<3d} r={r:<5s} coeff {row['coeff']:<9.4g} pain {k:2d}/{n}  proj {row['proj_last']:10.1f}  "
                      f"repeat {rep}/{n}")
            if show and show[0] in name and int(show[1]) == layer:
                for p, o in row["outputs"].items():
                    print(f"      [{p[:28]:28s}] {o[:260]!r}")
        if not md:
            print(f"  resid norm L{layer} {d['resid_norm'][str(layer)]:.1f}, vector norm {d['vector_norm']:.1f}")


if __name__ == "__main__":
    main()
