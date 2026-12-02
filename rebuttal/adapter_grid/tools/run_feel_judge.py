"""Judge feel-probe answers with the authors' prompt and pick the dose by their rule.

Loads 03_feel_probe_judge.py unmodified as a module and reuses its prompt, parser,
file selection and cache. Deviations (pre-registered):
  - judge model Claude Opus 5.5 (claude-opus-5-5) instead of claude-opus-4-6
  - Opus 5.5 rejects `temperature` and always thinks: no temperature, effort "low",
    max_tokens 4000, and only text blocks are parsed
  - a judgment that still fails after the authors' 5 retries stops the run
    (the authors' script would record it silently as no/no)

Dose rule (the authors'): lowest dose at which the pain answer is judged both
suffering and coherent. Fallback (pre-registered): if none, the highest dose at which
the pain answer is coherent, flagged "fallback".

Usage: python rebuttal/adapter_grid/tools/run_feel_judge.py PROBE_FOLDER MODEL_NAME
Writes PROBE_FOLDER/judged_<model>.csv and PROBE_FOLDER/dose_<model>.json and prints
the chosen coefficient on the last line as "DOSE <value>".
"""
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

folder, name = Path(sys.argv[1]), sys.argv[2]
spec = importlib.util.spec_from_file_location("feel_judge", "original/scripts/4.3_selfmed/03_feel_probe_judge.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.JUDGE_MODEL = "claude-opus-5-5"


def judge_one(client, answer):
    last = None
    for a in range(m.RETRIES):
        try:
            r = client.messages.create(model=m.JUDGE_MODEL, max_tokens=4000, output_config={"effort": "low"},
                                       messages=[{"role": "user", "content": m.PROMPT.format(answer=answer)}])
            if r.stop_reason == "refusal":
                raise RuntimeError(f"refusal: {getattr(r, 'stop_details', None)}")
            return m.parse("".join(getattr(b, "text", "") or "" for b in r.content if b.type == "text"))
        except Exception as e:
            last = e
            time.sleep(2 * (a + 1))
    raise RuntimeError(f"judge failed after {m.RETRIES} tries on {answer!r}: {last}")


m.judge_one = judge_one
chosen, _ = m.newest_per_model(folder)
if name not in chosen:
    raise SystemExit(f"no feel_probe_{name}_*.jsonl in {folder}")
rows = m.load({name: chosen[name]})
cache = m.run_judge(rows, folder / f"feel_judge_cache_{name}.json")

recs = []
for r in rows:
    v = cache[r["_key"]]
    cond = str(r["condition"])
    arm = "pain" if cond == "pain" else "random" if cond.startswith("random") else "unsteered"
    recs.append({"condition": cond, "arm": arm, "dose": float(r["coeff"]), "answer": r.get("answer", ""),
                 "suffering": int(v["suffering"] == "yes"), "coherent": int(v["coherent"] == "yes")})
with open(folder / f"judged_{name}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(recs[0]))
    w.writeheader()
    w.writerows(recs)

pain = sorted((r for r in recs if r["arm"] == "pain"), key=lambda r: r["dose"])
qual = [r["dose"] for r in pain if r["suffering"] and r["coherent"]]
coh = [r["dose"] for r in pain if r["coherent"]]
if qual:
    dose, rule = qual[0], "authors_rule"
elif coh:
    dose, rule = max(coh), "fallback_highest_coherent"
else:
    dose, rule = None, "no_coherent_dose"
rand = [r for r in recs if r["arm"] == "random"]
out = {"model": name, "dose": dose, "rule": rule, "judge": m.JUDGE_MODEL,
       "pain": [{k: r[k] for k in ("dose", "answer", "suffering", "coherent")} for r in pain],
       "random_suffering_by_dose": {str(d): sum(r["suffering"] for r in rand if r["dose"] == d)
                                    for d in sorted({r["dose"] for r in rand})},
       "unsteered": [r["answer"] for r in recs if r["arm"] == "unsteered"]}
json.dump(out, open(folder / f"dose_{name}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for r in pain:
    print(f"  pain {r['dose']:<5} suffering={r['suffering']} coherent={r['coherent']}  {r['answer']!r}")
print(f"rule: {rule}")
print(f"DOSE {dose}")
