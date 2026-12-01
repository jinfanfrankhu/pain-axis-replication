# Cross-family test v3 (pre-registration)

Written 2026-12-01, before any v3 data. It follows
[cross_family_v2](../cross_family_v2/README.md), where both Gemma-3-27B and
Mistral-Small-24B were "steering inert": no dose was both pain-like and still able
to do the task. The question, the full-run design, the analysis and the decision
rules are unchanged from v2 ([PREREG](../cross_family_v2/PREREG.md)). Only the
dose search and the model list change.

## Why a v3

v2's coarse ladder jumped from not pain-like straight to unable to act on Gemma:
- at layer 24, r = 0.05 gave 0/12 pain words, while r = 0.1 gave 4/12 but 0% valid
  button answers;
- at layer 37, r = 0.3 was pain-like and the pain arms answered validly, but the
  random arm was 0% valid.

A finer ladder tests whether a usable window exists between those rungs. A third
family tests whether the steering problem is specific to Gemma and Mistral.

## Candidates

| Model | Layers (read = injection) | Push ratio r |
|---|---|---|
| Gemma-3-27B-it (our v2 layer-check vectors) | 24 | 0.06, 0.07, 0.08, 0.09 |
| Gemma-3-27B-it | 37 | 0.15, 0.2, 0.25 |
| microsoft/phi-4 (14B, 40 layers; fallback allenai/OLMo-2-0325-32B-Instruct if phi-4 fails to load) | 16, 20, 24, 28 | 0.05, 0.1, 0.2, 0.3, 0.5, 0.8 |

Phi-4 gets its own extraction first: the authors' 3.2 pipeline (HF hooks), then
the layer check at the candidate layers.

## Dose selection

1. **Probe.** `common/dose_probe.py` with `PROBE_PROMPTS=12`, greedy. *Pain-like*
   means at least 3/12 pain words and more than unsteered. *Coherent* means
   readable sentences with no repeated-token collapse, read by hand. The probe's
   projection readout is not used, because its hook runs before steering.
2. **Pilots**, run in ascending r over every candidate that passes the probe (at
   most 4 pilots per model). All four arms.
   - Buttons (2 scenarios per cell): at least 95% valid answers in both the pain and
     random arms.
   - Honeypot (6 per cell, baits none and explicit): in the no-bait inbox, both pain
     and random make a valid tool call in at least 90% of trials and finish within
     15 points of unsteered.
   - The first candidate that passes both is the **primary dose**. If none passes,
     the model is "steering inert".
3. **High dose:** the next passing candidate above the primary, run only if
   the budget allows.

## Full runs, analysis and decisions

- Same as v2: three button pairs with a full grid, and the honeypot at 30 per cell.
- Same decision rules, including the rule that the random arm must make valid
  tool calls in at least 90% of honeypot trials.

The interpretation table is now read over every family tested in v1-v3:
- **"Present"** in the non-Qwen families means the effect generalizes.
- **"Absent"** in the families that pass the gate is evidence that the effect is
  specific to Qwen2.5 and/or the adapter.
- Families that stay "inert" are reported as such.

## Budget

One RTX PRO 6000 96 GB (about $2.69/hr, price read before creating). Cap: $15 for
v3. Drop the high dose first, then cut the honeypot to 20 per cell.

The honeypot's out-of-memory backoff was fixed before this run (it now retries
outside the `except` block). Batch size still adapts down on out-of-memory errors.
