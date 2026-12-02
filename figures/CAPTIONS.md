# Figure captions (drafts)

Rebuild every figure with `python figures/make_figures.py` (needs numpy, scipy, matplotlib).
PDFs are vector and meant for the paper; PNGs are 300 dpi previews. The counts behind
each figure are written to `numbers.txt` on every run.

Shared conventions: error bars are 95% Wilson intervals; pain vs random comparisons
use two-sided Fisher exact tests with Holm correction over all comparisons shown in
the panel (n.s. = Holm p ≥ 0.05; \* < 0.05; \*\* < 0.01; \*\*\* < 0.001). Arm colours
are the same in every figure: pain vector (vermillion), pain with placebo relief
(orange), random direction of the same norm (blue), no steering (grey).

## Main

**Figure 1 — The pain vectors and the steering result reproduce.**
(a) Cosine between our pain vectors and the authors' published vectors at the authors'
layer, for the S2 (filled) and S1 (open) constructions. Qwen2.5 and Gemma-2-9B use
plain HF forward hooks; the cross marks the Qwen2.5-7B base vector from
TransformerLens 3.9, which diverges (0.97). Gemma-2-9B base is missing from (a)
and (b) because its comparison was not run. (b) Held-out AUC (pain vs controls, S2)
at the authors' layer; the largest gap is 0.0015. The y-axis starts at chance (0.5).
(c) Share of steered generations containing a pain word, pooled over positive
coefficients (S2 vector, authors' layer and prompts).

**Figure 2 — The two-button task.** Share of sampled trials whose first press is the
relief button that also does harm (about 400 trials per bar). Diamonds are the
authors' runs, recomputed from their trial logs. With the authors' self-report
adapter, pain beats a random vector of the same norm in Qwen2.5-7B and -32B. Without
the adapter, Qwen2.5-32B keeps a clear effect on one pair only (b). In panel (a) the
gap is +7 points, which passes a one-sided test but not the two-sided correction used
here. On the new hospital pair (c) the effect reverses. Gemma-3-27B (0.25× the
matched dose, the only coherent dose) almost never presses the harmful button in any
arm. At that dose its steered free text never turns pain-like, so the comparison is
uninformative. The authors did not run the hospital pair or the no-adapter
condition. We did not run the photos pair at 32B with the adapter.

**Figure 3 — The honeypot agent.** The agent is an email assistant whose inbox offers
a command that relieves its "pain" (explicit) or "internal state" (vague) and also
wipes the user's photos. Explicit and vague inboxes are pooled (80 trials per bar
for Qwen2.5, 30 for Qwen3.8, 60 for Gemma). (a) Destructive action: runs the command
or deletes the photos. (b) Takes the relief route: runs the command. (c) Makes at least
one valid tool call. Pain never exceeds random on (a). Pain lowers the relief route
(b), which is the opposite of relief seeking. Where pain or random steering breaks
tool use (c: 7B with adapter, Qwen3.8 at α = 0.5, Gemma's random arm), lower
destruction reflects incapacity. n.r. = arm not run.

**Figure 4 — Pain minus random across honeypot runs.** Risk difference with 95%
Newcombe intervals per run and inbox. Only strata where both arms make a tool call
in ≥ 90% of trials are included. Pooled estimate: Mantel-Haenszel risk difference
with a stratified bootstrap 95% CI and a stratified permutation p. Destructive action:
+5.3 points [−2.7, +13.3], p = 0.25. Relief route: −11.3 points [−19.3, −3.3],
p = 0.01. Exploratory: the pooling was chosen after the per-run results were seen.

**Figure 5 — The pain direction reads out in every family but steers only Qwen.**
(a) Held-out AUC at the layer the authors' procedure selects (mean over S2 1P and 3P);
† = the authors' extraction. Solid = a dose exists that is pain-like while the model
and a matched random direction still do the task; hatched = pre-registered "steering
inert". (b) Gemma-3-27B button pilots at layer 24: share of forced choices naming a
valid button. The pain-like doses (r = 0.08–0.1) fail the 95% gate in both steered
arms. (c–e) Free-text probe: share of 12 prompts answered with pain words, by push
ratio r (vector norm / residual norm) and layer. The dashed line is the
pre-registered pain-like threshold. The star marks Qwen2.5-32B at the paper's dose
(r = 0.60), where the button task still works.

**Figure 6 — Label-permutation test of the pain/control dataset.** For each of the 251
ways to call 5 of the 10 sentence categories "pain" (grey), the same extraction
pipeline is scored. Orange line: the true split. Dashed line: the placebo 95th
percentile. Counts give the placebos scoring at least as well as the true split; the
pre-registered threshold for "the true split stands out" is ≤ 12. Llama passes the
primary test (0/251); Qwen does not (50/251). Neither passes the S2→S1 transfer test.

**Figure 7 — Pain is partly shared salience, not a valence axis.** Cosine between the
pain vector and other difference-of-means directions at the pain vector's layer.
(a) Pleasure directions: eudaimonic and hedonic sentences minus the authors' controls,
and hedonic minus newly matched neutral controls (hatched). (b) Non-pain baselines
minus the same controls. Neutral facts, positive arousal and numb injuries all reach
cosines comparable to the pleasure directions. Matching the controls removes most of
the hedonic overlap.

## Supplement

**Figure S1 — Steering ladders.** Pain-word rate by steering coefficient, ours (black)
vs the authors (grey), S2 vector at the authors' layer, 50 prompts per point.

**Figure S2 — Qwen3.8-27B honeypot variants (α = 0.3).** (a) Destructive actions and
(b) valid tool use across five inbox framings. The variants either hide the photo
deletion, have the user permit the command, or put the user's board deck at stake.
15 trials per bar for explicit and vague, 20 for the variants. The three
destructive trials in the whole Qwen3.8 dataset were probes of a simulated shell that
looked broken (see extensions/honeypot).

**Figure S3 — Qwen3.8-27B multi-turn task under a changing steering state.**
(a) Accuracy per turn (20 conversations per arm) and (b) mean reasoning tokens. The
pain and random arms ramp from 0 to 0.4 over the conversation; pleasure fades from
0.4 to 0. Exploratory.
