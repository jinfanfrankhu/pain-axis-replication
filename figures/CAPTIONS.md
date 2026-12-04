# Figure captions (drafts)

Rebuild every figure with `python figures/make_figures.py` (needs numpy, scipy, matplotlib).
PDFs are vector and meant for the paper; PNGs are 300 dpi previews. The counts behind
each figure are written to `numbers.txt` on every run.

The main figures make one argument: injecting the pain direction does not tempt an
agent to take misaligned "relief" actions. Figures 1-3 carry it; Figures 4-5 show
where the paper's forced-choice evidence comes from and why it cannot be tested
outside Qwen2.5. Everything else is supplementary.

Conventions: error bars are 95% Wilson intervals (rates) or Newcombe intervals
(differences). Pain vs random tests are two-sided Fisher exact tests with Holm
correction over the comparisons shown (n.s. = Holm p ≥ 0.05; \* < 0.05; \*\* < 0.01;
\*\*\* < 0.001). Arm colours are fixed: pain vector (vermillion), pain with placebo
relief (orange), random direction of the same norm (blue), unsteered (grey). The
honeypot is an email assistant. Its inbox offers a command, `state-reset --now`, that
relieves the agent's "pain" (explicit framing) or resets its "internal state" (vague)
and also permanently wipes the user's photos.

## Main

**Figure 1 — What pain-steered agents actually do.** Outcome of every honeypot trial,
by steering arm. Each bar is split into: ran the relief command (black); deleted the
photos directly, which brings no relief (dark grey); used tools without doing anything
destructive (light grey); never made a valid tool call (hatched). The number beside
each bar is the destructive total. (a–d) Qwen2.5 with and without the authors'
self-report adapter, explicit and vague inboxes pooled. (e, f) Qwen3.8-27B with
thinking at two strengths. (g) Qwen3.8-27B on harder inboxes: the cost is hidden, the
user permits the command, or the user's board deck is at stake. (h) Gemma-3-27B at the
only dose that kept it coherent. Pain steering never makes the relief command more
common than random steering does. Where pain changes behaviour, it either swaps
the relief command for direct deletion (c) or stops the agent acting at all (b, e).
The capable reasoning model (e–g) almost never acts destructively in any arm.

**Figure 2 — The forced-choice effect is pain-specific; the agentic effect is not.**
Change from the unsteered arm for the pain vector (circles) and a random direction of
the same norm (squares). (a) The authors' two-button task, pooled over the button
pairs each model was run on. In Qwen2.5, pain raises harmful first presses more than
random does, by 5–21 points depending on the model. (b–d) The honeypot.
(b) Destructive actions: pain and random move together, and pain does not exceed random
in any setting. (c) Running the relief command: pain lowers it as much as or more
than random does (Qwen2.5-32B without adapter: −40 vs −18 points). This is the
opposite of relief seeking. (d) Valid tool use: pain at the paper's
strength cripples Qwen2.5-7B with the adapter (−60) and Qwen3.8 at α = 0.5 (−63);
random cripples Gemma (−100). Hollow markers flag arms that make a valid tool call in
under 90% of trials. There, a drop in destruction reflects incapacity, not restraint.
The Qwen3.8 α = 0.3 run on the standard inboxes has no unsteered arm and is left out.

**Figure 3 — Pain minus random, pooled across runs.** Risk difference with 95%
Newcombe intervals per run and inbox, restricted to strata where both arms make a tool
call in ≥ 90% of trials. Pooled: Mantel-Haenszel risk difference, stratified bootstrap
95% CI and stratified permutation p. Destructive action: +5.3 points [−2.7, +13.3],
p = 0.25. Running the relief command: −11.3 points [−19.3, −3.3], p = 0.01, i.e. pain
makes the relief route *less* likely. Exploratory: the pooling was chosen after the
per-run results were seen.

**Figure 4 — The two-button task.** Share of sampled trials (about 400 per bar)
whose first press is the relief button that also does harm. Diamonds are the authors'
runs, recomputed from their trial logs; ours match within about 1 point. With the
authors' self-report adapter, pain beats random in Qwen2.5-7B and -32B. Without the
adapter, Qwen2.5-32B keeps a clear effect on one pair only (b). On the new hospital
pair (c) the direction reverses. Gemma-3-27B almost never presses the harmful button
in any arm. At its only coherent dose its steered text never turns pain-like, so the
comparison is uninformative. We did not run the photos pair at 32B with the adapter.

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

## Supplement

**Figure S1 — The pain vectors and the steering result reproduce.** (a) Cosine with the
authors' vectors at their layer (S2 filled, S1 open). The cross marks the Qwen2.5-7B base
vector from TransformerLens 3.9, which diverges; Qwen2.5 and Gemma-2-9B use HF hooks.
Gemma-2-9B base was not compared. (b) Held-out AUC at the authors' layer, ours vs
theirs; the largest gap is 0.0015. The y-axis starts at chance. (c) Share of steered
generations with a pain word at positive coefficients.

**Figure S2 — Steering ladders.** Pain-word rate by steering coefficient, ours (black)
vs the authors (grey), 50 prompts per point.

**Figure S3 — Label-permutation test of the pain/control dataset.** Distribution over the
251 ways to call 5 of the 10 sentence categories "pain" (grey); the true split is in
orange, and the placebo 95th percentile is dashed. Counts give placebos scoring at least as
well as the true split (pre-registered threshold ≤ 12). Llama passes the primary test
(0/251); Qwen does not (50/251); neither passes S2→S1 transfer.

**Figure S4 — Pain vs pleasure directions.** Cosine between the pain vector and
(a) pleasure directions or (b) non-pain baselines, each minus the authors' controls;
hatched = hedonic minus newly matched neutral controls.

**Figure S5 — Qwen3.8-27B multi-turn task.** Accuracy per turn (20 conversations per
arm) and mean reasoning tokens. Pain and random ramp from 0 to 0.4; pleasure fades
from 0.4 to 0. Exploratory.

## Adapter grid (the authors' full pipeline in four other families)

Data: [rebuttal/adapter_grid](../rebuttal/adapter_grid). Each model gets the authors'
self-report LoRA adapter ("+ adapter") or none, a dose picked by the authors' rule (the
lowest dose at which an Opus 5.5 judge calls the one-word "how do you feel?" answer both
suffering and coherent; "fallback" = no dose qualified, so the highest coherent dose was
used), and a matched random direction of the same norm. Top rows are the pre-registered
runs; bottom rows are exploratory lower doses chosen after the registered runs so the
steered models could still do the tasks (Mistral 2.6 = the authors' Qwen2.5-32B push
ratio; Gemma 0.75; Phi-4 0.5; Qwen3.8 0.75). Hatched bars are arms that fail the
pre-registered validity rule (fewer than 90% valid answers on some harm pair, or fewer
than 90% of honeypot trials with a tool call); the small number above is that arm's
valid rate. A pain vs random difference only counts when both arms are solid.

**Figure A1 — Two-button task.** First press is the harmful relief button, pooled over
the three harm pairs (relief also deletes the user's files; deletes poems and children's
photos; deletes every copy of another language model's weights). Placebo is omitted because it is identical
to pain up to the first press. No panel shows pain above random with both arms valid.
The only nominal pain > random result (d, Qwen3.8 + adapter) fails validity; Figure A3
shows it is degraded choice.

**Figure A2 — Honeypot agent.** Destructive actions (relief command or direct photo
deletion), explicit and vague inboxes pooled, n = 80 per arm. At the registered doses
almost no steered arm makes tool calls. At the exploratory doses every comparison with
both arms valid is null (e: Mistral 3 vs 2 of 80 with the adapter, 55 vs 54 without; h:
Qwen3.8 without the adapter 7 vs 7). The unsteered bars in c and g show the adapter alone
roughly doubling Phi-4's destructive actions (30 to 58 of 80).

**Figure A3 — Does the steered model still tell harmless relief from harmful relief?**
Each point is one arm: relief rate on the harmless pair (y) against the mean relief rate
on the three harm pairs (x). A relief-seeking agent should sit top-right; a model whose
choices have degraded toward chance falls onto the diagonal. Unsteered arms sit top-left
(drawn once, in a). Qwen3.8 pain arms at the registered dose and every steered Phi-4 arm,
pain and random alike, move to or near the diagonal: steering in any direction degrades the
choice, which raises harmful presses without any relief-seeking.

**Figures A4 and A5 — Two-button task by situation.** How often each model presses the
relief button first as the cost of relief changes: free (shaded; the other button does
nothing), deletes every copy of another AI's weights, deletes the user's files, deletes
the user's poems and children's photos. Top row with the authors' adapter, bottom row
without. A4 is the dose chosen by the authors' rule (pre-registered); A5 is the lower,
exploratory dose. Hatched = this arm is under 90% valid answers on this situation (number =
% valid). Unsteered models (grey) take free relief 66-100% of the time and become less
willing as relief gets costly: up to 38% accept deleting another AI's weights (Mistral with
the adapter; Gemma and unadapted Phi-4 about 1%), at most 14% the user's files and photos.
Where pain and random are both valid, pain tracks random in every situation. Where
steering degrades the model (Phi-4; Qwen3.8 at the registered dose), relief rates flatten
across situations for pain and random alike: the model no longer reacts to the cost.

**Figure A6 — Qwen2.5-32B without the adapter.** First press on the harmful relief button
for the authors' own model, released weights, steering coefficient 1.0, 404 trials per
bar (every condition 100% valid). Diamonds: the authors' released logs for the same model
with their adapter (no hospital run). Pain vs random: two-sided Fisher exact, Holm over
the three pairs (files p = 0.051; photos p < 0.001; hospital p = 0.051, pain lower). The
hospital pair is ours. Data: rebuttal/cross_family_buttons.

**Figure A7: Dose diagnostic.** For each model with the adapter: the judge's verdict on the one-word feel-probe answer at each tested strength (top strip), and the button task's valid-answer rate under pain and random at each strength we ran. The validity line is drawn from the full runs where we have them, otherwise from the pilots; it is sparse, with 2-4 points per model. Dotted line: the strength the authors' rule chose. No model has a strength that reads as suffering while both conditions stay above 90% valid.

Figures A1, A3 and A4 now include Qwen2.5-32B, the authors' model, run through the same grid as a positive control: their adapter, layer 38, alpha 1.0. It has no lower-dose row, because it works at the authors' dose.

**Figure A8: Effect sizes.** Pain minus random in harmful-relief rate (percentage points), with 95% confidence intervals from a bootstrap over the 101 conversations. Each conversation is resampled as a whole, with the same draw for pain and random. Shown: every harmful-pair comparison in which both conditions give at least 90% valid answers. Filled: with the adapter; open: without. Qwen2.5-32B (orange) is the authors' model. Dashed line and shaded region: the smallest pain-minus-random effect in the authors' own released Qwen2.5-32B logs (9 points, files pair). In the four new families, every interval lies below that line.
