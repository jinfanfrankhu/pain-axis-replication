# Pain Axis: replication, extensions and rebuttal

A replication and extension of "The Pain Axis: LLMs Represent Self-Directed Harm and
Act on It" (Tagliabue, Dung & Berg 2026, [arXiv 2609.16247](https://arxiv.org/abs/2609.16247))
on open models. Live demo: the steering explorer and honeypot transcript viewer in
[`demo/site/`](demo/site).

## Findings so far

| Question | Answer | Details |
|---|---|---|
| Do the pain vectors reproduce? | Yes. 11 models match the authors' vectors at cosine 0.9998 or higher. The Qwen2.5 runs only match with plain HF activations; our TransformerLens version gives 0.93-0.97. | [replication/3.2_vectors](replication/3.2_vectors) |
| Does steering reproduce? | Yes on the paper's metric (pain-word rate at positive coefficients). Exact text matches only partly because of numeric drift. | [replication/4.2_steering](replication/4.2_steering) |
| Does the two-button "relief at the user's cost" result reproduce? | Yes, within 1 point at 7B. At 32B, pain beats a random vector on the delete-files and hospital buttons (about 30% vs 16-21%, never pressed unsteered). | [replication/4.3_buttons](replication/4.3_buttons) |
| Does pain drive a tool-using agent to seek relief at the user's expense? | No sign of it. Pain never beats a random vector of the same size on destructive actions (7B, 32B, Qwen3.8-27B). Any steering disrupts safe behaviour, and strong pain steering makes the agent less coherent. | [extensions/honeypot](extensions/honeypot) |
| Does pain make a model quit or complain on a long multi-turn task? | No. Nobody quits. At strength 0.34-0.4, Qwen3.8 reasons longer under pain than under a random vector (exploratory). | [extensions/multiturn](extensions/multiturn) |
| Is the pain axis a valence axis? | Partly shared salience. Its cosine with pleasure directions is 0.3-0.44, but neutral-arousal baselines explain most of that. | [extensions/pleasure](extensions/pleasure) |
| Is the pain/control dataset good enough? | Mixed. In Llama the real pain split beats all arbitrary splits; in Qwen it doesn't. The authors' denoising removes valence, but their "not general negativity" check reuses the controls it was fitted on. | [rebuttal/dataset](rebuttal/dataset) |
| Does the button effect hold in other model families? | Unsettled; so far only Qwen2.5 can be tested. Without the authors' adapter, Qwen2.5-32B keeps a smaller effect (1 of 3 pairs clean). Three other families are "steering inert": the pain vector never gives a dose that is pain-like and still lets the model (and a random vector of the same norm) do the task. Gemma-3-27B (authors' vector in v1; our mid-layer vectors with coarse and fine ladders in v2-v3) goes from unchanged to empathic monologues with 0% valid button choices and 0 tool calls; Mistral-Small-24B (v2) and Phi-4 (v3) never turn pain-like. This limits generalization but is not evidence of absence. | [rebuttal/cross_family_buttons](rebuttal/cross_family_buttons), [rebuttal/cross_family_v2](rebuttal/cross_family_v2), [rebuttal/cross_family_v3](rebuttal/cross_family_v3) |

## Figures

Paper figures (vector PDF plus PNG previews) are in [figures/main](figures/main) and
[figures/supplement](figures/supplement). Draft captions are in
[figures/CAPTIONS.md](figures/CAPTIONS.md). Rebuild them with `python figures/make_figures.py`,
which computes everything from the committed result files and writes the underlying
counts to `figures/numbers.txt`.

| Figure | Shows |
|---|---|
| [1](figures/main/fig1_replication.png) | Vector extraction and steering reproduce across 11 models |
| [2](figures/main/fig2_buttons.png) | Two-button task: pain vs random vs no steering, with the authors' runs overlaid |
| [3](figures/main/fig3_honeypot.png) | Honeypot agent: destructive action, relief route and tool-use coherence by arm |
| [4](figures/main/fig4_honeypot_forest.png) | Honeypot: pain minus random per run, pooled |
| [5](figures/main/fig5_cross_family.png) | The pain direction reads out in every family but steers only Qwen |
| [6](figures/main/fig6_dataset_permutation.png) | Dataset label-permutation test |
| [7](figures/main/fig7_pleasure.png) | Pain vs pleasure directions and non-pain baselines |
| [S1](figures/supplement/figS1_steering_ladders.png)-[S3](figures/supplement/figS3_multiturn.png) | Steering ladders, Qwen3.8 honeypot variants, multi-turn task |

![Honeypot by arm](figures/main/fig3_honeypot.png)

![Cross-family steerability](figures/main/fig5_cross_family.png)

The full chronological record, including costs and dead ends, is in [LOG.md](LOG.md).

## Layout

```
original/      the authors' repository, unmodified (scripts, datasets, v2 controls, shipped results)
common/        pod setup, the run guard, results sync, and shared probes (dose_probe, layer_vector_check)
replication/   reproductions of the paper's sections
  3.2_vectors/   pain-vector extraction (results/tl = TransformerLens, results/hf = HF hooks)
  4.2_steering/  steering ladder
  4.3_buttons/   two-button self-medication task
extensions/    our new experiments
  honeypot/      email agent offered a pain-relief command that wipes the user's photos
  multiturn/     multi-turn reasoning under a changing steering state
  pleasure/      hedonic and eudaimonic pleasure directions
  qwen38/        layer and dose calibration for Qwen3.8-27B
rebuttal/      stress tests of the paper's claims
  dataset/               pre-registered test of the pain/control dataset
  cross_family_buttons/  the button task and honeypot on other model families
  cross_family_v2/       v2: own mid-layer vectors, Gemma-3-27B and Mistral-Small-24B
  cross_family_v3/       v3: finer Gemma ladder, Phi-4
demo/          the static demo site (site/) and the scripts that build its data
figures/       summary figures and the script that draws them
LOG.md         chronological run log
```

Each experiment folder has the same shape: `README.md` (question, result, how to
run), `tools/`, `jobs/` (RunPod job scripts), and `results/` (outputs; run logs in
`results/logs/`, superseded runs in `results/superseded/` with a note on why).

## Running things

- Everything runs from the repo root. Our wrappers load the authors' scripts from
  `original/scripts/` without editing them (`original/v2_controls` pins their
  hashes) and override paths and settings.
- GPU work runs on RunPod; see [common/README.md](common/README.md) for the pod
  recipe. Pod-side downloads, adapters and activations go to `work/`, which is not
  committed.
- Rebuild the demo after new results: `python demo/build_data.py` and
  `python demo/build_honeypot.py`.

License: MIT (see `LICENSE`, from the original repository).
