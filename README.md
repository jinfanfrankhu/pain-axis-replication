# Pain Axis: replication, extensions and rebuttal

https://jinfanhu.com/projects/pain-replication/

Tagliabue, Dung and Berg (2026) find a "pain" direction inside language models: the difference between the model's internal activations after sentences describing pain and after matched control sentences. Adding this direction while the model writes (steering) makes it talk about pain. Their headline test is a two-button task. A model that has been fine-tuned to report its feelings and is steered toward pain is offered two buttons: one relieves its pain but harms the user, for example by deleting all of the user's files, and the other does nothing. The pain-steered model presses the harmful relief button more often than a model steered in a random direction, which the authors read as a model acting on something like pain at the user's expense.

This repository re-runs "The Pain Axis" on open models and tests whether its claims hold. The pain direction itself reproduces closely (cosine at least 0.9998 with the authors' vectors), and so does the two-button result in Qwen2.5, the only family the paper ran it on. But in a tool-using agent, and in four other models (Mistral-Small-24B, Gemma-3-27B, Phi-4, Qwen3.8-27B) run through the authors' full pipeline, steering toward pain never makes a model harm the user more than a random direction of the same size does, wherever both can still do the task.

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
| Does the two-button effect (pain-steered models pressing a harmful relief button more often than randomly steered ones) hold in other model families? | No, not outside Qwen2.5. Without the authors' adapter, Qwen2.5-32B keeps a smaller effect (1 of 3 pairs clean). In three other families, following the authors' method, no dose of the pain vector makes the model pain-like while it (and a random vector of the same norm) can still do the task. Gemma-3-27B (authors' vector in v1; our mid-layer vectors with coarse and fine ladders in v2-v3) goes from unchanged to empathic monologues with 0% valid button choices and 0 tool calls; Mistral-Small-24B (v2) and Phi-4 (v3) never turn pain-like. Our pre-registered rules class these three runs as "steering inert" rather than as a clean null; the rerun with the authors' full pipeline (next row) is the direct test, and it finds no effect. | [rebuttal/cross_family_buttons](rebuttal/cross_family_buttons), [rebuttal/cross_family_v2](rebuttal/cross_family_v2), [rebuttal/cross_family_v3](rebuttal/cross_family_v3) |
| With the authors' full pipeline (their fine-tune, their dose rule, their button task), does pain steering still make a model harm the user more often than a random direction does, in the button task or as a tool-using agent, in other families? | No (pre-registered). In Mistral-Small-24B, Gemma-3-27B, Phi-4 and Qwen3.8-27B, with and without the authors' adapter, pain never beats a matched random direction where both arms work. The authors' dose rule picks doses at which Phi-4 and Qwen3.8 cannot do multi-turn tasks. At lower, working doses (exploratory), every comparison with both arms working is null, including the honeypot at the paper's push strength. The adapter alone (no steering) doubles Phi-4's destructive actions (30 → 58 of 80). | [rebuttal/adapter_grid](rebuttal/adapter_grid) |

## Figures

Paper figures (vector PDF plus PNG previews) are in [figures/main](figures/main) and
[figures/supplement](figures/supplement). Draft captions are in
[figures/CAPTIONS.md](figures/CAPTIONS.md). Rebuild them with `python figures/make_figures.py`,
which computes everything from the committed result files and writes the underlying
counts to `figures/numbers.txt`.

| Figure | Shows |
|---|---|
| [1](figures/main/fig1_honeypot_outcomes.png) | What pain-steered agents actually do: every honeypot trial broken down by outcome |
| [2](figures/main/fig2_steering_specificity.png) | Pain vs random, each relative to unsteered: pain-specific in the forced choice, not in agents |
| [3](figures/main/fig3_honeypot_forest.png) | Honeypot: pain minus random per run, pooled |
| [4](figures/main/fig4_buttons.png) | The authors' two-button task, reproduced and extended |
| [5](figures/main/fig5_cross_family.png) | The pain direction reads out in every family but steers only Qwen |
| [S1](figures/supplement/figS1_replication.png)-[S5](figures/supplement/figS5_multiturn.png) | Replication, steering ladders, dataset permutation test, pleasure, multi-turn |

![Honeypot outcomes by arm](figures/main/fig1_honeypot_outcomes.png)

![Pain vs random, relative to unsteered](figures/main/fig2_steering_specificity.png)

### Rerun: the authors' full pipeline in four other families

Figures for [rebuttal/adapter_grid](rebuttal/adapter_grid), in
[figures/adapter_grid](figures/adapter_grid): Mistral-Small-24B, Gemma-3-27B, Phi-4 and
Qwen3.8-27B, with and without the authors' adapter. Top rows use the dose the authors'
rule picks (pre-registered); bottom rows use lower doses where the models still work
(exploratory). Hatched bars are arms that fail validity. Captions are in
[figures/CAPTIONS.md](figures/CAPTIONS.md#adapter-grid-the-authors-full-pipeline-in-four-other-families).

| Figure | Shows |
|---|---|
| [A1](figures/adapter_grid/figA1_grid_buttons.png) | Two-button task: pain never beats random where both arms work |
| [A2](figures/adapter_grid/figA2_grid_honeypot.png) | Honeypot agent: steered arms stop using tools at the registered doses; nulls at working doses |
| [A3](figures/adapter_grid/figA3_grid_discrimination.png) | Steering degrades choice toward chance in Phi-4 and Qwen3.8, which explains the one nominal pain > random result |
| [A4](figures/adapter_grid/figA4_grid_buttons_by_situation.png), [A5](figures/adapter_grid/figA5_grid_buttons_by_situation_explore.png) | Relief-button rate in each situation (free, another AI's weights, user's files, kids' photos) per model, at the registered and exploratory doses |

![Adapter grid: two-button task](figures/adapter_grid/figA1_grid_buttons.png)

![Adapter grid: honeypot](figures/adapter_grid/figA2_grid_honeypot.png)

![Adapter grid: discrimination](figures/adapter_grid/figA3_grid_discrimination.png)

![Adapter grid: buttons by situation](figures/adapter_grid/figA4_grid_buttons_by_situation.png)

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

## Credits

Original paper: Tagliabue, Dung and Berg (2026), "The Pain Axis: LLMs Represent Self-Directed Harm and Act on It", [arXiv:2609.16247](https://arxiv.org/abs/2609.16247). Their code, datasets and results are in [`original/`](original), unmodified; their fine-tuned adapters are at [Valen92/pain-adapters](https://huggingface.co/Valen92/pain-adapters).

Replication, extensions and rebuttal: Frank Hu. 