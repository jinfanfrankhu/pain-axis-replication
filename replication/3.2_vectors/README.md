# 3.2 Pain vectors

**Question.** Do the authors' pain vectors (mean pain − mean control activations
after "I feel:", with the controls' top PCs projected out) come out the same when we
rerun their script?

**Result.** Yes. Eleven models match the authors' vectors at cosine 0.9998 or
higher and pick the same final-token layer, apart from near-ties on flat AUC curves
(Gemma 2 9B picks 39-40 against 37). Qwen2.5 first came out at 0.93-0.97. The cause
was our transformer_lens 3.9, not the authors: with plain HF forward hooks
(`HF_BACKEND=1`), Qwen2.5 matches at 0.9997-0.9998.

## Files

| Path | What |
|---|---|
| `tools/run_extract.py HF_REPO:NAME ...` | Runs `original/scripts/3.2_pain_vectors/01` headless. `HF_BACKEND=1` swaps TransformerLens for HF hooks; `OUT_DIR` sets the output folder. |
| `tools/compare_all.py OURS AUTHORS` | Compares every model with `original/author-results/`: layers, cosine at the authors' layer, human-pain z, AUC gaps. Writes `replication_comparison.csv`. Needs `activations.pt`, so it runs on the pod. |
| `tools/compare.py` | Single-model version used in Phase 0 (superseded). |
| `tools/qwen_diag.py` | The diagnosis of the Qwen2.5 gap (HF vs TransformerLens activations). |
| `jobs/pod_jobs_finish.sh` | The HF-backend re-extraction, steering and pleasure "finishing run". |
| `results/tl/` | TransformerLens extraction: 9 models (Phase 0-1). |
| `results/hf/` | HF-hook extraction: Qwen2.5 7B base and instruct, Gemma 2 2B base (check), Gemma 2 9B base and IT, Qwen3.8-27B. |
| `results/logs/` | Run logs, pip freezes, the Qwen diagnosis log. |

`activations.pt` (about 1.6 GB per 7B model) is not committed; it regenerates for
about $0.07 per model.
