# Pleasure directions

**Question.** Is the pain axis just the negative end of a valence axis? We build
hedonic and eudaimonic pleasure directions the same way as the pain vector and
compare them.

**Result.** Pain's cosine with pleasure-minus-controls is about 0.3-0.44 across
models, with eudaimonic above hedonic. Baselines show most of that is shared
salience, not valence. On Llama 3.1 8B base: neutral facts give 0.07, positive
arousal 0.31, numb injuries 0.27, and hedonic pleasure measured against the new
controls gives 0.10. The demo shows steering along the hedonic and eudaimonic
directions for every model.

## Files

| Path | What |
|---|---|
| `data/build_pleasure_dataset.py`, `data/build_pleasure_v02.py` | Generate the stimulus sets `pleasure_v0.json` and `pleasure_v02.json` (v0.2 adds the baselines). |
| `tools/pleasure_analysis.py` | Builds the pleasure directions and their cosines with pain. |
| `jobs/pod_jobs_qwen38_pleasure.sh` | Qwen3.8-27B run. |
| `results/<model>/` | Directions (`pleasure_vectors.pt`) and cosine tables per model. |
