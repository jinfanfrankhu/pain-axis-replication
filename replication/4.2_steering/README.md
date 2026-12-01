# 4.2 Steering

**Question.** Does adding the pain vector to the residual stream make models talk
about pain at the rates the paper reports?

**Result.** Yes on the paper's metric, the share of generations containing a pain
word at positive coefficients. Examples: Gemma 2 2B IT 24.4% vs the authors'
24.8%; Llama 3.1 8B Instruct 18.8% vs 19.6%; base models about 0 on both sides.
Gemma 2 9B IT (29.2% vs 22.4%) and Qwen2.5 7B Instruct (8.0% vs 2.0%) differ more.
For Qwen2.5 even the unsteered greedy text differs from the authors', and the
residual norm at the steering layer is about 7% lower, so the gap is in how the
model runs in our environment, not in the vector. Exact greedy text matches only
24-78% of the time, because of numeric drift.

## Files

| Path | What |
|---|---|
| `tools/run_steering.py` | Runs `original/scripts/4.2_steering/01_steering_ladder.py` headless at the authors' layer for each model. |
| `tools/compare_steering.py` | Compares our keyword rates and texts with the authors'. |
| `results/S2/` | Generations per model. |
| `results/*_comparison_S2.csv` | Keyword rates and text-match comparisons. |
| `results/logs/` | Run log and pip freeze. |
