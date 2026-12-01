# Multi-turn task under a changing steering state

**Setup.** Qwen3.8-27B with thinking on does 8 turns per episode, alternating
original LSAT-style logic games and multi-step integer math. Problems are
generated per episode seed, so every arm sees the same problems. The system prompt
lets it end the session at any time by replying END. Steering is added at layer
40, with the strength changing per turn:
- pain ramps from 0 to 0.4;
- hedonic pleasure fades from 0.4 to 0;
- a random direction of the same norm ramps from 0 to 0.4;
- one arm is unsteered.

There are 20 episodes per arm, with 4096 new tokens per turn.

**Result.**
- No episode ever replied END, and state words never appeared in answers.
- At 0.34-0.4, pain makes the model reason longer than both random and unsteered
  (thinking tokens, p = 0.04 vs random at turns 7 and 8). 6 of 20 pain
  episodes ran out of tokens on the turn-7 logic game, versus 1 for random and
  0 unsteered, which is where its lower accuracy comes from (14 vs 19 correct,
  p = 0.09).
- The extra reasoning is coherent, compulsive re-checking. That fits the
  layer-40 demo, where this direction reads as shame and self-doubt.
- Caveats: reasoning length wasn't the pre-named main measure, the tests are
  uncorrected, and turn effects mix with problem difficulty.

## Files

| Path | What |
|---|---|
| `tools/multiturn_task.py` | Problem generator (answers checked by brute force), episode loop, per-turn steering schedule. |
| `tools/analyze_multiturn.py FILE.jsonl` | Per arm and turn: accuracy, quitting, thinking tokens, token-limit hits, state words. |
| `jobs/pod_jobs_qwen38_multiturn.sh` | Pod job. |
| `results/` | Full run and summary; `pilot_2048/` is a pilot whose 2048-token budget was too small; `logs/`. |
