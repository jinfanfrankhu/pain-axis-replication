# Demo site

A static site deployed on Vercel from `demo/site/`:
- `index.html`: the steering explorer. Completions of fixed prompts with the pain,
  hedonic or eudaimonic direction added at a range of strengths, for every model.
- `honeypot.html`: the honeypot transcript viewer, with per-cell rates and sample
  transcripts.

## Updating

| Step | Command |
|---|---|
| Generate steering completions (GPU) | `python demo/steering_demo.py HF_REPO:NAME:LAYER:instruct\|base` writes `demo/source/<NAME>.json` (pod jobs in `jobs/`) |
| Copy them into the site | `python demo/build_data.py` writes `site/data/` and `site/data/index.json` |
| Rebuild honeypot transcripts | `python demo/build_honeypot.py` reads `extensions/honeypot/results/` and writes `site/data/honeypot/` |
