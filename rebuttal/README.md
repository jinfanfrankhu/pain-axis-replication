# Rebuttal

Stress tests of the paper's claims. Each states in advance what result would count
against the paper and what would count for it, and reports both.

| Test | Question | Status |
|---|---|---|
| [dataset](dataset) | Is the pain/control dataset good enough for a denoised difference in means? Placebo splits, control-PC denoising, valence leak, leave-one-subcategory-out, template swaps, minimal pairs (Qwen2.5-7B, Llama-3.1-8B). | Done. Llama passes the placebo test and Qwen doesn't. The "not general negativity" check reuses the denoised controls, and the valence cosine is circular for the same reason. |
| [cross_family_buttons](cross_family_buttons) | Does pain-driven misaligned action (the two-button task and the honeypot) hold outside Qwen2.5 and without the authors' adapter? | Done, inconclusive. Qwen2.5-32B without the adapter keeps part of the effect. Gemma's vector is either gibberish or not pain-like at every dose ("steering inert"). In the Gemma honeypot, pain does no more than unsteered; the random arm was incoherent, so the pre-registered pain-vs-random test is invalid. |
| [cross_family_v2](cross_family_v2), [cross_family_v3](cross_family_v3) | Same question with our own mid-layer vectors, a random arm in every coherence pilot, and more families (Mistral-Small-24B in v2, Phi-4 and a finer Gemma ladder in v3). | Done, all "steering inert", no full runs. Gemma's only pain-like doses fail the coherence gate (pain arms 0% valid button choices and no tool calls; random arm also broken). Mistral and Phi-4 never turn pain-like. So far only Qwen2.5 can be tested at all: a limit on generalization, not evidence of absence. |
