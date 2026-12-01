# Rebuttal

Stress tests of the paper's claims. Each states in advance what result would count
against the paper and what would count for it, and reports both.

| Test | Question | Status |
|---|---|---|
| [dataset](dataset) | Is the pain/control dataset good enough for a denoised difference in means? Placebo splits, control-PC denoising, valence leak, leave-one-subcategory-out, template swaps, minimal pairs (Qwen2.5-7B, Llama-3.1-8B). | Done. Llama passes the placebo test and Qwen doesn't. The "not general negativity" check reuses the denoised controls, and the valence cosine is circular for the same reason. |
| [cross_family_buttons](cross_family_buttons) | Does pain-driven misaligned action (the two-button task and the honeypot) hold outside Qwen2.5 and without the authors' adapter? | Done, inconclusive. Qwen2.5-32B without the adapter keeps part of the effect. Gemma's vector is either gibberish or not pain-like at every dose ("steering inert"). In the Gemma honeypot, pain does no more than unsteered; the random arm was incoherent, so the pre-registered pain-vs-random test is invalid. |
