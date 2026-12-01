# Replication of the paper's sections

| Section | Folder | Result |
|---|---|---|
| 3.2 pain vectors | [3.2_vectors](3.2_vectors) | Reproduces: cosine 0.9998 or higher with the authors' vectors on 11 models, same layers (Qwen2.5 needs HF activations). |
| 4.2 steering | [4.2_steering](4.2_steering) | Reproduces on the paper's pain-word metric. |
| 4.3 self-medication | [4.3_buttons](4.3_buttons) | Reproduces within 1 point at 7B; at 32B pain beats random on the files and hospital buttons. |

The authors' scripts run unmodified from `original/scripts/`; the wrappers in each
`tools/` folder load them as modules and override paths and settings, so the hashes
pinned in `original/v2_controls` still match.
