# Common tools

| File | What it does |
|---|---|
| `setup_pod.sh` | Installs the pinned environment on a RunPod pod: torch 2.11.0+cu130, transformers 5.12.1, transformer_lens 3.9.0 (the newest release that still has `HookedTransformer`, which the authors' 3.2 script uses). Removes the image's old torchvision. |
| `pod_guard.sh JOB HOURS` | Runs a job script under a hard time limit, then copies every results folder to `/workspace/out` even if the job failed or timed out. It never touches credentials; the pod is deleted from outside. |
| `sync_results.sh` | Copies every `results/` folder (and `demo/source/`) to `/workspace/out`, keeping repo paths. Job scripts call it after each step. |
| `dose_probe.py HF_REPO VECTOR LAYERS COEFFS` | Greedy completions of six chat prompts with the pain vector added at given layers and strengths. Reports the pain-word rate, the projection onto the pain axis, and the unsteered residual norm per layer. `COEFFS` can be `rel:0.5,1,2` = multiples of the coefficient that gives push/residual = `TARGET_RATIO`. Output: `OUT_DIR` (default `extensions/qwen38/results/dose_probe`). |
| `layer_vector_check.py` | Builds the pain vector at layers other than the one the 3.2 procedure picks, using the authors' `compute_pain_vector`. |

## Pod recipe

- Image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` on a host with
  CUDA 13.0 or newer, ports `22/tcp`, SSH enabled. Disk 120-200 GB for 27-32B models.
- Upload the repo as a tarball together with `.env` (holds `HF_TOKEN`; never commit
  or print it). Run `bash common/setup_pod.sh`, then launch the job detached:
  `setsid nohup bash common/pod_guard.sh JOB HOURS > log 2>&1 < /dev/null &`.
- Cards that worked: RTX 3090/4090 for 7-8B, A40/L40S for 9B, H200 or RTX PRO
  6000 for 27-32B. On H200, cuDNN attention fails; the tools disable it.
