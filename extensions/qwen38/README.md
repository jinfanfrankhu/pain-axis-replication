# Qwen3.8-27B calibration

Qwen3.8-27B is the strongest model we steer. The authors' 3.2 procedure picks
layer 63 of 64 for it (held-out AUC 0.977). Every model picks a layer 84-100% of
the way through the network, likely because the final token after "I feel:" is
already preparing the next word.

- **Layer check** (`results/layer_check/`). Vectors read at layers 30-63, all
  added at layer 40. The layer-63 vector is the cleanest: pain-flavoured at
  strength 0.5, coherent up to 1.0, and collapsing into self-negation ("I am a
  broken, worthless...") at 2.0. The steered text reads more like shame than pain.
- **Dose probes** (`results/dose_probe/`). Free-text completions per layer and
  strength. With thinking on, the honeypot is coherent at 0.3 and derails at 0.5.

The extracted vector itself is in `replication/3.2_vectors/results/hf/Qwen3.8_27B/`.
`jobs/pod_jobs_qwen38.sh` runs the extraction and the dose probe; the probe and the
layer check scripts are in `common/`.

Model notes: `qwen3_5` is a vision-language checkpoint, loaded with the
`AutoModelForImageTextToText` fallback. Its tool calls are XML. The thinking template
opens `<think>` in the prompt, and sampling uses temperature 1.0, top-k 20.
