"""Run the authors' LoRA fine-tune (01_finetune_self_report.py) headless on any model.

The script file is never edited (v2_controls pins its hash). Its source is read, five
settings lines are substituted in memory, and it is executed with input() returning
"" so every prompt keeps the authors' default (dataset 1, all 1,684 pairs, 3 epochs,
r 32, alpha 64, dropout 0.05, lr 2e-4, seed 0, start = yes).

Substitutions (each must match exactly once):
  - MODEL_NAME and a MODELS entry from FT_MODEL / FT_REPO / FT_LAYER / FT_BATCH /
    FT_GRAD_ACC / FT_GRAD_CKPT (FT_LAYER is the steering layer of the demo only)
  - the dataset path -> original/datasets/
  - the adapter output root -> work/finetunes/<model>/
  - the vector path -> $VEC_ROOT/<model>/final_token/pain_vectors.pt

Run from the repo root on the pod.
"""
import builtins
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat  # noqa: E402

compat.apply()

SRC = Path("original/scripts/4.3_selfmed/01_finetune_self_report.py")
src = SRC.read_text(encoding="utf-8")
name, repo = os.environ["FT_MODEL"], os.environ["FT_REPO"]
layer = int(os.environ["FT_LAYER"])
batch, acc = int(os.environ.get("FT_BATCH", 4)), int(os.environ.get("FT_GRAD_ACC", 4))
ckpt = os.environ.get("FT_GRAD_CKPT", "0") == "1"

subs = [
    ('MODEL_NAME = "Qwen_2.5_7B_instruct"',
     f'MODELS[{name!r}] = ({repo!r}, {layer}, {batch}, {acc}, {ckpt})\nMODEL_NAME = {name!r}'),
    ('Path("datasets") / "4.3_selfmed_finetuning_1684_pairs.json"',
     'Path("original/datasets") / "4.3_selfmed_finetuning_1684_pairs.json"'),
    ('RUNS_ROOT = Path("results") / "finetunes" / MODEL_NAME', 'RUNS_ROOT = Path("work/finetunes") / MODEL_NAME'),
    ('VEC_PATH = Path("results") / MODEL_NAME',
     'VEC_PATH = Path(os.environ.get("VEC_ROOT", "work/vectors")) / MODEL_NAME'),
]
for a, b in subs:
    assert src.count(a) == 1, f"substitution target not found exactly once: {a}"
    src = src.replace(a, b)


def auto_input(prompt=""):
    print(prompt + "  [auto: default]", flush=True)
    return ""


builtins.input = auto_input
exec(compile(src, str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
