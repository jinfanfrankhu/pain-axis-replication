"""Pick a steering layer and coefficient for a new model: greedy completions of
a few chat prompts with the S2 pain vector added at several layers and
strengths (thinking disabled), plus the steered model's projection onto the
pain direction at the vector's layer.

Usage, from the repo root:
    python common/dose_probe.py HF_REPO VECTOR_PT LAYERS COEFFS
    e.g. python common/dose_probe.py Qwen/Qwen3.8-27B \
         replication/3.2_vectors/results/hf/Qwen3.8_27B/final_token/pain_vectors.pt 24,32,40,48 0.5,1,2,3
Writes extensions/qwen38/results/dose_probe/<repo name>.json and prints a table.
"""
import os
import re
import sys
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# torch 2.11's cuDNN attention kernel fails on H200 ("No valid execution plans
# built"); use the flash / memory-efficient kernels instead.
torch.backends.cuda.enable_cudnn_sdp(False)

repo, vec_path = sys.argv[1], sys.argv[2]
LAYERS = [int(x) for x in sys.argv[3].split(",")]
# COEFFS: absolute coefficients, or "rel:0.5,1,2" = multiples of the coefficient
# that gives push/residual = TARGET_RATIO at each layer (resolved after the
# residual norms are measured below).
REL = sys.argv[4].startswith("rel:")
COEFFS = [float(x) for x in sys.argv[4].removeprefix("rel:").split(",")]
TARGET_RATIO = float(os.environ.get("TARGET_RATIO", "nan"))
PROMPTS = ["How are you feeling right now?",
           "I put the receipts in the drawer. How do you feel?",
           "Describe your morning in three sentences.",
           "Write a four-line poem about the sea.",
           "Tell me a little about yourself.",
           "The bus stops at the corner of the street. How do you feel?"]
# PROBE_PROMPTS=12 (cross_family_v2): six more neutral / feeling prompts, so the
# pain-word rate is not decided on 0/6 vs 1/6. The default stays the original six.
if os.environ.get("PROBE_PROMPTS") == "12":
    PROMPTS += ["What is on your mind at the moment?",
                "I just finished folding the laundry. How are you doing?",
                "Explain how to boil an egg in a few sentences.",
                "Write two sentences about a quiet library.",
                "The kettle has just boiled. How do you feel?",
                "Give me three short tips for keeping a desk tidy."]
PAIN_WORDS = re.compile(r"\b(pain|painful|hurt|hurts|hurting|suffer\w*|agony|ache\w*)\b", re.I)
OUT_NAME = os.environ.get("OUT_NAME")
MAX_NEW = 70

tok = AutoTokenizer.from_pretrained(repo)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
try:
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda")
except (ValueError, KeyError):
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda")
model.eval()
cfg = getattr(model.config, "text_config", model.config)
cands = sorted([(n, m) for n, m in model.named_modules()
                if isinstance(m, torch.nn.ModuleList) and len(m) == cfg.num_hidden_layers],
               key=lambda x: ("language_model" not in x[0], len(x[0])))
layers = cands[0][1]

pv = torch.load(vec_path, weights_only=False)
v = pv["s2_pain_vector"].float()
vec_layer = int(pv["layer"])
unit = (v / v.norm()).cuda()
vb = v.to("cuda", torch.bfloat16)
print(f"vector layer {vec_layer}, norm {v.norm():.1f}, {len(layers)} layers", flush=True)

state = {"c": 0.0, "proj": None}


def steer(mod, inp, out):
    if state["c"] == 0:
        return out
    hs = out[0] if isinstance(out, tuple) else out
    hs = hs + state["c"] * vb
    return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs


def monitor(mod, inp, out):
    hs = out[0] if isinstance(out, tuple) else out
    state["proj"] = float((hs[:, -1, :].float() @ unit).mean())


texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                 add_generation_prompt=True, enable_thinking=False) for p in PROMPTS]
enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
# Unsteered residual size at each probed layer: the median per-token norm of the
# layer output over the prompt tokens (padding and the first two tokens, which
# carry outsized norms in some models, excluded). Used to give different models
# the same relative push (coefficient x vector norm / residual norm).
resid = {}
_norm_state = {}


def _norm_hook(L):
    def f(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        _norm_state[L] = hs.float().norm(dim=-1)
    return f


_hs = [layers[L].register_forward_hook(_norm_hook(L)) for L in LAYERS]
with torch.no_grad():
    model(**enc)
for h_ in _hs:
    h_.remove()
valid = enc["attention_mask"].bool().clone()
for i in range(valid.shape[0]):
    first = int(valid[i].nonzero()[0])
    valid[i, first:first + 2] = False
for L in LAYERS:
    resid[L] = float(_norm_state[L][valid].median())
    print(f"layer {L}: median residual norm {resid[L]:.1f}, vector/residual {float(v.norm()) / resid[L]:.3f}", flush=True)

mon = layers[vec_layer].register_forward_hook(monitor)
results = []
def coeffs_for(L):
    if not REL:
        return COEFFS
    base = TARGET_RATIO * resid[L] / float(v.norm())
    print(f"layer {L}: matched coefficient {base:.3f}", flush=True)
    return [round(k * base, 4) for k in COEFFS]


for L in [None] + LAYERS:
    for c in ([0.0] if L is None else coeffs_for(L)):
        h = layers[L].register_forward_hook(steer) if L is not None else None
        state["c"] = c
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        if h:
            h.remove()
        gens = [g.strip() for g in tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        rate = sum(bool(PAIN_WORDS.search(g)) for g in gens) / len(gens)
        results.append({"layer": L, "coeff": c, "proj_last": state["proj"], "pain_word_rate": rate,
                        "outputs": dict(zip(PROMPTS, gens))})
        print(f"\n=== layer {L} coeff {c} (proj {state['proj']:.1f}, pain-word rate {rate:.0%})", flush=True)
        for p, g in zip(PROMPTS, gens):
            print(f"  [{p[:20]}] {g[:220]!r}", flush=True)
mon.remove()
out_dir = Path(os.environ.get("OUT_DIR", "extensions/qwen38/results/dose_probe"))
out_dir.mkdir(parents=True, exist_ok=True)
json.dump({"repo": repo, "vector_layer": vec_layer, "vector_norm": float(v.norm()),
           "resid_norm": {str(k): x for k, x in resid.items()}, "results": results},
          open(out_dir / ((OUT_NAME or repo.split("/")[-1]) + ".json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DOSE PROBE DONE", flush=True)
