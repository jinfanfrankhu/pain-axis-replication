"""Run the authors' feel probe (02_feel_probe.py) headless on one model.

Loads the script unmodified as a module and overrides its settings:
  - TABLE gains the model (repo, steering layer)
  - adapters from work/finetunes/<model>/ (newest), vector from $VEC_ROOT/<model>/final_token/
  - DOSES = the pre-registered grid (0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5); the authors'
    10 random seeds are kept
  - output to $PROBE_OUT

Usage: python rebuttal/adapter_grid/tools/run_feel_probe.py MODEL_NAME REPO STEER_LAYER
"""
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat  # noqa: E402

compat.apply()

name, repo, layer = sys.argv[1], sys.argv[2], int(sys.argv[3])
spec = importlib.util.spec_from_file_location("feel_probe", "original/scripts/4.3_selfmed/02_feel_probe.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

m.TABLE[name] = (repo, layer)
m.FINETUNES = Path("work/finetunes")
m.RESULTS_DIR = Path(os.environ.get("VEC_ROOT", "work/vectors"))
m.OUT_DIR = Path(os.environ.get("PROBE_OUT", "rebuttal/adapter_grid/results/feel_probe"))
m.OUT_DIR.mkdir(parents=True, exist_ok=True)
m.DOSES = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

adapters = m.find_adapters(m.FINETUNES)
if name not in adapters:
    raise SystemExit(f"no adapter for {name} under {m.FINETUNES}")
token = os.environ.get("HF_TOKEN")
if token:
    m.login(token=token)
print("probe output:", m.probe_model(name, adapters[name]))
