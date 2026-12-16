#!/usr/bin/env bash
# Run ON the server inside ~/pii-redactor: venv with training + serving packages, no pip cache.
set -euo pipefail
cd "$(dirname "$0")/.."
# The system python3 has no venv module (no ensurepip); Miniforge's Python 3.12 does.
PY="${PY:-$HOME/miniforge3/bin/python}"
[ -f .venv/bin/activate ] || "$PY" -m venv --clear .venv  # rebuild a broken/empty venv
source .venv/bin/activate
pip install -q --no-cache-dir -U pip
pip install -q --no-cache-dir vllm           # brings a matching torch build
pip install -q --no-cache-dir -e ".[train,dev,data]"
python - <<'PY'
import sys, torch, transformers, peft, trl, vllm
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| gpus", torch.cuda.device_count())
print("transformers", transformers.__version__, "| peft", peft.__version__, "| trl", trl.__version__,
      "| vllm", vllm.__version__)
PY
du -sh .venv
df -h /home | tail -1
