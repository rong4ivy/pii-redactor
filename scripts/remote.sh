#!/usr/bin/env bash
# Work on the GPU server over plain SSH. Host from server.env (git-ignored): REDACTOR_SSH=user@host
#   scripts/remote.sh sync              code + data to ~/pii-redactor (no venv, no .git, no runs)
#   scripts/remote.sh run GPU NAME CMD  start CMD in the background on GPU (0/1) if it is free;
#                                       log in runs/logs/NAME.log
#   scripts/remote.sh status            GPU usage and the last lines of every log
#   scripts/remote.sh fetch             copy runs/ (results, logs, small artefacts) back
set -euo pipefail
cd "$(dirname "$0")/.."
source server.env
HOST="$REDACTOR_SSH"
DIR="pii-redactor"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST")
case "${1:-}" in
  sync)
    rsync -az --delete --exclude .venv --exclude .git --exclude runs --exclude .env \
      --exclude server.env --exclude .superpowers --exclude __pycache__ ./ "$HOST:$DIR/"
    ;;
  run)
    gpu="$2"; name="$3"; shift 3
    used=$("${SSH[@]}" "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu")
    if [ "$used" -gt 1000 ]; then echo "GPU $gpu is busy (${used} MiB used) - not starting"; exit 1; fi
    "${SSH[@]}" "cd $DIR && mkdir -p runs/logs && CUDA_VISIBLE_DEVICES=$gpu nohup bash -c \
      'source .venv/bin/activate && $*' > runs/logs/$name.log 2>&1 < /dev/null & echo started $name on GPU $gpu"
    ;;
  status)
    "${SSH[@]}" "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; \
      for f in $DIR/runs/logs/*.log; do [ -e \"\$f\" ] && echo \"== \$f\" && tail -n 3 \"\$f\"; done; \
      df -h /home | tail -1"
    ;;
  fetch)
    rsync -az --exclude 'checkpoint-*' --exclude '*.safetensors' --exclude '*.bin' \
      "$HOST:$DIR/runs/" runs/
    ;;
  *) sed -n '2,8p' "$0"; exit 1 ;;
esac
