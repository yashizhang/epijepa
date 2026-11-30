#!/usr/bin/env bash
set -euo pipefail
project=/home/toolkit/epijepa
cd "$project/study"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 LOKY_MAX_CPU_COUNT=8
export EPI_OUT="$project/artifacts"
export EPI_DATA=/tmp/epijepa-study-data
mkdir -p "$EPI_DATA"
if [[ "$2" == imagenette || "$2" == all ]]; then
  if [[ ! -f "$EPI_DATA/.imagenette_ready" ]]; then
    archive="$project/downloads/imagenette2-160.tgz"
    echo "e793b78cc4c9e9a4ccc0c1155377a412  $archive" | md5sum --check
    tar xzf "$archive" -C "$EPI_DATA"
    touch "$EPI_DATA/.imagenette_ready"
  fi
fi
if [[ "$2" == cifar || "$2" == all ]]; then
  cp "$project/data/cifar-10-python.tar.gz" "$EPI_DATA/cifar-10-python.tar.gz"
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$project/.venv/bin/python" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(), flush=True)'
case "$1" in
  replay)  exec "$project/.venv/bin/python" -u -m experiments.replay_failures "$2" ;;
  verify)  exec "$project/.venv/bin/python" -u -m experiments.verify_imagenette ;;
  profile) exec "$project/.venv/bin/python" -u -m experiments.profile "$2" ;;
  worker)  exec "$project/.venv/bin/python" -u -m experiments.queue "$2" ;;
  *) exit 2 ;;
esac
