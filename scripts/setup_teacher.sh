#!/usr/bin/env bash
# Reference teacher runs separately from the student’s pinned Transformers version.
set -eu
if [ ! -f /content/startlux/pyproject.toml ]; then
  git init /content/startlux
  git -C /content/startlux fetch --depth 1 https://github.com/StartLuxLabs/StartLux-Decision.git 83fe6c7d61a687a6e17f118b4f7d8f429f5d3a01
  git -C /content/startlux checkout --detach FETCH_HEAD
fi
python -m venv --without-pip --system-site-packages /content/teacher-env
uv pip install --python /content/teacher-env/bin/python 'transformers==5.8.1' 'aiohttp>=3.9' 'flash-linear-attention==0.5.2'
# Hide the system's newer TorchAO (requires newer torch); BF16 teacher needs no quantizer.
uv pip install --python /content/teacher-env/bin/python --no-deps 'torchao==0.13.0' /content/startlux
/content/teacher-env/bin/python - <<'PY'
import torch, transformers
from huggingface_hub import snapshot_download
print('TEACHER_ENV', torch.__version__, transformers.__version__, flush=True)
snapshot_download('startlux-models/StartLux-Decision-v1.1-27B-Instant',
    revision='32e7d35d74db615c4a059181efbf21c5421f3561',local_dir='/content/teacher-model',
    ignore_patterns=['*.gguf','figures/*'])
print('TEACHER_SETUP_OK', flush=True)
PY
