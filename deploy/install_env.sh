#!/usr/bin/env bash
set -euo pipefail

# Arguments are the new environment parent, the verified input directory, and Python 3.12.
parent=$(realpath -m "$1")
inputs=$(realpath -e "$2")
python=$(realpath -e "$3")
uv=$(command -v uv)
"$python" -c 'import sys; assert sys.version_info[:2] == (3,12)'
mkdir -- "$parent"
export UV_CACHE_DIR="$parent/cache" UV_PYTHON_INSTALL_DIR="$parent/python"
export UV_PYTHON_DOWNLOADS=never
cd -- "$inputs"
torch='torch-2.11.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl'
vision='torchvision-0.26.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl'
audio='torchaudio-2.11.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl'
printf '%s  %s\n' \
    64c97cabcED66997202c87cd4e30b090c299a8b693df2db1a314b1cef15fbf23 verl.zip \
    96911323dcfcd42028c7e8edde7bdf25bb187753234e8775f0f3f112e86a22db "$torch" \
    0f030a9bd8ada1a31b7111ea1589c1ecb5fa0884fee700a203e731b4cf378a98 "$vision" \
    3fba988f4301fe13547fe5e99c76d9ae36a27e19ded82eeffed9d2456e12edef "$audio" |
    tr 'A-F' 'a-f' | sha256sum -c -
unzip -q verl.zip -d "$parent"
cd -- "$parent/verl-0.9.1"
"$uv" sync --frozen --all-packages --extra fsdp --extra vllm --extra math \
    --no-install-package flash-attn --no-install-package torch --no-install-package torchvision \
    --no-install-package torchaudio --python "$python"
"$uv" pip install --python .venv/bin/python --no-deps "$inputs/$torch" "$inputs/$vision" "$inputs/$audio"
.venv/bin/python -c 'import torch, verl, vllm, math_verify; assert (verl.__version__, vllm.__version__) == ("0.9.1", "0.24.0"); assert torch.version.cuda == "13.0" and torch.cuda.is_available(); print(torch.cuda.get_device_name())'
