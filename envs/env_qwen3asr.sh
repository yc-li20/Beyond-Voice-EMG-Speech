#!/bin/bash
# Environment for Qwen3-ASR, sEMG-to-speech and speech-to-sEMG (Python 3.10, torch 2.6 + CUDA 12.4, Vocos).
# Usage: bash envs/env_qwen3asr.sh
set -eo pipefail
ENV=${QWEN3ASR_ENV:-$HOME/envs/env_qwen3asr}
[ -x "$ENV/bin/python" ] || conda create -y -p "$ENV" python=3.10
eval "$(conda shell.bash hook)"; conda activate "$ENV"
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
echo "torch==2.6.0" > /tmp/qwen3asr_constraints.txt
pip install -c /tmp/qwen3asr_constraints.txt qwen-asr pandas zhconv soundfile
pip install --no-deps vocos==0.1.0 encodec==0.1.1 einops
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-ASR-1.7B')"
python -c "from vocos import Vocos; Vocos.from_pretrained('charactr/vocos-mel-24khz')"
