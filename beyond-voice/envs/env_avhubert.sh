#!/bin/bash
# AV-HuBERT environment (Python 3.8, fairseq from the av_hubert submodule) and checkpoints.
# Usage: AVHUBERT_ROOT=/path/to/av_hubert bash envs/env_avhubert.sh
set -eo pipefail
REPO=${AVHUBERT_ROOT:-$HOME/av_hubert}
ENV=${AVHUBERT_ENV:-$HOME/envs/env_avhubert}

[ -d "$REPO/.git" ] || git clone https://github.com/facebookresearch/av_hubert "$REPO"
git -C "$REPO" submodule update --init fairseq

[ -d "$ENV" ] || conda create -y -p "$ENV" python=3.8
eval "$(conda shell.bash hook)"; conda activate "$ENV"
python -m pip install "pip<24.1"          # omegaconf 2.0.6 (fairseq) fails with newer pip
pip install torch==1.13.1
# Put the pip-installed CUDA libraries ahead of system ones
mkdir -p "$ENV/etc/conda/activate.d"
cat > "$ENV/etc/conda/activate.d/nvidia_libs.sh" <<'EOS'
for d in "$CONDA_PREFIX"/lib/python3.8/site-packages/nvidia/*/lib; do
  [ -d "$d" ] && LD_LIBRARY_PATH="$d:$LD_LIBRARY_PATH"
done
export LD_LIBRARY_PATH
EOS
conda deactivate; conda activate "$ENV"
pip install "numpy==1.23.5" cython python-speech-features==0.6 scipy==1.10.0 sentencepiece==0.1.96 \
    editdistance==0.6.0 opencv-python-headless==4.5.5.64 pandas==1.5.3 scikit-learn==1.2.2
(cd "$REPO/fairseq" && python -c "import fairseq" 2>/dev/null || env -u CUDA_HOME pip install --editable ./)

mkdir -p "$REPO/ckpt"
U=https://dl.fbaipublicfiles.com/avhubert/model/lrs3_vox
for f in clean-pretrain/large_vox_iter5.pt vsr/self_large_vox_433h.pt; do
  n=$(basename $f)
  [ -s "$REPO/ckpt/$n" ] || wget -nv -c "$U/$f" -O "$REPO/ckpt/$n"
done
