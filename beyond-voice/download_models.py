# Download all models to the local cache so that jobs can run offline.
# Usage:
#   export HF_HOME=/path/to/hf_cache MODELSCOPE_CACHE=/path/to/modelscope_cache
#   python download_models.py
# Models already in the cache are skipped (about 10 GB in total).
import os
from huggingface_hub import snapshot_download

HF = ["openai/whisper-large-v3",
      "facebook/wav2vec2-large-960h-lv60-self",
      "jonatasgrosman/wav2vec2-large-xlsr-53-english",
      "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
      "facebook/wav2vec2-large-xlsr-53",
      "Qwen/Qwen2.5-Omni-7B"]
MS = ["iic/SenseVoiceSmall", "iic/emotion2vec_plus_large"]

print("HF_HOME =", os.environ.get("HF_HOME"))
for m in HF:
    p = snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt", "*.model",
                                             "*.py", "*.tiktoken", "merges.txt", "vocab*"])
    print("OK", m, "->", p, flush=True)

from modelscope import snapshot_download as ms_download
cache = os.environ.get("MODELSCOPE_CACHE", os.path.expanduser("~/modelscope_cache"))
for m in MS:
    p = ms_download(m, cache_dir=cache)
    print("OK", m, "->", p, flush=True)
print("all models ready")
