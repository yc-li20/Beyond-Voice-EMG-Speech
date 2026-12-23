# Qwen3-ASR-1.7B transcription of normal and whispered speech.
# The language is given per speaker (Chinese / English), as for the other models.
# Usage: python run_asr_qwen3.py [--vad]
# Environment: envs/env_qwen3asr.sh
# Output: WORK/results/asr_result_qwen3{_vad}.csv
import os, sys
import pandas as pd, torch
from qwen_asr import Qwen3ASRModel
import common as C

VAD = "--vad" in sys.argv
MID = "Qwen/Qwen3-ASR-1.7B"
LANG = {"ZH": "Chinese", "EN": "English"}
BS = 64
model = Qwen3ASRModel.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda:0",
                                      max_inference_batch_size=32, max_new_tokens=64)
print(f"model loaded  [{C.elapsed()}]", flush=True)

items = C.audio_items(audio_dir="audio_vad" if VAD else "audio")
rows = []
for i in range(0, len(items), BS):
    chunk = items[i:i + BS]
    res = model.transcribe(audio=[w for _, w, _ in chunk], language=[LANG[r.lang] for _, _, r in chunk])
    for (tag, _, r), o in zip(chunk, res):
        hyp = o.text
        err, matched = C.asr_error(r.text, hyp, r.lang)
        rows.append(dict(model="Qwen3-ASR-1.7B", tag=tag, lang=r.lang, task=r.task, phonation=r.phonation,
                         ref=r.text, matched=matched, hyp=hyp, err=err))
    print(f"  {min(i + BS, len(items))}/{len(items)}  [{C.elapsed()}]", flush=True)

df = pd.DataFrame(rows)
out = os.path.join(C.RES_DIR, f"asr_result_qwen3{'_vad' if VAD else ''}{C.SUF}.csv")
df.to_csv(out, index=False)
C.summarize_asr(df, "Qwen3-ASR-1.7B" + (" (VAD)" if VAD else ""))
sa = df[df.ref.isin(["再说一遍", "Say again"])]
print('\nError rate for "再说一遍 / Say again":')
print(sa.groupby(["lang", "phonation"]).err.mean().round(3).to_string())
for _, r in sa.groupby(["lang", "phonation"]).head(2).iterrows():
    print(f"  [{r.lang} {r.phonation}] {r.hyp!r}  err={r.err:.2f}")
print(f"saved: {out}  [{C.elapsed()}]")
