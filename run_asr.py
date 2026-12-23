# Zero-shot ASR on normal and whispered speech.
# Mandarin: SenseVoice, Whisper-large-v3, XLSR-53 (Mandarin fine-tuned)
# English:  Whisper-large-v3, wav2vec 2.0, XLSR-53 (English fine-tuned)
# Usage: python run_asr.py [--vad] [--smoke]
#   --vad uses the trimmed audio from vad_trim.py and writes asr_result_vad.csv
# Output: WORK/results/asr_result.csv
import os, sys
import pandas as pd
import torch
from transformers import pipeline
import common as C

DEV = 0 if torch.cuda.is_available() else -1
MODELS = {
    "ZH": {"Whisper-v3": "openai/whisper-large-v3",
           "XLSR-53":    "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn"},
    "EN": {"Whisper-v3": "openai/whisper-large-v3",
           "wav2vec2":   "facebook/wav2vec2-large-960h-lv60-self",
           "XLSR-53":    "jonatasgrosman/wav2vec2-large-xlsr-53-english"},
}

VAD = "--vad" in sys.argv
items = C.audio_items(audio_dir="audio_vad" if VAD else "audio")  # emotion and command sentences, normal and whispered
print(f"{len(items)} utterances")
rows = []

# SenseVoice
try:
    from funasr import AutoModel
    sv = AutoModel(model=C.ms_model("iic/SenseVoiceSmall"), device="cuda:0" if DEV == 0 else "cpu",
                   disable_update=True)
    for tag, wav, r in items:
        if r.lang != "ZH":
            continue
        hyp = sv.generate(input=wav, language="zh", use_itn=False)[0]["text"]
        err, matched = C.asr_error(r.text, hyp, r.lang)
        rows.append(dict(model="SenseVoice", tag=tag, lang=r.lang, task=r.task, phonation=r.phonation,
                         ref=r.text, matched=matched, hyp=hyp, err=err))
    print(f"SenseVoice done  [{C.elapsed()}]")
except Exception as e:
    print("SenseVoice skipped:", e)

# Hugging Face models (Whisper, wav2vec 2.0, XLSR)
for lang, mm in MODELS.items():
    for mname, mid in mm.items():
        asr = pipeline("automatic-speech-recognition", model=mid, device=DEV,
                       torch_dtype=torch.float16 if DEV == 0 else torch.float32)
        # Whisper temperature fallback on high compression ratio or low log-probability, with a length cap
        kw = {"generate_kwargs": {"language": "zh" if lang == "ZH" else "en", "task": "transcribe",
                                  "max_new_tokens": 40, "condition_on_prev_tokens": False,
                                  "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                                  "compression_ratio_threshold": 1.35, "logprob_threshold": -1.0}} \
             if "whisper" in mid else {}
        for tag, wav, r in items:
            if r.lang != lang:
                continue
            hyp = asr(wav, **kw)["text"]
            err, matched = C.asr_error(r.text, hyp, r.lang)
            rows.append(dict(model=mname, tag=tag, lang=r.lang, task=r.task, phonation=r.phonation,
                             ref=r.text, matched=matched, hyp=hyp, err=err))
        print(f"{mname} ({lang}) done  [{C.elapsed()}]", flush=True)
        del asr; torch.cuda.empty_cache() if DEV == 0 else None

df = pd.DataFrame(rows)
out = os.path.join(C.RES_DIR, f"asr_result{'_vad' if VAD else ''}{C.SUF}.csv")
df.to_csv(out, index=False)
C.summarize_asr(df, "ASR")
print("saved:", out)
