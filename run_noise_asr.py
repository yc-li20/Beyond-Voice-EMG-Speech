# ASR under additive noise for the command task.
# Command sentences, normal and whispered; Whisper-large-v3 with the same decoding settings, batched.
#   white  = Gaussian white noise
#   babble = sum of 4 normal utterances by other speakers, drawn with a fixed seed
#   SNR: clean, 20, 10, 5, 0, -5 dB. Signal power is measured on speech frames (VAD segments if
#   vad_report.csv exists, otherwise the 30% highest-energy frames); noise covers the full 5 s segment.
# Usage: python run_noise_asr.py [--smoke]
# Output: WORK/results/asr_noise.csv
import os, zlib
import numpy as np, pandas as pd, soundfile as sf, torch
from transformers import pipeline
import common as C

SNRS = ["clean", 20, 10, 5, 0, -5]
NOISES = ["white", "babble"]
BS = 16
DEV = 0 if torch.cuda.is_available() else -1

items = C.audio_items(task="command")  # command sentences, normal and whispered
pool = [(t, w, r) for t, w, r in C.audio_items(phonations=("Normal",))]  # babble source: all normal utterances
vad_csv = os.path.join(C.RES_DIR, "vad_report.csv")
VR = pd.read_csv(vad_csv).set_index("tag") if os.path.exists(vad_csv) else None
print(f"commands {len(items)}, babble pool {len(pool)}, speech power from {'VAD' if VR is not None else 'top 30% energy frames'}", flush=True)

_cache = {}
def load(path):
    if path not in _cache:
        w, sr = sf.read(path, dtype="float32")
        _cache[path] = (w.mean(1) if w.ndim > 1 else w, sr)
    return _cache[path]

def speech_power(tag, w, sr):
    if VR is not None and tag in VR.index and VR.loc[tag, "status"] == "trimmed":
        seg = w[int(VR.loc[tag, "start"] * sr):int(VR.loc[tag, "end"] * sr)]
    else:
        n = len(w) // 320; fr = w[:n * 320].reshape(n, 320); en = (fr ** 2).mean(1)
        seg = fr[en >= np.percentile(en, 70)].ravel()
    return float(np.mean(seg ** 2)) + 1e-12

def make_noise(kind, tag, r, n, rng):
    if kind == "white":
        return rng.standard_normal(n).astype(np.float32)
    others = [p for p in pool if p[2].pid != r.pid]
    out = np.zeros(n, np.float32)
    for k in rng.choice(len(others), 4, replace=False):
        x, _ = load(others[k][1]); x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9)
        x = np.resize(x, n) if len(x) < n else x[:n]
        out += x
    return out

def mixture(tag, r, kind, snr):
    w, sr = load(os.path.join(C.SEG_DIR, "audio", tag + ".wav"))
    if snr == "clean":
        return w
    rng = np.random.default_rng(zlib.crc32(f"{tag}|{kind}".encode()))
    nz = make_noise(kind, tag, r, len(w), rng)
    k = np.sqrt(speech_power(tag, w, sr) / (np.mean(nz ** 2) * 10 ** (snr / 10)))
    y = w + k * nz
    m = np.abs(y).max()
    return (y / m * 0.99).astype(np.float32) if m > 0.99 else y.astype(np.float32)  # avoid clipping; global scaling keeps the SNR

def nearest_command(hyp, lang):
    hyp = "" if pd.isna(hyp) else str(hyp)
    cands = list(C.TEXT[(lang, "command")].values())
    errs = [C.asr_error(c, hyp, lang)[0] for c in cands]
    return "none" if min(errs) >= 1.0 else C.CONCEPT[cands[int(np.argmin(errs))]]

asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", device=DEV,
               torch_dtype=torch.float16 if DEV == 0 else torch.float32)
print(f"Whisper loaded  [{C.elapsed()}]", flush=True)
rows = []
for lang in ("ZH", "EN"):
    kw = {"language": "zh" if lang == "ZH" else "en", "task": "transcribe", "max_new_tokens": 40,
          "condition_on_prev_tokens": False, "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
          "compression_ratio_threshold": 1.35, "logprob_threshold": -1.0}
    its = [x for x in items if x[2].lang == lang]
    for kind in NOISES:
        for snr in SNRS:
            if snr == "clean" and kind != NOISES[0]:
                continue  # clean condition only once
            audios = [{"raw": mixture(t, r, kind, snr), "sampling_rate": 16000} for t, _, r in its]
            outs = asr(audios, batch_size=BS, generate_kwargs=kw)
            for (t, _, r), o in zip(its, outs):
                hyp = o["text"]; err, _ = C.asr_error(r.text, hyp, lang)
                rows.append(dict(tag=t, pid=r.pid, lang=lang, phonation=r.phonation,
                                 noise="none" if snr == "clean" else kind, snr=str(snr), ref=r.text, hyp=hyp,
                                 err=err, true=r.concept, pred=nearest_command(hyp, lang)))
            print(f"  {lang} {kind} {snr}  [{C.elapsed()}]", flush=True)

df = pd.DataFrame(rows)
out = os.path.join(C.RES_DIR, f"asr_noise{C.SUF}.csv")
df.to_csv(out, index=False)
order = {s: i for i, s in enumerate(map(str, SNRS))}
for metric, name in (("acc", "command accuracy %"), ("err", "CER/WER %")):
    print(f"\n== {name} (rows = noise / SNR dB, columns = language x phonation) ==")
    d = df.assign(acc=(df.true == df.pred).astype(float))
    t = d.groupby(["noise", "snr", "lang", "phonation"])[metric].mean().mul(100).round(1).unstack(["lang", "phonation"])
    t = t.reset_index().assign(o=lambda x: x.snr.map(order)).sort_values(["noise", "o"]).drop(columns="o").set_index(["noise", "snr"])
    print(t.to_string())
print(f"\nsaved: {out}  [{C.elapsed()}]")
