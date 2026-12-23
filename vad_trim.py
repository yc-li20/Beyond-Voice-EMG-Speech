# Trim audio segments to the speech of the current utterance with Silero VAD (normal and whispered only).
# The 5 s windows from segment_av.py may include the end of the previous utterance and breathing noise.
# Threshold 0.35, retried at 0.1 if nothing is found (mostly whispered speech).
# Segments ending before 0.6 s, and segments starting after 3.8 s with a gap of at least 0.5 s, are dropped.
# The remaining span is kept with 0.15 s padding; without detected speech the full segment is kept.
# Usage: python vad_trim.py [--smoke]
# Output: WORK/segments/audio_vad/*.wav, WORK/results/vad_report.csv
import os
import numpy as np, pandas as pd, soundfile as sf, torch
from silero_vad import load_silero_vad, get_speech_timestamps
import common as C

THS, DROP_END, LATE_START, LATE_GAP, PAD, MIN_KEEP = (0.35, 0.1), 0.6, 3.8, 0.5, 0.15, 0.3
SRC = os.path.join(C.SEG_DIR, "audio")
DST = os.path.join(C.SEG_DIR, "audio_vad"); os.makedirs(DST, exist_ok=True)
torch.set_num_threads(1)
model = load_silero_vad()

lab = C.smoke_filter(C.load_labels())
lab = lab[lab.phonation.isin(["Normal", "Whispered"])]
rows = []
for i, (tag, r) in enumerate(lab.iterrows(), 1):
    src = os.path.join(SRC, tag + ".wav")
    if not os.path.exists(src):
        continue
    w, sr = sf.read(src, dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    dur = len(w) / sr
    for th in THS:
        ts = get_speech_timestamps(torch.from_numpy(w), model, sampling_rate=sr, threshold=th, return_seconds=True,
                                   min_silence_duration_ms=150, min_speech_duration_ms=100)
        keep = [t for t in ts if t["end"] > DROP_END]
        while len(keep) > 1 and keep[-1]["start"] >= LATE_START and keep[-1]["start"] - keep[-2]["end"] >= LATE_GAP:
            keep = keep[:-1]
        if keep:
            break
    if keep:
        s, e, status = max(0.0, keep[0]["start"] - PAD), min(dur, keep[-1]["end"] + PAD), "trimmed"
        if e - s < MIN_KEEP:
            s, e, status = 0.0, dur, "too_short_kept_full"
    else:
        s, e, status = 0.0, dur, "no_speech_kept_full"
    sf.write(os.path.join(DST, tag + ".wav"), w[int(s * sr):int(e * sr)], sr)
    rows.append(dict(tag=tag, lang=r.lang, task=r.task, phonation=r.phonation, n_seg=len(ts),
                     n_dropped=len(ts) - len(keep), threshold=th if keep else None, start=round(s, 2), end=round(e, 2), dur=round(e - s, 2),
                     status=status))
    if i % 300 == 0 or i == len(lab):
        print(f"  {i}/{len(lab)}  [{C.elapsed()}]", flush=True)

rep = pd.DataFrame(rows)
rep.to_csv(os.path.join(C.RES_DIR, f"vad_report{C.SUF}.csv"), index=False)
print("\n== outcome (utterances) ==")
print(rep.assign(status=rep.status + "@" + rep.threshold.astype(str)).groupby(["lang", "phonation"]).status
      .value_counts().unstack(fill_value=0).to_string())
print("\n== mean duration after trimming (s, original 5 s) and share with neighbouring speech removed ==")
print(rep.groupby(["lang", "phonation"]).agg(mean_dur=("dur", "mean"), dropped_share=("n_dropped", lambda x: (x > 0).mean()))
      .round(2).to_string())
print(f"\ndone: {len(rep)} utterances -> {DST}  [{C.elapsed()}]")
