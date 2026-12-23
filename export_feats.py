# Per-utterance feature sequences of the three modalities for cross-attention fusion.
# Usage: python export_feats.py emotion|command
#   sEMG : 77 windows x 135 features (from the sEMG cache)
#   audio: last hidden layer of wav2vec2-XLSR-53, averaged over 5 frames (about 50 x 1024); none for silent speech
#   lips : 48 uniformly sampled mouth frames, 24x24 grayscale, flattened (576)
# Output: WORK/cache/feats_{task}.pkl
import os, sys
import numpy as np, pandas as pd, cv2, torch, librosa
import common as C

TASK = C.task_arg()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
lab = C.smoke_filter(C.load_labels()); lab = lab[lab.task == TASK]

# EMG
emg = C.load_emg(TASK).set_index("tag")["seq"].to_dict()

# audio
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
MID = "facebook/wav2vec2-large-xlsr-53"
fe = Wav2Vec2FeatureExtractor.from_pretrained(MID)
w2v = Wav2Vec2Model.from_pretrained(MID).to(DEV).eval()
aud = {}
with torch.no_grad():
    for tag, r in lab.iterrows():
        wav = os.path.join(C.SEG_DIR, "audio", tag + ".wav")
        if r.phonation == "Silent" or not os.path.exists(wav):
            continue
        x, _ = librosa.load(wav, sr=16000)
        iv = fe(x, sampling_rate=16000, return_tensors="pt").input_values.to(DEV)
        h = w2v(iv).last_hidden_state[0].cpu().numpy()
        n = len(h) // 5 * 5
        aud[tag] = h[:n].reshape(-1, 5, h.shape[1]).mean(1).astype(np.float32)
print(f"audio features: {len(aud)} utterances")

# lips
lip = {}
for tag in lab.index:
    p = os.path.join(C.SEG_DIR, "mouth", tag + ".mp4")
    if not os.path.exists(p):
        continue
    cap = cv2.VideoCapture(p); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = f[..., 0] if f.ndim == 3 else f
        fr.append(cv2.resize(g, (24, 24)).reshape(-1))
    if len(fr) >= 10:
        idx = np.linspace(0, len(fr) - 1, 48).astype(int)
        lip[tag] = (np.stack([fr[i] for i in idx]).astype(np.float32) / 255.0)
print(f"lip features: {len(lip)} utterances")

rows = []
for tag, r in lab.iterrows():
    rows.append(dict(tag=tag, pid=r.pid, phonation=r.phonation, label=r[C.label_col(TASK)],
                     emg=emg.get(tag), aud=aud.get(tag), lip=lip.get(tag)))
out = os.path.join(C.CACHE_DIR, f"feats_{TASK}{C.SUF}.pkl")
pd.DataFrame(rows).to_pickle(out)
print("saved:", out)
