# CNN-LSTM on log-mel spectrograms, LOSO, normal and whispered speech.
# Usage: python run_ser_cnnlstm.py [--smoke]
import os, random
import numpy as np, pandas as pd, librosa, torch, torch.nn as nn
import common as C

torch.manual_seed(0); np.random.seed(0); random.seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BS, FRAMES = C.epochs(30), 32, 160  # 5 s -> about 157 frames (hop 512 at 16 kHz)

items = C.audio_items(task="emotion")
meta = pd.DataFrame([dict(tag=t, pid=r.pid, phonation=r.phonation, true=r.emotion) for t, _, r in items])
cache = os.path.join(C.CACHE_DIR, f"logmel_emotion{C.SUF}.npy")
if os.path.exists(cache):
    M = np.load(cache)
else:
    def logmel(w):
        y, _ = librosa.load(w, sr=16000)
        m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=16000, n_mels=64, hop_length=512))
        return librosa.util.fix_length(m, size=FRAMES, axis=1)
    M = np.stack([logmel(w) for _, w, _ in items]).astype(np.float32)   # (N, 64, FRAMES)
    np.save(cache, M)
M = (M - M.mean(axis=(1, 2), keepdims=True)) / (M.std(axis=(1, 2), keepdims=True) + 1e-6)  # per-utterance normalisation
y = np.array([C.EMOTIONS.index(e) for e in meta.true])
pids = meta.pid.to_numpy()

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.cnn = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Dropout(0.3))
        s.lstm = nn.LSTM(32 * 16, 64, batch_first=True, bidirectional=True)
        s.fc = nn.Linear(128, 3)
    def forward(s, x):                               # x: (B, 1, 64, T)
        h = s.cnn(x)                                  # (B, 32, 16, T/4)
        h = h.permute(0, 3, 1, 2).flatten(2)          # (B, T/4, 512)
        h, _ = s.lstm(h)
        return s.fc(h.mean(1))

preds = []
for p in C.test_pids():
    tr, te = np.where(pids != p)[0], np.where(pids == p)[0]
    if len(te) == 0:
        continue
    net = Net().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xtr = torch.tensor(M[tr])[:, None]; ytr = torch.tensor(y[tr])
    for ep in range(EPOCHS):
        net.train(); perm = torch.randperm(len(tr))
        for i in range(0, len(tr), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xtr[b].to(DEV)), ytr[b].to(DEV)).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pr = net(torch.tensor(M[te])[:, None].to(DEV)).argmax(1).cpu().numpy()
    preds.append(meta.iloc[te].assign(pred=[C.EMOTIONS[i] for i in pr]))
    print(f"  LOSO {p} done", flush=True)

summary = []
C.report_by_phonation("CNN-LSTM", pd.concat(preds), summary, dict(model="CNN-LSTM"))
pd.DataFrame(summary).to_csv(os.path.join(C.RES_DIR, f"ser_cnnlstm_summary{C.SUF}.csv"), index=False)
