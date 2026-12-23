# Lip-based classification with a 3D-CNN front end and BiGRU, LOSO, all phonation modes.
# Usage:
#   python run_lip_cls.py emotion  # 3 emotions
#   python run_lip_cls.py command  # 10 commands
# Requires crop_mouth.py. A GPU is recommended.
# Output: WORK/results/lip_{task}_summary.csv, lip_{task}_proba.csv (for fusion)
import os, sys, glob, random
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn
import common as C

TASK = C.task_arg()
LABEL = C.label_col(TASK)
torch.manual_seed(0); np.random.seed(0); random.seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T, EPOCHS, BS = 48, C.epochs(25), 16  # 48 frames sampled uniformly from 150 (5 s at 30 fps)

lab = C.smoke_filter(C.load_labels())
lab = lab[lab.task == TASK]
cache = os.path.join(C.CACHE_DIR, f"mouth_{TASK}_T{T}{C.SUF}.npz")
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); V, tags = z["V"], list(z["tags"])
else:
    V, tags = [], []
    for tag in lab.index:
        p = os.path.join(C.SEG_DIR, "mouth", tag + ".mp4")
        if not os.path.exists(p):
            continue
        cap = cv2.VideoCapture(p); fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(f[..., 0] if f.ndim == 3 else f)
        if len(fr) < 10:
            continue
        idx = np.linspace(0, len(fr) - 1, T).astype(int)
        V.append(np.stack([fr[i] for i in idx])); tags.append(tag)
    V = np.stack(V).astype(np.uint8)                       # (N, T, 96, 96)
    np.savez(cache, V=V, tags=np.array(tags))
meta = lab.loc[tags]
classes = sorted(meta[LABEL].unique()); ci = {c: i for i, c in enumerate(classes)}
y = np.array([ci[v] for v in meta[LABEL]]); pids = meta.pid.to_numpy()
print(f"{TASK}: {len(tags)} clips, {len(classes)} classes, device {DEV}")

def to_tensor(v, train):
    x = torch.tensor(v, dtype=torch.float32) / 255.0      # (B, T, 96, 96)
    if train:  # random 88x88 crop and horizontal flip
        i, j = np.random.randint(0, 9, 2)
        x = x[:, :, i:i + 88, j:j + 88]
        if np.random.rand() < 0.5:
            x = x.flip(-1)
    else:
        x = x[:, :, 4:92, 4:92]
    x = (x - x.mean(dim=(1, 2, 3), keepdim=True)) / (x.std(dim=(1, 2, 3), keepdim=True) + 1e-6)
    return x[:, None]                                       # (B, 1, T, 88, 88)

class LipNet(nn.Module):
    def __init__(s, n):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv3d(i, o, (3, 3, 3), padding=1), nn.BatchNorm3d(o), nn.ReLU(),
                                 nn.MaxPool3d((1, 2, 2)))
        s.front = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 96), blk(96, 128),
                                nn.AdaptiveAvgPool3d((None, 1, 1)), nn.Dropout(0.3))
        s.gru = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        s.fc = nn.Linear(256, n)
    def forward(s, x):                                      # (B,1,T,88,88)
        h = s.front(x).squeeze(-1).squeeze(-1).transpose(1, 2)   # (B, T, 128)
        h, _ = s.gru(h)
        return s.fc(h.mean(1))

preds, probas = [], []
for p in C.test_pids():
    tr, te = np.where(pids != p)[0], np.where(pids == p)[0]
    if len(te) == 0:
        continue
    net = LipNet(len(classes)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-2)
    for ep in range(EPOCHS):
        net.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            nn.functional.cross_entropy(net(to_tensor(V[b], True).to(DEV)),
                                        torch.tensor(y[b]).to(DEV)).backward()
            opt.step()
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(te), BS):
            out.append(torch.softmax(net(to_tensor(V[te[i:i + BS]], False).to(DEV)), 1).cpu().numpy())
    pr = np.concatenate(out)
    preds.append(pd.DataFrame(dict(tag=np.array(tags)[te], true=meta[LABEL].to_numpy()[te],
                                   pred=[classes[k] for k in pr.argmax(1)], phonation=meta.phonation.to_numpy()[te])))
    pp = pd.DataFrame(pr, columns=[f"p_{c}" for c in classes]); pp.insert(0, "tag", np.array(tags)[te])
    probas.append(pp)
    print(f"  LOSO {p} done", flush=True)

summary = []
C.report_by_phonation(f"Lip 3D-CNN ({TASK})", pd.concat(preds), summary,
                      dict(task=TASK, model="Lip3DCNN", protocol="loso"))
pd.DataFrame(summary).to_csv(os.path.join(C.RES_DIR, f"lip_{TASK}_summary{C.SUF}.csv"), index=False)
pd.concat(probas).to_csv(os.path.join(C.RES_DIR, f"lip_{TASK}_proba{C.SUF}.csv"), index=False)
print("saved:", C.RES_DIR)
