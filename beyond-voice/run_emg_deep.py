# BiLSTM on the sEMG window sequence (77 x 135), LOSO, reported per phonation mode.
# Usage:
#   python run_emg_deep.py emotion
#   python run_emg_deep.py command
# Uses the sEMG cache written by run_emg.py.
import os, sys, random
import numpy as np, pandas as pd, torch, torch.nn as nn
import common as C

TASK = C.task_arg()
LABEL = C.label_col(TASK)
torch.manual_seed(0); np.random.seed(0); random.seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BS = C.epochs(40), 32

df = C.smoke_filter(C.load_emg(TASK)).reset_index(drop=True)
classes = sorted(df[LABEL].unique()); ci = {c: i for i, c in enumerate(classes)}
y = np.array([ci[v] for v in df[LABEL]])
pids = df.pid.to_numpy()
S = np.stack(df.seq.to_numpy()).astype(np.float32)  # (N, 77, 135)
# Per-speaker z-score
for p in np.unique(pids):
    m = pids == p
    mu = S[m].reshape(-1, S.shape[2]).mean(0); sd = S[m].reshape(-1, S.shape[2]).std(0) + 1e-6
    S[m] = (S[m] - mu) / sd
print(f"{TASK}: {len(df)} utterances, sequence {S.shape[1:]}, {len(classes)} classes, device {DEV}")

class BiLSTM(nn.Module):
    def __init__(s, d_in, n_cls):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.3))
        s.lstm = nn.LSTM(128, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        s.fc = nn.Linear(128, n_cls)
    def forward(s, x):
        h, _ = s.lstm(s.inp(x))
        return s.fc(h.mean(1))

preds = []
for p in C.test_pids():
    tr, te = np.where(pids != p)[0], np.where(pids == p)[0]
    net = BiLSTM(S.shape[2], len(classes)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    Xtr, ytr = torch.tensor(S[tr]), torch.tensor(y[tr])
    for ep in range(EPOCHS):
        net.train(); perm = torch.randperm(len(tr))
        for i in range(0, len(tr), BS):
            b = perm[i:i + BS]
            xb = Xtr[b] + 0.05 * torch.randn_like(Xtr[b])  # Gaussian noise augmentation
            opt.zero_grad()
            nn.functional.cross_entropy(net(xb.to(DEV)), ytr[b].to(DEV)).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pr = net(torch.tensor(S[te]).to(DEV)).argmax(1).cpu().numpy()
    preds.append(pd.DataFrame(dict(tag=df.tag[te], true=df[LABEL][te], pred=[classes[i] for i in pr],
                                   phonation=df.phonation[te])))
    print(f"  LOSO {p} done", flush=True)

summary = []
C.report_by_phonation(f"BiLSTM LOSO ({TASK})", pd.concat(preds), summary,
                      dict(task=TASK, model="BiLSTM", protocol="loso"))
out = os.path.join(C.RES_DIR, f"emg_{TASK}_bilstm_summary{C.SUF}.csv")
pd.DataFrame(summary).to_csv(out, index=False)
print("saved:", out)
