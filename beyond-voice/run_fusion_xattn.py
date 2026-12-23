# Cross-attention fusion: a Transformer over tokens of the three modalities, LOSO.
# Usage: python run_fusion_xattn.py emotion|command (after export_feats.py for the same task)
# Each modality is projected to 128 dims with a modality embedding, concatenated with a [CLS] token
# and passed through a 2-layer Transformer encoder. Missing audio is masked, and one modality is
# dropped at random during training.
import os, sys, random
import numpy as np, pandas as pd, torch, torch.nn as nn
import common as C

TASK = C.task_arg()
torch.manual_seed(0); np.random.seed(0); random.seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BS, D = C.epochs(40), 32, 128
MODS = ["emg", "aud", "lip"]

df = pd.read_pickle(os.path.join(C.CACHE_DIR, f"feats_{TASK}{C.SUF}.pkl"))
df = df[df.emg.notna() | df.lip.notna()].reset_index(drop=True)
classes = sorted(df.label.unique()); ci = {c: i for i, c in enumerate(classes)}
y = np.array([ci[v] for v in df.label]); pids = df.pid.to_numpy()
DIMS, LENS = {}, {}
for m in MODS:
    ex = next(v for v in df[m] if v is not None and not (isinstance(v, float)))
    DIMS[m] = ex.shape[1]; LENS[m] = max(len(v) for v in df[m] if v is not None and not isinstance(v, float))
print(f"{TASK}: {len(df)} utterances; dims {DIMS}; max lengths {LENS}")

# Per-speaker z-score for each modality
def zfit(m):
    out = {}
    for p in np.unique(pids):
        vs = [v for v, pp in zip(df[m], pids) if pp == p and v is not None and not isinstance(v, float)]
        if vs:
            a = np.concatenate(vs); out[p] = (a.mean(0), a.std(0) + 1e-6)
    return out
STATS = {m: zfit(m) for m in MODS}

def batch(idx, train):
    X, M = {}, {}
    for m in MODS:
        x = np.zeros((len(idx), LENS[m], DIMS[m]), np.float32); mk = np.zeros((len(idx), LENS[m]), bool)
        for j, i in enumerate(idx):
            v = df[m].iat[i]
            if v is None or isinstance(v, float):
                continue
            mu, sd = STATS[m][pids[i]]
            x[j, :len(v)] = (v - mu) / sd; mk[j, :len(v)] = True
        X[m], M[m] = torch.tensor(x).to(DEV), torch.tensor(mk).to(DEV)
    if train:  # modality dropout
        for j in range(len(idx)):
            have = [m for m in MODS if M[m][j].any()]
            if len(have) > 1 and random.random() < 0.3:
                M[random.choice(have)][j] = False
    return X, M

class XAttn(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(DIMS[m], D), nn.Dropout(0.2)) for m in MODS})
        s.typ = nn.ParameterDict({m: nn.Parameter(torch.randn(D) * 0.02) for m in MODS})
        s.pos = nn.ParameterDict({m: nn.Parameter(torch.randn(LENS[m], D) * 0.02) for m in MODS})
        s.cls = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 256, dropout=0.2, batch_first=True), 2)
        s.fc = nn.Linear(D, n)
    def forward(s, X, M):
        B = next(iter(X.values())).shape[0]
        toks = [s.cls.expand(B, -1, -1)]; pad = [torch.zeros(B, 1, dtype=torch.bool, device=DEV)]
        for m in MODS:
            toks.append(s.proj[m](X[m]) + s.typ[m] + s.pos[m]); pad.append(~M[m])
        h = s.enc(torch.cat(toks, 1), src_key_padding_mask=torch.cat(pad, 1))
        return s.fc(h[:, 0])

preds = []
for p in C.test_pids():
    tr, te = np.where(pids != p)[0], np.where(pids == p)[0]
    net = XAttn(len(classes)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-2)
    for ep in range(EPOCHS):
        net.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]; X, M = batch(b, True)
            opt.zero_grad()
            nn.functional.cross_entropy(net(X, M), torch.tensor(y[b]).to(DEV)).backward()
            opt.step()
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(te), BS):
            X, M = batch(te[i:i + BS], False); out.append(net(X, M).argmax(1).cpu().numpy())
    pr = np.concatenate(out)
    preds.append(pd.DataFrame(dict(tag=df.tag.to_numpy()[te], true=df.label.to_numpy()[te], pred=[classes[k] for k in pr],
                                   phonation=df.phonation.to_numpy()[te])))
    print(f"  LOSO {p} done", flush=True)

summary = []
C.report_by_phonation(f"Cross-attention fusion ({TASK})", pd.concat(preds), summary,
                      dict(task=TASK, model="XAttn", protocol="loso"))
pd.DataFrame(summary).to_csv(os.path.join(C.RES_DIR, f"fusion_xattn_{TASK}_summary{C.SUF}.csv"), index=False)
