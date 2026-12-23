# Late fusion: weighted average of class probabilities, reported per phonation mode.
# Usage:
#   python run_fusion.py emotion  # sEMG + audio + lips
#   python run_fusion.py command  # sEMG + lips
# Probability files in WORK/results/:
#   emg_{task}_proba.csv  <- run_emg.py
#   audio_emotion_proba.csv <- run_ser.py (emotion only)
#   lip_{task}_proba.csv  <- run_lip_cls.py
# Missing files are skipped. Silent utterances have no audio and fuse sEMG and lips only.
# Weights are chosen by nested LOSO: for each test speaker, only the other 9 speakers are used.
import os, sys, itertools
import numpy as np, pandas as pd
import common as C

TASK = C.task_arg()
LABEL = C.label_col(TASK)
lab = C.load_labels(); lab = lab[lab.task == TASK]

FILES = {"EMG": f"emg_{TASK}_proba.csv", "Audio": f"audio_{TASK}_proba{C.SUF}.csv", "Lip": f"lip_{TASK}_proba{C.SUF}.csv"}
src = {}
for k, f in FILES.items():
    p = os.path.join(C.RES_DIR, f)
    if os.path.exists(p):
        src[k] = pd.read_csv(p).set_index("tag")
        print(f"loaded {k}: {f} ({len(src[k])} utterances)")
    else:
        print(f"({f} not found, {k} excluded)")
assert len(src) >= 2, "fusion needs at least two modalities"
classes = sorted({c[2:] for d in src.values() for c in d.columns})
tags = sorted(set().union(*[d.index for d in src.values()]) & set(lab.index))
meta = lab.loc[tags]
y, pids, ph = meta[LABEL].to_numpy(), meta.pid.to_numpy(), meta.phonation.to_numpy()
# P[m]: (N, K) probabilities, NaN where missing
P = {k: d.reindex(tags)[[f"p_{c}" for c in classes]].to_numpy(dtype=float) for k, d in src.items()}

def fuse(w, idx):
    num = np.zeros((len(idx), len(classes))); den = np.zeros((len(idx), 1))
    for k, wk in w.items():
        if wk == 0:
            continue
        p = P[k][idx]; ok = ~np.isnan(p).any(1)
        num[ok] += wk * p[ok]; den[ok] += wk
    pred = np.where(den[:, 0] > 0, np.argmax(num / np.maximum(den, 1e-9), 1), -1)
    return np.array([classes[i] if i >= 0 else "NA" for i in pred])

def uar(idx, pred):
    return C.metrics(y[idx], pred)["UAR"]

summary = []
def report(name, pred_all):
    d = pd.DataFrame(dict(tag=tags, true=y, pred=pred_all, phonation=ph))  # utterances without any prediction count as wrong
    C.report_by_phonation(name, d, summary, dict(task=TASK, model=name, protocol="loso"))

print("\n== single modalities (same utterances) ==")
for k in P:
    report(f"{k} only", fuse({k: 1}, np.arange(len(tags))))

GRID = [0, 0.5, 1, 2]
mods = list(P)
print("\n== fusion (nested LOSO weights) ==")
for r in range(2, len(mods) + 1):
    for combo in itertools.combinations(mods, r):
        pred_all = np.empty(len(tags), dtype=object)
        for p in C.PIDS:
            te = np.where(pids == p)[0]; va = np.where(pids != p)[0]
            if len(te) == 0:
                continue
            best = None
            for ws in itertools.product(GRID, repeat=len(combo)):
                if sum(ws) == 0:
                    continue
                w = dict(zip(combo, ws)); s = uar(va, fuse(w, va))
                if best is None or s > best[0]:
                    best = (s, w)
            pred_all[te] = fuse(best[1], te)
        report(" + ".join(combo), pred_all)
        eq = fuse({m: 1 for m in combo}, np.arange(len(tags)))
        report(" + ".join(combo) + " (equal)", eq)

out = os.path.join(C.RES_DIR, f"fusion_late_{TASK}_summary{C.SUF}.csv")
pd.DataFrame(summary).to_csv(out, index=False)
print("\nsaved:", out)
