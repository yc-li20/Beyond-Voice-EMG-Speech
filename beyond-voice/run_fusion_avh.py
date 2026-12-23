# Fusion of sEMG with AV-HuBERT lip features (and audio), CPU only.
# AV-HuBERT lips are strong on commands and sEMG is strong on emotion, so the two are combined:
#   1) AV-HuBERT features (VSR fine-tuned, crop s100) -> calibrated SVM, LOSO, saved as lipavh_{task}_proba.csv
#   2) late fusion of sEMG, audio (emotion only, none for silent) and AV-HuBERT, weights by nested LOSO
#   3) early fusion: sEMG utterance features (810) concatenated with AV-HuBERT features -> SVM, LOSO
#   4) speaker-level paired Wilcoxon: best fusion vs best single modality
# Audio-visual features: python run_fusion_avh.py --key=av_pre_s100 --cache=avhubert_av_feats
# Audio-only features:   python run_fusion_avh.py --key=a_pre --cache=avhubert_av_feats
# Requires the outputs of run_emg.py, run_ser.py and run_lip_avhubert.py.
# Output: WORK/results/fusion_avh_summary.csv, fusion_avh_wilcoxon.csv, fusion_avh_{task}_*_pred.csv
import os, itertools
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
import common as C

import sys
ARGS = dict(a.split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
AVH_KEY = ARGS.get("--key", "vsr_s100")
CACHE = ARGS.get("--cache", "avhubert_feats")
OUT = "" if AVH_KEY == "vsr_s100" else f"_{AVH_KEY}"
MOD = {"vsr_s100": "Lip(AV-HuBERT)", "av_pre_s100": "AV(AV-HuBERT)", "a_pre": "Audio(AV-HuBERT)"}.get(AVH_KEY, AVH_KEY)
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2))
GRID = [0, 0.5, 1, 2]
lab = C.load_labels()
z = np.load(os.path.join(C.CACHE_DIR, f"{CACHE}{C.SUF}.npz"), allow_pickle=True)
AVH = pd.DataFrame(z[AVH_KEY], index=[str(t) for t in z["tags"]])
print(f"AV-HuBERT features {AVH_KEY}: {AVH.shape}  [{C.elapsed()}]", flush=True)

def svm():
    return make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale"))

def fast_uar(t, p):
    t, p = np.asarray(t), np.asarray(p)
    return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))

summary, subj = [], {}
def report(task, name, tags, true, pred):
    d = pd.DataFrame(dict(tag=tags, true=true, pred=pred))
    d = d.join(lab[["pid", "phonation"]], on="tag")
    C.report_by_phonation(f"{name} ({task})", d, summary, dict(task=task, model=name, protocol="loso"))
    subj[(task, name)] = d.groupby("pid").apply(lambda g: fast_uar(g.true, g.pred), include_groups=False)
    d.to_csv(os.path.join(C.RES_DIR, f"fusion_avh{OUT}_{task}_{name.replace(' ', '').replace('+', '_')}_pred{C.SUF}.csv"),
             index=False)

for task in ("emotion", "command"):
    print(f"\n== {task} ==", flush=True)
    L = lab[lab.task == task]
    tags = [t for t in L.index if t in AVH.index]
    meta = L.loc[tags]; y = meta[C.label_col(task)].to_numpy(); pids = meta.pid.to_numpy()
    classes = sorted(set(y))

    # 1) AV-HuBERT probabilities (LOSO, calibrated SVM)
    Xa = C.per_subject_zscore(AVH.loc[tags].to_numpy(), pids)
    def fold(p):
        tr, te = np.where(pids != p)[0], np.where(pids == p)[0]
        m = CalibratedClassifierCV(svm(), cv=5, ensemble=False).fit(Xa[tr], y[tr])
        return pd.DataFrame(m.predict_proba(Xa[te]), index=np.array(tags)[te], columns=[f"p_{c}" for c in m.classes_])
    pa = pd.concat(Parallel(n_jobs=N_JOBS)(delayed(fold)(p) for p in C.test_pids()))
    pa.index.name = "tag"
    pa.to_csv(os.path.join(C.RES_DIR, f"lipavh{OUT}_{task}_proba{C.SUF}.csv"))
    print(f"AV-HuBERT probabilities done  [{C.elapsed()}]", flush=True)

    # 2) late fusion
    src = {"EMG": pd.read_csv(os.path.join(C.RES_DIR, f"emg_{task}_proba.csv")).set_index("tag"), MOD: pa}
    f = os.path.join(C.RES_DIR, "audio_emotion_proba.csv")
    if task == "emotion" and os.path.exists(f):
        src["Audio"] = pd.read_csv(f).set_index("tag")
    P = {k: d.reindex(tags)[[f"p_{c}" for c in classes]].to_numpy(dtype=float) for k, d in src.items()}

    def fuse(w, idx):
        num = np.zeros((len(idx), len(classes))); den = np.zeros((len(idx), 1))
        for k, wk in w.items():
            if wk == 0:
                continue
            p = P[k][idx]; ok = ~np.isnan(p).any(1)
            num[ok] += wk * p[ok]; den[ok] += wk
        pred = np.where(den[:, 0] > 0, np.argmax(num / np.maximum(den, 1e-9), 1), -1)
        return np.array([classes[i] if i >= 0 else "NA" for i in pred], dtype=object)

    for k in P:
        report(task, f"{k} only", tags, y, fuse({k: 1}, np.arange(len(tags))))
    for r in range(2, len(P) + 1):
        for combo in itertools.combinations(list(P), r):
            pred_all = np.empty(len(tags), dtype=object); chosen = []
            for p in C.test_pids():
                te, va = np.where(pids == p)[0], np.where(pids != p)[0]
                best = max(((fast_uar(y[va], fuse(dict(zip(combo, ws)), va)), ws)
                            for ws in itertools.product(GRID, repeat=len(combo)) if sum(ws) > 0), key=lambda s: s[0])
                pred_all[te] = fuse(dict(zip(combo, best[1])), te); chosen.append(best[1])
            report(task, " + ".join(combo), tags, y, pred_all)
            print(f"    weights per fold ({', '.join(combo)}): {chosen}", flush=True)

    # 3) early fusion
    d = C.load_emg(task).set_index("tag")
    common_tags = [t for t in tags if t in d.index]
    de = d.loc[common_tags]
    Xe = C.per_subject_zscore(C.utterance_features(de.reset_index()), de.pid.to_numpy())
    Xc = np.hstack([Xe, C.per_subject_zscore(AVH.loc[common_tags].to_numpy(), de.pid.to_numpy())])
    yc, pc = de[C.label_col(task)].to_numpy(), de.pid.to_numpy()
    def fold2(p):
        tr, te = pc != p, pc == p
        return np.where(te)[0], svm().fit(Xc[tr], yc[tr]).predict(Xc[te])
    pred = np.empty(len(yc), dtype=object)
    for te, pr in Parallel(n_jobs=N_JOBS)(delayed(fold2)(p) for p in C.test_pids()):
        pred[te] = pr
    report(task, f"EMG+{MOD} early fusion", common_tags, yc, pred)
    print(f"  {task} done  [{C.elapsed()}]", flush=True)

# 4) best fusion vs best single modality (speaker-level Wilcoxon)
S = pd.DataFrame(summary)
rows = []
for task in ("emotion", "command"):
    a = S[(S.task == task) & (S.phonation == "All")]
    uni = a[a.model.str.endswith(" only")].sort_values("UAR").iloc[-1].model
    fus = a[~a.model.str.endswith(" only")].sort_values("UAR").iloc[-1].model
    x, w = subj[(task, fus)], subj[(task, uni)]
    rows.append(dict(task=task, best_fusion=fus, UAR_fusion=x.mean(), best_single=uni, UAR_single=w.mean(),
                     n_better=int((x > w).sum()), n_worse=int((x < w).sum()),
                     p=stats.wilcoxon(x, w).pvalue if np.any(x != w) else 1.0))
W = pd.DataFrame(rows)
S.to_csv(os.path.join(C.RES_DIR, f"fusion_avh{OUT}_summary{C.SUF}.csv"), index=False)
W.to_csv(os.path.join(C.RES_DIR, f"fusion_avh{OUT}_wilcoxon{C.SUF}.csv"), index=False)
print("\n== summary (UAR) ==")
print(S.pivot_table(index=["task", "model"], columns="phonation", values="UAR", sort=False)
      [["All"] + C.PHONATIONS].round(3).to_string())
print("\nBest fusion vs best single modality (paired Wilcoxon over speakers):")
print(W.round(4).to_string(index=False))
print(f"\ndone  [{C.elapsed()}]")
