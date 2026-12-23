# Additional analyses (CPU only; reads existing results and the sEMG cache).
# Usage: python run_analysis.py [--smoke]
# Requires the outputs of run_emg.py, make_labels.py, run_asr*.py, run_ser.py and run_lip_cls.py.
# Results go to WORK/results/analysis_*.csv:
#   1) per-speaker UAR (mean, std, speaker-bootstrap 95% CI), permutation tests with labels shuffled
#      within speakers, and paired Wilcoxon tests with Holm correction
#   2) recording-order controls for the emotion task:
#      a. decoding the session rank within an emotion (time drift unrelated to emotion)
#      b. decoding the block position (first/middle/last)
#      c. for speakers whose order differs from the majority, do predictions follow emotion or position?
#   3) ablations (SVM, LOSO): single channel, leave one channel out, feature groups
#   4) command recognition from ASR transcripts mapped to the closest command
#   5) few-shot calibration with 1-2 sessions of the target speaker
#   6) phonation mode recognition (3 classes, sEMG, LOSO)
import os, itertools, difflib
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import common as C

# Optional channel groups by region (channel numbers 1-15) for region ablations
REGIONS = {}  # e.g. {"cheek_left": [1, 2, 3], "chin": [7, 8]}

N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2))
N_TREES = 50 if C.SMOKE else 500
N_PERM = 200 if C.SMOKE else 2000
N_BOOT = 200 if C.SMOKE else 2000
rng = np.random.default_rng(0)
CHANCE = {"emotion": 1 / 3, "command": 1 / 10}

def out(name):
    return os.path.join(C.RES_DIR, f"analysis_{name}{C.SUF}.csv")

def fast_uar(t, p):
    t, p = np.asarray(t), np.asarray(p)
    return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))

def svm():
    return make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale"))

def rf():
    return RandomForestClassifier(n_estimators=N_TREES, class_weight="balanced", n_jobs=N_JOBS, random_state=0)

lab = C.load_labels()
EMG = {}
for task in ("emotion", "command"):
    d = C.load_emg(task).reset_index(drop=True)
    d["y"] = d[C.label_col(task)]
    d["rank"] = d.groupby(["pid", "emotion"])["session"].rank(method="dense").astype(int)
    EMG[task] = (d, C.per_subject_zscore(C.utterance_features(d), d.pid.to_numpy()))
print(f"sEMG loaded  [{C.elapsed()}]  jobs={N_JOBS}", flush=True)

def loso_predict(X, y, pids, make, mask=None):
    """LOSO predictions restricted to mask; entries outside the mask are None."""
    idx = np.arange(len(y)) if mask is None else np.where(mask)[0]
    def fold(p):
        tr, te = idx[pids[idx] != p], idx[pids[idx] == p]
        return te, make().fit(X[tr], y[tr]).predict(X[te])
    pred = np.array([None] * len(y), dtype=object)
    for te, pr in Parallel(n_jobs=N_JOBS if make is svm else 1)(delayed(fold)(p) for p in C.PIDS):
        pred[te] = pr
    return pred

def by_phonation(name, d, pred, rows, **extra):
    m = pred != None   # noqa: E711
    for ph in ["All"] + C.PHONATIONS:
        k = m & ((d.phonation == ph).to_numpy() if ph != "All" else True)
        if k.sum():
            rows.append(dict(name=name, phonation=ph, UAR=fast_uar(d.y.to_numpy()[k], pred[k]),
                             N=int(k.sum()), **extra))

print("\n== 4) Command recognition from ASR transcripts ==", flush=True)
asr = pd.concat([pd.read_csv(os.path.join(C.RES_DIR, f)) for f in ("asr_result.csv", "asr_result_qwen.csv")
                 if os.path.exists(os.path.join(C.RES_DIR, f))])
asr = asr[asr.task == "command"].copy()

def nearest_command(hyp, lang):
    hyp = "" if pd.isna(hyp) else str(hyp)
    cands = list(C.TEXT[(lang, "command")].values())
    errs = [C.asr_error(c, hyp, lang)[0] for c in cands]
    if min(errs) >= 1.0:  # no matching word or character (empty output, refusal): wrong
        return "none"
    return C.CONCEPT[cands[int(np.argmin(errs))]]

asr["pred"] = [nearest_command(h, l) for h, l in zip(asr.hyp, asr.lang)]
asr["true"] = asr.ref.map(C.CONCEPT)
asr["pid"] = asr.tag.str[:3]
rows4 = []
for (model, lang), g in asr.groupby(["model", "lang"]):
    for ph in ["Normal", "Whispered"]:
        h = g[g.phonation == ph]
        rows4.append(dict(model=model, lang=lang, phonation=ph, UAR=fast_uar(h.true, h.pred), N=len(h)))
for model, g in asr.groupby("model"):
    if g.lang.nunique() == 2:  # models covering both languages also get an overall figure
        for ph in ["Normal", "Whispered"]:
            h = g[g.phonation == ph]
            rows4.append(dict(model=model, lang="All", phonation=ph, UAR=fast_uar(h.true, h.pred), N=len(h)))
t4 = pd.DataFrame(rows4)
t4.to_csv(out("asr_command"), index=False)
print(t4.pivot_table(index=["model", "lang"], columns="phonation", values="UAR").round(3).to_string())
print("(silent speech has no audio)")

print("\n== 1) Per-speaker statistics, permutation tests, Wilcoxon ==", flush=True)
SYSTEMS = {}  # (task, name) -> DataFrame[tag, true, pred, phonation, pid]
for task in ("emotion", "command"):
    for m in ("SVM", "RF", "MLP"):
        f = os.path.join(C.RES_DIR, f"emg_{task}_{m}_loso_pred.csv")
        if os.path.exists(f):
            SYSTEMS[(task, f"EMG {m}")] = pd.read_csv(f)
    f = os.path.join(C.RES_DIR, f"lip_{task}_proba.csv")
    if os.path.exists(f):
        pr = pd.read_csv(f); pcols = [c for c in pr.columns if c.startswith("p_")]
        d = pd.DataFrame(dict(tag=pr.tag, pred=pr[pcols].to_numpy().argmax(1)))
        d["pred"] = [pcols[i][2:] for i in d.pred]
        d = d.join(lab, on="tag"); d["true"] = d[C.label_col(task)]
        SYSTEMS[(task, "Lip 3D-CNN")] = d[["tag", "true", "pred", "phonation", "pid"]]
f = os.path.join(C.RES_DIR, "audio_emotion_proba.csv")
if os.path.exists(f):
    pr = pd.read_csv(f); pcols = [c for c in pr.columns if c.startswith("p_")]
    d = pd.DataFrame(dict(tag=pr.tag, pred=[pcols[i][2:] for i in pr[pcols].to_numpy().argmax(1)]))
    d = d.join(lab, on="tag"); d["true"] = d.emotion
    SYSTEMS[("emotion", "Audio emotion2vec+SVM")] = d[["tag", "true", "pred", "phonation", "pid"]]
for model in ("Whisper-v3", "Qwen2.5-Omni"):
    d = asr[asr.model == model]
    if d.lang.nunique() == 2:
        SYSTEMS[("command", f"Audio {model}->cmd")] = d[["tag", "true", "pred", "phonation", "pid"]]

def subject_uar(d):
    return d.groupby("pid").apply(lambda g: fast_uar(g.true, g.pred), include_groups=False)

def perm_p(d):
    """Shuffle labels within speakers (keeping class balance); statistic = pooled UAR."""
    obs = fast_uar(d.true, d.pred)
    t = d.true.to_numpy(); p = d.pred.to_numpy(); groups = [np.where(d.pid.to_numpy() == s)[0] for s in d.pid.unique()]
    cnt = 0
    for _ in range(N_PERM):
        tp = t.copy()
        for g in groups:
            tp[g] = t[rng.permutation(g)]
        cnt += fast_uar(tp, p) >= obs
    return (cnt + 1) / (N_PERM + 1)

rows1, SUBJ = [], {}
for (task, name), d in SYSTEMS.items():
    for ph in ["All"] + C.PHONATIONS:
        h = d if ph == "All" else d[d.phonation == ph]
        if len(h) == 0:
            continue
        su = subject_uar(h); SUBJ[(task, name, ph)] = su
        boot = [su.sample(len(su), replace=True, random_state=int(rng.integers(1 << 31))).mean() for _ in range(N_BOOT)]
        rows1.append(dict(task=task, system=name, phonation=ph, UAR_pooled=fast_uar(h.true, h.pred),
                          subj_mean=su.mean(), subj_sd=su.std(ddof=1), ci_lo=np.percentile(boot, 2.5),
                          ci_hi=np.percentile(boot, 97.5), n_above_chance=int((su > CHANCE[task]).sum()),
                          n_subj=len(su), perm_p=perm_p(h)))
t1 = pd.DataFrame(rows1)
t1.to_csv(out("stats"), index=False)
pd.DataFrame({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in SUBJ.items()}).to_csv(out("per_subject_uar"))
with pd.option_context("display.width", 200):
    print(t1.round(3).to_string(index=False))

COMPARE = [
    ("emotion", ("EMG RF", "Normal"), ("EMG RF", "Whispered")),
    ("emotion", ("EMG RF", "Normal"), ("EMG RF", "Silent")),
    ("emotion", ("EMG RF", "Whispered"), ("EMG RF", "Silent")),
    ("emotion", ("EMG SVM", "Normal"), ("EMG SVM", "Silent")),
    ("emotion", ("Audio emotion2vec+SVM", "Normal"), ("Audio emotion2vec+SVM", "Whispered")),
    ("emotion", ("EMG SVM", "Normal"), ("Audio emotion2vec+SVM", "Normal")),
    ("emotion", ("EMG SVM", "Whispered"), ("Audio emotion2vec+SVM", "Whispered")),
    ("emotion", ("EMG SVM", "All"), ("Lip 3D-CNN", "All")),
    ("command", ("EMG RF", "Normal"), ("EMG RF", "Whispered")),
    ("command", ("EMG RF", "Normal"), ("EMG RF", "Silent")),
    ("command", ("EMG SVM", "Normal"), ("EMG SVM", "Silent")),
    ("command", ("EMG SVM", "All"), ("Lip 3D-CNN", "All")),
    ("command", ("Audio Whisper-v3->cmd", "Normal"), ("Audio Whisper-v3->cmd", "Whispered")),
    ("command", ("EMG SVM", "Whispered"), ("Audio Whisper-v3->cmd", "Whispered")),
]
rows1b = []
for task, a, b in COMPARE:
    ka, kb = (task,) + a, (task,) + b
    if ka not in SUBJ or kb not in SUBJ:
        continue
    x, z = SUBJ[ka], SUBJ[kb]
    common_p = x.index.intersection(z.index)
    x, z = x[common_p], z[common_p]
    p = stats.wilcoxon(x, z).pvalue if np.any(x != z) else 1.0
    rows1b.append(dict(task=task, A=f"{a[0]} @{a[1]}", B=f"{b[0]} @{b[1]}", mean_A=x.mean(), mean_B=z.mean(),
                       median_diff=float(np.median(x - z)), n=len(x), p=p))
t1b = pd.DataFrame(rows1b)
for task in t1b.task.unique():  # Holm correction within each task
    k = t1b.task == task
    ps = t1b.loc[k, "p"].to_numpy(); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    t1b.loc[k, "p_holm"] = adj
t1b.to_csv(out("wilcoxon"), index=False)
with pd.option_context("display.width", 200):
    print("\nPaired Wilcoxon (speaker-level UAR):"); print(t1b.round(4).to_string(index=False))

print("\n== 2) Recording-order controls (emotion) ==", flush=True)
d, X = EMG["emotion"]
pids = d.pid.to_numpy()
first = d.groupby(["pid", "emotion"]).session.transform("min")
d["block"] = first.groupby(d.pid).rank(method="dense").astype(int).to_numpy()  # block position of this emotion (1/2/3)
print("Recording order per speaker (block 1 -> 2 -> 3):")
print(d.groupby(["pid", "block"]).emotion.first().unstack().to_string())
rows2 = []
for name, col in (("session rank within emotion (drift)", "rank"), ("block position", "block"),
                  ("emotion (reference)", "emotion")):
    y = d[col].astype(str).to_numpy()
    for mk, mn in ((svm, "SVM"), (rf, "RF")):
        pred = loso_predict(X, y, pids, mk)
        dd = d.assign(y=y)
        by_phonation(name, dd, pred, rows2, model=mn)
        h = pd.DataFrame(dict(true=y, pred=pred, pid=pids))
        rows2[-4]["perm_p"] = perm_p(h)  # rows2[-4] is All
t2 = pd.DataFrame(rows2)
print(t2.pivot_table(index=["name", "model"], columns="phonation", values="UAR", sort=False)
      [["All"] + C.PHONATIONS].round(3).to_string())
print("(chance 0.333; permutation p-values in analysis_order.csv)")

# Attribution: the typical emotion at a position is the most common one among the other 9 speakers
rows2c = []
for m in ("SVM", "RF"):
    f = os.path.join(C.RES_DIR, f"emg_emotion_{m}_loso_pred.csv")
    if not os.path.exists(f):
        continue
    pr = pd.read_csv(f).merge(d[["tag", "block", "emotion"]], on="tag")
    for p in C.PIDS:
        others = d[d.pid != p].groupby(["pid", "block"]).emotion.first().reset_index()
        typical = others.groupby("block").emotion.agg(lambda s: s.value_counts().idxmax())
        g = pr[pr.pid == p].copy(); g["typical"] = g.block.map(typical)
        for mismatch, h in g.groupby(g.typical != g.true):
            rows2c.append(dict(model=m, pid=p, mismatch=bool(mismatch), n=len(h),
                               pred_is_true=np.mean(h.pred == h.true), pred_is_typical=np.mean(h.pred == h.typical)))
t2c = pd.DataFrame(rows2c)

# d. Within speaker: for session pairs with the same time gap, are different-emotion pairs easier
#    to separate than same-emotion pairs? Tests whether within-speaker accuracy reflects drift.
from sklearn.model_selection import StratifiedKFold, cross_val_score
sess_num = d.session.str[1:].astype(int).to_numpy()
rows2d = []
for p in C.PIDS:
    for gap in (1, 2):
        for s in range(1, 10 - gap):
            a, b = np.where((pids == p) & (sess_num == s))[0], np.where((pids == p) & (sess_num == s + gap))[0]
            same = d.emotion.iloc[a[0]] == d.emotion.iloc[b[0]]
            idx = np.concatenate([a, b]); yy = np.r_[np.zeros(len(a)), np.ones(len(b))]
            acc = cross_val_score(svm(), X[idx], yy, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
            rows2d.append(dict(pid=p, gap=gap, pair=f"S{s:02d}-S{s+gap:02d}", same_emotion=same, acc=acc))
t2d = pd.DataFrame(rows2d)
print("\nWithin-speaker separability of session pairs (SVM, 5-fold, chance 0.5):")
pv = t2d.groupby(["gap", "same_emotion", "pid"]).acc.mean().groupby(["gap", "same_emotion"]).agg(["mean", "std"])
print(pv.round(3).to_string())
for gap in (1, 2):
    s_ = t2d[(t2d.gap == gap) & t2d.same_emotion].groupby("pid").acc.mean()
    d_ = t2d[(t2d.gap == gap) & ~t2d.same_emotion].groupby("pid").acc.mean()
    print(f"  gap {gap}: different emotion {d_.mean():.3f} vs same emotion {s_.mean():.3f}, Wilcoxon p={stats.wilcoxon(d_, s_).pvalue:.4f}")
pd.concat([t2.assign(part="decode"), t2c.assign(part="attribution"), t2d.assign(part="pairs")]) \
  .to_csv(out("order"), index=False)
if len(t2c):
    s = t2c.assign(w_true=t2c.pred_is_true * t2c.n, w_typ=t2c.pred_is_typical * t2c.n) \
           .groupby(["model", "mismatch"])[["n", "w_true", "w_typ"]].sum()
    s["P(pred=true emotion)"] = s.w_true / s.n; s["P(pred=typical emotion)"] = s.w_typ / s.n
    print("\nAttribution (mismatch=True: the speaker's emotion at this position differs from the majority):")
    print(s[["n", "P(pred=true emotion)", "P(pred=typical emotion)"]].round(3).to_string())

print("\n== 3) Ablations (SVM, LOSO) ==", flush=True)
NF = len(C.FEATS)
GROUPS = {"amplitude(RMS,MAV,WL)": ["RMS", "MAV", "WL"], "frequency(ZC,SSC)": ["ZC", "SSC"], "AR(AR1-4)": ["AR1", "AR2", "AR3", "AR4"]}
rows3 = []
for task in ("emotion", "command"):
    d, X = EMG[task]
    y, pids = d.y.to_numpy(), d.pid.to_numpy()
    j = np.arange(X.shape[1]) % (len(C.CHANNELS) * NF)
    ch_of, ft_of = j // NF + 1, np.array(C.FEATS)[j % NF]
    configs = [("all", "all", np.ones(X.shape[1], bool))]
    configs += [(f"only ch{c:02d}", "single_ch", ch_of == c) for c in range(1, 16)]
    configs += [(f"without ch{c:02d}", "drop_ch", ch_of != c) for c in range(1, 16)]
    configs += [(f"only {g}", "single_feat", np.isin(ft_of, fs)) for g, fs in GROUPS.items()]
    configs += [(f"without {g}", "drop_feat", ~np.isin(ft_of, fs)) for g, fs in GROUPS.items()]
    configs += [(f"only {r}", "single_region", np.isin(ch_of, cs)) for r, cs in REGIONS.items()]
    configs += [(f"without {r}", "drop_region", ~np.isin(ch_of, cs)) for r, cs in REGIONS.items()]
    for name, kind, cols in configs:
        pred = loso_predict(X[:, cols], y, pids, svm)
        by_phonation(name, d, pred, rows3, task=task, kind=kind)
    print(f"  {task} done  [{C.elapsed()}]", flush=True)
t3 = pd.DataFrame(rows3)
t3.to_csv(out("ablation"), index=False)
for task in ("emotion", "command"):
    print(f"\n[{task}] chance {CHANCE[task]:.3f}")
    print(t3[t3.task == task].pivot_table(index="name", columns="phonation", values="UAR", sort=False)
          [["All"] + C.PHONATIONS].round(3).to_string())

print("\n== 5) Few-shot calibration (k target sessions per emotion in training) ==", flush=True)
rows5 = []
for task in ("emotion", "command"):
    d, X = EMG[task]
    y, pids, rk = d.y.to_numpy(), d.pid.to_numpy(), d["rank"].to_numpy()
    for mk, mn in ((svm, "SVM"), (rf, "RF")):
        recs = []
        for p in C.PIDS:
            others, me = np.where(pids != p)[0], np.where(pids == p)[0]
            loso = mk().fit(X[others], y[others])
            for k in (1, 2):
                for R in itertools.combinations((1, 2, 3), k):
                    tr_me = me[np.isin(rk[me], R)]; te = me[~np.isin(rk[me], R)]
                    preds = {"cross-speaker (k=0)": loso.predict(X[te]),
                             "target only": mk().fit(X[tr_me], y[tr_me]).predict(X[te])}
                    tr = np.concatenate([others, tr_me])
                    preds["cross-speaker + target"] = mk().fit(X[tr], y[tr]).predict(X[te])
                    w = np.concatenate([np.ones(len(others)), np.full(len(tr_me), len(others) / len(tr_me))])
                    kw = {"svc__sample_weight": w} if mn == "SVM" else {"sample_weight": w}
                    preds["cross-speaker + target (weighted)"] = mk().fit(X[tr], y[tr], **kw).predict(X[te])
                    for scheme, pr in preds.items():
                        recs.append(pd.DataFrame(dict(k=k, scheme=scheme, true=y[te], pred=pr,
                                                      phonation=d.phonation.to_numpy()[te], pid=p)))
        r = pd.concat(recs)
        for (k, scheme), g in r.groupby(["k", "scheme"]):
            for ph in ["All"] + C.PHONATIONS:
                h = g if ph == "All" else g[g.phonation == ph]
                su = h.groupby("pid").apply(lambda q: fast_uar(q.true, q.pred), include_groups=False)
                rows5.append(dict(task=task, model=mn, k=k, scheme=scheme, phonation=ph,
                                  UAR=fast_uar(h.true, h.pred), subj_sd=su.std(ddof=1)))
        print(f"  {task} {mn} done  [{C.elapsed()}]", flush=True)
t5 = pd.DataFrame(rows5)
t5.to_csv(out("fewshot"), index=False)
print(t5[t5.phonation == "All"].pivot_table(index=["task", "model", "scheme"], columns="k", values="UAR", sort=False)
      .round(3).to_string())
print("(k = target sessions per emotion, or command sessions, used for training; the rest are test)")

print("\n== 6) Phonation mode recognition (3 classes, sEMG, LOSO) ==", flush=True)
rows6 = []
for task in ("emotion", "command"):
    d, X = EMG[task]
    for mk, mn in ((svm, "SVM"), (rf, "RF")):
        y = d.phonation.to_numpy()
        pred = loso_predict(X, y, d.pid.to_numpy(), mk)
        rows6.append(dict(task=task, model=mn, UAR=fast_uar(y, pred)))
        if mn == "SVM":
            print(f"[{task} SVM] confusion matrix (rows = true, columns = predicted):")
            print(pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="pred")).to_string())
t6 = pd.DataFrame(rows6)
t6.to_csv(out("phonation"), index=False)
print(t6.round(3).to_string(index=False))
print(f"\ndone  [{C.elapsed()}]  results: {C.RES_DIR}/analysis_*{C.SUF}.csv")
