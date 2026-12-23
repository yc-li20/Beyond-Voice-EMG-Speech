# sEMG emotion and command recognition with SVM, RF and MLP.
# Usage:
#   python run_emg.py emotion  # 3 emotions
#   python run_emg.py command  # 10 commands
# Each utterance (77 windows) is summarised by 5 segment means and the std (810 dims).
# Four protocols, reported overall and per phonation mode:
#   1) within: within-subject, one session per emotion held out (3 folds)
#   2) loso:   leave one subject out (10 folds)
#   3) xphon:  cross-phonation under LOSO, train on one mode and test on another (SVM)
#   4) xlang:  train on Mandarin speakers and test on English speakers, and vice versa (SVM)
import sys, os, time
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
import common as C

TASK = C.task_arg()
LABEL = "emotion" if TASK == "emotion" else "concept"

MODELS = {
    "SVM": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale")),
    "RF":  lambda: RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                          n_jobs=-1, random_state=0),
    "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier((256, 128), alpha=1e-3, max_iter=1000,
                                                                 early_stopping=True, random_state=0)),
}

t0 = time.time()
print(f"== loading sEMG ({TASK}) ==")
df = C.load_emg(TASK).reset_index(drop=True)
X = C.per_subject_zscore(C.utterance_features(df), df.pid.to_numpy())
y = df[LABEL].to_numpy()
# Integer labels for training (MLP with early stopping in sklearn 1.7 rejects string labels)
CLASSES, yi = np.unique(y, return_inverse=True)
pids = df.pid.to_numpy()
print(f"utterances={len(df)}  dims={X.shape[1]}  classes={sorted(set(y))}")
print(df.groupby(["phonation"]).size().to_dict())

summary = []

def collect(model_name, protocol, test_idx, pred):
    return pd.DataFrame(dict(tag=df.tag.to_numpy()[test_idx], true=y[test_idx], pred=pred,
                             phonation=df.phonation.to_numpy()[test_idx],
                             pid=pids[test_idx]))

# Protocol 1: within-subject
# The 3 sessions of each emotion are sorted in time; fold k tests the k-th session of every emotion
sess_rank = df.groupby(["pid", "emotion"])["session"].rank(method="dense").astype(int).to_numpy()
print("\n== 1) within-subject (one session per emotion held out, 3 folds) ==")
for name, mk in MODELS.items():
    outs = []
    for p in C.PIDS:
        for k in (1, 2, 3):
            tr = np.where((pids == p) & (sess_rank != k))[0]
            te = np.where((pids == p) & (sess_rank == k))[0]
            if len(te) == 0:
                continue
            m = mk().fit(X[tr], yi[tr])
            outs.append(collect(name, "within", te, CLASSES[m.predict(X[te])]))
    C.report_by_phonation(f"{name} within", pd.concat(outs), summary,
                          dict(task=TASK, model=name, protocol="within"))

# Protocol 2: LOSO
print("\n== 2) LOSO (10 folds) ==")
for name, mk in MODELS.items():
    outs, probas = [], []
    for p in C.PIDS:
        tr, te = np.where(pids != p)[0], np.where(pids == p)[0]
        m = mk().fit(X[tr], yi[tr])
        outs.append(collect(name, "loso", te, CLASSES[m.predict(X[te])]))
        if name == "SVM":  # calibrated SVM probabilities for late fusion
            cal = CalibratedClassifierCV(MODELS["SVM"](), cv=5, ensemble=False).fit(X[tr], yi[tr])
            pr = pd.DataFrame(cal.predict_proba(X[te]), columns=[f"p_{c}" for c in CLASSES[cal.classes_]])
            pr.insert(0, "tag", df.tag.to_numpy()[te])
            probas.append(pr)
    res = pd.concat(outs)
    C.report_by_phonation(f"{name} LOSO", res, summary, dict(task=TASK, model=name, protocol="loso"))
    res.to_csv(os.path.join(C.RES_DIR, f"emg_{TASK}_{name}_loso_pred.csv"), index=False)
    if probas:
        pd.concat(probas).to_csv(os.path.join(C.RES_DIR, f"emg_{TASK}_proba.csv"), index=False)

# Protocol 3: cross-phonation
print("\n== 3) cross-phonation (SVM, LOSO; rows = train, columns = test, UAR) ==")
ph = df.phonation.to_numpy()
mat = pd.DataFrame(index=C.PHONATIONS, columns=C.PHONATIONS, dtype=float)
for a in C.PHONATIONS:
    for b in C.PHONATIONS:
        yt, yp = [], []
        for p in C.PIDS:
            tr = np.where((pids != p) & (ph == a))[0]
            te = np.where((pids == p) & (ph == b))[0]
            m = MODELS["SVM"]().fit(X[tr], yi[tr])
            yt += list(y[te]); yp += list(CLASSES[m.predict(X[te])])
        mat.loc[a, b] = C.metrics(yt, yp)["UAR"]
        summary.append(dict(name=f"SVM xphon {a}->{b}", phonation=b, task=TASK, model="SVM",
                            protocol=f"xphon_train_{a}", **C.metrics(yt, yp)))
print(mat.round(3).to_string())

# Protocol 4: cross-lingual
print("\n== 4) cross-lingual (SVM) ==")
lang = df.lang.to_numpy()
for a, b in (("ZH", "EN"), ("EN", "ZH")):
    tr, te = np.where(lang == a)[0], np.where(lang == b)[0]
    m = MODELS["SVM"]().fit(X[tr], yi[tr])
    C.report_by_phonation(f"SVM {a}->{b}", collect("SVM", "xlang", te, CLASSES[m.predict(X[te])]), summary,
                          dict(task=TASK, model="SVM", protocol=f"xlang_{a}->{b}"))

out = os.path.join(C.RES_DIR, f"emg_{TASK}_summary.csv")
pd.DataFrame(summary).to_csv(out, index=False)
print(f"\nsaved: {out}  ({time.time()-t0:.0f} s)")
