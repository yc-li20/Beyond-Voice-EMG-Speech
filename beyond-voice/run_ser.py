# Speech emotion recognition on normal and whispered speech, reported overall and per mode:
#   1) emotion2vec zero-shot: 9 emotion classes merged into positive / negative / neutral
#   2) emotion2vec utterance embeddings + SVM (LOSO)
#   3) openSMILE eGeMAPS (88) + SVM (LOSO)
# Usage: python run_ser.py [--smoke]
# Output: WORK/results/ser_summary.csv, audio_emotion_proba.csv (for fusion)
import os, warnings
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
import common as C
warnings.filterwarnings("ignore")

items = C.audio_items(task="emotion")
tags = [t for t, _, _ in items]
meta = pd.DataFrame([dict(tag=t, pid=r.pid, phonation=r.phonation, true=r.emotion) for t, _, r in items])
print(f"{len(items)} emotion utterances with audio")
summary = []

# emotion2vec: zero-shot and utterance embeddings
MAP9 = {"happy": "Positive", "surprised": "Positive",
        "angry": "Negative", "sad": "Negative", "disgusted": "Negative", "fearful": "Negative",
        "neutral": "Neutral", "other": "Neutral", "unknown": "Neutral", "<unk>": "Neutral"}
cache_e2v = os.path.join(C.CACHE_DIR, f"emotion2vec_emotion{C.SUF}.npz")
if os.path.exists(cache_e2v):
    z = np.load(cache_e2v, allow_pickle=True); E, P3 = z["E"], z["P3"]
else:
    from funasr import AutoModel
    m = AutoModel(model=C.ms_model("iic/emotion2vec_plus_large"), disable_update=True)
    E, P3 = [], []
    for i, (t, wav, r) in enumerate(items, 1):
        o = m.generate(wav, granularity="utterance", extract_embedding=True)[0]
        E.append(np.asarray(o["feats"]).reshape(-1))
        p = dict.fromkeys(C.EMOTIONS, 0.0)
        for lab, sc in zip(o["labels"], o["scores"]):
            p[MAP9.get(lab.split("/")[-1].strip().lower(), "Neutral")] += float(sc)
        P3.append([p[c] for c in C.EMOTIONS])
        if i % 300 == 0:
            print(f"  emotion2vec {i}/{len(items)}", flush=True)
    E, P3 = np.stack(E), np.array(P3)
    np.savez(cache_e2v, E=E, P3=P3)

print("\n== 1) emotion2vec zero-shot ==")
zs = meta.assign(pred=[C.EMOTIONS[i] for i in P3.argmax(1)])
C.report_by_phonation("emotion2vec zero-shot", zs, summary, dict(model="emotion2vec-zeroshot"))

def loso_svm(X, name, save_proba=None):
    X = C.per_subject_zscore(X, meta.pid.to_numpy())
    y, pids = meta.true.to_numpy(), meta.pid.to_numpy()
    preds, probas = [], []
    for p in C.test_pids():
        tr, te = pids != p, pids == p
        if te.sum() == 0:
            continue
        clf = CalibratedClassifierCV(make_pipeline(StandardScaler(), SVC(C=1.0)), cv=5, ensemble=False)
        clf.fit(X[tr], y[tr])
        preds.append(meta[te].assign(pred=clf.predict(X[te])))
        pr = pd.DataFrame(clf.predict_proba(X[te]), columns=[f"p_{c}" for c in clf.classes_])
        pr.insert(0, "tag", meta.tag[te].to_numpy()); probas.append(pr)
    res = pd.concat(preds)
    C.report_by_phonation(name, res, summary, dict(model=name))
    if save_proba:
        pd.concat(probas).to_csv(os.path.join(C.RES_DIR, save_proba), index=False)

print("\n== 2) emotion2vec embeddings + SVM (LOSO) ==")
loso_svm(E, "emotion2vec+SVM", save_proba=f"audio_emotion_proba{C.SUF}.csv")

# openSMILE
print("\n== 3) openSMILE eGeMAPS + SVM（LOSO）==")
cache_os = os.path.join(C.CACHE_DIR, f"opensmile_emotion{C.SUF}.npy")
if os.path.exists(cache_os):
    O = np.load(cache_os)
else:
    import opensmile
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    O = np.stack([smile.process_file(w).to_numpy()[0] for _, w, _ in items])
    np.save(cache_os, O)
loso_svm(np.nan_to_num(O), "openSMILE+SVM")

out = os.path.join(C.RES_DIR, f"ser_summary{C.SUF}.csv")
pd.DataFrame(summary).to_csv(out, index=False)
print("\nsaved:", out, "| fusion probabilities: audio_emotion_proba.csv")
