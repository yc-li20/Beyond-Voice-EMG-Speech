# Command recognition under noise: fusion of noisy ASR, AV-HuBERT lips and sEMG (CPU only).
# Inputs: asr_noise.csv (run_noise_asr.py), lipavh_command_proba.csv (run_fusion_avh.py), emg_command_proba.csv (run_emg.py)
# Audio probabilities: 0.9 for the command the transcript maps to and 0.1 shared by the rest; uniform if none.
# Late fusion with nested LOSO weights; silent utterances fuse lips and sEMG only.
# Output: WORK/results/fusion_noise_summary.csv, fusion_noise_wilcoxon.csv
import os, itertools
import numpy as np, pandas as pd
from scipy import stats
import common as C

GRID, EPS = [0, 0.5, 1, 2], 0.1
lab = C.load_labels(); lab = lab[lab.task == "command"]
tags = list(lab.index)
y, pids, ph = lab.concept.to_numpy(), lab.pid.to_numpy(), lab.phonation.to_numpy()
classes = sorted(set(y)); K = len(classes); cidx = {c: i for i, c in enumerate(classes)}
cols = [f"p_{c}" for c in classes]
P = {"EMG": pd.read_csv(os.path.join(C.RES_DIR, "emg_command_proba.csv")).set_index("tag").reindex(tags)[cols].to_numpy(float),
     "Lip": pd.read_csv(os.path.join(C.RES_DIR, f"lipavh_command_proba{C.SUF}.csv")).set_index("tag").reindex(tags)[cols].to_numpy(float)}
asr = pd.read_csv(os.path.join(C.RES_DIR, f"asr_noise{C.SUF}.csv"), dtype={"snr": str})
CONDS = [("none", "clean")] + [(n, s) for n in ("white", "babble") for s in ("20", "10", "5", "0", "-5")]

def audio_P(noise, snr):
    a = asr[(asr.noise == noise) & (asr.snr == snr)].set_index("tag").pred
    M = np.full((len(tags), K), np.nan)
    for i, t in enumerate(tags):
        if t in a.index:
            p = a[t]
            if p in cidx:
                M[i] = EPS / (K - 1); M[i, cidx[p]] = 1 - EPS
            else:
                M[i] = 1.0 / K
    return M

def fast_uar(t, p):
    t, p = np.asarray(t), np.asarray(p)
    return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))

def fuse(Pm, w, idx):
    num = np.zeros((len(idx), K)); den = np.zeros((len(idx), 1))
    for k, wk in w.items():
        if wk == 0:
            continue
        q = Pm[k][idx]; ok = ~np.isnan(q).any(1)
        num[ok] += wk * q[ok]; den[ok] += wk
    pr = np.where(den[:, 0] > 0, np.argmax(num / np.maximum(den, 1e-9), 1), -1)
    return np.array([classes[i] if i >= 0 else "NA" for i in pr], dtype=object)

SYSTEMS = [("Audio",), ("Audio", "Lip"), ("Audio", "EMG"), ("Audio", "Lip", "EMG"), ("Lip",), ("EMG",), ("Lip", "EMG")]
rows, subj = [], {}
for noise, snr in CONDS:
    Pm = dict(P, Audio=audio_P(noise, snr))
    for combo in SYSTEMS:
        if "Audio" not in combo and (noise, snr) != CONDS[0]:
            continue  # systems without audio do not depend on noise
        pred = np.empty(len(tags), dtype=object)
        for p in C.PIDS:
            te, va = np.where(pids == p)[0], np.where(pids != p)[0]
            if len(combo) == 1:
                w = {combo[0]: 1}
            else:
                w = dict(zip(combo, max(((fast_uar(y[va], fuse(Pm, dict(zip(combo, ws)), va)), ws)
                                         for ws in itertools.product(GRID, repeat=len(combo)) if sum(ws) > 0),
                                        key=lambda s: s[0])[1]))
            pred[te] = fuse(Pm, w, te)
        name = " + ".join(combo)
        d = pd.DataFrame(dict(tag=tags, pid=pids, phonation=ph, true=y, pred=pred))
        for phs in (["Normal", "Whispered"], ["Normal"], ["Whispered"], ["Silent"], ["Normal", "Whispered", "Silent"]):
            h = d[d.phonation.isin(phs)]
            rows.append(dict(noise=noise, snr=snr, system=name, phonation="+".join(phs), Acc=100 * fast_uar(h.true, h.pred)))
        nw = d[d.phonation.isin(["Normal", "Whispered"])]
        subj[(noise, snr, name)] = nw.groupby("pid").apply(lambda g: fast_uar(g.true, g.pred), include_groups=False)
    print(f"  {noise} {snr} done  [{C.elapsed()}]", flush=True)

S = pd.DataFrame(rows)
S.to_csv(os.path.join(C.RES_DIR, f"fusion_noise_summary{C.SUF}.csv"), index=False)
W = []
for noise, snr in CONDS:
    a, f = subj[(noise, snr, "Audio")], subj[(noise, snr, "Audio + Lip + EMG")]
    W.append(dict(noise=noise, snr=snr, Acc_audio=100 * a.mean(), Acc_fused=100 * f.mean(),
                  n_better=int((f > a).sum()), n_worse=int((f < a).sum()),
                  p=stats.wilcoxon(f, a).pvalue if np.any(f != a) else 1.0))
W = pd.DataFrame(W)
W.to_csv(os.path.join(C.RES_DIR, f"fusion_noise_wilcoxon{C.SUF}.csv"), index=False)
order = {c: i for i, c in enumerate(CONDS)}
for phs in ("Normal", "Whispered"):
    t = S[S.phonation == phs].pivot_table(index=["noise", "snr"], columns="system", values="Acc")
    t = t.loc[sorted(t.index, key=lambda c: order.get(c, 99))]
    print(f"\n== command accuracy % ({phs}; rows = noise / SNR dB) ==")
    print(t[[" + ".join(c) for c in SYSTEMS if "Audio" in c]].round(1).to_string())
const = S[(S.noise == "none") & S.system.isin(["Lip", "EMG", "Lip + EMG"])]
print("\nSystems without audio (noise independent):")
print(const.pivot_table(index="system", columns="phonation", values="Acc").round(1).to_string())
print("\nAudio + lips + sEMG vs audio only (normal + whispered, speaker-level Wilcoxon):")
print(W.round(4).to_string(index=False))
print(f"\ndone  [{C.elapsed()}]")
