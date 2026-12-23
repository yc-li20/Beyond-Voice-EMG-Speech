# Speech-to-sEMG envelope prediction, LOSO.
# Input: aligned 4 s audio (16 kHz) -> 80-dim log-mel at 100 fps (400 frames)
# Target: 15-channel log-RMS envelope (20 Hz high-pass, 10 ms frames, 400 x 15), z-scored per speaker and channel
# Only reliably aligned utterances (session peak >= 0.2); trained on normal speech, tested on normal and whispered
# Model: 2 conv layers + 4-layer Transformer, MSE loss
# Metric: Pearson r per utterance and channel, averaged. Baselines:
#   a) mean template: frame-wise mean of all training targets (utterance timing only)
#   b) loudness regression: linear regression on audio log energy with lags up to +-200 ms
# Usage: python run_speech2emg.py [--smoke]   (environment: env_qwen3asr)
# Output: WORK/results/speech2emg_{utt,summary,channel}.csv
import os, numpy as np, pandas as pd, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F, torchaudio
from scipy.signal import butter, sosfiltfilt
import common as C

torch.manual_seed(0); np.random.seed(0)
DEV = "cuda"
EPOCHS, BS, LR, T = (3 if C.SMOKE else 150), 32, 3e-4, 400
z = np.load(os.path.join(C.CACHE_DIR, "emg_raw2k.npz"))
tags, codes, lag, peak = z["tag"], z["code"], z["lag_ms"], z["peak"]
lab = C.load_labels().loc[tags]
pids, pho = lab.pid.to_numpy(), lab.phonation.to_numpy()
use = np.isin(pho, ["Normal", "Whispered"]) & (peak >= 0.2)
if C.SMOKE: use &= np.isin(pids, C.SMOKE_PIDS)
idx_all = np.where(use)[0]

# Target: sEMG log-RMS envelope
sos = butter(4, 20, "hp", fs=2000, output="sos")
E = sosfiltfilt(sos, z["emg"][idx_all].astype(np.float32), axis=1)
E = np.log(np.sqrt((E.reshape(len(idx_all), T, 20, 15) ** 2).mean(2)) + 1e-3).astype(np.float32)  # (n, 400, 15)
for p in np.unique(pids[idx_all]):
    m = pids[idx_all] == p; E[m] = (E[m] - E[m].mean((0, 1))) / (E[m].std((0, 1)) + 1e-6)
# Input: aligned audio log-mel
melf = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=80)
def audio_feat(i):
    w, sr = sf.read(os.path.join(C.SEG_DIR, "audio", tags[i] + ".wav"), dtype="float32")
    s = int(round((1.0 + lag[i] / 1000) * sr)); n = 4 * sr
    seg = np.zeros(n, np.float32); a, b = max(s, 0), min(s + n, len(w))
    if b > a: seg[a - s:b - s] = w[a:b]
    m = torch.log(melf(torch.from_numpy(seg)) + 1e-6)[:, :T]
    return m.T.numpy(), np.log(np.sqrt((seg.reshape(T, 160) ** 2).mean(1)) + 1e-6)
A, EN = map(np.stack, zip(*[audio_feat(i) for i in idx_all]))  # (n,400,80), (n,400)
for p in np.unique(pids[idx_all]):
    m = pids[idx_all] == p; A[m] = (A[m] - A[m].mean((0, 1))) / (A[m].std((0, 1)) + 1e-6)
print(f"{len(idx_all)} utterances (normal + whispered, reliably aligned)  [{C.elapsed()}]", flush=True)

class Net(nn.Module):
    def __init__(s, cin=80, d=256, nl=4, out=15):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv1d(cin, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, 5, padding=2), nn.GELU())
        s.pos = nn.Parameter(torch.zeros(1, T, d))
        s.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 1024, 0.2, batch_first=True, norm_first=True), nl)
        s.out = nn.Linear(d, out)
    def forward(s, x):
        h = s.conv(x.transpose(1, 2)).transpose(1, 2)
        return s.out(s.tf(h + s.pos))

def pearson(a, b):  # (T, C) -> r per channel
    a = a - a.mean(0); b = b - b.mean(0)
    return (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-9)

def lagged(en, L=20):  # loudness with lags up to +-200 ms
    return np.stack([np.roll(en, s, axis=-1) for s in range(-L, L + 1, 5)], -1)

rows = []; P_ = pids[idx_all]; H = pho[idx_all]
for p in C.test_pids() or sorted(np.unique(P_)):
    tr = np.where((P_ != p) & (H == "Normal"))[0]; te = np.where(P_ == p)[0]
    if len(te) == 0: continue
    print(f"== test {p}: {len(tr)} training utterances  [{C.elapsed()}]", flush=True)
    net = Net().to(DEV); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * int(np.ceil(len(tr) / BS)))
    Xa, Ye = torch.from_numpy(A), torch.from_numpy(E)
    for ep in range(EPOCHS):
        perm = np.random.permutation(tr); tot = 0
        for k in range(0, len(perm), BS):
            b = perm[k:k + BS]; x = Xa[b].to(DEV); x = x + 0.1 * torch.randn_like(x)
            loss = F.mse_loss(net(x), Ye[b].to(DEV)); opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item() * len(b)
        if ep % 25 == 0 or ep == EPOCHS - 1: print(f"    epoch {ep:3d}  MSE {tot / len(tr):.3f}", flush=True)
    net.eval()
    with torch.no_grad(): pred = net(Xa[te].to(DEV)).cpu().numpy()
    tmpl = E[tr].mean(0)
    Lx = lagged(EN[tr]).reshape(-1, 9); Ly = E[tr].reshape(-1, 15)
    Lx1 = np.c_[Lx, np.ones(len(Lx))]; W = np.linalg.lstsq(Lx1, Ly, rcond=None)[0]
    for j, i in enumerate(te):
        lr_ = np.c_[lagged(EN[i]), np.ones(T)] @ W
        for name, pr in (("model", pred[j]), ("mean_template", tmpl), ("loudness_regression", lr_)):
            r = pearson(pr, E[i])
            rows.append(dict(tag=tags[idx_all[i]], pid=p, phonation=H[i], system=name, r=float(np.nanmean(r)),
                             **{f"r_ch{c + 1:02d}": float(r[c]) for c in range(15)}))
    del net; torch.cuda.empty_cache()
D = pd.DataFrame(rows); D.to_csv(os.path.join(C.RES_DIR, f"speech2emg_utt{C.SUF}.csv"), index=False)
S = D.groupby(["system", "phonation"]).r.mean().unstack().round(3)
S.to_csv(os.path.join(C.RES_DIR, f"speech2emg_summary{C.SUF}.csv"))
print("\n== Pearson r between predicted and real envelopes (test speakers) ==")
print(S.to_string())
spk = D[D.phonation == "Normal"].groupby(["pid", "system"]).r.mean().unstack()
from scipy import stats
for b in ("mean_template", "loudness_regression"):
    print(f"model vs {b} (normal, speaker-level Wilcoxon): better for {int((spk.model > spk[b]).sum())}/10, p = {stats.wilcoxon(spk.model, spk[b]).pvalue:.4f}")
ch = D[(D.system == "model") & (D.phonation == "Normal")][[f"r_ch{c:02d}" for c in range(1, 16)]].mean().round(3)
ch.to_csv(os.path.join(C.RES_DIR, f"speech2emg_channel{C.SUF}.csv"))
print("\nper-channel r (model, normal):", ch.to_dict())
print(f"\ndone  [{C.elapsed()}]")
