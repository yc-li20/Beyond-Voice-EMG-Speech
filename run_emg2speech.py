# sEMG-to-speech conversion.
# Settings (--setting=):
#   loso: leave one speaker out
#   seen: seen speakers, unseen sessions (3 folds; fold k holds out the k-th emotion session group
#         and the k-th command session of every speaker)
# Targets:
#   a) normal utterances with reliable alignment (session peak >= 0.2): 100-dim 24 kHz log-mel of the aligned audio (Vocos)
#   b) whispered and silent utterances: the normal recording of the same sentence by the same speaker,
#      warped to the sEMG time axis by DTW every 10 epochs after 40 warm-up epochs (Gaddy and Klein, 2020)
#   c) auxiliary character CTC loss on all utterances
# Model: 3 conv layers (8000 samples -> 400 frames) + 4-layer Transformer; mel head (376 frames) and CTC head
# Evaluation on test utterances:
#   a) LSD on normal utterances; baseline: mean training spectrum
#   b) Qwen3-ASR on the synthesised speech: closed-set accuracy (5 or 10 candidates) and CER/WER
#   c) DTW template matching against real normal mels of the same speaker from other sessions
#   d) upper bound: real mel resynthesised by the vocoder
# Usage: python run_emg2speech.py --setting=seen|loso [--smoke]   (environment: env_qwen3asr)
# Output: WORK/segments/emg2speech_{setting}/*.wav, WORK/results/emg2speech_{setting}_{utt,summary}.csv
import os, sys, numpy as np, pandas as pd, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F, torchaudio
from vocos import Vocos
import common as C

SET = dict(a.split("=", 1) for a in sys.argv[1:] if a.startswith("--setting=")).get("--setting", "seen")
torch.manual_seed(0); np.random.seed(0)
DEV = "cuda"
EPOCHS, WARM, REALIGN, BS, LR, W_CTC = (12, 4, 4, 32, 3e-4, 0.3) if C.SMOKE else (160, 40, 10, 32, 3e-4, 0.3)
SR_V, T_MEL, T_ENC = 24000, 376, 400
TAG = f"{SET}{C.SUF}"
OUT_W = os.path.join(C.SEG_DIR, f"emg2speech_{TAG}"); os.makedirs(OUT_W, exist_ok=True)
OUT_G = os.path.join(C.SEG_DIR, f"emg2speech_gt{C.SUF}"); os.makedirs(OUT_G, exist_ok=True)

# Data
z = np.load(os.path.join(C.CACHE_DIR, "emg_raw2k.npz"))
tags, codes, lag, peak = z["tag"], z["code"], z["lag_ms"], z["peak"]
lab = C.load_labels().loc[tags]
assert (lab.phonation.values == np.array([C.PHO_CODE[c[1]] for c in codes])).mean() > 0.99
pids, pho, sess = lab.pid.to_numpy(), lab.phonation.to_numpy(), lab.session.to_numpy()
text, lang, task = lab.text.to_numpy(), lab.lang.to_numpy(), lab.task.to_numpy()
emo = np.array([c[0] for c in codes]); sent = np.array([c[2] for c in codes])
N = len(tags)
X = z["emg"].astype(np.float32)
for p in np.unique(pids):
    m = pids == p; X[m] = (X[m] - X[m].mean((0, 1))) / (X[m].std((0, 1)) + 1e-6)
X = torch.from_numpy(X).permute(0, 2, 1)
keep = np.ones(N, bool)
if C.SMOKE: keep &= np.isin(pids, C.SMOKE_PIDS)

# Character set for CTC
def chars(t, l): return list(t) if l == "ZH" else list(t.lower())
VOC = sorted({ch for t, l in zip(text, lang) for ch in chars(t, l)}); V = {c: i + 1 for i, c in enumerate(VOC)}
LBL = [torch.tensor([V[c] for c in chars(t, l)]) for t, l in zip(text, lang)]

vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
def target_mel(i):
    w, sr = sf.read(os.path.join(C.SEG_DIR, "audio", tags[i] + ".wav"), dtype="float32")
    w = torchaudio.functional.resample(torch.from_numpy(w), sr, SR_V)
    s = int(round((1.0 + lag[i] / 1000) * SR_V)); n = 4 * SR_V
    seg = torch.zeros(n); a, b = max(s, 0), min(s + n, len(w))
    if b > a: seg[a - s:b - s] = w[a:b]
    with torch.no_grad(): return vocos.feature_extractor(seg[None].to(DEV))[0].cpu()
GOOD = keep & (pho == "Normal") & (peak >= 0.2)
MEL = {i: target_mel(i) for i in np.where(GOOD)[0]}
print(f"[{SET}] aligned normal utterances {len(MEL)}, characters {len(VOC)}  [{C.elapsed()}]", flush=True)

# Batched DTW on GPU (anti-diagonal recursion)
def dtw_cost_matrix(a, b):  # a (B,n,F), b (B,m,F) -> L1 frame distances (B,n,m)
    return torch.cdist(a, b, p=1) / a.size(-1)
def dtw(Cm, path=False):
    B, n, m = Cm.shape; INF = 1e9
    D = torch.full((B, n + 1, m + 1), INF, device=Cm.device); D[:, 0, 0] = 0
    for d in range(2, n + m + 1):
        i = torch.arange(max(1, d - m), min(n, d - 1) + 1, device=Cm.device); j = d - i
        best = torch.minimum(torch.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
        D[:, i, j] = Cm[:, i - 1, j - 1] + best
    cost = D[:, n, m] / (n + m)
    if not path: return cost
    Dn = D.cpu().numpy(); paths = []
    for k in range(B):
        i, j, p = n, m, []
        while i > 0 and j > 0:
            p.append((i - 1, j - 1))
            c = [Dn[k, i - 1, j - 1], Dn[k, i - 1, j], Dn[k, i, j - 1]]; s = int(np.argmin(c))
            i, j = (i - 1, j - 1) if s == 0 else ((i - 1, j) if s == 1 else (i, j - 1))
        paths.append(p[::-1])
    return cost, paths
def warp(target, p, n):  # warp target (F,m) to n frames along the path
    out = torch.zeros(target.size(0), n); cnt = torch.zeros(n)
    for a, b in p: out[:, a] += target[:, b]; cnt[a] += 1
    return out / cnt.clamp(min=1)

# Model
class EMG2Speech(nn.Module):
    def __init__(s, cin=15, d=256, nl=4, out=100, nv=len(VOC) + 1):
        super().__init__()
        blk = lambda i, o, k, st: nn.Sequential(nn.Conv1d(i, o, k, st, padding=k // 2), nn.GroupNorm(8, o), nn.GELU())
        s.conv = nn.Sequential(blk(cin, 128, 7, 2), blk(128, 256, 5, 2), blk(256, d, 5, 5))
        s.pos = nn.Parameter(torch.zeros(1, T_ENC, d))
        s.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 1024, 0.2, batch_first=True, norm_first=True), nl)
        s.mel, s.ctc = nn.Linear(d, out), nn.Linear(d, nv)
    def forward(s, x):
        h = s.tf(s.conv(x).transpose(1, 2) + s.pos)
        mel = F.interpolate(s.mel(h).transpose(1, 2), size=T_MEL, mode="linear", align_corners=False)
        return mel, s.ctc(h).log_softmax(-1)
def augment(x):
    x = x * torch.empty(x.size(0), x.size(1), 1, device=x.device).uniform_(0.8, 1.2)
    x = x * (torch.rand(x.size(0), x.size(1), 1, device=x.device) > 0.1)
    return x + 0.05 * torch.randn_like(x)

def train(tr):
    # Normal utterances have direct targets; whispered/silent ones use DTW targets from normal training utterances
    direct = [i for i in tr if i in MEL]
    src = {}
    for i in tr:
        if pho[i] == "Normal": continue
        cand = [j for j in direct if pids[j] == pids[i] and task[j] == task[i] and sent[j] == sent[i] and emo[j] == emo[i]]
        if cand: src[i] = cand
    print(f"    train: normal {len(direct)}, whispered/silent (DTW) {len(src)}, CTC {len(tr)}", flush=True)
    net = EMG2Speech().to(DEV); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * int(np.ceil(len(tr) / BS)))
    warped = {}
    for ep in range(EPOCHS):
        if ep >= WARM and (ep - WARM) % REALIGN == 0 and src:  # realign
            net.eval(); ids = list(src)
            with torch.no_grad():
                for k in range(0, len(ids), 64):
                    b = ids[k:k + 64]; ref = [src[i][np.random.randint(len(src[i]))] for i in b]
                    pred, _ = net(X[b].to(DEV)); tgt = torch.stack([MEL[j] for j in ref]).to(DEV)
                    _, paths = dtw(dtw_cost_matrix(pred.transpose(1, 2), tgt.transpose(1, 2)), path=True)
                    for i, j, p in zip(b, ref, paths): warped[i] = warp(MEL[j], p, T_MEL)
            net.train()
        pool = np.array(direct + list(warped) + [i for i in tr if i not in MEL and i not in warped])
        perm = np.random.permutation(pool); tl = [0, 0]
        for k in range(0, len(perm), BS):
            b = perm[k:k + BS]
            mel, lp = net(augment(X[b].to(DEV)))
            has = [n for n, i in enumerate(b) if i in MEL or i in warped]
            lm = F.l1_loss(mel[has], torch.stack([MEL[i] if i in MEL else warped[i] for i in b[has]]).to(DEV)) if has else 0
            tg = [LBL[i] for i in b]
            lc = F.ctc_loss(lp.transpose(0, 1), torch.cat(tg).to(DEV), torch.full((len(b),), T_ENC, dtype=torch.long),
                            torch.tensor([len(t) for t in tg]), zero_infinity=True)
            loss = lm + W_CTC * lc; opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            tl[0] += float(lm) * len(b); tl[1] += lc.item() * len(b)
        if ep % 20 == 0 or ep == EPOCHS - 1:
            print(f"    epoch {ep:3d}  mel L1 {tl[0] / len(perm):.3f}  CTC {tl[1] / len(perm):.3f}  DTW targets {len(warped)}", flush=True)
    return net.eval(), torch.stack([MEL[i] for i in direct]).mean(0)

# Folds
if SET == "loso":
    folds = [(np.where(keep & (pids != p))[0], np.where(keep & (pids == p))[0]) for p in C.test_pids()]
else:
    def grp(s): k = int(s[1:]); return (k - 1) % 3 if k <= 9 else k - 10
    g = np.array([grp(s) for s in sess])
    folds = [(np.where(keep & (g != k))[0], np.where(keep & (g == k))[0]) for k in range(1 if C.SMOKE else 3)]

DB = lambda x: x * (20 / np.log(10))
rows = []; PRED = {}
for f, (tr, te) in enumerate(folds):
    print(f"== fold {f + 1}/{len(folds)}: train {len(tr)}, test {len(te)}  [{C.elapsed()}]", flush=True)
    net, mean_mel = train(tr)
    with torch.no_grad():
        for k in range(0, len(te), 64):
            b = te[k:k + 64]; mel, _ = net(X[b].to(DEV)); mel = mel.cpu()
            wav = torchaudio.functional.resample(vocos.decode(mel.to(DEV)).cpu(), SR_V, 16000).numpy()
            for n, i in enumerate(b):
                sf.write(os.path.join(OUT_W, tags[i] + ".wav"), wav[n], 16000); PRED[i] = mel[n]
                r = dict(tag=tags[i], fold=f)
                if i in MEL:
                    r["lsd"] = DB(mel[n] - MEL[i]).pow(2).mean(0).sqrt().mean().item()
                    r["lsd_mean"] = DB(mean_mel - MEL[i]).pow(2).mean(0).sqrt().mean().item()
                    g_ = os.path.join(OUT_G, tags[i] + ".wav")
                    if not os.path.exists(g_):
                        sf.write(g_, torchaudio.functional.resample(vocos.decode(MEL[i][None].to(DEV)).cpu(), SR_V, 16000).numpy()[0], 16000)
                rows.append(r)
    del net; torch.cuda.empty_cache()
M = pd.DataFrame(rows).set_index("tag")
print(f"\n[{SET}] LSD on normal test utterances (dB): model {M.lsd.mean():.2f}, mean spectrum {M.lsd_mean.mean():.2f}", flush=True)

# DTW template matching
def template_match(mel, i):
    refs = [j for j in MEL if pids[j] == pids[i] and task[j] == task[i] and sess[j] != sess[i]]
    if not refs: return np.nan
    cost = dtw(dtw_cost_matrix(mel[None].expand(len(refs), -1, -1).transpose(1, 2).to(DEV),
                               torch.stack([MEL[j] for j in refs]).transpose(1, 2).to(DEV))).cpu().numpy()
    best = {}
    for j, c in zip(refs, cost): best[sent[j]] = min(best.get(sent[j], 1e9), c)
    return float(min(best, key=best.get) == sent[i])
M["template_correct"] = pd.Series({tags[i]: template_match(m, i) for i, m in PRED.items()})
M["template_correct_gt"] = pd.Series({tags[i]: template_match(MEL[i], i) for i in PRED if i in MEL})
print(f"DTW template matching done  [{C.elapsed()}]", flush=True)

# b) ASR
del vocos; torch.cuda.empty_cache()
from qwen_asr import Qwen3ASRModel
asr = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0",
                                    max_inference_batch_size=32, max_new_tokens=64)
LG = {"ZH": "Chinese", "EN": "English"}
res = []
for src_, d in (("EMG->speech", OUT_W), ("resynthesis (upper bound)", OUT_G)):
    its = [t for t in M.index if os.path.exists(os.path.join(d, t + ".wav")) and (src_ == "EMG->speech" or not np.isnan(M.loc[t, "lsd"]))]
    for k in range(0, len(its), 64):
        ch = its[k:k + 64]; rr = lab.loc[ch]
        out = asr.transcribe(audio=[os.path.join(d, t + ".wav") for t in ch], language=[LG[l] for l in rr.lang])
        for t, (_, r), o in zip(ch, rr.iterrows(), out):
            cands = list(C.TEXT[(r.lang, r.task)].values()); errs = [C.asr_error(c, o.text, r.lang)[0] for c in cands]
            res.append(dict(source=src_, tag=t, pid=r.pid, lang=r.lang, task=r.task, phonation=r.phonation, hyp=o.text,
                            err=C.asr_error(r.text, o.text, r.lang)[0], asr_correct=cands[int(np.argmin(errs))] == r.text))
R = pd.DataFrame(res).join(M, on="tag")
gt = R.source != "EMG->speech"
R.loc[gt, "template_correct"] = R.loc[gt, "template_correct_gt"]; R.loc[gt, ["lsd", "lsd_mean"]] = np.nan
R = R.drop(columns="template_correct_gt")
R.to_csv(os.path.join(C.RES_DIR, f"emg2speech_{TAG}_utt.csv"), index=False)
S = R.groupby(["source", "task", "phonation"]).agg(n=("tag", "size"), asr_closed_set=("asr_correct", "mean"),
        template_closed_set=("template_correct", "mean"), cer_wer=("err", "mean"), lsd=("lsd", "mean")).reset_index()
for c in ("asr_closed_set", "template_closed_set", "cer_wer"): S[c] *= 100
S.insert(0, "setting", SET); S.to_csv(os.path.join(C.RES_DIR, f"emg2speech_{TAG}_summary.csv"), index=False)
print(f"\n== [{SET}] results (closed-set accuracy %, chance 20 for emotion and 10 for command; CER/WER %; LSD dB) ==")
print(S.round(1).to_string(index=False))
print(f"\ndone  [{C.elapsed()}]")
