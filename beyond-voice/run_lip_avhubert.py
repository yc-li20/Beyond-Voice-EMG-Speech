# AV-HuBERT lip reading (LRS3 + VoxCeleb2), all phonation modes.
# Runs both tasks:
#   (1) visual features + SVM (LOSO) for 2 checkpoints x 2 crop scales
#       pre = large_vox_iter5 (self-supervised pretraining)
#       vsr = self_large_vox_433h (fine-tuned for English VSR on 433 h of LRS3)
#       s100 = box from crop_mouth.py (0.65 x face width)
#       s070 = same centre, 0.7 x size (closer to the AV-HuBERT mouth ROI)
#   (2) zero-shot English VSR (P06-P10) with the vsr checkpoint: WER, and closed-set accuracy
#       after mapping each output to the closest candidate sentence
#   (3) --av: audio-visual features (av_pre_s100) and audio-only features (a_pre) from the pretrained
#       checkpoint; silent utterances use the recorded near-silent audio. Output lip_avhubert_av_summary.csv
# Usage: python run_lip_avhubert.py [--av] [--smoke]
# Environment: envs/env_avhubert.sh. Requires segment_av.py, crop_mouth.py and make_labels.py.
# Output: WORK/results/lip_avhubert_summary.csv, lip_avhubert_zeroshot.csv,
#         lip_avhubert_zeroshot_summary.csv, lip_avhubert_{task}_{ckpt}_{crop}_pred.csv
import os, re, sys, argparse, warnings, logging, difflib
import numpy as np, pandas as pd, cv2, torch
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import common as C
warnings.filterwarnings("ignore")
logging.getLogger("fairseq").setLevel(logging.WARNING)

CKPT = {"pre": os.path.join(C.AVHUBERT_ROOT, "ckpt", "large_vox_iter5.pt"),
        "vsr": os.path.join(C.AVHUBERT_ROOT, "ckpt", "self_large_vox_433h.pt")}
SCALES = {"s100": 1.0, "s070": 0.7}
AV = "--av" in sys.argv
if AV:
    SCALES = {"s100": 1.0}
MEAN, STD, FPS = 0.421, 0.165, 25.0  # normalisation and frame rate used in AV-HuBERT training
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device {DEV}; torch {torch.__version__}", flush=True)

# Load AV-HuBERT
sys.path.insert(0, os.path.join(C.AVHUBERT_ROOT, "fairseq"))
from fairseq import checkpoint_utils, utils as fu
from fairseq.data import Dictionary
from fairseq.dataclass.configs import GenerationConfig
from fairseq.tasks import TASK_REGISTRY
_argv = sys.argv; sys.argv = _argv + ["_"]  # avhubert switches to relative imports when argv is empty
fu.import_user_module(argparse.Namespace(user_dir=os.path.join(C.AVHUBERT_ROOT, "avhubert")))
sys.argv = _argv

# The checkpoints point to dictionary files (dict.*.txt) on the authors' machines.
# The pretraining cluster dictionary is only needed for the loss; the decoding dictionary comes from task_state.
_T = TASK_REGISTRY["av_hubert_pretraining"]
_orig_load = _T.load_dictionaries
VOCAB = {}  # vocabulary sizes read from weight shapes: km = clusters, tgt = decoder
def _dummy(n):
    d = Dictionary()
    while len(d) < n:
        d.add_symbol(f"<dummy{len(d)}>")
    return d
def _safe_load(self):
    label_dir = self.cfg.data if self.cfg.label_dir is None else self.cfg.label_dir
    paths = [f"{label_dir}/dict.{l}.txt" for l in self.cfg.labels]
    if all(os.path.exists(p) for p in paths):
        return _orig_load(self)
    if not self.cfg.fine_tuning:  # pretraining dictionary, only to match weight shapes
        return [_dummy(VOCAB["km"]) if (len(paths) == 1 and VOCAB.get("km")) else None for _ in paths]
    print("  no decoding dictionary in checkpoint; features only", flush=True)
    VOCAB["dummy_tgt"] = True
    return _dummy(VOCAB.get("tgt") or 1000)
_T.load_dictionaries = _safe_load

def load_model(ck):
    if not os.path.exists(ck):
        raise FileNotFoundError(f"checkpoint {ck} not found; run envs/env_avhubert.sh first")
    st = torch.load(ck, map_location="cpu")
    sd = st["model"]
    VOCAB["km"] = sd["label_embs_concat"].shape[0] if "label_embs_concat" in sd else None
    VOCAB["tgt"] = sd["decoder.embed_tokens.weight"].shape[0] if "decoder.embed_tokens.weight" in sd else None
    print(f"  {os.path.basename(ck)}: task_state keys {list((st.get('task_state') or {}).keys())}", flush=True)
    del st, sd
    try:
        models, cfg, task = checkpoint_utils.load_model_ensemble_and_task([ck])
    except RuntimeError as e:
        print(f"  strict loading failed, using strict=False: {str(e)[:300]}", flush=True)
        models, cfg, task = checkpoint_utils.load_model_ensemble_and_task([ck], strict=False)
    return models[0].to(DEV).eval(), task

pre, pre_task = load_model(CKPT["pre"])
if AV:
    ENC, CAN_DECODE = {"pre": pre}, False
    NORM_AUDIO = bool(getattr(pre_task.cfg, "normalize", True))
    print(f"audio-visual mode: per-frame layer norm on audio = {NORM_AUDIO}", flush=True)
else:
    vsr, vsr_task = load_model(CKPT["vsr"])
    ENC = {"pre": pre, "vsr": vsr.encoder.w2v_model}
    CAN_DECODE = not VOCAB.get("dummy_tgt", False)
    if CAN_DECODE:
        TD = vsr_task.target_dictionary
        GEN = vsr_task.build_generator([vsr], GenerationConfig(beam=5, max_len_b=30))  # sentences have at most 6 words; the cap prevents loops on silence
print(f"model loaded (zero-shot decoding: {'on' if CAN_DECODE else 'off'})  [{C.elapsed()}]", flush=True)

# Mouth ROI: re-crop the 5 s video with the fixed box
boxes = pd.read_csv(os.path.join(C.RES_DIR, "mouth_boxes.csv"), index_col=0)

def read_rois(tag):
    """Return {scale: (1,1,T,88,88) tensor}; boxes are in 720-wide coordinates."""
    b = boxes.loc[tag[:7]]
    cap = cv2.VideoCapture(os.path.join(C.SEG_DIR, "video", tag + ".mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    if len(frames) < 10:
        return None
    idx = np.round(np.arange(0, len(frames), fps / FPS)).astype(int)
    idx = np.minimum(idx, len(frames) - 1)
    H, W = frames[0].shape
    out = {}
    for name, s in SCALES.items():
        side = int(round(b.side * s)); half = side // 2
        x0 = int(np.clip(round(b.cx) - half, 0, max(0, W - side))); y0 = int(np.clip(round(b.cy) - half, 0, max(0, H - side)))
        roi = np.stack([cv2.resize(frames[i][y0:y0 + side, x0:x0 + side], (96, 96), interpolation=cv2.INTER_AREA)
                        for i in idx]).astype(np.float32) / 255.0
        roi = roi[:, 4:92, 4:92]  # centre 88 of 96
        out[name] = torch.from_numpy((roi - MEAN) / STD)[None, None].to(DEV)
    return out

def audio_input(tag, T):
    """As in AV-HuBERT training: 16 kHz -> 26-dim log-fbank at 100 fps -> stack 4 frames (104 dims, 25 fps)
    -> pad or cut to T video frames -> per-frame layer norm. Returns (1, 104, T)."""
    from python_speech_features import logfbank
    from scipy.io import wavfile
    sr, x = wavfile.read(os.path.join(C.SEG_DIR, "audio", tag + ".wav"))
    if x.ndim > 1:
        x = x.mean(1)
    f = logfbank(x, samplerate=sr).astype(np.float32)
    if len(f) % 4:
        f = np.concatenate([f, np.zeros((4 - len(f) % 4, f.shape[1]), np.float32)])
    f = f.reshape(-1, 4 * f.shape[1])
    if len(f) < T:
        f = np.concatenate([f, np.zeros((T - len(f), f.shape[1]), np.float32)])
    f = torch.from_numpy(f[:T])
    if NORM_AUDIO:
        f = torch.nn.functional.layer_norm(f, f.shape[1:])
    return f.T[None].to(DEV)

def decode(v):
    sample = {"net_input": {"source": {"audio": None, "video": v},
                            "padding_mask": torch.zeros(1, v.shape[2], dtype=torch.bool, device=DEV)}}
    hyp = GEN.generate([vsr], sample)[0][0]["tokens"].int().cpu()
    txt = TD.string(hyp, bpe_symbol="sentencepiece", extra_symbols_to_ignore={TD.pad(), TD.bos(), TD.eos()})
    return " ".join(re.sub(r"\{[^}]*\}", " ", txt).split())  # drop noise tokens such as {ns}

def nearest(hyp, lang, task):
    """Map the decoded text to the most similar candidate sentence; empty output counts as wrong."""
    h = C._en_tokens(hyp)
    if not h:
        return "none"
    cands = list(C.TEXT[(lang, task)].values())
    sim = [max(difflib.SequenceMatcher(None, C._en_tokens(v), h).ratio() for v in C.reference_variants(c)) for c in cands]
    return C.CONCEPT[cands[int(np.argmax(sim))]]

# Feature extraction (and English zero-shot decoding)
lab = C.smoke_filter(C.load_labels())
cache = os.path.join(C.CACHE_DIR, f"avhubert{'_av' if AV else ''}_feats{C.SUF}.npz")
zs_csv = os.path.join(C.RES_DIR, f"lip_avhubert_zeroshot{C.SUF}.csv")
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); tags = list(z["tags"])
    FEATS = {k: z[k] for k in z.files if k != "tags"}
    print(f"loading feature cache {cache} ({len(tags)} clips)", flush=True)
else:
    FEATS = {"av_pre_s100": [], "a_pre": []} if AV else {f"{m}_{s}": [] for m in ENC for s in SCALES}
    tags, zs = [], []
    with torch.no_grad():
        for i, (tag, r) in enumerate(lab.iterrows(), 1):
            if not os.path.exists(os.path.join(C.SEG_DIR, "video", tag + ".mp4")) or tag[:7] not in boxes.index:
                continue
            rois = read_rois(tag)
            if rois is None:
                continue
            if AV:
                v = rois["s100"]; a = audio_input(tag, v.shape[2])
                for key, src in (("av_pre_s100", {"video": v, "audio": a}), ("a_pre", {"video": None, "audio": a})):
                    f, _ = pre.extract_finetune(source=src, padding_mask=None, output_layer=None)
                    f = f.squeeze(0).float().cpu().numpy()
                    FEATS[key].append(np.concatenate([f.mean(0), f.std(0)]))
                rois = {}
            for s, v in rois.items():
                for m, enc in ENC.items():
                    f, _ = enc.extract_finetune(source={"video": v, "audio": None}, padding_mask=None, output_layer=None)
                    f = f.squeeze(0).float().cpu().numpy()
                    FEATS[f"{m}_{s}"].append(np.concatenate([f.mean(0), f.std(0)]))
                if CAN_DECODE and r.lang == "EN":
                    hyp = decode(v)
                    zs.append(dict(tag=tag, task=r.task, phonation=r.phonation, scale=s, ref=r.text, hyp=hyp,
                                   wer=C.asr_error(r.text, hyp, "EN")[0], true=r.concept,
                                   pred=nearest(hyp, "EN", r.task)))
            tags.append(tag)
            if i % 100 == 0 or i == len(lab):
                print(f"  {i}/{len(lab)}  [{C.elapsed()}]", flush=True)
    FEATS = {k: np.stack(v) for k, v in FEATS.items()}
    np.savez(cache, tags=np.array(tags), **FEATS)
    if zs:
        pd.DataFrame(zs).to_csv(zs_csv, index=False)

# (2) zero-shot English VSR
if not AV and os.path.exists(zs_csv):
    zs = pd.read_csv(zs_csv)
    rows = []
    for (task, s), g in zs.groupby(["task", "scale"]):
        for ph in ["All"] + C.PHONATIONS:
            h = g if ph == "All" else g[g.phonation == ph]
            if len(h):
                m = C.metrics(h.true, h.pred)
                rows.append(dict(task=task, scale=s, phonation=ph, WER=h.wer.mean(), closed_set_UAR=m["UAR"], N=len(h)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(C.RES_DIR, f"lip_avhubert_zeroshot_summary{C.SUF}.csv"), index=False)
    print("\n== zero-shot English VSR (AV-HuBERT): WER and closed-set accuracy ==")
    print(t.round(3).to_string(index=False))
    print("examples:")
    for _, r in zs[zs.scale == "s070"].head(10).iterrows():
        print(f"  [{r.phonation}] {r.ref}  ->  {r.hyp}")

# (1) features + SVM (LOSO)
meta = lab.loc[tags]
pids = meta.pid.to_numpy()
summary = []
print("\n== AV-HuBERT features + SVM (LOSO) ==")
for task in ("emotion", "command"):
    k = (meta.task == task).to_numpy()
    if k.sum() == 0:
        continue
    y = meta[C.label_col(task)].to_numpy()[k]
    for name, F in FEATS.items():
        X = C.per_subject_zscore(F[k], pids[k])
        preds = []
        for p in C.test_pids():
            tr, te = pids[k] != p, pids[k] == p
            if te.sum() == 0 or len(set(y[tr])) < 2:
                continue
            m = make_pipeline(StandardScaler(), SVC(C=1.0)).fit(X[tr], y[tr])
            preds.append(pd.DataFrame(dict(tag=np.array(tags)[k][te], true=y[te], pred=m.predict(X[te]),
                                           phonation=meta.phonation.to_numpy()[k][te], pid=p)))
        if not preds:
            continue
        res = pd.concat(preds)
        res.to_csv(os.path.join(C.RES_DIR, f"lip_avhubert_{task}_{name}_pred{C.SUF}.csv"), index=False)
        C.report_by_phonation(f"AV-HuBERT {name} ({task})", res, summary,
                              dict(task=task, model=f"AV-HuBERT-{name}", protocol="loso"))
pd.DataFrame(summary).to_csv(os.path.join(C.RES_DIR, f"lip_avhubert{'_av' if AV else ''}_summary{C.SUF}.csv"), index=False)
print(f"\ndone  [{C.elapsed()}]")
