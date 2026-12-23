# Shared paths, label definitions and sEMG loading.
import os, sys, glob, time, re as _re
import numpy as np
import pandas as pd

ROOT = os.path.expanduser(os.environ.get("EMG_ROOT", "~/data/EMG_data"))  # root of the corpus (contains EMG/ and Video/)
WORK = os.path.expanduser(os.environ.get("EMG_WORK", "~/EMG_work"))  # segments, labels, caches and results
# Only needed for run_lip_avhubert.py
AVHUBERT_ROOT = os.path.expanduser(os.environ.get("AVHUBERT_ROOT", "~/av_hubert"))  # clone of facebookresearch/av_hubert
AVHUBERT_CKPT = os.path.join(AVHUBERT_ROOT, "ckpt/base_lrs3_iter5.pt")  # pretrained checkpoint
MS_CACHE = os.environ.get("MODELSCOPE_CACHE", os.path.join(WORK, "modelscope_cache"))  # SenseVoice, emotion2vec

EMG_DIR   = os.path.join(ROOT, "EMG")  # EMG/P01/Participant01_Emotion.xlsx ...
VID_DIR   = os.path.join(ROOT, "Video")  # Video/P01/P01-S01.mov ...
RAND_XLSX = os.path.join(VID_DIR, "Randomisation_Process.xlsx")
RAW2K_DIR = os.environ.get("EMG_RAW2K", os.path.join(ROOT, "EMG raw 2k"))  # 2 kHz sEMG release
SEG_DIR   = os.path.join(WORK, "segments")  # per-utterance audio/, video/, mouth/
CACHE_DIR = os.path.join(WORK, "cache")
RES_DIR   = os.path.join(WORK, "results")
LABELS_CSV = os.path.join(WORK, "labels.csv")
for _d in (WORK, SEG_DIR, CACHE_DIR, RES_DIR):
    os.makedirs(_d, exist_ok=True)

PIDS       = [f"P{i:02d}" for i in range(1, 11)]
EMOTIONS   = ["Neutral", "Positive", "Negative"]
PHONATIONS = ["Normal", "Whispered", "Silent"]
CHANNELS   = [f"ch{c:02d}" for c in range(1, 16)]
FEATS      = ["RMS", "MAV", "ZC", "SSC", "WL", "AR1", "AR2", "AR3", "AR4"]
SESSIONS   = {"emotion": [f"S{k:02d}" for k in range(1, 10)],
              "command": [f"S{k:02d}" for k in range(10, 13)]}
BLOCK      = {"emotion": 5, "command": 10}  # utterances per phonation block

# Three-digit randomisation code: emotion, phonation, sentence index
EMO_CODE = {"1": "Neutral", "2": "Positive", "3": "Negative"}
PHO_CODE = {"1": "Normal", "2": "Whispered", "3": "Silent"}
# Sentence index -> text. Indices differ between languages, see the Info sheet of Randomisation_Process.xlsx.
TEXT = {
    ("ZH", "emotion"): {"1": "按你说的做", "2": "稍等一下", "3": "好的", "4": "谢谢", "5": "再说一遍"},
    ("EN", "emotion"): {"1": "Thank you", "2": "Say again", "3": "I'll do as you say",
                        "4": "Wait a moment", "5": "Okay"},
    ("ZH", "command"): {"1": "我想吃饭", "2": "我想喝水", "3": "我想翻个身", "4": "我有点冷",
                        "5": "播放我喜欢的歌", "6": "调高音量", "7": "调低音量", "8": "播放下一首",
                        "9": "暂停播放", "A": "我想上厕所"},
    ("EN", "command"): {"1": "I need to use the toilet", "2": "I want to eat",
                        "3": "I want to drink water", "4": "Pause the playback",
                        "5": "Play the next song", "6": "Turn down the volume",
                        "7": "Turn up the volume", "8": "Play my favorite songs",
                        "9": "I'm a bit cold", "A": "I want to turn over"},
}

# Language-independent sentence concept. Translations share a class; used as the command label.
_CONCEPT_BY_CODE = {
    ("ZH", "emotion"): {"1": "do_as_you_say", "2": "wait", "3": "okay", "4": "thanks", "5": "say_again"},
    ("EN", "emotion"): {"1": "thanks", "2": "say_again", "3": "do_as_you_say", "4": "wait", "5": "okay"},
    ("ZH", "command"): {"1": "eat", "2": "drink", "3": "turn_over", "4": "cold", "5": "fav_songs",
                        "6": "vol_up", "7": "vol_down", "8": "next_song", "9": "pause", "A": "toilet"},
    ("EN", "command"): {"1": "toilet", "2": "eat", "3": "drink", "4": "pause", "5": "next_song",
                        "6": "vol_down", "7": "vol_up", "8": "fav_songs", "9": "cold", "A": "turn_over"},
}
CONCEPT = {TEXT[k][d]: c for k, m in _CONCEPT_BY_CODE.items() for d, c in m.items()}  # text -> concept

# Four English prompts in the printed script differ in wording from the randomisation table.
# For WER both wordings are accepted and the lower error is kept.
EN_VARIANTS = {
    "Wait a moment": ["Wait a moment", "Just a moment"],
    "I want to drink water": ["I want to drink water", "I want to drink some water"],
    "I'm a bit cold": ["I'm a bit cold", "I feel cold"],
    "I need to use the toilet": ["I need to use the toilet", "I want to use the bathroom"],
}

def reference_variants(text):
    return EN_VARIANTS.get(text, [text])

# Smoke mode (--smoke): three speakers, one utterance per block, one fold, one epoch.
# Cache and result files get a _smoke suffix.
SMOKE = "--smoke" in sys.argv
SUF = "_smoke" if SMOKE else ""
SMOKE_PIDS = ["P01", "P02", "P06"]
TEST_PIDS = ["P01"] if SMOKE else None  # None: every speaker is tested in turn
_T0 = time.time()

def test_pids():
    return TEST_PIDS or PIDS

def epochs(n):
    return 1 if SMOKE else n

def smoke_filter(df):
    """Keep a small subset in smoke mode (df needs pid and set columns)."""
    if not SMOKE:
        return df
    return df[df.pid.isin(SMOKE_PIDS) & df.set.isin([1, 6, 11, 21])]

def task_arg(default="emotion"):
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    t = args[0] if args else default
    assert t in ("emotion", "command"), "task must be emotion or command"
    return t

def elapsed():
    return f"{time.time() - _T0:.0f}s"

def ms_model(model_id):
    """Local path of a ModelScope model, downloaded beforehand with download_models.py."""
    org, name = model_id.split("/")
    cands = [os.path.join(MS_CACHE, model_id), os.path.join(MS_CACHE, "models", model_id),
             os.path.join(MS_CACHE, "hub", model_id), os.path.join(MS_CACHE, "hub", "models", model_id)]
    # newer modelscope layout: models/iic--SenseVoiceSmall/snapshots/master
    snaps = sorted(glob.glob(os.path.join(MS_CACHE, "models", f"{org}--{name}", "snapshots", "*")))
    cands += [s for s in snaps if s.endswith("master")] + snaps
    for c in cands:
        if os.path.isdir(c) and (os.path.exists(os.path.join(c, "config.yaml"))
                                 or os.path.exists(os.path.join(c, "configuration.json"))):
            return c
    raise FileNotFoundError(f"model {model_id} not found under {MS_CACHE}; run download_models.py first")

def clean_llm_output(text, lang):
    """Keep only the first sentence of an LLM transcription (every utterance is a single sentence).
    Drops continuations such as "Human: ...", closing remarks, quotes and prefixes."""
    t = str(text)
    for stop in ("<|im_end|>", "\nHuman", "Human:", "\nUser", "\n\n"):
        t = t.split(stop)[0]
    t = t.strip().split("\n")[0].strip()
    t = _re.sub(r"^(the )?(original )?(content|transcription)( of (this|the) (audio|speech))?( is)?\s*[:：]\s*", "", t, flags=_re.I)
    t = _re.sub(r"^(语音)?(转写|内容)(结果)?(是|为)?\s*[:：]\s*", "", t)
    t = t.strip().strip("\"'“”‘’「」『』").strip()
    if lang == "ZH":
        t = _re.split(r"[。！？!?]", t)[0]
    else:
        t = _re.split(r"(?<=[.!?])\s+", t)[0]
    return t.strip().strip("\"'“”‘’「」『』").strip()

def lang_of(pid):
    return "ZH" if int(pid[1:]) <= 5 else "EN"

def task_of(session):
    return "emotion" if int(session[1:]) <= 9 else "command"

def norm_code(c):
    """Codes may be read as 111.0; normalise to '111' / '11A'."""
    s = str(c).strip().upper()
    return s[:-2] if s.endswith(".0") else s

def norm_phonation(p):
    p = str(p).strip()
    return {"Whispering": "Whispered", "Silent Speech": "Silent"}.get(p, p)

def make_tag(pid, session, set_idx):
    """Utterance id, e.g. P01-S01-u07 (u = position within the session, 1..15 or 1..30)."""
    return f"{pid}-{session}-u{int(set_idx):02d}"

def seg_to_set(task, seg_id):
    """Seg_ID in the sEMG sheet (including rest segments) -> utterance index, or None for rest."""
    b = BLOCK[task]
    blk, k = divmod(int(seg_id) - 1, b + 1)
    return None if k == b else blk * b + k + 1

def _read_sheets(path):
    try:
        return pd.read_excel(path, sheet_name=CHANNELS, engine="calamine")
    except Exception:
        return pd.read_excel(path, sheet_name=CHANNELS)  # fallback

def load_emg(task):
    """Load sEMG features for all speakers of a task, one row per utterance; seq is (windows, 135).
    Reading the Excel files takes a few minutes the first time; later runs use the cache."""
    cache = os.path.join(CACHE_DIR, f"emg_{task}.pkl")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    fname = "Emotion" if task == "emotion" else "Command"
    rows = []
    for pid in PIDS:
        path = os.path.join(EMG_DIR, pid, f"Participant{pid[1:]}_{fname}.xlsx")
        print(f"  reading {path}", flush=True)
        sh = _read_sheets(path)
        base = sh["ch01"]
        groups = base.groupby("Seg_ID").indices
        for s in SESSIONS[task]:
            X = np.concatenate([sh[ch][[f"{f}_{s}" for f in FEATS]].to_numpy(dtype=float)
                                for ch in CHANNELS], axis=1)  # (rows, 15 channels x 9 features)
            for seg, idx in sorted(groups.items()):
                utt = base[f"UTT_{s}"].iloc[idx[0]]
                set_idx = seg_to_set(task, seg)
                if set_idx is None or str(utt) in ("背景", "Background"):
                    continue
                rows.append(dict(
                    tag=make_tag(pid, s, set_idx), pid=pid, lang=lang_of(pid), session=s,
                    set=set_idx, task=task, text=str(utt), concept=CONCEPT.get(str(utt)),
                    phonation=norm_phonation(base[f"Phonation_Mode_{s}"].iloc[idx[0]]),
                    emotion=str(base[f"Emotion_Type_{s}"].iloc[idx[0]]),
                    seq=np.nan_to_num(X[idx]).astype(np.float32)))
    df = pd.DataFrame(rows)
    bad = df[df.concept.isna()].text.unique()
    if len(bad):
        print("  sentences missing from TEXT:", list(bad))
    df.to_pickle(cache)
    print(f"  cached -> {cache} ({len(df)} utterances)")
    return df

def utterance_features(df, n_chunks=5):
    """Window sequence -> utterance vector: means over 5 equal time segments plus the overall std
    (5 x 135 + 135 = 810 dims)."""
    def f(s):
        return np.concatenate([c.mean(0) for c in np.array_split(s, n_chunks)] + [s.std(0)])
    return np.stack([f(s) for s in df["seq"]])

def per_subject_zscore(X, pids):
    """Per-speaker z-score using that speaker's unlabelled statistics."""
    X = X.copy()
    for p in np.unique(pids):
        m = pids == p
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-8
        X[m] = (X[m] - mu) / sd
    return X

def load_labels():
    if not os.path.exists(LABELS_CSV):
        raise FileNotFoundError(f"{LABELS_CSV} not found; run make_labels.py first")
    return pd.read_csv(LABELS_CSV).set_index("tag")

# ASR error rate: CER for Mandarin, WER for English
import re as _re

def _edit_distance(r, h):
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = np.arange(len(r) + 1); d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i-1, j] + 1, d[i, j-1] + 1, d[i-1, j-1] + (r[i-1] != h[j-1]))
    return d[len(r), len(h)]

def _to_simplified(s):
    try:
        import zhconv  # Whisper sometimes outputs traditional characters
        return zhconv.convert(s, "zh-cn")
    except ImportError:
        return s

def _zh_tokens(s):
    return list(_re.sub(r"[^一-鿿]", "", _to_simplified(str(s))))  # keep Chinese characters only

def _en_tokens(s):
    s = str(s).lower().replace("’", "'").replace("i'm", "i am").replace("i'll", "i will")
    s = _re.sub(r"\bo\.?k\.?(?=\W|$)", "okay", s)          # OK / O.K. -> okay
    return _re.sub(r"[^a-z' ]", " ", s).split()

def asr_error(ref, hyp, lang):
    """Return (error rate, matched reference). English sentences with two wordings use the lower WER."""
    if lang == "ZH":
        r = _zh_tokens(ref)
        return _edit_distance(r, _zh_tokens(hyp)) / max(1, len(r)), ref
    best = None
    for v in reference_variants(ref):
        r = _en_tokens(v)
        e = _edit_distance(r, _en_tokens(hyp)) / max(1, len(r))
        if best is None or e < best[0]:
            best = (e, v)
    return best

def summarize_asr(df, name):
    """Mean error rate by language and phonation (ZH = CER, EN = WER)."""
    print(f"== {name}: mean error rate (ZH=CER, EN=WER) ==")
    t = df.groupby(["model", "lang", "phonation"])["err"].mean().unstack("phonation")
    print(t[[c for c in PHONATIONS if c in t.columns]].round(3).to_string())
    en = df[(df.lang == "EN") & (df.ref != df.matched)]
    if len(en):
        print("(EN: %d utterances matched the alternative wording better, see column 'matched')" % len(en))

def audio_items(task=None, phonations=("Normal", "Whispered"), audio_dir="audio"):
    """Utterances with audio (silent excluded): [(tag, wav path, label row)].
    audio_dir="audio_vad" uses the VAD-trimmed segments from vad_trim.py."""
    lab = smoke_filter(load_labels())
    out = []
    for tag, row in lab.iterrows():
        if task and row.task != task:
            continue
        if row.phonation not in phonations:
            continue
        wav = os.path.join(SEG_DIR, audio_dir, tag + ".wav")
        if os.path.exists(wav):
            out.append((tag, wav, row))
    if not out:
        raise FileNotFoundError("no audio segments found; run segment_av.py first")
    return out

def label_col(task):
    """Emotion task: emotion column. Command task: language-independent concept column."""
    return "emotion" if task == "emotion" else "concept"

def metrics(y_true, y_pred):
    """Unweighted average recall over the classes present in y_true; any other prediction counts as wrong."""
    from sklearn.metrics import accuracy_score, recall_score, f1_score
    labels = sorted(set(y_true))
    return dict(ACC=accuracy_score(y_true, y_pred),
                UAR=recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
                F1=f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
                N=len(y_true))

def report_by_phonation(name, df_pred, rows_out=None, extra=None):
    """Print and collect metrics overall and per phonation (df_pred needs true, pred, phonation)."""
    for ph in ["All"] + PHONATIONS:
        d = df_pred if ph == "All" else df_pred[df_pred.phonation == ph]
        if len(d) == 0:
            continue
        m = metrics(d.true, d.pred)
        print(f"  [{name}] {ph:9s} UAR={m['UAR']:.3f} ACC={m['ACC']:.3f} F1={m['F1']:.3f} (n={m['N']})"
              + (f"  [{elapsed()}]" if ph == "All" else ""), flush=True)
        if rows_out is not None:
            rows_out.append(dict(name=name, phonation=ph, **m, **(extra or {})))
    # With a tag column, also save per-utterance predictions and print results per language.
    if "tag" in df_pred.columns:
        d = df_pred.assign(lang=[lang_of(str(t)[:3]) for t in df_pred["tag"]])
        pdir = os.path.join(RES_DIR, "preds"); os.makedirs(pdir, exist_ok=True)
        safe = _re.sub(r"[^A-Za-z0-9_.+()-]+", "_", name).strip("_")
        d.to_csv(os.path.join(pdir, f"{safe}{SUF}.csv"), index=False)
        for lg in ("ZH", "EN"):
            vals = []
            for ph in ["All"] + PHONATIONS:
                h = d[d.lang == lg] if ph == "All" else d[(d.lang == lg) & (d.phonation == ph)]
                vals.append(f"{ph}={metrics(h.true, h.pred)['UAR']:.3f}" if len(h) else f"{ph}=—")
            print(f"  [{name}] {lg}: " + "  ".join(vals), flush=True)
