# Per-session lag between the 2 kHz sEMG and the video audio.
# For every normal and whispered utterance, the log energy envelope and the onset envelope (positive
# difference) of sEMG and audio are cross-correlated over +-2 s. Curves are averaged within a session
# and the peak gives the session lag.
# Usage: python align_emg_audio.py [P01 [S01 S02 ...]]   (default: all speakers and sessions)
# Output: WORK/cache/emg_audio_offsets.csv (per session), emg_audio_offsets_utt.csv (per utterance)
import os, sys, glob, subprocess
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
import common as C

RAW = os.path.join(C.RAW2K_DIR, "signal")
IDX, FR, PRE, W, NL = 1.5, 100, 2.0, 400, 401   # grid offset (s), envelope rate (Hz), search start (s), window, lags
sheet = pd.read_excel(C.RAND_XLSX, sheet_name=None)
HP = butter(4, 20, "hp", fs=2000, output="sos")


def grid(task, i):
    """Onset of the i-th utterance on the session time grid (s)."""
    starts = [0.2, 26.6, 53.0] if task == "Emotion" else [0.2, 46.6, 93.0]
    k = 5 if task == "Emotion" else 10
    return starts[i // k] + 4 * (i % k)


def emg_env(prefix):
    x = np.stack([np.loadtxt(f"{prefix}_ch{c:02d}.csv") for c in range(1, 16)], 1)
    x = sosfiltfilt(HP, x, axis=0)
    e = np.sqrt((x ** 2).mean(1))
    return np.log(e[:8000].reshape(-1, 20).mean(1) + 1e-6)


def audio_env(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True).stdout
    w = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    w = w[:len(w) // 160 * 160].reshape(-1, 160)
    return np.log(np.sqrt((w ** 2).mean(1)) + 1e-6)


def z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def onset(x):
    d = np.convolve(np.diff(x, prepend=x[0]), np.ones(3) / 3, "same")
    return np.maximum(d, 0)


def xcorr(e, a):
    e1, e2 = z(e), z(onset(e))
    c1, c2 = np.empty(NL), np.empty(NL)
    for lag in range(NL):
        s = a[lag:lag + W]
        c1[lag] = (e1 * z(s)).mean()
        c2[lag] = (e2 * z(onset(s))).mean()
    return c1, c2


prefix = {}
for f in glob.glob(f"{RAW}/*/*/*/*/*/*_ch01.csv"):
    n = os.path.basename(f).split("_")
    prefix[(n[1], n[0])] = f[:-9]

pids = sys.argv[1:2] or C.PIDS
rows, utt = [], []
for P in pids:
    sessions = sys.argv[2:] or list(sheet[P].columns)
    for S in sessions:
        task = "Emotion" if int(S[1:]) <= 9 else "Command"
        codes = [C.norm_code(c) for c in sheet[P][S].dropna()]
        A, C1, C2 = None, [], []
        for i, code in enumerate(codes):
            key = (f"{P}-{S}", code)
            if code[1] not in "12" or key not in prefix:
                continue
            if A is None:
                A = audio_env(os.path.join(C.VID_DIR, P, f"{P}-{S}.mov"))
            a0 = int(round((grid(task, i) + IDX - PRE) * FR))
            if a0 < 0 or a0 + W + NL > len(A):
                continue
            c1, c2 = xcorr(emg_env(prefix[key]), A[a0:a0 + W + NL])
            C1.append(c1); C2.append(c2)
            utt.append(dict(P=P, S=S, slot=i, code=code,
                            lag_env=(int(c1.argmax()) - 200) * 10, lag_on=(int(c2.argmax()) - 200) * 10))
        if not C1:
            continue
        m = np.mean(C1, 0) + np.mean(C2, 0)
        k = int(m.argmax())
        half = np.where(m >= m[k] - 0.5 * (m[k] - np.median(m)))[0]
        rows.append(dict(P=P, S=S, n=len(C1), lag_ms=(k - 200) * 10,
                         width_ms=(half.max() - half.min()) * 10, peak=round(m[k], 3)))
        print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv(os.path.join(C.CACHE_DIR, "emg_audio_offsets.csv"), index=False)
pd.DataFrame(utt).to_csv(os.path.join(C.CACHE_DIR, "emg_audio_offsets_utt.csv"), index=False)
