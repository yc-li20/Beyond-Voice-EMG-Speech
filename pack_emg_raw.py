# Pack the per-utterance, per-channel CSV files of the 2 kHz sEMG release into one npz
# for the conversion experiments. Run align_emg_audio.py first.
# Output: WORK/cache/emg_raw2k.npz
#   emg (N, 8000, 15) float16: 4 s at 2 kHz, 15 channels
#   tag: as in labels.csv (P01-S01-u07)
#   code: randomisation code (emotion 1/2/3 = neutral/positive/negative,
#         phonation 1/2/3 = normal/whispered/silent, sentence)
#   lag_ms, peak: session lag and cross-correlation peak (peak < 0.2 is unreliable)
import os, glob
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import common as C

RAW = os.path.join(C.RAW2K_DIR, "signal")
sheet = pd.read_excel(C.RAND_XLSX, sheet_name=None)
off = pd.read_csv(os.path.join(C.CACHE_DIR, "emg_audio_offsets.csv")).set_index(["P", "S"])

prefix = {}
for f in glob.glob(f"{RAW}/*/*/*/*/*/*_ch01.csv"):
    n = os.path.basename(f).split("_")
    prefix[(n[1], n[0])] = f[:-9]

items = []
for P in C.PIDS:
    for S in sheet[P].columns:
        for i, c in enumerate(sheet[P][S].dropna()):
            code = C.norm_code(c)
            items.append((f"{P}-{S}-u{i + 1:02d}", P, S, code, prefix.get((f"{P}-{S}", code))))


def load(p):
    x = np.stack([np.loadtxt(f"{p}_ch{c:02d}.csv", dtype=np.float32) for c in range(1, 16)], 1)
    return x.astype(np.float16)


missing = [it for it in items if it[4] is None]
items = [it for it in items if it[4] is not None]
with ProcessPoolExecutor(4) as ex:
    X = np.stack(list(ex.map(load, [it[4] for it in items], chunksize=20)))


def session_value(it, col):
    return off.loc[(it[1], it[2]), col] if (it[1], it[2]) in off.index else np.nan


np.savez(os.path.join(C.CACHE_DIR, "emg_raw2k.npz"), emg=X,
         tag=np.array([it[0] for it in items]), code=np.array([it[3] for it in items]),
         lag_ms=np.array([session_value(it, "lag_ms") for it in items], float),
         peak=np.array([session_value(it, "peak") for it in items], float))
print("packed", X.shape, "missing", len(missing), missing[:5])
