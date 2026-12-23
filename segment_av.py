# Cut every PXX-SYY.mov into per-utterance 16 kHz audio and video.
# Output: WORK/segments/audio/P01-S01-u01.wav, WORK/segments/video/P01-S01-u01.mp4
# The time grid follows Video/ReadMe_Timestamps.txt (idx = 1.5). Some speakers start 0.2-1 s early,
# so each segment spans [grid - 1 s, grid + 4 s). Existing files are skipped.
import os, glob, subprocess, shutil
from concurrent.futures import ProcessPoolExecutor
import common as C

IDX = 1.5  # offset from ReadMe_Timestamps.txt
PRE, POST = 1.0, 4.0  # segment = [grid - PRE, grid + POST)
N_JOBS = 8  # worker processes
VIDEO_WIDTH = 720  # scale the 1080x1920 portrait video to 720 wide

def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # bundles a static ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()
FFMPEG = _ffmpeg()

# Grid onset of each utterance (s): emotion 3 blocks x 5, command 3 blocks x 10, rest between blocks
GRID = {
    "emotion": [0.2 + IDX + 4 * i for i in range(5)] + [26.6 + IDX + 4 * i for i in range(5)]
             + [53.0 + IDX + 4 * i for i in range(5)],
    "command": [0.2 + IDX + 4 * i for i in range(10)] + [46.6 + IDX + 4 * i for i in range(10)]
             + [93.0 + IDX + 4 * i for i in range(10)],
}
OUT_A = os.path.join(C.SEG_DIR, "audio"); os.makedirs(OUT_A, exist_ok=True)
OUT_V = os.path.join(C.SEG_DIR, "video"); os.makedirs(OUT_V, exist_ok=True)

def cut_one(mov):
    base = os.path.splitext(os.path.basename(mov))[0]          # P01-S01
    pid, sess = base.split("-")
    n_done = 0
    for i, g in enumerate(GRID[C.task_of(sess)], start=1):
        tag = C.make_tag(pid, sess, i)
        wav, mp4 = os.path.join(OUT_A, tag + ".wav"), os.path.join(OUT_V, tag + ".mp4")
        if os.path.exists(wav) and os.path.exists(mp4):
            continue
        start = max(0.0, g - PRE)
        cmd = [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{PRE + POST:.3f}",
               "-i", mov,
               "-map", "0:a:0", "-ac", "1", "-ar", "16000", wav,
               "-map", "0:v:0", "-an", "-vf", f"scale={VIDEO_WIDTH}:-2",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", mp4]
        subprocess.run(cmd, check=True)
        n_done += 1
    return base, n_done

if __name__ == "__main__":
    movs = sorted(glob.glob(os.path.join(C.VID_DIR, "P*", "P*-S*.mov")))
    print(f"{len(movs)} videos, {N_JOBS} workers")
    with ProcessPoolExecutor(N_JOBS) as ex:
        for base, n in ex.map(cut_one, movs):
            print(f"  {base}: {n} new", flush=True)
    n_wav = len(glob.glob(os.path.join(OUT_A, "*.wav")))
    n_mp4 = len(glob.glob(os.path.join(OUT_V, "*.mp4")))
    print(f"done: {n_wav} wav, {n_mp4} mp4 (expected 2250 each) -> {C.SEG_DIR}")
