# Mouth cropping for the lip-reading experiments (96x96 grayscale, original frame rate).
# The eyes are blurred and the cheeks and chin carry electrodes, so face-mesh landmarks fail on most frames.
# Instead:
#   1) per session, sample all utterances at 4 fps (360x640), detect a coarse face box,
#      and locate the mouth in the lower centre of the box as the region that is both red and moving
#      (the nose is red but static, the chin electrodes move but are not red);
#   2) per speaker, fill failed sessions with the median and set the crop size to 0.65 x median face width;
#   3) crop every utterance of a session with the same fixed box.
# Usage: python crop_mouth.py
# Output: WORK/segments/mouth/*.mp4, results/mouth_boxes.csv, results/mouth_qc.jpg
import os, glob
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, cv2
import common as C

N_JOBS = 8
SIZE = 96
SMALL = (360, 640)  # localisation runs at half resolution (segments are 720x1280)
SIDE_RATIO = 0.65
IN_DIR = os.path.join(C.SEG_DIR, "video")
OUT_DIR = os.path.join(C.SEG_DIR, "mouth"); os.makedirs(OUT_DIR, exist_ok=True)
_FD = None

def _detector():
    global _FD
    if _FD is None:
        import mediapipe as mp
        _FD = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.2)
    return _FD

def read_small(path, fps_out=4):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps / fps_out))); fr = []; i = 0
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            if ok:
                fr.append(cv2.resize(f, SMALL, interpolation=cv2.INTER_AREA))
        i += 1
    return fr

def face_box(frames):
    fd = _detector(); boxes = []
    for f in frames[::max(1, len(frames) // 24)]:
        h, w = f.shape[:2]
        r = fd.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if r.detections:
            d = max(r.detections, key=lambda d: d.score[0]).location_data.relative_bounding_box
            boxes.append((d.xmin * w, d.ymin * h, d.width * w, d.height * h))
    return np.median(np.array(boxes), 0) if boxes else None

def mouth_from_maps(clips, box):
    """Redness x motion. clips: one frame list per utterance; motion is computed within an utterance."""
    x0, y0, bw, bh = box
    allf = [f for c in clips for f in c]
    med = np.median(np.stack(allf[::max(1, len(allf) // 60)]), 0).astype(np.uint8)
    h, w = med.shape[:2]
    lab = cv2.cvtColor(med, cv2.COLOR_BGR2LAB).astype(np.float32)
    red = (lab[..., 1] - 128) - 0.5 * np.maximum(0, 128 - lab[..., 2])
    mot = np.zeros((h, w), np.float32)
    for c in clips:
        prev = None
        for f in c:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None:
                mot += np.abs(g - prev)
            prev = g
    sig = max(1.0, 0.04 * bw)
    red = cv2.GaussianBlur(red, (0, 0), sig); mot = cv2.GaussianBlur(mot, (0, 0), sig)
    cx = x0 + bw / 2
    sx0, sx1 = int(max(0, cx - 0.3 * bw)), int(min(w, cx + 0.3 * bw))
    sy0, sy1 = int(max(0, y0 + 0.4 * bh)), int(min(h, y0 + 1.5 * bh))
    R = red[sy0:sy1, sx0:sx1]; M = mot[sy0:sy1, sx0:sx1]
    R = np.clip((R - np.percentile(R, 50)) / (R.max() - np.percentile(R, 50) + 1e-6), 0, 1)
    M = np.clip((M - np.percentile(M, 50)) / (M.max() - np.percentile(M, 50) + 1e-6), 0, 1)
    yy, xx = np.unravel_index((R * M).argmax(), R.shape)
    return float(sx0 + xx), float(sy0 + yy)

def locate_session(item):
    sess, paths = item
    clips = [read_small(p) for p in paths]
    clips = [c for c in clips if len(c) >= 2]
    if not clips:
        return sess, None
    box = face_box([f for c in clips for f in c])
    if box is None:
        return sess, None
    mx, my = mouth_from_maps(clips, box)
    s = 720 / SMALL[0]  # back to 720x1280 coordinates
    return sess, (mx * s, my * s, float(box[2]) * s)

def crop_clip(item):
    path, cx, cy, side = item
    out = os.path.join(OUT_DIR, os.path.basename(path))
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    half = int(side / 2); writer = None; n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        pad = cv2.copyMakeBorder(f, half, half, half, half, cv2.BORDER_REPLICATE)
        crop = pad[int(cy):int(cy) + 2 * half, int(cx):int(cx) + 2 * half]
        crop = cv2.cvtColor(cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if writer is None:
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (SIZE, SIZE), isColor=False)
        writer.write(crop); n += 1
    if writer:
        writer.release()
    return n

if __name__ == "__main__":
    clips = sorted(glob.glob(os.path.join(IN_DIR, "*.mp4")))
    by_sess = defaultdict(list)
    for p in clips:
        by_sess[os.path.basename(p)[:7]].append(p)          # P01-S01
    print(f"{len(clips)} clips, {len(by_sess)} sessions. Locating mouths ...", flush=True)
    est = {}
    with ProcessPoolExecutor(N_JOBS) as ex:
        for sess, e in ex.map(locate_session, sorted(by_sess.items())):
            est[sess] = e
    print(f"  failed sessions: {[k for k, v in est.items() if v is None] or 'none'}  [{C.elapsed()}]", flush=True)

    # Per-speaker median, fill gaps, set box size
    rows = []
    allok = np.array([v for v in est.values() if v])
    for pid in sorted({k[:3] for k in est}):
        ok = np.array([v for k, v in est.items() if k.startswith(pid) and v])
        mx_m, my_m, bw_m = np.median(ok if len(ok) else allok, 0)  # all sessions failed: use the global median
        for k in sorted(k for k in est if k.startswith(pid)):
            v = est[k]
            cx, cy = (v[0], v[1]) if v else (mx_m, my_m)
            rows.append(dict(session=k, cx=cx, cy=cy, side=SIDE_RATIO * bw_m, filled=v is None))
    boxes = pd.DataFrame(rows).set_index("session")
    boxes.to_csv(os.path.join(C.RES_DIR, "mouth_boxes.csv"))

    # Crop each utterance with the fixed box
    print("Cropping ...", flush=True)
    jobs = [(p, *boxes.loc[os.path.basename(p)[:7], ["cx", "cy", "side"]]) for p in clips]
    with ProcessPoolExecutor(N_JOBS) as ex:
        nf = list(ex.map(crop_clip, jobs, chunksize=8))
    print(f"  cropped {sum(1 for n in nf if n > 0)} clips, {np.mean(nf):.0f} frames on average  [{C.elapsed()}]", flush=True)

    # Overview image: middle frame of the first utterance of each session, one row per speaker
    grid = []
    for pid in sorted({k[:3] for k in boxes.index}):
        row = []
        for k in sorted(k for k in boxes.index if k.startswith(pid)):
            p = os.path.join(OUT_DIR, f"{k}-u01.mp4"); cap = cv2.VideoCapture(p)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * 0.4)); ok, f = cap.read()
            f = f if ok else np.zeros((SIZE, SIZE, 3), np.uint8)
            f = cv2.copyMakeBorder(f, 14, 2, 2, 2, cv2.BORDER_CONSTANT,
                                   value=(0, 165, 255) if boxes.loc[k, "filled"] else (255, 255, 255))
            cv2.putText(f, k.replace("-", ""), (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1)
            row.append(f)
        grid.append(np.hstack(row))
    cv2.imwrite(os.path.join(C.RES_DIR, "mouth_qc.jpg"), np.vstack(grid))
    print("done ->", OUT_DIR, "| overview:", os.path.join(C.RES_DIR, "mouth_qc.jpg"))
