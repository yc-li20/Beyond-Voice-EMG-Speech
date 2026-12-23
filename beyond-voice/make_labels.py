# Build labels.csv from Randomisation_Process.xlsx, one row per utterance:
# tag (P01-S01-u07), language, task, phonation, emotion, sentence text and sentence concept.
# If the sEMG cache exists, the labels are checked against the sEMG sheets.
import os
import pandas as pd
import common as C

xl = pd.ExcelFile(C.RAND_XLSX)
rows = []
for pid in C.PIDS:
    sheet = xl.parse(pid)  # columns S01..S12, utterance order top to bottom
    lang = C.lang_of(pid)
    for col in sheet.columns:
        sess = str(col).strip()
        if not sess.startswith("S"):
            continue
        task = C.task_of(sess)
        codes = [C.norm_code(c) for c in sheet[col].dropna()]
        for i, code in enumerate(codes, start=1):  # position in session (1..15 or 1..30), as in the segment file names
            text = C.TEXT[(lang, task)][code[2]]
            rows.append(dict(tag=C.make_tag(pid, sess, i), pid=pid, lang=lang, session=sess,
                             set=i, task=task, code=code,
                             emotion=C.EMO_CODE[code[0]], phonation=C.PHO_CODE[code[1]],
                             text=text, concept=C.CONCEPT[text]))
lab = pd.DataFrame(rows)
lab.to_csv(C.LABELS_CSV, index=False)
print(f"wrote {C.LABELS_CSV}: {len(lab)} utterances")
print(lab.groupby(["task", "phonation"]).size().unstack().to_string())

# Cross-check against the sEMG labels
for task in ("emotion", "command"):
    cache = os.path.join(C.CACHE_DIR, f"emg_{task}.pkl")
    if not os.path.exists(cache):
        print(f"(no sEMG cache for {task}; run run_emg.py first to enable the check)")
        continue
    emg = pd.read_pickle(cache).set_index("tag")[["phonation", "emotion", "text"]]
    m = lab.set_index("tag").join(emg, rsuffix="_emg", how="inner")
    bad = m[(m.phonation != m.phonation_emg) | (m.emotion != m.emotion_emg) | (m.text != m.text_emg)]
    print(f"[check {task}] {len(m)} matched, {len(bad)} mismatched")
    if len(bad):
        print(bad.head(20).to_string())
