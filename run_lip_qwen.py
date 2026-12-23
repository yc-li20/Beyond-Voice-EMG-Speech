# Zero-shot lip reading with Qwen2.5-Omni-7B: choose the spoken sentence from the candidates.
# Input: mouth crops from crop_mouth.py, resized to 224x224 at 6 fps, without audio.
# Usage:
#   python run_lip_qwen.py command  # 10 commands
#   python run_lip_qwen.py emotion  # 5 emotion sentences (which sentence, not which emotion)
#   add --smoke for a quick run
# Output: WORK/results/lip_qwen_{task}.csv with raw model answers
import os, difflib
import numpy as np, pandas as pd, cv2, torch
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
import common as C

TASK = C.task_arg("command")
FPS_OUT, SIZE = 6.0, 224
MID = "Qwen/Qwen2.5-Omni-7B"
SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
       "auditory and visual inputs, as well as generating text and speech.")
proc = Qwen2_5OmniProcessor.from_pretrained(MID)
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    MID, torch_dtype=torch.bfloat16, device_map="auto").eval()
print(f"model loaded  [{C.elapsed()}]", flush=True)
TOK = proc.tokenizer
EOS = sorted({i for i in (TOK.convert_tokens_to_ids("<|im_end|>"), TOK.convert_tokens_to_ids("<|endoftext|>"),
                          TOK.eos_token_id) if isinstance(i, int) and i >= 0})

def load_frames(path):
    """Read a mouth clip at FPS_OUT and resize to SIZE; even frame count (frames are encoded in pairs)."""
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30; fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    if len(fr) < 4:
        return None
    idx = np.arange(0, len(fr), fps / FPS_OUT).astype(int)
    idx = idx[: len(idx) // 2 * 2]
    return np.stack([cv2.cvtColor(cv2.resize(fr[i], (SIZE, SIZE)), cv2.COLOR_BGR2RGB) for i in idx])

def ask(frames, q):
    conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
            {"role": "user", "content": [{"type": "video", "video": "mouth.mp4"}, {"type": "text", "text": q}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    try:  # pass the true frame rate; the argument name differs between transformers versions
        inp = proc(text=text, videos=[frames], fps=[FPS_OUT], return_tensors="pt", padding=True,
                   use_audio_in_video=False)
    except TypeError:
        inp = proc(text=text, videos=[frames], return_tensors="pt", padding=True, use_audio_in_video=False)
    inp = inp.to(model.device).to(model.dtype)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=32, do_sample=False, eos_token_id=EOS, pad_token_id=EOS[0])
    return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

lab = C.smoke_filter(C.load_labels()); lab = lab[lab.task == TASK]
rows = []
for i, (tag, r) in enumerate(lab.iterrows(), 1):
    p = os.path.join(C.SEG_DIR, "mouth", tag + ".mp4")
    frames = load_frames(p) if os.path.exists(p) else None
    if frames is None:
        continue
    cands = list(C.TEXT[(r.lang, TASK)].values())
    if r.lang == "ZH":
        q = ("这是一个人说话时嘴部的特写视频（没有声音，他可能根本没出声）。请只根据嘴唇动作，"
             "从下列候选中选出他最可能说的一句，只输出该句原文，不要解释：\n" + "\n".join(cands))
    else:
        q = ("This is a close-up video of a person's mouth while speaking (no sound; they may not have "
             "voiced at all). Based only on the lip movements, choose the sentence they most likely said "
             "from the candidates below. Output only that sentence, nothing else:\n" + "\n".join(cands))
    raw = ask(frames, q)
    hyp = C.clean_llm_output(raw, r.lang)
    pick = max(cands, key=lambda c: difflib.SequenceMatcher(None, c.lower(), hyp.lower()).ratio())
    rows.append(dict(tag=tag, lang=r.lang, phonation=r.phonation, true=C.CONCEPT[r.text],
                     pred=C.CONCEPT[pick], ref=r.text, hyp=hyp, raw=raw))
    if i % 100 == 0 or i == len(lab):
        print(f"  {i}/{len(lab)}  [{C.elapsed()}]", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(C.RES_DIR, f"lip_qwen_{TASK}{C.SUF}.csv"), index=False)
summary = []
C.report_by_phonation(f"Qwen2.5-Omni zero-shot ({TASK})", df, summary,
                      dict(task=TASK, model="Qwen2.5-Omni", protocol="zeroshot"))
pd.DataFrame(summary).to_csv(os.path.join(C.RES_DIR, f"lip_qwen_{TASK}_summary{C.SUF}.csv"), index=False)
print(f"(chance: {1/len(C.TEXT[('ZH', TASK)]):.2f})")
