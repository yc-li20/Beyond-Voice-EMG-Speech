# Beyond Voice

Baseline code for *Beyond Voice: An sEMG and Audio-Visual Corpus of Emotional and Command Speech Across Phonation Modes*.

The corpus contains 15-channel surface electromyography (sEMG), audio and lip video from ten speakers (five Mandarin, five English) producing emotional sentences and voice commands in normal, whispered and silent speech.

## Setup

```bash
pip install -r requirements.txt
export EMG_ROOT=/path/to/corpus      # contains EMG/, Video/ and "EMG raw 2k/"
export EMG_WORK=/path/to/work        # segments, labels, caches and results
```

AV-HuBERT and Qwen3-ASR need their own environments: `envs/env_avhubert.sh` and `envs/env_qwen3asr.sh`. The latter is also used for sEMG-to-speech and speech-to-sEMG.

Paths, label definitions and the sEMG reader are in `common.py`. Every script accepts `--smoke` for a quick run on three speakers. `run_all.sh` lists the full sequence of runs.

## Preprocessing

| Script | Purpose |
|---|---|
| `make_labels.py` | Per-utterance labels from the randomisation table, checked against the sEMG sheets |
| `segment_av.py` | 5 s audio and video segment for every utterance |
| `crop_mouth.py` | Mouth crops for lip reading |
| `vad_trim.py` | Silero VAD trimming of the audio segments |
| `align_emg_audio.py` | Session lag between sEMG and audio |
| `pack_emg_raw.py` | 2 kHz sEMG packed into one file for the conversion experiments |
| `download_models.py` | Pretrained models for offline runs |

## Experiments

| Paper section | Script |
|---|---|
| sEMG emotion and command recognition (SVM, RF, MLP; within-subject, LOSO, cross-phonation, cross-lingual) | `run_emg.py`, `run_emg_deep.py` |
| Speech emotion recognition (emotion2vec, openSMILE, CNN-LSTM) | `run_ser.py`, `run_ser_cnnlstm.py` |
| ASR (SenseVoice, Whisper, wav2vec 2.0, XLSR-53, Qwen2.5-Omni, Qwen3-ASR) | `run_asr.py`, `run_asr_qwen.py`, `run_asr_qwen3.py` |
| Lip reading (3D-CNN, Qwen2.5-Omni, AV-HuBERT) | `run_lip_cls.py`, `run_lip_qwen.py`, `run_lip_avhubert.py` |
| Late and cross-attention fusion | `run_fusion.py`, `export_feats.py`, `run_fusion_xattn.py`, `run_fusion_avh.py` |
| Noise robustness | `run_noise_asr.py`, `run_fusion_noise.py` |
| Speech-to-sEMG and sEMG-to-speech | `run_speech2emg.py`, `run_emg2speech.py` |
| Statistical tests, recording-order controls, ablations, few-shot calibration | `run_analysis.py` |

## Citation

```bibtex
@article{li2026beyondvoice,
  title   = {Beyond Voice: An sEMG and Audio-Visual Corpus of Emotional and Command Speech Across Phonation Modes},
  author  = {Li, Yuanchao and others},
  journal = {IEEE Transactions on Affective Computing},
  year    = {2026}
}
```

## License

The code is released under the MIT License. The corpus is distributed under its own license.
