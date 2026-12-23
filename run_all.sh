#!/bin/bash
# Order in which the experiments were run. GPU steps are marked; the rest run on CPU.
set -e
python download_models.py
python run_emg.py emotion && python run_emg.py command      # also builds the sEMG cache
python make_labels.py
python segment_av.py && python crop_mouth.py && python vad_trim.py

python run_emg_deep.py emotion && python run_emg_deep.py command          # GPU
python run_asr.py && python run_asr.py --vad                              # GPU
python run_asr_qwen.py && python run_asr_qwen.py --vad                    # GPU
python run_ser.py && python run_ser_cnnlstm.py                            # GPU
python run_lip_cls.py emotion && python run_lip_cls.py command            # GPU
python run_lip_qwen.py command && python run_lip_qwen.py emotion          # GPU
python run_fusion.py emotion && python run_fusion.py command
for t in emotion command; do python export_feats.py $t && python run_fusion_xattn.py $t; done   # GPU
python run_noise_asr.py                                                   # GPU
python run_analysis.py

# AV-HuBERT environment (envs/env_avhubert.sh)
python run_lip_avhubert.py && python run_lip_avhubert.py --av             # GPU
python run_fusion_avh.py
python run_fusion_avh.py --key=av_pre_s100 --cache=avhubert_av_feats
python run_fusion_avh.py --key=a_pre --cache=avhubert_av_feats
python run_fusion_noise.py

# Qwen3-ASR environment (envs/env_qwen3asr.sh)
python run_asr_qwen3.py && python run_asr_qwen3.py --vad                  # GPU
python pack_emg_raw.py && python align_emg_audio.py
python run_speech2emg.py                                                  # GPU
python run_emg2speech.py --setting=seen && python run_emg2speech.py --setting=loso   # GPU
