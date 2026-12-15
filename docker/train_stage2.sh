#!/bin/bash
# Reduced stage-2 retraining (lGMM + E_reg on the in-domain Shifts dev scenes, frozen released
# trajectory predictor), then evaluation of the retrained heads on the Shifts eval set.
# Mounts: /data/Shifts (eval + development), /models (released joodu.zip), /out (results).
set -eu
OUT=${OUT:-/out}
TP=/models/traj_pred/000_enc_dec/model/enc_dec_iros_2023.ckpt
python docker/preprocess.py /data/Shifts dev "$(nproc)"
python docker/train_stage2.py --traj_pred_model_path "$TP" --out "$OUT" --split dev \
  --e_reg_max_epochs "${EPOCHS:-100}"
OOD_MODEL="$OUT/lgmm.joblib" UNC_CKPT="$OUT/e_reg.ckpt" bash docker/run_demo.sh
