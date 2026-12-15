#!/bin/bash
# Evaluate the released JOODU models (IROS 2023) on the Shifts evaluation set.
# Expects the Shifts data at /data/Shifts and the unzipped joodu.zip at /models
# (see download_model.sh). Prints trajectory, OOD-detection and uncertainty metrics
# for the ID / OOD / full eval set, then "[demo] RESULT: PASS|FAIL".
set -u
MODELS=${MODELS:-/models}
SPLIT=${SPLIT:-eval}
WORKERS=${WORKERS:-$(nproc)}
TP=${TP_CKPT:-$MODELS/traj_pred/000_enc_dec/model/enc_dec_iros_2023.ckpt}
OOD=${OOD_MODEL:-$MODELS/ood_detection/000_lgmm/model/lgmm_iros_2023.joblib}
UNC=${UNC_CKPT:-$MODELS/uncertainty_estimation/000_e_reg/model/e_reg_iros_2023.ckpt}
LOG=$(mktemp)

for f in "$TP" "$OOD" "$UNC"; do
  [ -f "$f" ] || { echo "[demo] missing model file $f"; echo "[demo] RESULT: FAIL"; exit 1; }
done

python docker/preprocess.py /data/Shifts "$SPLIT" "$WORKERS" || { echo "[demo] RESULT: FAIL"; exit 1; }

python eval.py --traj_pred_model_path "$TP" --ood_detection_model_path "$OOD" \
  --uncertainty_model_path "$UNC" --split "$SPLIT" --batch_size "${BATCH:-16}" \
  --num_workers 4 2>&1 | tee "$LOG"

if grep -q "AUROC" "$LOG" && grep -q "weightedADE R-AUC" "$LOG"; then
  echo "[demo] RESULT: PASS"
else
  echo "[demo] RESULT: FAIL"; exit 1
fi
