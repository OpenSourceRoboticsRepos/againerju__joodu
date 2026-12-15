# CLAUDE.md

## What this is

JOODU (Wiederer et al., IROS 2023): joint out-of-distribution (OOD) detection and uncertainty
estimation for trajectory prediction on the Shifts Vehicle Motion Prediction dataset. A HiVT-style
trajectory predictor (scene encoder + multi-modal decoder) is trained first; then, with its weights
frozen, two small heads are fitted on its 128-d latent scene features:

- **lGMM** (`src/model/lgmm.py`): sklearn Gaussian mixture (K=6, full covariance) fitted on
  in-domain features; OOD score = negative log-likelihood.
- **E_reg** (`src/model/e_reg.py`): 3-layer MLP (Lightning) regressing log(wADE) of the predictor,
  used as the uncertainty for retention curves (R-AUC).

## Layout

- `train.py`: stage 1 (trajectory predictor, 64 epochs on the 388k-scene train set) and stage 2
  (lGMM + E_reg on exported train-set features, `src/data/joodu_dataset.py`).
- `eval.py`: evaluates the three released models on `--split eval` (or dev) and prints trajectory
  metrics (minADE, wADE, ..., ID / OOD / full), OOD AUROC and R-AUC of each metric.
- `src/data/shifts_dataset.py`: converts each Shifts protobuf scene (+ HD map via the Argoverse
  utilities) into a PyG `TemporalData` `.pt` file under `<split dir>/processed/` on first use
  (sequential; slow). `ood` flag per scene from `sdc.filters`.
- `src/eval/evaluator.py`: metrics via the Shifts API (`ysdc_dataset_api`, `sdc`).
- Data root: `data/Shifts/canonical-eval-data/evaluation`, `data/Shifts/canonical-trn-dev-data/{train,development}`.

## Build and run (Docker)

See the header of `Dockerfile`. Python 3.8, PyTorch 1.8.0+cu111, PyG 1.7.2, Lightning 1.5.2,
Shifts API and argoverse-api installed `--no-deps` at pinned commits.

- `docker/fetch_shifts_subset.sh <data>`: downloads only `evaluation.tar.gz` (6.0 GB) and
  `development.tar.gz` (5.6 GB) from the upstream tars via HTTP ranges (skips renders and train set).
- `docker/download_model.sh <models>`: released checkpoints (joodu.zip, 30 MB) from Google Drive via
  the direct `drive.usercontent.google.com` URL (the README's gdown 4.7.1 call now fails).
- `docker/run_demo.sh` (default CMD): parallel preprocessing (`docker/preprocess.py`), then
  `eval.py` with the released models; ends with `[demo] RESULT: PASS|FAIL`.
- `docker/train_stage2.sh` / `docker/train_stage2.py`: reduced stage-2 retraining (lGMM + E_reg) on ID dev scenes with the
  released frozen predictor; evaluate the result with `run_demo.sh` and `OOD_MODEL=`/`UNC_CKPT=`.
- `docker/joodu.patch` (applied in the image only): `ShiftsDataModule` passed an extra `azure`
  argument to `ShiftsDataset` and read an undefined `args.azure`; `eval.py` called
  `validation_step(batch, i, eval=True)` against the signature `validation_step(data, eval=False)`
  and kept the networks on the CPU (the patch moves them and the batch to CUDA when available).
- Image fixes: `nvidia-cusparse-cu11` for torch-sparse (`libcusparse.so.11`), and a
  `libnvrtc-builtins.so.11.1` symlink in `torch/lib` for the GPU JIT fuser.
- Phase 1 (`train.py`) runs in the image; 64 epochs on the 388k-scene train set is ~2.5 h per
  epoch on an RTX 3080 Laptop, so only a 1-epoch smoke run on the dev set was done.

Mount the data at `/data/Shifts` (writable: processed `.pt` files are written next to the raw
data) and the models at `/models`; use `--gpus all --shm-size 8g`.
