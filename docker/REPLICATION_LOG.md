---
venue: IROS
year: 2023
repo: againerju__joodu
url: https://github.com/againerju/joodu
commit: 92c7cc8
paper: Joint Out-of-Distribution Detection and Uncertainty Estimation for Trajectory Prediction
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/joodu.patch, docker/run_demo.sh, docker/preprocess.py, docker/train_stage2.sh, docker/train_stage2.py, docker/download_model.sh, docker/fetch_shifts_subset.sh
base_image: python:3.8-slim-bookworm (+ torch 1.8.0+cu111, PyG 1.7.2, Lightning 1.5.2, Shifts API 81b8094, argoverse-api f886ac5)
gpu_required: optional
data: "downloaded: Shifts SDC evaluation.tar.gz (6.0 GB, 36,804 scenes) and development.tar.gz (5.6 GB, 36,605 scenes) by HTTP range from the upstream tars (renders and the 61 GB train set skipped); released checkpoints joodu.zip (30 MB, Google Drive)"
demo: "released HiVT* + lGMM + E_reg evaluated on the full Shifts eval set (trajectory metrics ID/OOD/full, OOD AUROC, R-AUC); stage 2 (lGMM + E_reg) retrained on in-domain dev scenes with the frozen predictor and re-evaluated; 1-epoch phase-1 smoke training"
run_command: "docker build -t osrr/againerju__joodu:demo . && docker run --rm --gpus all --shm-size 8g -v <data>:/data/Shifts -v <models>:/models osrr/againerju__joodu:demo"
result: success
result_detail: "released models on the full Shifts eval set (36,804 scenes) match the paper: wADE 1.031/1.234/1.072 ID/OOD/full (paper 1.031/1.234/1.072), minADE 0.394/0.473/0.410 (same), NLL -20.41/-16.44/-19.62 (same), OOD AUROC 56.81% (56.8), wADE R-AUC 0.223/0.272/0.232 (0.222/0.272/0.232); stage 2 (lGMM K=6 + E_reg 100 epochs) retrained on 328k in-domain dev agents instead of the train set: AUROC 56.84%, wADE R-AUC 0.224/0.273/0.233; stage 1 not reproduced (64 epochs x 388k scenes), only a 1-epoch dev smoke run (loss 3.5e4 -> 60, 20 min)"
fixes: "args.azure undefined and extra azure argument to ShiftsDataset (ShiftsDataModule); eval.py validation_step(batch, i, eval=True) signature clash; eval.py ran on CPU (moved to CUDA); gdown link broken (direct drive.usercontent URL); bullseye apt 404 (bookworm base); libcusparse.so.11 missing (nvidia-cusparse-cu11); libnvrtc-builtins.so.11.1 symlink; Shifts/argoverse APIs installed --no-deps; parallel scene preprocessing; only the eval/dev members fetched from the 140 GB tars by HTTP range"
image_size: 6.2 GB
build_minutes: 18
work_minutes: 150
date: "2026-12-15"
---

## Summary

JOODU adds two light heads to a frozen HiVT-style trajectory predictor on the Shifts Vehicle
Motion Prediction benchmark: a Gaussian mixture on the 128-d latent scene features (lGMM, K=6)
whose negative log-likelihood is the OOD score, and a small MLP (E_reg) that regresses log(wADE)
as the uncertainty. The released checkpoints evaluated on the full Shifts eval set (36,804
scenes) reproduce Table I (HiVT*) and Table II (lGMM + E_reg) of the paper to the third decimal:
OOD AUROC 56.81 % (paper 56.8), wADE R-AUC 0.223 / 0.272 / 0.232 (ID / OOD / full; paper
0.222 / 0.272 / 0.232). Retraining the paper's contribution, stage 2 (lGMM + E_reg on frozen
predictor features), on the in-domain dev scenes instead of the 61 GB train set gives the same
numbers: AUROC 56.84 %, wADE R-AUC 0.224 / 0.273 / 0.233. Stage 1 (the HiVT predictor, 64 epochs
on 388k scenes on four V100s) is far beyond the budget (~2.5 h per epoch on this laptop plus a
61 GB download); a 1-epoch smoke run on the dev set shows `train.py` works.

## Repository

Python / PyTorch 1.8 / PyG 1.7.2 / Lightning 1.5.2. `train.py` (stage 1: trajectory predictor;
stage 2: lGMM + E_reg on exported features), `eval.py` (evaluates the three models on a Shifts
split), `src/data/shifts_dataset.py` (converts each protobuf scene and its HD map, via the
Argoverse utilities, into a PyG graph `.pt` on first use), `src/eval/evaluator.py` (Shifts metrics,
AUROC, retention curves). No Dockerfile, no tests. Released weights: `joodu.zip` on Google Drive.
The Shifts download script fetches both full tars (129 GB + 11 GB including the BEV renders).

## Steps

1. **Data size.** HEAD requests: `canonical-trn-dev-data.tar` 129.1 GB, `canonical-eval-data.tar`
   11.3 GB. Walking the tar headers with range requests showed the members: `evaluation.tar.gz`
   5.96 GB, `development.tar.gz` 5.58 GB, `train.tar.gz` 61.4 GB, and 67 GB of renders that JOODU
   does not use. Downloaded only evaluation and development (11.5 GB) with 24 parallel range
   requests (single connection ~1 MB/s; aggregate 2-5 MB/s, ~65 min in total). First attempt used
   the header offset instead of the data offset for the eval member (512-byte shift); repaired by
   stripping the header and fetching the missing last 512 bytes; `docker/fetch_shifts_subset.sh`
   has the correct offsets. The full train set (61 GB, >4 h at this bandwidth) was not fetched.
2. **Checkpoints.** `scripts/download_model.sh` (gdown 4.7.1) fails: "Cannot retrieve the public
   link of the file". The file is public; the direct
   `drive.usercontent.google.com/download?id=...&confirm=t` URL works (`docker/download_model.sh`).
3. **Docker.** `python:3.8-slim-bullseye` failed at `apt-get` (bullseye-security 404 after the LTS
   end); switched to `python:3.8-slim-bookworm`. Pip pins from `environment.yml`; Shifts API and
   argoverse-api installed `--no-deps` at pinned commits (their requirements pull wandb,
   transformers, open3d...); `tensorflow-cpu==2.4.4` is still needed because
   `ysdc_dataset_api.dataset` imports TensorFlow at module level. First run:
   `OSError: libcusparse.so.11` from torch-sparse (installed `nvidia-cusparse-cu11`). On GPU:
   `nvrtc: error: failed to open libnvrtc-builtins.so.11.1` (the torch wheel ships it unversioned;
   symlink added).
4. **Upstream bugs** (fixed by `docker/joodu.patch`, applied to the image copy only):
   `ShiftsDataModule.add_shifts_specific_args` reads `args.azure`, which no parser defines
   (AttributeError in both `train.py` and `eval.py`), and passes `self.azure` as a fifth argument
   to `ShiftsDataset(root, split, transform, local_radius)` (TypeError); `eval.py` calls
   `validation_step(batch, i, eval=True)` against `validation_step(self, data, eval=False)`
   ("got multiple values for argument 'eval'"). `eval.py` also never moves the networks to the GPU
   (3 s per batch of 16 on CPU, ~2 h for the eval set); the patch moves models and batches to
   CUDA when available (identical metrics on a 200-scene CPU/GPU check).
5. **Preprocessing.** The upstream conversion is sequential (~0.12 s per scene).
   `docker/preprocess.py` runs the same `process_shifts` over a spawn pool (a fork pool deadlocked)
   with the same raw-path/tag pairing: 36,804 eval scenes in 17 min and 36,605 dev scenes in
   15 min, 0 errors, 16 workers.
6. **Released models on the eval set** (`docker/run_demo.sh`): ~10 min on the GPU (4 GB VRAM).
7. **Stage-2 retraining** (`docker/train_stage2.sh`): features of the frozen released predictor
   on the dev set (465,355 agents in 36,583 scenes, 55,660 OOD agents; 6 min); in-domain agents
   split 80/20 by scene (328,237 fit / 81,458 val); upstream `LGMM(K=6)` fitted on the fit
   features (sklearn EM, converged, 5 min on CPU); upstream `Ereg` trained 100 epochs (lr 1e-3,
   batch 1024, target log(wADE), paper's settings) with checkpoint selection on the ID val loss
   (best 0.418; ~2 min); then `run_demo.sh` with the new heads.
8. **Stage-1 smoke** (`train.py --train_set_name dev --val_set_name dev --max_epochs 1 --T_max 1`,
   default batch 12, stage 2 skipped): 3,051 steps on the 36,605 dev scenes plus validation in
   20 min (3.4-5 it/s, 9 GB VRAM); training loss fell from 3.5e4 to ~60, val minADE 13.5 m,
   val wADE 14.0 m after this single short epoch (the released model: 0.41 m). It only shows
   that the stage-1 code trains; the paper's schedule would be ~2.5 h per epoch on this laptop
   for the full train set (32k steps at batch 12), i.e. ~160 GPU-hours for 64 epochs.

## Result

Released models, full Shifts eval set (`docker/run_demo.sh`):

```
--- Trajectory Prediction Metrics ---
                     	- ID -    	- OOD -   	- FULL -
              minADE:	   0.39401	   0.47292	   0.40980
         weightedADE:	   1.03149	   1.23387	   1.07199
              minFDE:	   0.74801	   0.96845	   0.79213
         weightedFDE:	   2.36744	   2.93318	   2.48066
                 NLL:	 -20.41044	 -16.44044	 -19.61588
--- OOD Detection Metrics ---
               AUROC:	          	          	  56.80786
--- Uncertainty Estimation Metrics ---
   weightedADE R-AUC:	   0.22253	   0.27238	   0.23193
   weightedFDE R-AUC:	   0.51106	   0.66091	   0.53924
[demo] RESULT: PASS
```

Paper, Table I (HiVT*): wADE 1.031 / 1.234 / 1.072, minADE 0.394 / 0.473 / 0.410,
wFDE 2.367 / 2.933 / 2.480, minFDE 0.748 / 0.968 / 0.792, NLL -20.42 / -16.44 / -19.62.
Table II (lGMM + E_reg): AUROC 56.8 %, wADE R-AUC 0.222 / 0.272 / 0.232. All match.

Stage 2 retrained here (lGMM + E_reg on in-domain dev features, `docker/train_stage2.sh`):

```
[stage2] dev: 465355 agents, 55660 OOD, 36583 scenes; mean wADE ID 1.018 OOD 1.103
[stage2] ID agents: fit 328237, val 81458
Initialization converged: True	 time lapse 310.09762s	 ll -13.21752
[stage2] E_reg best val loss 0.4177; saved
               AUROC:	          	          	  56.84073
   weightedADE R-AUC:	   0.22370	   0.27341	   0.23306
   weightedFDE R-AUC:	   0.51335	   0.66324	   0.54155
[demo] RESULT: PASS
```

| | OOD AUROC (%) | wADE R-AUC ID / OOD / full |
|---|---|---|
| paper (lGMM + E_reg) | 56.8 | 0.222 / 0.272 / 0.232 |
| released checkpoints, this run | 56.81 | 0.223 / 0.272 / 0.232 |
| stage 2 retrained on ID dev scenes | 56.84 | 0.224 / 0.273 / 0.233 |

The paper's references for R-AUC: random 0.536, oracle 0.190. Both the OOD gain over chance and
the uncertainty ranking are reproduced; the AUROC is low in absolute terms, as the paper reports.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/againerju__joodu.git
cd againerju__joodu
docker build -t osrr/againerju__joodu:demo .
# data: eval (6.0 GB) and dev (5.6 GB) members only, extracted under <data>
bash docker/fetch_shifts_subset.sh <data>
sh docker/download_model.sh <models>
# released models on the Shifts eval set (~30 min incl. one-time preprocessing)
docker run --rm --gpus all --shm-size 8g -v <data>:/data/Shifts -v <models>:/models \
  osrr/againerju__joodu:demo
# retrain stage 2 (lGMM + E_reg) on the in-domain dev scenes and evaluate it (~45 min)
docker run --rm --gpus all --shm-size 8g -v <data>:/data/Shifts -v <models>:/models -v <out>:/out \
  osrr/againerju__joodu:demo bash docker/train_stage2.sh
# optional stage-1 smoke run (1 epoch on dev, ~20 min)
docker run --rm --gpus all --shm-size 8g -v <data>:/data/Shifts osrr/againerju__joodu:demo \
  python train.py --train_set_name dev --val_set_name dev --max_epochs 1 --T_max 1 \
  --skip_ood_model_training --skip_uncertainty_model_training
```

`<data>` must be writable by uid 1000 (processed `.pt` files, 11-13 GB per split, are written next
to the raw scenes). Without `--gpus all` everything runs on the CPU (eval ~2 h).

## Limitations / notes

- Stage 1 (the HiVT* trajectory predictor) was not retrained: 64 epochs on the 388k-scene train
  set (61 GB, not downloaded) on four V100s in the paper, ~160 GPU-hours on this laptop. Only a
  1-epoch smoke run on the dev set; its metrics are not comparable to the paper.
- Stage 2 was fitted on the in-domain (Moscow, no precipitation) dev scenes, the same
  distribution as the train set the paper uses, but ~1/12 of its size; the E_reg checkpoint was
  selected on an ID dev hold-out (upstream monitors the full dev set, ID + OOD).
- `eval.py` from upstream keeps the networks on the CPU; the patch only adds `.to(device)`.
  `train.py`, `eval.py` and the datamodule do not run unpatched (see Steps 4).
- The Shifts dev/eval preprocessing writes 24 GB of `.pt` files next to 16 GB of raw scenes (~40 GB of disk).
- RTX 3080 Laptop (16 GB): eval used ~4 GB, stage-1 training ~9 GB at the default batch 12; no
  batch size change was needed.
- `docker/fetch_shifts_subset.sh` packages the range download used here (same offsets after the
  512-byte fix, same extraction layout) but was not re-run end to end, to avoid fetching 11.5 GB
  twice.

## Review note (2026-12-15)

Kept as success. The paper's contribution is the joint OOD-detection / uncertainty stage (stage 2),
which was retrained here (on the in-domain dev split instead of the train split) and reproduces
the paper's AUROC and R-AUC to within 0.002. The stage-1 trajectory predictor is the backbone the
method builds on; it was evaluated from the released checkpoint (all Table I metrics identical)
but not retrained, since the paper's schedule is ~160 GPU-hours on this laptop.
