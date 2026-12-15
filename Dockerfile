# JOODU (IROS 2023): joint OOD detection and uncertainty estimation for trajectory prediction.
#
# Build:
#   docker build -t osrr/againerju__joodu:demo .
#
# Data (not in the image): the Shifts Vehicle Motion Prediction data, extracted so that
#   <data>/canonical-eval-data/evaluation/...      (evaluation.tar.gz, 6.0 GB)
#   <data>/canonical-trn-dev-data/development/...  (development.tar.gz, 5.6 GB, only for training)
# docker/fetch_shifts_subset.sh downloads just these two members (no renders, no 61 GB train set).
# Released checkpoints (Google Drive, ~30 MB) go to <models>; docker/download_model.sh fetches them.
#
# Evaluate the released IROS 2023 models on the Shifts eval set (Table I/II of the paper):
#   docker run --rm --gpus all --shm-size 8g -v <data>:/data/Shifts -v <models>:/models \
#     --name osrr_joodu osrr/againerju__joodu:demo
# Train the second stage (lGMM + E_reg) on in-domain dev scenes and evaluate it:
#   docker run --rm --gpus all --shm-size 8g -v <data>:/data/Shifts -v <models>:/models \
#     -v <out>:/out --name osrr_joodu osrr/againerju__joodu:demo bash docker/train_stage2.sh
FROM python:3.8-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git patch unzip \
    && rm -rf /var/lib/apt/lists/*

# Versions follow environment.yml (PyTorch 1.8.0 / CUDA 11.1, PyG 1.7.2, Lightning 1.5.2).
RUN pip install setuptools==59.5.0 wheel \
    && pip install torch==1.8.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html \
    && pip install torch-scatter==2.0.8 torch-sparse==0.6.12 \
       -f https://data.pyg.org/whl/torch-1.8.0+cu111.html \
    && pip install torch-geometric==1.7.2 pytorch-lightning==1.5.2 torchmetrics==0.9.3 \
       numpy==1.19.5 pandas==1.4.4 scipy==1.9.1 scikit-learn==1.1.2 joblib==1.1.0 \
       matplotlib==3.5.3 numba==0.56.0 transforms3d==0.4 protobuf==3.20.3 tqdm \
       opencv-python-headless==4.6.0.66 tensorflow-cpu==2.4.4 gdown==4.7.1 \
       typing-extensions==3.7.4.3

# Shifts SDC API (ysdc_dataset_api, sdc) and the Argoverse map utilities, pinned, without their
# heavy optional dependencies (wandb, transformers, open3d, ...), which JOODU does not use.
RUN git clone https://github.com/Shifts-Project/shifts.git /opt/shifts \
    && git -C /opt/shifts checkout 81b8094 \
    && pip install --no-deps /opt/shifts/sdc \
    && pip install --no-deps git+https://github.com/argoai/argoverse-api.git@f886ac5

# torch-sparse's CUDA build links against libcusparse.so.11, which the torch wheel does not ship;
# the wheel's NVRTC (used by the JIT fuser on GPU) looks for libnvrtc-builtins.so.11.1, which the
# wheel ships without the version suffix.
ARG SP=/usr/local/lib/python3.8/site-packages
RUN pip install nvidia-cusparse-cu11==11.7.5.86 \
    && ln -s $SP/torch/lib/libnvrtc-builtins.so $SP/torch/lib/libnvrtc-builtins.so.11.1
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.8/site-packages/nvidia/cusparse/lib:/usr/local/lib/python3.8/site-packages/torch/lib

WORKDIR /joodu
COPY . /joodu
# Upstream bug fix applied to the image copy only: ShiftsDataModule passed an extra `azure`
# argument to ShiftsDataset and read an undefined `args.azure`; eval.py passed the batch index as
# `eval` to validation_step and kept the networks on the CPU.
RUN patch -p1 < docker/joodu.patch \
    && mkdir -p data experiments \
    && ln -s /data/Shifts data/Shifts \
    && useradd -m -u 1000 joodu && chown -R joodu /joodu

USER joodu
CMD ["bash", "docker/run_demo.sh"]
