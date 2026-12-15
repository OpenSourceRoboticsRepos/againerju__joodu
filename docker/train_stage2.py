"""Reduced re-training of JOODU's second stage (lGMM OOD detector + E_reg uncertainty net).

The paper fits both on latent features of the frozen trajectory predictor over the Shifts
*train* set (388k in-domain scenes, 61 GB). This script uses only the in-domain (ID) scenes of
the Shifts *development* set instead (5.6 GB download), split 80/20 by scene into fit / val.
It reuses the repository's classes: TrajPredEncoderDecoder (released checkpoint, frozen),
LGMM (K=6, full covariance) and Ereg (100 epochs, lr 1e-3, batch 1024, target log(wADE)).

Usage: python docker/train_stage2.py --traj_pred_model_path <ckpt> --out <dir>
Writes <out>/lgmm.joblib and <out>/e_reg.ckpt (then evaluate with docker/run_demo.sh).
"""
import argparse
import os
import sys

import numpy as np
import pytorch_lightning as pl
import torch
from torch_geometric.data import DataLoader as GeoLoader
from tqdm import tqdm
from ysdc_dataset_api.evaluation.metrics import compute_all_aggregator_metrics

sys.path.insert(0, os.getcwd())
from src.data.shifts_dataset import ShiftsDataset  # noqa: E402
from src.eval.evaluator import Evaluator  # noqa: E402
from src.model.e_reg import Ereg  # noqa: E402
from src.model.lgmm import LGMM  # noqa: E402
from src.model.traj_pred import TrajPredEncoderDecoder  # noqa: E402


def extract_features(model, dataset, device, batch_size, workers):
    """Latent features h, wADE and OOD flag per target agent, plus a scene index."""
    loader = GeoLoader(dataset, batch_size=batch_size, shuffle=False,
                       num_workers=workers, pin_memory=True)
    evaluator = Evaluator()
    feats, wade, ood, scene = [], [], [], []
    offset = 0
    for batch in tqdm(loader):
        with torch.no_grad():
            agent_index = batch.agent_index[batch.valid].cpu().numpy().tolist()
            n_scenes = int(batch.num_graphs)
            if agent_index:
                y = batch.y[agent_index].cpu().numpy()
                batch = batch.to(device)
                model.validation_step(batch, eval=True)
                y_hat, pi, _ = model.get_predictions(agent_index, numpy=True)
                y_hat, pi = evaluator.select_top_d_trajectories(y_hat, pi)
                metrics = compute_all_aggregator_metrics(pi, y_hat, y)
                feats.append(model.get_latent_features()[agent_index].cpu().numpy())
                wade.append(np.asarray(metrics["weightedADE"]))
                ood.append(batch.ood[agent_index].cpu().numpy())
                scene.append(batch.batch[agent_index].cpu().numpy() + offset)
            offset += n_scenes
    return (np.concatenate(feats), np.concatenate(wade),
            np.concatenate(ood).astype(bool), np.concatenate(scene))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj_pred_model_path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shifts_root", default=os.path.join(os.getcwd(), "data", "Shifts"))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--K", type=int, default=6)
    parser.add_argument("--e_reg_max_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()
    pl.seed_everything(2022)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TrajPredEncoderDecoder.load_from_checkpoint(
        checkpoint_path=args.traj_pred_model_path, parallel=False)
    model.eval().to(device)

    cache = os.path.join(args.out, f"{args.split}_features.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        h, wade, ood, scene = d["h"], d["wade"], d["ood"], d["scene"]
    else:
        dataset = ShiftsDataset(root=args.shifts_root, split=args.split,
                                local_radius=model.hparams.local_radius)
        h, wade, ood, scene = extract_features(
            model, dataset, device, args.batch_size, args.num_workers)
        np.savez(cache, h=h, wade=wade, ood=ood, scene=scene)
    print(f"[stage2] {args.split}: {len(h)} agents, {int(ood.sum())} OOD, "
          f"{len(np.unique(scene))} scenes; mean wADE ID {wade[~ood].mean():.3f} "
          f"OOD {wade[ood].mean():.3f}")

    # in-domain agents only, split by scene
    id_scenes = np.unique(scene[~ood])
    rng = np.random.default_rng(2022)
    val_scenes = rng.choice(id_scenes, int(len(id_scenes) * args.val_fraction), replace=False)
    is_val = np.isin(scene, val_scenes)
    fit_mask, val_mask = ~ood & ~is_val, ~ood & is_val
    print(f"[stage2] ID agents: fit {fit_mask.sum()}, val {val_mask.sum()}")

    def as_loader(mask, shuffle):
        tensors = torch.utils.data.TensorDataset(
            torch.tensor(h[mask]).float(),
            torch.log(torch.tensor(wade[mask]).float() + 1e-3))
        return torch.utils.data.DataLoader(
            tensors, batch_size=1024, shuffle=shuffle,
            collate_fn=lambda b: {"h": torch.stack([x[0] for x in b]),
                                  "e": torch.stack([x[1] for x in b])})

    # lGMM on ID features (upstream class: K=6, full covariance, EM from k-means init)
    lgmm = LGMM(K=args.K)
    lgmm.train(as_loader(fit_mask, False))
    lgmm.export_model(os.path.join(args.out, "lgmm.joblib"))
    print("[stage2] lGMM fitted and saved")

    # E_reg: MLP regressing log(wADE) from h (upstream class and hyper-parameters)
    ereg = Ereg()
    ckpt_cb = pl.callbacks.ModelCheckpoint(monitor="val_uncertainty_loss", mode="min",
                                           dirpath=args.out, filename="e_reg_best")
    trainer = pl.Trainer(max_epochs=args.e_reg_max_epochs, gpus=1 if device.type == "cuda" else 0,
                         callbacks=[ckpt_cb], default_root_dir=args.out,
                         enable_progress_bar=False)
    trainer.fit(ereg, as_loader(fit_mask, True), as_loader(val_mask, False))
    os.replace(ckpt_cb.best_model_path, os.path.join(args.out, "e_reg.ckpt"))
    print(f"[stage2] E_reg best val loss {float(ckpt_cb.best_model_score):.4f}; saved")


if __name__ == "__main__":
    main()
