"""Transparent training wrapper around the authors' original, MIT-licensed SAITS."""

from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from official_saits.saits import SAITS as OriginalSAITS


class SAITSPilot:
    """Small experiment wrapper; no change to the upstream SAITS architecture."""

    def __init__(
        self, *, n_steps, n_features, n_layers, d_model, n_heads, d_k, d_v,
        d_ffn, dropout, batch_size, epochs, patience, device, saving_path,
        mask_rate=0.2, seed=20261026, training_mask_mode="random",
        block_lengths=(3, 7, 14), core_steps=None, batch_guard=None, **unused,
    ):
        self.device = torch.device(device)
        self.batch_size, self.epochs, self.patience = batch_size, epochs, patience
        self.mask_rate = mask_rate
        if training_mask_mode not in ("random", "mixed"):
            raise ValueError("training_mask_mode must be random or mixed")
        self.training_mask_mode = training_mask_mode
        self.block_lengths = tuple(block_lengths)
        self.core_steps = core_steps or n_steps
        self.batch_guard = batch_guard
        self.masking_counts = {"random": 0, "block": 0, "fallback_random": 0}
        self.rng = np.random.default_rng(seed)
        self.output = Path(saving_path).parent
        self.checkpoints = Path(saving_path)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self.architecture = dict(
            n_groups=n_layers, n_group_inner_layers=1, d_time=n_steps,
            d_feature=n_features, d_model=d_model, d_inner=d_ffn,
            n_head=n_heads, d_k=d_k, d_v=d_v, dropout=dropout,
            input_with_mask=True, param_sharing_strategy="inner_group",
            MIT=True, device=str(self.device), diagonal_attention_mask=True,
        )
        self.net = OriginalSAITS(**self.architecture).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)
        self.best_epoch, self.best_validation_mae = 0, float("inf")
        self.history = []
        self.normalization_std = 1.0
        self.normalization_mean = 0.0
        self._started = time.time()
        self.status_file = self.output / "status.json"
        self._status("initialized", parameters=sum(p.numel() for p in self.net.parameters()))

    def _log(self, text):
        print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)

    def _status(self, stage, **fields):
        record = dict(
            stage=stage, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            elapsed_seconds=round(time.time() - self._started, 2),
            best_epoch=self.best_epoch,
            best_validation_mae_normalized=(
                self.best_validation_mae if np.isfinite(self.best_validation_mae) else None
            ),
            **fields,
        )
        self.status_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

    def _inputs(self, x, truth):
        visible = np.isfinite(x)
        hidden = np.isfinite(truth) & ~visible
        return {
            "X": torch.from_numpy(np.nan_to_num(x)).to(self.device),
            "missing_mask": torch.from_numpy(visible.astype(np.float32)).to(self.device),
            "X_holdout": torch.from_numpy(np.nan_to_num(truth)).to(self.device),
            "indicating_mask": torch.from_numpy(hidden.astype(np.float32)).to(self.device),
        }

    def _mask_training_batch(self, truth):
        # Mask only actually observed entries; use fresh masks each epoch/batch.
        x = truth.copy()
        for i in range(truth.shape[0]):
            offset = (truth.shape[1] - self.core_steps) // 2
            all_indices = np.flatnonzero(np.isfinite(truth[i].reshape(-1)))
            targets = np.flatnonzero(
                np.isfinite(truth[i, offset:offset+self.core_steps, 0])
            ) + offset
            if targets.size and all_indices.size > 1:
                if self.training_mask_mode == "mixed" and self.rng.random() < 0.5:
                    length = int(self.rng.choice(self.block_lengths))
                    # Place the synthetic gap in the same core date range for
                    # both window sizes. Natural missingness remains untouched.
                    for _ in range(20):
                        start = offset + int(self.rng.integers(0, self.core_steps-length+1))
                        selected = targets[(targets >= start) & (targets < start+length)]
                        if 0 < selected.size < all_indices.size:
                            x[i].reshape(-1)[selected] = np.nan
                            self.masking_counts["block"] += 1
                            break
                    else:
                        self.masking_counts["fallback_random"] += 1
                        count = min(targets.size, max(1, round(targets.size*self.mask_rate)))
                        chosen = self.rng.choice(targets, size=count, replace=False)
                        if chosen.size == all_indices.size and all_indices.size > 1:
                            chosen = chosen[:-1]
                        if chosen.size:
                            x[i].reshape(-1)[chosen] = np.nan
                    continue
                count = min(targets.size, max(1, round(targets.size * self.mask_rate)))
                chosen = self.rng.choice(targets, size=count, replace=False)
                if chosen.size == all_indices.size and all_indices.size > 1:
                    chosen = chosen[:-1]
                if chosen.size:
                    x[i].reshape(-1)[chosen] = np.nan
                self.masking_counts["random"] += 1
        return x

    def _guard(self):
        if self.batch_guard is not None:
            self.batch_guard()

    def fit(self, train_set, val_set):
        train, vx, vt = train_set["X"], val_set["X"], val_set["X_ori"]
        batches = (len(train) + self.batch_size - 1) // self.batch_size
        stale, best_weights = 0, None
        self._log(f"{getattr(self, 'model_name', 'Original SAITS')} parameters={sum(p.numel() for p in self.net.parameters()):,}; "
                  f"Adam lr=0.001; {batches} batches/epoch; fresh observed-value masks per batch")
        for epoch in range(1, self.epochs + 1):
            epoch_start = time.time()
            self.net.train()
            order = self.rng.permutation(len(train))
            loss_total, ort_total, mit_total, weight = 0.0, 0.0, 0.0, 0
            for batch_index, offset in enumerate(range(0, len(train), self.batch_size), 1):
                self._guard()
                truth = train[order[offset:offset + self.batch_size]]
                x = self._mask_training_batch(truth)
                inputs = self._inputs(x, truth)
                self.optimizer.zero_grad(set_to_none=True)
                results = self.net(inputs, stage="train")
                loss = results["reconstruction_loss"] + results["imputation_loss"]
                if not torch.isfinite(loss):
                    self._status("failed", reason="nonfinite training loss", epoch=epoch)
                    raise FloatingPointError(f"Nonfinite training loss at epoch={epoch}, batch={batch_index}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.optimizer.step()
                n = len(truth)
                loss_total += loss.item() * n
                ort_total += results["reconstruction_loss"].item() * n
                mit_total += results["imputation_loss"].item() * n
                weight += n
                if batch_index == 1 or batch_index % 100 == 0 or batch_index == batches:
                    self._log(f"epoch={epoch:02d}/{self.epochs} batch={batch_index}/{batches} "
                              f"train_loss={loss_total/weight:.5f}")
                    self._status("training", epoch=epoch, batch=batch_index, batches=batches)
            self.net.eval()
            absolute_sum, squared_sum, count = 0.0, 0.0, 0
            with torch.no_grad():
                for offset in range(0, len(vx), self.batch_size):
                    self._guard()
                    x, truth = vx[offset:offset+self.batch_size], vt[offset:offset+self.batch_size]
                    inputs = self._inputs(x, truth)
                    estimate, _ = self.net.impute(inputs)
                    hidden = inputs["indicating_mask"].bool()
                    error = estimate[hidden] - inputs["X_holdout"][hidden]
                    absolute_sum += error.abs().sum().item()
                    squared_sum += error.square().sum().item()
                    count += error.numel()
            if count == 0:
                raise ValueError("Validation has no artificially hidden observations")
            mae, rmse = absolute_sum / count, (squared_sum / count) ** 0.5
            improved = mae < self.best_validation_mae
            if improved:
                self.best_validation_mae, self.best_epoch, stale = mae, epoch, 0
                best_weights = copy.deepcopy({k: v.detach().cpu() for k, v in self.net.state_dict().items()})
                torch.save(
                    dict(state_dict=best_weights, architecture=self.architecture,
                         epoch=epoch, validation_mae_normalized=mae,
                         normalization_mean=self.normalization_mean,
                         normalization_std=self.normalization_std),
                    self.checkpoints / "best_model.pt",
                )
            else:
                stale += 1
            row = dict(
                epoch=epoch, train_loss=loss_total/weight, train_ort=ort_total/weight,
                train_mit=mit_total/weight, val_mae_normalized=mae,
                val_rmse_normalized=rmse, val_mae_cm3_cm3=mae*self.normalization_std,
                val_rmse_cm3_cm3=rmse*self.normalization_std,
                seconds=time.time()-epoch_start, improved=int(improved),
            )
            self.history.append(row)
            with (self.output / "epoch_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(self.history)
            self._log(f"EPOCH {epoch:02d} train={row['train_loss']:.5f} "
                      f"val_MAE={mae*self.normalization_std:.5f} "
                      f"val_RMSE={rmse*self.normalization_std:.5f} cm3/cm3 "
                      f"time={row['seconds']:.1f}s best_epoch={self.best_epoch} "
                      f"stale={stale}/{self.patience}")
            self._status("epoch_completed", **row)
            if stale >= self.patience:
                self._log(f"Early stopping at epoch {epoch}; restoring epoch {self.best_epoch}")
                break
        if best_weights is None:
            raise RuntimeError("No valid model checkpoint was created")
        self.net.load_state_dict(best_weights)
        self.net.eval()
        self._status("trained", epochs_completed=len(self.history))

    def impute(self, dataset):
        x = dataset["X"]
        predictions = []
        self.net.eval()
        with torch.no_grad():
            for offset in range(0, len(x), self.batch_size):
                self._guard()
                chunk = x[offset:offset+self.batch_size]
                out, _ = self.net.impute(self._inputs(chunk, chunk))
                predictions.append(out.cpu().numpy())
        return np.concatenate(predictions, axis=0)
