"""Run the day-one FY-3C benchmark, using only training and validation years."""
import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np
import torch

from fy3c_benchmark_models import CAPACITIES, CenterPrediction, architecture_settings
from fy3c_benchmark_protocol import (CENTER, OUTPUT, PATCHES, REFERENCE, SCENES,
                                    SPLIT_SEED, TRAIN_SEED, YEARS, baselines, masked,
                                    metrics, prepare, training_remove)
from run_fy3c_cnn_moderntcn import build_config, dump, tensor_input
from run_fy3c_spatiotemporal_pilot import InMemoryThermalGuard


def say(message):
    print(message, flush=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Fit:
    def __init__(self, name, capacity, mean, std, recipe):
        torch.manual_seed(TRAIN_SEED)
        self.model = CenterPrediction(name, capacity).cuda()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=.001)
        self.rng = np.random.default_rng(TRAIN_SEED + 3000)
        self.mean, self.std, self.recipe = mean, std, recipe
        self.guard = InMemoryThermalGuard()

    def predict(self, values):
        x, visible = tensor_input(values, self.mean, self.std, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = self.model(x, visible)
        return prediction.float()

    def update(self, truth):
        self.guard()
        values, hidden = masked(truth, training_remove(truth, self.rng, self.recipe))
        count = int(hidden.sum())
        if not count:
            return 0., 0
        selection = torch.from_numpy(hidden).cuda()
        labels = (torch.from_numpy(truth[:, :, CENTER]).cuda()[selection] - self.mean) / self.std
        self.optimizer.zero_grad(set_to_none=True)
        loss = (self.predict(values)[selection] - labels).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        return loss.item(), count

    def epoch_batches(self, train, batch):
        order = self.rng.permutation(len(train))
        self.model.train()
        for start in range(0, len(train), batch):
            yield self.update(train[order[start:start + batch]])

    @torch.no_grad()
    def validate(self, validation, labels, batch):
        self.model.eval()
        results = {}
        for scene, (visible, score) in validation.items():
            predictions = []
            for start in range(0, len(visible), batch):
                self.guard()
                predictions.append(self.predict(visible[start:start+batch]).cpu().numpy())
            results[scene] = metrics(np.concatenate(predictions) * self.std + self.mean, labels, score)
        return results


def smoke(name, capacity, train, labels, validation, batch, mean, std, recipe, steps):
    job = Fit(name, capacity, mean, std, recipe)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    done = 0
    while done < steps:
        for loss, count in job.epoch_batches(train, batch):
            if count:
                done += 1
            if steps >= 200 and done and done % 50 == 0:
                say(f"Smoke {name} {capacity}, batch {batch}: {done}/{steps}")
            if done == steps:
                break
    torch.cuda.synchronize()
    seconds_per_step = (time.monotonic() - start) / steps
    start = time.monotonic()
    check = validation if steps > 1 else {
        scene: (x[:batch], score[:batch]) for scene, (x, score) in validation.items()}
    job.validate(check, labels if steps > 1 else labels[:batch], batch)
    epoch_seconds = seconds_per_step * math.ceil(len(train) / batch) + time.monotonic() - start
    if steps >= 200:
        peak = torch.cuda.max_memory_reserved() / 1024**2
        say(f"Smoke {name}: {seconds_per_step:.3f} s per step, estimated {epoch_seconds:.1f} s per epoch, {peak:.0f} MiB reserved")
    return epoch_seconds


def fit(name, capacity, train, labels, validation, batch, mean, std, recipe, epochs, details, status):
    folder = details / f"{name}_{capacity}_seed{TRAIN_SEED}"
    configuration = dict(model=name, capacity=capacity, seed=TRAIN_SEED, batch_size=batch,
                         max_epochs=epochs, patience=8, learning_rate=.001,
                         precision="bfloat16 autocast", architecture=architecture_settings(name, capacity))
    done = folder / "complete.json"
    if done.exists():
        record = json.loads(done.read_text(encoding="utf-8"))
        if record["configuration"] != configuration:
            raise ValueError(f"Saved configuration differs: {folder}")
        return record
    dump(folder / "config.json", configuration)
    job = Fit(name, capacity, mean, std, recipe)
    best, stale, history = float("inf"), 0, []
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        weighted_loss, targets = 0., 0
        for loss, count in job.epoch_batches(train, batch):
            weighted_loss += loss * count
            targets += count
        scores = job.validate(validation, labels, batch)
        val = float(np.mean([result["mae"] for result in scores.values()]))
        train_mse = weighted_loss / targets
        history.append(dict(epoch=epoch, train_mse=train_mse, validation_macro_mae=val, scenes=scores))
        dump(folder / "epochs.json", history)
        if val < best:
            best, stale, best_epoch, best_scores = val, 0, epoch, scores
            torch.save({"state_dict": job.model.state_dict(), "configuration": configuration,
                        "epoch": epoch, "mean": mean, "std": std}, folder / "best_model.pt")
        else:
            stale += 1
        dump(status, dict(stage="screening", model=name, capacity=capacity, epoch=epoch,
                          validation_macro_mae=val, best_epoch=best_epoch))
        say(f"{name} {capacity} {epoch:02d}/{epochs:02d} | MSE {train_mse:.5f} | MAE {val:.5f}")
        if stale >= 8:
            break
    record = dict(configuration=configuration, epochs=epoch, best_epoch=best_epoch,
                  validation_macro_mae=best, scenes=best_scores,
                  fit_seconds=round(time.monotonic() - started, 1),
                  checkpoint=str(folder / "best_model.pt"))
    dump(done, record)
    return record


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    details = args.output / "details"
    details.mkdir(parents=True, exist_ok=True)
    (args.output / "core_results").mkdir(exist_ok=True)
    status = args.output / "run_status.json"
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dump(status, {"stage": "preparing"})
    train, labels, validation, fixed, mean, std = prepare()
    np.savez_compressed(details / "fixed_protocol_2018.npz", **fixed)
    prior = build_config(argparse.Namespace(seeds=[TRAIN_SEED], max_epochs=40, patience=8,
                                            batch_size=64), None)
    recipe = {key: prior[key] for key in ("mask_modes", "mask_probabilities", "gap_lengths", "gap_probabilities")}
    base_scores = {}
    for scene, (visible, score) in validation.items():
        linear, neighbor, no_center, count = baselines(visible, mean)
        has_context = np.isfinite(visible).any(axis=(1, 2))
        base_scores[scene] = dict(linear=metrics(linear, labels, score),
                                  neighbor_mean=metrics(neighbor, labels, score),
                                  linear_mean_fraction=float(no_center[score].mean()),
                                  neighbor_mean_fallback_fraction=float((no_center & (count == 0))[score].mean()),
                                  no_window_observation_fraction=float(
                                      np.broadcast_to(~has_context[:, None], score.shape)[score].mean()))
    dump(details / "baselines_2018.json", base_scores)
    config = dict(train_years=YEARS, validation_year=2018, evaluation_year=2019,
                  patch_shape=[31, 5, 5], center=CENTER, train_windows=len(train),
                  validation_windows=len(labels), scenes=SCENES, split_seed=SPLIT_SEED,
                  partition_sizes={key: len(fixed[key]) for key in ("train_ids","held_ids","buffer_ids","held_blocks")},
                  mean=mean, std=std, masks=recipe, cache_sha256={p.name: digest(p) for p in (REFERENCE, PATCHES)})
    dump(args.output / "config.json", config)
    say(f"Prepared {len(train)} train windows and {len(labels)} validation windows.")
    if args.prepare_only:
        dump(status, {"stage": "prepared"})
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected CUDA with bfloat16 support")
    batch = 64
    deferred, selected = {}, {}
    inputs = (train, labels, validation)
    for name, capacities in CAPACITIES.items():
        dump(status, dict(stage="batch_check", model=name, batch=batch))
        while True:
            try:
                smoke(name, max(capacities), *inputs, batch, mean, std, recipe, 1)
                break
            except torch.cuda.OutOfMemoryError:
                if batch == 32:
                    deferred[name] = "OOM at batch 32"
                    break
                batch = 32
                say("Batch 64 ran out of memory. All experiments will use batch 32.")
            finally:
                cleanup()
    config.update(batch_size=batch, learning_rate=.001, patience=8, precision="bfloat16 autocast",
                  loss="MSE on originally observed and artificially hidden center values",
                  selection="2018 equal-weight seven-scene MAE", torch=torch.__version__)
    dump(args.output / "config.json", config)
    for name, capacities in CAPACITIES.items():
        if name in deferred:
            continue
        dump(status, dict(stage="smoke", model=name, batch=batch))
        try:
            epoch_seconds = smoke(name, max(capacities), *inputs, batch, mean, std, recipe, 200)
        except (RuntimeError, FloatingPointError, ValueError) as exc:
            deferred[name] = str(exc)
            say(f"Deferred {name}: {exc}")
            continue
        finally:
            cleanup()
        epochs = min(40, max(1, int(900 / epoch_seconds)))
        seeds = [20261026, 20261027] if epochs < 40 else [20261026, 20261027, 20261028]
        say(f"Screen {name}: up to {epochs} epochs each, proposed confirmation seeds {seeds}")
        records = []
        for capacity in capacities:
            records.append(fit(name, capacity, *inputs, batch, mean, std, recipe, epochs, details, status))
            cleanup()
        if any(record["fit_seconds"] > 900 for record in records):
            seeds = seeds[:2]
        selected[name] = dict(winner=min(records, key=lambda result: result["validation_macro_mae"]),
                              candidates=records, confirmation_seeds=seeds)
        dump(details / "selection_2018.json", dict(selected=selected, deferred=deferred))
    dump(details / "selection_2018.json", dict(selected=selected, deferred=deferred))
    dump(status, dict(stage="day_one_complete" if not deferred else "day_one_partial",
                      screened=list(selected), deferred=deferred))


if __name__ == "__main__":
    main()
