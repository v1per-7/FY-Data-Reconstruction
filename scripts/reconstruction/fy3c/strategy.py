"""MLP and residual CNN paired splits and optimization on the original 31 days."""

import json

import numpy as np
import torch
from torch import nn

from .features import GAP_FRACTION, encode, features
from .metrics import LONG_GAP_DAYS, metrics
from .runtime import DEVICE
from .runtime import scale_guard as guard
from .splits import D, samples, save

BATCH = 192


def pack(data):
    x, y, m = data
    f, _ = features(x)
    assert not np.any(np.isfinite(x[:, :, 12][m]))
    return [
        torch.as_tensor(a, device=DEVICE)
        for a in [np.nan_to_num(x), np.isfinite(x), f[:, :, 2], np.nan_to_num(y), m, f[:, :, 3]]
    ]


def train(tag, seed, modeltype, train_batch, dev, stats, lr, loss_kind, epochs=50):
    name = f"{tag}_{seed}"
    done = D / (name + ".json")
    if done.exists():
        return json.loads(done.read_text())
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = modeltype().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.4)
    history = []
    best = np.inf
    best_epoch = 0
    j = stats["gap"] >= LONG_GAP_DAYS
    for epoch in range(1, epochs + 1):
        batch = train_batch(epoch - 1)
        order = rng.permutation(len(batch[0]))
        err = count = 0
        for step, start in enumerate(range(0, len(order), BATCH), 1):
            guard()
            model.train()
            ids = torch.as_tensor(order[start : start + BATCH], device=DEVICE)
            *inputs, y, m, g = [a[ids] for a in batch]
            p = model(*inputs)
            diff = (p - y) / 0.05
            if loss_kind == "mse":
                loss = diff.square()
            else:
                loss = nn.functional.smooth_l1_loss(
                    diff, torch.zeros_like(diff), beta=0.08, reduction="none"
                )
                if loss_kind == "long":
                    loss = loss * torch.where(g >= LONG_GAP_DAYS, 2.0, 1.0)
            loss = (loss * m).sum() / m.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            err += (diff.detach().abs() * m).sum() * 0.05
            count += m.sum()
            last = start + BATCH >= len(order)
            if not last and not (epoch == 1 and step in (10, 25, 50, 75)):
                continue
            pred = infer(model, dev)
            ae = abs(pred - stats["y"])
            val = float(ae[j].mean())
            history.append(
                {
                    "epoch": epoch,
                    "step": step,
                    "train_mae": float(err / count),
                    "dev_mae": ae.mean(),
                    "dev_long": val,
                    "lr": opt.param_groups[0]["lr"],
                }
            )
            if val < best:
                best = val
                best_epoch = epoch
                best_step = step
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "tag": tag,
                        "seed": seed,
                        "epoch": epoch,
                        "step": step,
                    },
                    D / (name + ".pt"),
                )
                np.save(D / (name + ".npy"), pred)
        schedule.step(val)
        save(name + "_curve.json", history)
        if epoch - best_epoch >= 7:
            break
    result = metrics(np.load(D / (name + ".npy")), stats)
    result.update(
        tag=tag, name=name, epoch=best_epoch, step=best_step, stop=epoch, lr=lr, loss=loss_kind
    )
    print(name, best_epoch, best_step, epoch, result["long"], result["mae"], flush=True)
    save(name + ".json", result)
    return result


@torch.no_grad()
def infer(model, data):
    model.eval()
    out = []
    for i in range(0, len(data[0]), BATCH):
        guard()
        *inputs, _, m, _ = [a[i : i + BATCH] for a in data]
        out.append(model(*inputs)[m].cpu().numpy())
    return np.concatenate(out)


def cached(epoch):
    k = epoch % 12
    path = D / f"view{k}.npz"
    if not path.exists():
        data = pack(samples("random", k))
        np.savez(path, **{str(i): a.cpu().numpy() for i, a in enumerate(data)})
        return data
    with np.load(path) as f:
        return [torch.as_tensor(f[str(i)], device=DEVICE) for i in range(6)]


def tensors(data):
    x, y, m = data
    p = np.concatenate([encode(x[i : i + 256]) for i in range(0, len(x), 256)])
    assert np.isfinite(p).all()
    arr = [p, np.nan_to_num(y), m, p[:, :, GAP_FRACTION] * 31]
    return [torch.as_tensor(a, device=DEVICE) for a in arr]


def views(epoch):
    f = D / f"weights_input{epoch % 12}.npz"
    if f.exists():
        with np.load(f) as p:
            return [torch.as_tensor(p[str(k)], device=DEVICE) for k in range(4)]
    data = tensors(samples("random", epoch))
    np.savez_compressed(f, **{str(i): a.cpu().numpy() for i, a in enumerate(data)})
    return data
