"""Fit all stage-3 arms on the previous mixed masks, select only on 2018."""

import json

import numpy as np
import torch
from fy3c.adaptive import DETAIL as D
from fy3c.io import js
from fy3c.models.adaptive import AdaptiveIF
from fy3c.runtime import B2_MEMORY_FRACTION, DEVICE, SEEDS, configure_device, guard

MODES = ["fixed", "rule", "learn"]
CONFIG = dict(
    seeds=SEEDS,
    policies=MODES,
    epochs=36,
    patience=7,
    lr=0.003,
    batch=384,
    objective="window-normalized Smooth L1 beta .004, double weight >=7 days",
    dev="mean window MAE balanced across long, donor and shorter",
    frozen="IF_2_5_{31,61,91} seed 20261026",
    primary="2019 30/45/60 point MAE vs same91 and fixed, 2000 paired block bootstrap",
    rule="first bracketed window with >=2 calibrated neighbors, else 91",
)


def load(key):
    with np.load(D / f"{key}.npz") as h:
        return dict(h)


def pack(data):
    ids = data["n91"] > 0
    y, m, gap, z = [
        torch.as_tensor(data[k][ids], device=DEVICE) for k in ["truth", "score", "gap", "z"]
    ]
    weights = m.float() * (1 + (gap >= 7).float())
    weights /= weights.sum(1, keepdim=True)
    length = data["length"][ids]
    return z, y, m, weights, length


@torch.no_grad()
def evaluate(model, dev):
    z, y, m, _, length = dev
    model.eval()
    out = []
    for t in z.split(CONFIG["batch"]):
        guard()
        out.append(model(t))
    p = torch.cat(out)
    e = ((abs(p - y) * m).sum(1) / m.sum(1)).cpu().numpy()
    assert np.isfinite(e).all()
    return [e[i].mean().item() for i in [length >= 30, length == 0, (length > 0) & (length < 30)]]


def fit(mode, seed, train, dev, *, factory=AdaptiveIF, folder=D):
    key = f"{mode}_{seed}"
    if (folder / f"{key}.json").exists():
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = factory(mode).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=CONFIG["lr"], weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.4, patience=2)
    z, y, _, weights, _ = train
    best = np.inf
    history = []
    for e in range(1, CONFIG["epochs"] + 1):
        net.train()
        total = 0
        order = torch.as_tensor(rng.permutation(len(z)), device=DEVICE)
        for i in order.split(CONFIG["batch"]):
            guard()
            opt.zero_grad(set_to_none=True)
            p = net(z[i])
            loss = (
                (
                    torch.nn.functional.smooth_l1_loss(p, y[i], beta=0.004, reduction="none")
                    * weights[i]
                )
                .sum(1)
                .mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(i)
        scores = evaluate(net, dev)
        metric = float(np.mean(scores))
        history.append(
            dict(
                epoch=e,
                lr=opt.param_groups[0]["lr"],
                train=total.item() / len(z),
                dev=metric,
                long=scores[0],
                donor=scores[1],
                shorter=scores[2],
            )
        )
        if metric < best:
            best = metric
            best_epoch = e
            torch.save(net.state_dict(), folder / f"{key}.pt")
        sched.step(metric)
        js(folder / f"{key}_curve.json", history)
        if e - best_epoch >= CONFIG["patience"]:
            break
    print(key, best_epoch, e, history[best_epoch - 1], flush=True)
    js(folder / f"{key}.json", dict(seed=seed, mode=mode, stop=e, selected=history[best_epoch - 1]))


if __name__ == "__main__":
    configure_device(B2_MEMORY_FRACTION)
    assert (D / "prepared.json").exists()
    js(D / "config.json", CONFIG)
    train = pack(load("mix"))
    dev = pack(load("2018"))
    assert len(train[0]) == 17768 and len(dev[0]) == 3558
    for s in SEEDS:
        for mode in MODES:
            fit(mode, s, train, dev)
    js(
        D / "frozen.json",
        dict(
            complete=True,
            runs=[json.loads((D / f"{m}_{s}.json").read_text()) for m in MODES for s in SEEDS],
        ),
    )
