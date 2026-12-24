"""B1/B2: short-window evaluation and extended temporal contexts. No regional training."""

import json

import numpy as np
import torch
from torch import nn

from fy3c.batches import epochdata, prepare, tensor
from fy3c.inference import predict
from fy3c.io import js
from fy3c.metrics import LONG_GAP_DAYS
from fy3c.models.residual import ResidualModel
from fy3c.models.residual import model_for as build_model
from fy3c.paths import B
from fy3c.runtime import B2_MEMORY_FRACTION, DEVICE, SEEDS, configure_device, guard

Model = ResidualModel


def model_for(tag):
    return build_model(tag, DEVICE)


def train(tag, dev, seed=SEEDS[0]):
    name = tag + "_" + str(seed)
    fn = B / (name + ".json")
    if fn.exists():
        return json.loads(fn.read_text())
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = model_for(tag)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.0001)
    labels = dev[2].numpy()
    mask = labels[:, :, 1] > 0
    long = mask & (labels[:, :, 2] >= LONG_GAP_DAYS)
    best = 1
    curve = []
    batch = 96
    for e in range(1, 9):
        if e in (5, 7):
            for p in opt.param_groups:
                p["lr"] *= 0.5
        data = epochdata(e - 1)
        order = rng.permutation(len(data[0]))
        total = den = 0
        for start in range(0, len(order), batch):
            guard()
            idx = order[start : start + batch]
            x, b, label = [v[idx].to(DEVICE) for v in data]
            net.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=DEVICE == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                est = net(x, b)
            w = label[:, :, 1] * (1 + (label[:, :, 2] >= LONG_GAP_DAYS).float())
            loss = (
                nn.functional.smooth_l1_loss(est, label[:, :, 0], beta=0.004, reduction="none") * w
            ).sum() / w.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * w.sum()
            den += w.sum()
            if (e == 1 and start in (9 * batch, 49 * batch)) or start + batch >= len(order):
                y = predict(net, dev)
                ae = abs(y - labels[:, :, 0])
                val = float(ae[long].mean())
                curve.append(
                    dict(
                        epoch=e,
                        step=start // batch + 1,
                        loss=float(total / den),
                        val_long=val,
                        val_mae=float(ae[mask].mean()),
                    )
                )
                if val < best:
                    best = val
                    record = curve[-1]
                    torch.save(net.state_dict(), B / (name + ".pt"))
                    np.save(B / (name + ".npy"), y)
        js(B / (name + "_curve.json"), curve)
        if e - record["epoch"] >= 3:
            break
    result = dict(tag=tag, seed=seed, stop=e, **record)
    js(fn, result)
    print(name, round(best, 7), e, flush=True)
    return result


def run():
    configure_device(B2_MEMORY_FRACTION)
    js(
        B / "config.json",
        dict(
            seeds=SEEDS,
            training="2014-17",
            dev=2018,
            held=2019,
            windows=20000,
            epochs=8,
            batch=96,
            patience=3,
            base="frozen 31 day Blend three seed mean",
            method=f"AdamW .0008, Smooth L1 beta .004, double weight for >={LONG_GAP_DAYS} days",
            selection="lowest dev long MAE, then freeze without held scores",
            tiling="30x30 held with buffer",
            threshold="2% paired improvement over MLP, CI excludes 0 and overall non-inferior by point estimate",
        ),
    )
    dev = tensor(prepare(2018, 0))
    arms = [train(f"IF_{i}_0_31", dev) for i in range(1, 5)]
    mode = min(arms, key=lambda r: r["val_long"])["tag"].split("_")[1]
    stages = [train(f"IF_{mode}_{i}_31", dev) for i in range(6)]
    add = min(stages, key=lambda r: r["val_long"])["tag"].split("_")[2]
    sizes = [train(f"IF_{mode}_{add}_{n}", dev) for n in [31, 61, 91]]
    verify = [train(f"T1_{mode}_{i}_31", dev) for i in sorted(set([0, 5, int(add)]))]
    top = min(sizes + verify, key=lambda r: r["val_long"])
    js(B / "frozen.json", dict(arms=arms, stages=stages, sizes=sizes, verify=verify, winner=top))
    for seed in SEEDS[1:]:
        train(top["tag"], dev, seed)
    js(B / "status.json", dict(state="trained", winner=top))


if __name__ == "__main__":
    run()
