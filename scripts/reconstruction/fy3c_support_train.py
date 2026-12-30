"""Paired IF91 refits. Same initialization and schedule, only sample recipe varies."""

import sys
import time

import numpy as np
import torch
from fy3c.io import js
from fy3c.models.residual import model_for
from fy3c.observations import composite
from fy3c.runtime import B2_MEMORY_FRACTION, DEVICE, SEEDS, configure_device, guard
from fy3c.support_data import D
from fy3c.support_models import inputs, load_blends
from fy3c.windows import view

CFG = dict(
    tag="IF_2_5_91",
    batch=64,
    learning_rate=0.0008,
    beta=0.004,
    patience=3,
    epochs=8,
    seeds=SEEDS,
    control="historical 20k donor view 0 fixed",
    mix="fresh 20k fixed mixed masks",
    base="frozen Blend with 91-day linear only if empty core, no prediction without 91-day center",
    selection="mean of window-balanced MAE in artificial >=30, real donor and artificial 7/14",
    loss="window balanced masked SmoothL1, double point weight for gaps>=7",
    decay=[5, 7],
)


def prepare(name):
    file = D / (name + "_data.npz")
    if file.exists():
        return
    mlps = load_blends()
    parts = []
    for year in [int(name)] if name.isdigit() else range(2014, 2018):
        if name == "control":
            orig, x, m, meta = view(year)
            score = m[:, 30:61]
            truth = composite(orig[:, 30:61, 12])
            length = np.zeros(len(x), int)
        else:
            with np.load(D / f"mix{year}.npz") as f:
                x, score, truth, length, meta = [
                    f[k] for k in ["raw", "score", "truth", "length", "meta"]
                ]
        assert not (x[:, 30:61, 12][score] >= 0).any() and np.isfinite(truth[score]).all()
        base, gap, n91, n31 = [
            np.concatenate(g)
            for g in zip(*(inputs(x[i : i + 256], mlps) for i in range(0, len(x), 256)))
        ]
        assert np.isfinite(base[n91 > 0]).all()
        assert np.isnan(base[n91 == 0]).all()
        parts.append(
            dict(
                x=x,
                base=np.nan_to_num(base),
                gap=gap,
                n91=n91,
                n31=n31,
                truth=np.nan_to_num(truth),
                score=score,
                length=length,
                meta=meta,
            )
        )
        print(name, year, "rows", len(x), "no prior", sum(n91 == 0), flush=True)
    np.savez(file, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


def load(name):
    with np.load(D / (name + "_data.npz")) as f:
        return dict(f)


def tensors(data):
    return [torch.from_numpy(data[k]) for k in ["x", "base", "truth", "score", "gap"]]


@torch.inference_mode()
def predict(model, arrays, valid):
    model.eval()
    out = np.full((len(valid), 31), np.nan, "f")
    ids = np.flatnonzero(valid)
    for j in range(0, len(ids), CFG["batch"]):
        guard()
        k = ids[j : j + CFG["batch"]]
        out[k] = model(*[a[k].to(DEVICE) for a in arrays[:2]]).float().cpu().numpy()
    assert np.isfinite(out[valid]).all()
    return out


def train(name, seed, dev):
    tag = f"{name}_{seed}"
    if (D / (tag + ".json")).exists():
        return
    tr = load(name)
    data = tensors(tr)
    val = tensors(dev)
    valid = dev["n91"] > 0
    length = dev["length"]
    ids = np.flatnonzero(tr["n91"] > 0)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = model_for(CFG["tag"], DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["learning_rate"], weight_decay=0.0001)
    best = 1.0
    history = []
    for epoch in range(1, CFG["epochs"] + 1):
        start = time.monotonic()
        if epoch in CFG["decay"]:
            for group in opt.param_groups:
                group["lr"] *= 0.5
        net.train()
        total = 0
        # Sample the eligible rows with replacement only to equalize optimizer steps.
        order = rng.permutation(ids)
        order = np.r_[order, rng.choice(ids, 20000 - len(order))]
        for j in range(0, len(order), CFG["batch"]):
            guard()
            k = order[j : j + CFG["batch"]]
            x, b, y, mask, g = [a[k].to(DEVICE) for a in data]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=DEVICE == "cuda" and torch.cuda.is_bf16_supported(),
            ):
                p = net(x, b)
            w = mask * (1 + (g >= 7).float())
            loss = torch.nn.functional.smooth_l1_loss(
                p.float(), y, beta=CFG["beta"], reduction="none"
            )
            loss = ((loss * w).sum(1) / w.sum(1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(k)
            if epoch == 1 and j in [0, 64 * 49]:
                print(
                    tag,
                    "batches",
                    j // 64 + 1,
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        p = predict(net, val, valid)
        ae = (abs(p - dev["truth"]) * dev["score"]).sum(1) / dev["score"].sum(1)
        scores = [
            float(ae[valid & q].mean())
            for q in [length >= 30, length == 0, (length > 0) & (length < 30)]
        ]
        metric = float(np.mean(scores))
        if metric < best:
            best = metric
            best_epoch = epoch
            torch.save(net.state_dict(), D / (tag + ".pt"))
            np.save(D / (tag + "_dev.npy"), p)
        history.append(
            dict(
                epoch=epoch,
                lr=opt.param_groups[0]["lr"],
                train=float(total / len(order)),
                dev=metric,
                long=scores[0],
                donor=scores[1],
                shorter=scores[2],
            )
        )
        js(D / (tag + "_curve.json"), history)
        print(tag, epoch, np.round(scores, 6), round(time.monotonic() - start, 1), flush=True)
        if epoch - best_epoch >= CFG["patience"]:
            break
    js(
        D / (tag + ".json"),
        dict(tag=tag, seed=seed, eligible=len(ids), best_epoch=best_epoch, stop=epoch, best=best),
    )


if __name__ == "__main__":
    configure_device(B2_MEMORY_FRACTION)
    if sys.argv[1] == "prepare":
        js(D / "fit_config.json", CFG)
        for name in ["2018", "mix", "control", "2019"]:
            prepare(name)
    else:
        dev = load("2018")
        for seed in SEEDS[: int(sys.argv[1])]:
            for name in ["mix", "control"]:
                train(name, seed, dev)
