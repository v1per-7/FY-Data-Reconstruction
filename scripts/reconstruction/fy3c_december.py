"""Matched 91-day CNN trials and gate-capacity controls on the frozen FY split."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from fy3c.io import js
from fy3c.models.cnn import CNNModernTCN, Residual
from fy3c.models.spatial_fusion import NoResidual
from fy3c.observations import composite
from fy3c.paths import EXPERIMENTS
from fy3c.runtime import B2_MEMORY_FRACTION, DEVICE, SEEDS, configure_device, guard
from fy3c.support_data import D as SUPPORT
from fy3c_ablate_train import D as REF, strip
from fy3c_adaptive_train import CONFIG, evaluate, fit, load, pack

D = EXPERIMENTS / "fy3c_december_v1" / "details"
CNN = ("res91", "direct91")
GATES = ("linear_gate", "wide")
SETTINGS = dict(CONFIG)
CNN_SETTINGS = dict(batch=128, lr=0.0008, epochs=18, patience=5)


class ExtendedCNN(nn.Module):
    """91-day input and imputation head, central 31 daily predictions for scoring."""

    def __init__(self, mode):
        super().__init__()
        self.residual = mode == "res91"
        self.net = Residual("standard", 91) if self.residual else CNNModernTCN(5, 91)
        if self.residual:
            nn.init.zeros_(self.net.net.readout.weight)
            nn.init.zeros_(self.net.net.readout.bias)

    def forward(self, z):
        values, mask = z[..., :25], z[..., 25:50].bool()
        if self.residual:
            return self.net(values, mask, None, z[..., 50])[:, 30:61]
        # Same normalization convention as the old direct model, in physical units.
        x = torch.where(mask, (values - 0.21) / 0.14, 0.0)
        return self.net(x, mask)[:, 30:61] * 0.14 + 0.21


class Capacity(NoResidual):
    def __init__(self, mode):
        super().__init__(mode)
        if mode == "wide":
            self.gate = nn.Sequential(
                nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 14)
            )
        elif mode == "linear_gate":
            self.gate = nn.Sequential(nn.Linear(32, 14))
        else:
            raise ValueError(mode)
        nn.init.zeros_(self.gate[-1].bias)
        nn.init.normal_(self.gate[-1].weight, std=0.01)


def restore(mode, seed):
    root = REF if mode == "no_residual" else D
    model = (NoResidual if mode == "no_residual" else ExtendedCNN if mode in CNN else Capacity)(mode)
    model.load_state_dict(torch.load(root / f"{mode}_{seed}.pt", map_location="cpu", weights_only=True))
    return model.to(DEVICE).eval()


@torch.no_grad()
def predict(model, z):
    out = []
    for b in z.split(CONFIG["batch"]):
        guard()
        out.append(model(b).cpu().numpy())
    return np.concatenate(out)


def inputs(key, cnn):
    d = load(key)
    d["z"] = strip(d["z"], "no_residual")
    assert d["score"].any(1).all()
    assert np.isfinite(d["truth"][d["score"]]).all()
    if cnn:
        with np.load(SUPPORT / f"{key}_data.npz") as h:
            for k in ("meta", "truth", "score", "length", "gap", "n91", "n31"):
                np.testing.assert_array_equal(h[k], d[k])
            raw = h["x"]
        assert not (raw[:, 30:61, 12][d["score"]] >= 0).any()
        z = np.zeros((*raw.shape[:2], 51), dtype="f")
        for i in range(0, len(raw), 256):
            x = composite(raw[i:i+256])
            z[i:i+len(x), :, :25] = np.nan_to_num(x)
            z[i:i+len(x), :, 25:50] = np.isfinite(x)
        # Baseline is a frozen, seed-matched first stage. No truth or metadata in z.
        feats = d.pop("z")
        use = d["n91"] > 0
        for seed in SEEDS:
            y = predict(restore("no_residual", seed), torch.from_numpy(feats[use]).to(DEVICE))
            assert np.isfinite(y).all()
            if key == "2019":
                with np.load(REF / "held_predictions.npz") as ref:
                    np.testing.assert_allclose(y, ref[f"no_residual_{seed}"][use], atol=1e-6)
            d[seed] = y
        d["z"] = z
    return d


def train(cnn):
    modes = CNN if cnn else GATES
    name = "cnn" if cnn else "capacity"
    if cnn:
        CONFIG.update(CNN_SETTINGS)
    else:
        assert json.loads((REF / "config.json").read_text())["training"] == CONFIG
    cfg = dict(
        arms=modes, source=[SUPPORT.parent.name, REF.parent.name],
        seeds=SEEDS, settings={k:CONFIG[k] for k in ("batch","lr","epochs","patience","objective","dev")},
        optimizer="AdamW decay .0001; plateau x0.4 patience 2; clip 1",
        train="2014-17 mix, n91>0", dev=2018, held="2019 spatial holdout reused",
        cnn="5x5, 91 steps, kernel 31/5, dense 91-day head, center 31 loss; frozen same-seed no_residual prior for res91 only, trained on same training split",
        gates="32->14 vs cached 32->64->32->14 vs 32->128->64->14, no IF residual",
        primary="28,258 paired points, 30/45/60 day masks, 2000 paired spatial block draws",
    )
    path = D / f"{name}_config.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(cfg))
    js(path, cfg)
    print("preparing", name, flush=True)
    tr, val = (inputs(k, cnn) for k in ("mix", "2018"))
    trainset, dev = pack(tr), pack(val)
    assert len(trainset[0]) == 17768 and len(dev[0]) == 3558
    for mode in modes:
        for seed in SEEDS:
            js(D / "status.json", dict(stage=name, mode=mode, seed=seed, state="training"))
            if cnn:
                for data, tensors in ((tr,trainset),(val,dev)):
                    tensors[0][:,30:61,50] = torch.as_tensor(data[seed],device=DEVICE)
            print("training", mode, seed, flush=True)
            fit(mode, seed, trainset, dev, factory=ExtendedCNN if cnn else Capacity, folder=D)
            selected = json.loads((D / f"{mode}_{seed}.json").read_text())["selected"]
            test = evaluate(restore(mode,seed), dev)
            np.testing.assert_allclose(test, [selected[k] for k in ("long","donor","shorter")],atol=5e-7)
    js(D / f"{name}_frozen.json", [json.loads((D / f"{m}_{s}.json").read_text()) for m in modes for s in SEEDS])
    js(D / "status.json", dict(stage=name,state="frozen"))
    CONFIG.update(SETTINGS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["cnn", "capacity"])
    args = parser.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    configure_device(B2_MEMORY_FRACTION)
    try:
        train(args.stage == "cnn")
    except Exception as e:
        js(D / "status.json", dict(stage=args.stage,state="failed",error=str(e)))
        raise
