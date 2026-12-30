"""Retrain ablations using the original split, seeds and selection procedure."""

import json

import numpy as np
from fy3c.adaptive import DETAIL as OLD
from fy3c.io import js
from fy3c.models.spatial_fusion import KEEP, NoResidual, SpatialFusion
from fy3c.paths import EXPERIMENTS
from fy3c.runtime import B2_MEMORY_FRACTION, SEEDS, configure_device
from fy3c_adaptive_train import CONFIG, fit, load, pack

D = EXPERIMENTS / "fy3c_adaptive_ablation_v1" / "details"
ARMS = {"no_residual": NoResidual, "spatial": SpatialFusion}


def strip(z, arm):
    if arm == "spatial":
        return np.take(z, KEEP, axis=-1)
    if arm == "no_residual":
        z = z.copy()
        z[..., [30, 40]] = 0
    return z


def dataset(key, arm):
    data = load(key)
    data["z"] = strip(data["z"], arm)
    return pack(data)


def run():
    configure_device(B2_MEMORY_FRACTION)
    D.mkdir(exist_ok=True, parents=True)
    assert CONFIG == json.loads((OLD / "config.json").read_text())
    js(
        D / "config.json",
        dict(
            source=OLD.parent.name,
            training=CONFIG,
            arms=list(ARMS),
            primary="learned gate, paired 30/45/60 MAE, 2000 paired spatial block draws",
            earlier_screen="2% reference for practical size, descriptive not a formal equivalence design",
            dropped=[30, 31, 38, 40],
            initialization="same seed, matching input and output rows",
        ),
    )
    for mode, model in ARMS.items():
        train = dataset("mix", mode)
        dev = dataset("2018", mode)
        assert len(train[0]) == 17768 and len(dev[0]) == 3558
        for seed in SEEDS:
            fit(mode, seed, train, dev, factory=model, folder=D)
        del train, dev
    js(
        D / "frozen.json",
        [json.loads((D / f"{m}_{s}.json").read_text()) for m in ARMS for s in SEEDS],
    )


if __name__ == "__main__":
    run()
