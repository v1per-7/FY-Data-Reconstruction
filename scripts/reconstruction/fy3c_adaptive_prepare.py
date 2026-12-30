"""Prepare fixed two-orbit inputs without exposing labels to the model."""

import numpy as np
from fy3c.adaptive import DETAIL, backbones, encode_all
from fy3c.io import js
from fy3c.runtime import B2_MEMORY_FRACTION, configure_device
from fy3c.support_data import D
from fy3c.windows import targets, view


def prepare(name, nets):
    dest = DETAIL / (name + ".npz")
    if dest.exists():
        return
    if name == "legacy":
        x, y, m = targets(*view(2019))
        data = dict(
            truth=y[:, :, 0],
            score=y[:, :, 1] > 0,
            gap=y[:, :, 2],
            meta=m,
            length=np.zeros(len(x), int),
            n31=(x[:, 30:61, 12] >= 0).any(2).sum(1),
            n91=(x[:, :, 12] >= 0).any(2).sum(1),
        )
    else:
        with np.load(D / f"{name}_data.npz") as f:
            data = {
                key: f[key] for key in ("truth", "score", "meta", "length", "gap", "n91", "n31")
            }
            x = f["x"]
    assert not (x[:, 30:61, 12][data["score"]] >= 0).any()
    z = encode_all(x, nets)
    assert np.array_equal(z[:, :, 2, 0].all(1), data["n91"] > 0)
    assert np.array_equal(z[:, :, 0, 0].all(1), data["n31"] > 0)
    assert (z[:, :, 0, 0] <= z[:, :, 1, 0]).all()
    if name in ["2019", "legacy"]:
        key = "held" if name == "2019" else "legacy"
        with np.load(D / f"{key}_predictions.npz") as ref:
            i = data["n91"] > 0
            for k, tag in enumerate(["linear", "same"]):
                np.testing.assert_allclose(z[i, :, 2, -13 + k], ref[tag][i], atol=1e-6)
    np.savez(dest, z=z, **data)
    print(name, z.shape, int((data["n91"] > 0).sum()), flush=True)


if __name__ == "__main__":
    configure_device(B2_MEMORY_FRACTION)
    DETAIL.mkdir(exist_ok=True, parents=True)
    nets = backbones()
    for name in ["2018", "mix", "2019", "legacy"]:
        prepare(name, nets)
    js(DETAIL / "prepared.json", dict(status="ready", source=D.name, masked=True))
