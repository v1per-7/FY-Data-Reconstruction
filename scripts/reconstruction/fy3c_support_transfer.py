"""Frozen six-way comparison on mixed held windows, without fitting or changing the recipe."""

import numpy as np
from fy3c.io import csvout
from fy3c.runtime import B2_MEMORY_FRACTION, configure_device
from fy3c.support_data import D
from fy3c.support_models import Frozen
from fy3c_support_train import load


def run():
    configure_device(B2_MEMORY_FRACTION)
    x = load("2019")
    path = D / "frozen_held.npz"
    if not path.exists():
        net = Frozen()
        p = net.predict(x["x"])
        np.savez_compressed(path, **p)
    with np.load(path) as f:
        p = dict(f)
    i, t = np.where(x["score"])
    y = x["truth"][i, t]
    span = x["length"][i]
    count = x["n31"][i]
    n = x["n91"][i]
    with np.load(D / "mix2019.npz") as h:
        kind = h["kind"][i]
    long = span >= 30
    groups = dict(
        long=long,
        donor=span == 0,
        shorter=(span > 0) & (span < 30),
        center=long & (kind == 1),
        local=long & (kind == 2),
        patch=long & (kind == 3),
        sparse=long & (count < 5),
        empty=long & (count == 0),
        no91=n == 0,
        eligible=long & (count >= 5),
    )
    methods = ["linear91", "same91", "CNN", "CR", "IF91", "T1"]
    common = np.logical_and.reduce([np.isfinite(p[k][i, t]) for k in methods])
    rows = []
    for label, mask in groups.items():
        for key in methods:
            pred = p[key][i, t]
            q = mask & np.isfinite(pred)
            r = mask & common
            result = dict(
                group=label,
                model=key,
                total=int(mask.sum()),
                available=int(q.sum()),
                common=int(r.sum()),
            )
            if q.any():
                result["available_mae"] = abs(pred[q] - y[q]).mean()
                result["out_of_range"] = ((pred[q] < 0) | (pred[q] > 1)).sum()
            if r.any():
                result["common_mae"] = abs(pred[r] - y[r]).mean()
            rows.append(result)
    csvout(D / "frozen_held.csv", rows)
    print(rows[:6])


if __name__ == "__main__":
    run()
