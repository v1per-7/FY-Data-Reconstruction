"""Train the adaptive MLP. The default experiment also replays the selected CNN."""

import argparse
import json

import numpy as np

from fy3c.features import encode as encode
from fy3c.metrics import metrics
from fy3c.models.blend import Blend
from fy3c.runtime import SEEDS, STRATEGY_MEMORY_FRACTION, configure_device
from fy3c.splits import D, samples, save, split
from fy3c.strategy import cached, pack, tensors, train, views


def run(*, mlp_only=False):
    configure_device(STRATEGY_MEMORY_FRACTION)
    data, stats = split("dev")
    dev = tensors(data)
    p = dev[0][dev[-2]].cpu().numpy()
    np.testing.assert_allclose(p[:, 23] + p[:, 18], stats["cross"], atol=2e-7)
    rows = []
    for i, label in enumerate(["weighted_bridge", "offset_bridge"]):
        est = p[:, 23] + p[:, 19 + i]
        rows.append(dict(tag=label, **metrics(est, stats)))
    print(rows, flush=True)
    save("rules.json", rows)
    results = []
    for seed in SEEDS:
        results.append(train("blend", seed, Blend, views, dev, stats, 0.003, "long"))
    save("blend.json", results)
    if mlp_only:
        return
    from fy3c.models.cnn import CNN

    screen = json.loads((D / "screen.json").read_text())
    chosen = min(screen, key=lambda a: a["long"])
    tag = chosen["tag"]
    if tag in ("calendar", "random"):
        fixed = pack(samples(tag))
        get = lambda epoch: fixed
    else:
        get = cached
    cnn_dev = pack(data)
    cnn = [chosen]
    for seed in SEEDS[1:]:
        cnn.append(train(tag, seed, CNN, get, cnn_dev, stats, chosen["lr"], chosen["loss"]))
    save("finalists.json", dict(cnn=cnn, blend=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mlp-only",
        action="store_true",
        help="Skip the CNN screening dependency and finalists comparison",
    )
    run(mlp_only=parser.parse_args().mlp_only)
