"""Export and replay the retained neighbor scorer and gates without running ImputeFormer."""

import sys
from types import SimpleNamespace

import numpy as np
import torch
from fy3c.adaptive import SCALES
from fy3c.io import js
from fy3c.models.residual import ResidualModel
from fy3c.models.spatial_fusion import KEEP, NoResidual, independent_features
from fy3c.paths import B
from fy3c.runtime import B2_MEMORY_FRACTION, DEVICE, SEEDS, configure_device, guard
from fy3c.support_data import D as SOURCE
from fy3c.windows import view
from fy3c_ablate_train import D


def export():
    layers = {}
    for n in SCALES:
        old = torch.load(B / f"IF_2_5_{n}_{SEEDS[0]}.pt", map_location="cpu", weights_only=True)
        layers[n] = {k: old["spatial." + k].clone() for k in ["weight", "bias"]}
    gates = [
        torch.load(D / f"no_residual_{s}.pt", map_location="cpu", weights_only=True) for s in SEEDS
    ]
    torch.save(dict(spatial=layers, gates=gates), D / "compact.pt")


def load_compact(path):
    blob = torch.load(path, map_location=DEVICE, weights_only=True)
    layers = {}
    for n, state in blob["spatial"].items():
        net = torch.nn.Linear(4, 1).to(DEVICE)
        net.load_state_dict(state)
        distance = torch.tensor(
            [np.hypot(i // 5 - 2, i % 5 - 2) for i in range(25)], device=DEVICE, dtype=torch.float32
        )
        layers[n] = SimpleNamespace(days=n, add=5, spatial=net.eval(), distance=distance)
    gates = []
    for state in blob["gates"]:
        net = NoResidual("learn").to(DEVICE)
        net.load_state_dict(state)
        gates.append(net.eval())
    return layers, gates


@torch.inference_mode()
def predict(raw, compact):
    """Input [N,91,25,2] in thousandths. Returns raw estimates, no prediction if unsupported."""
    layers, gates = compact
    z = np.zeros((len(raw), 31, 3, 45), "f")
    z[..., KEEP] = independent_features(raw)
    guard()
    x = torch.as_tensor(raw, device=DEVICE)
    for j, n in enumerate(SCALES):
        scorer = layers[n]
        _, _, ok, c, _ = ResidualModel._observations(scorer, x)
        _, _, borrow = ResidualModel._neighbors(scorer, ok, c)
        start = (n - 31) // 2
        val = (borrow[:, start : start + 31] * 0.14 + 0.21).cpu().numpy()
        u = z[:, :, j]
        u[..., 38] = np.where(u[..., 2] > 0, val, u[..., 32])
        u[..., 31] = ((u[..., 38] - u[..., 39]) / 0.05).clip(-5, 5)
    feats = torch.as_tensor(z, device=DEVICE)
    out = np.mean([net(feats).cpu().numpy() for net in gates], axis=0)
    out[z[:, :, 2, 0] == 0] = np.nan
    return out


def replay():
    compact = load_compact(D / "compact.pt")
    errors = {}
    for label in ["held", "legacy"]:
        if label == "held":
            with np.load(SOURCE / "mix2019.npz") as f:
                x = f["raw"]
        else:
            x = view(2019)[1]
        out = np.concatenate([predict(x[k : k + 64], compact) for k in range(0, len(x), 64)])
        with np.load(D / f"{label}_predictions.npz") as f:
            ref = f["no_residual"]
            np.testing.assert_allclose(out, ref, atol=2.0e-7, rtol=0, equal_nan=True)
            errors[label] = float(np.nanmax(abs(out - ref)))
    assert "official_imputeformer.model" not in sys.modules
    print(errors)
    js(
        D / "compact_check.json",
        dict(max_absolute_error=errors, IF_loaded=False, bytes=(D / "compact.pt").stat().st_size),
    )


if __name__ == "__main__":
    configure_device(B2_MEMORY_FRACTION)
    if sys.argv[1] == "export":
        export()
    elif sys.argv[1] == "replay":
        replay()
