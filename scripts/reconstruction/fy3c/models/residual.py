"""ImputeFormer and T1 residual networks, compatible with the B1/B2 state dicts."""

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .config import t1_settings


class ResidualModel(nn.Module):
    """Predict a correction to the 31-day MLP estimate from a 91-day raw window.

    mode 1..4: merged, merged + orbit flags, separate orbits, independent encoders.
    add 0..5: cumulative time gaps, neighbour correction, distance, agreement,
    and finally neighbour mixing in the ImputeFormer hidden state.
    """

    def __init__(self, mode, add, days, back):
        super().__init__()
        if back not in ("IF", "T1") or days not in (31, 61, 91):
            raise ValueError(f"Unsupported backbone or time window: {back}, {days}")
        if mode not in range(1, 5) or add not in range(6):
            raise ValueError(f"Unsupported input mode or ablation: {mode}, {add}")
        self.mode, self.add, self.days, self.back = mode, add, days, back
        if back == "T1":
            from official_t1.model import Model as T1

            cfg = t1_settings(16, days)
            cfg.update(n_blocks=[1, 1], seq_len=days, pred_len=days)
            self.net = T1(SimpleNamespace(**cfg))
            self.param = nn.Parameter(torch.tensor(0.01))
            self.extra = nn.Linear(7, 1, bias=False)
        else:
            from official_imputeformer.model import ImputeFormerModel

            self.net = ImputeFormerModel(
                num_nodes=25,
                input_dim=6,
                output_dim=1,
                input_embedding_dim=16,
                learnable_embedding_dim=16,
                windows=days,
                dim_proj=8,
                feed_forward_dim=64,
                num_layers=1,
            )
            self.orbits = nn.ModuleList(
                [nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 16)) for _ in range(2)]
            )
            self.delta = nn.Linear(2, 16, bias=False)
            nn.init.zeros_(self.net.readout[-1].weight)
            nn.init.zeros_(self.net.readout[-1].bias)
        self.register_buffer(
            "distance",
            torch.tensor([np.hypot(i // 5 - 2, i % 5 - 2) for i in range(25)], dtype=torch.float32),
        )
        self.spatial = nn.Linear(4, 1)

    def _observations(self, raw):
        n = self.days
        xx = raw[:, (91 - n) // 2 : (91 + n) // 2]
        v = xx >= 0
        ok = v.any(-1)
        y = (xx.float() * 0.001 - 0.21) / 0.14 * v
        c = y.sum(-1) / v.sum(-1).clamp_min(1)
        day = torch.arange(n, device=c.device)[None, :, None]
        prev = torch.where(ok, day, -1).cummax(1).values
        nxt = torch.where(ok, day, n).flip(1).cummin(1).values.flip(1)
        dt = (
            torch.stack(
                [torch.where(prev < 0, n, day - prev), torch.where(nxt == n, n, nxt - day)], -1
            ).float()
            / n
        )
        return y, v, ok, c, dt

    def _neighbors(self, ok, c):
        """Calibrate on jointly visible dates. An empty gate means zero correction."""
        n = self.days
        pair = ok & ok[:, :, 12:13]
        count = pair.sum(1, keepdim=True)
        diff = (c - c[:, :, 12:13]) * pair
        off = diff.sum(1, keepdim=True) / count.clamp_min(1)
        sd = (
            ((diff - off) * pair).square().sum(1, keepdim=True) / count.clamp_min(1) + 0.0001
        ).sqrt()
        features = torch.stack(
            [count / n, self.distance.view(1, 1, -1).expand_as(sd) / 3, sd, off.abs()], -1
        )
        # An adaptive neighbor estimate, based only on joint visible dates.
        att = self.spatial(
            features
            * features.new_tensor(
                [1.0, float(self.add >= 3), float(self.add >= 4), float(self.add >= 4)]
            )
        ).squeeze(-1)
        gate = ok & (count >= 2) & (self.distance > 0)
        att = torch.softmax(torch.where(gate, att, -1e4), 2) * gate
        borrow = ((c - off) * att).sum(2)
        return att, gate, borrow

    def _t1_residual(self, y, v, ok, c, dt):
        """Inject orbit and gap information before the temporal backbone."""
        a, b = v.unbind(-1)
        z = torch.stack([c, y[..., 0], y[..., 1], a.float(), b.float(), dt[..., 0], dt[..., 1]], -1)
        if self.mode == 1:
            z[..., 1:5] = 0
        if self.mode == 2:
            z[..., 1:3] = 0
        if self.add == 0:
            z[..., 5:] = 0
        enriched = c + self.extra(z).squeeze(-1) * ok
        latent = self.net(enriched, mask=ok)[:, :, 12]
        return self.param * latent

    def _imputeformer_residual(self, y, v, ok, c, dt, att):
        """Encode the selected orbit inputs and mix neighbours after temporal attention."""
        a, b = v.unbind(-1)
        net = self.net
        arr = torch.stack([c, ok.float(), a.float(), b.float(), y[..., 0], y[..., 1]], -1)
        if self.mode == 1:
            arr[..., 2:] = 0
        if self.mode == 2:
            arr[..., 4:] = 0
        if self.mode == 3:
            arr[..., :2] = 0
        if self.mode == 4:
            h = sum(
                layer(torch.stack([y[..., i], v[..., i].float()], -1)) * v[..., i, None]
                for i, layer in enumerate(self.orbits)
            )
        else:
            h = net.input_proj(arr)
        if self.add >= 1:
            h = h + self.delta(dt)
        h = torch.cat(
            [h, net.learnable_embedding.unsqueeze(0).expand(len(y), -1, -1, -1)], -1
        ).transpose(1, 2)
        for t, s in zip(net.attn_layers_t, net.attn_layers_s):
            h = t(h)
            if self.add >= 5:
                center = h[:, 12] + (h.transpose(1, 2) * att[..., None]).sum(2)
                h = torch.cat([h[:, :12], center[:, None], h[:, 13:]], dim=1)
            h = s(h, net.learnable_embedding, dim=1)
        return 0.04 * net.readout(h[:, 12]).squeeze(-1)

    def forward(self, raw, base):
        """raw [N,91,25,2] in thousandths, base [N,31,3] in physical units."""
        n = self.days
        y, v, ok, c, dt = self._observations(raw)
        att, gate, borrow = self._neighbors(ok, c)
        if self.back == "T1":
            q = self._t1_residual(y, v, ok, c, dt)
        else:
            q = self._imputeformer_residual(y, v, ok, c, dt, att)
        begin = (n - 31) // 2
        sl = slice(begin, begin + 31)
        prior = base[:, :, 2]
        result = prior + q[:, sl]
        if self.add >= 2:
            candidate = borrow[:, sl] * 0.14 + 0.21
            result = result + 0.1 * (candidate - prior) * gate[:, sl].any(2)
        return result


def model_for(tag, device="cpu"):
    """Build a tagged architecture, e.g. IF_2_5_31, without loading weights."""
    arch, mode, add, days = tag.split("_")
    return ResidualModel(int(mode), int(add), int(days), arch).to(device)
