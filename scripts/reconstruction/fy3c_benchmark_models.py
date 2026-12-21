"""Adapters for the supported backbones and the 5x5 CNN baseline."""
from types import SimpleNamespace

import torch
from torch import nn

from fy3c_benchmark_protocol import CENTER, DAYS, SIDE
from official_t1.model import Model as T1
from official_helix.backbone import BackboneHELIX
from official_imputeformer.model import ImputeFormerModel
from run_fy3c_cnn_moderntcn import CNNModernTCN

CAPACITIES = {"t1": (32, 64), "helix": (64, 128), "imputeformer": (8, 16), "cnn": (0,)}


def architecture_settings(name, capacity):
    if name == "t1":
        return dict(task_name="imputation", seq_len=DAYS, pred_len=DAYS, label_len=0,
                    enc_in=SIDE**2, n_heads=capacity, patch_size=2, patch_stride=1,
                    n_blocks=[2, 2], downsample_ratio=2, kernel_size_large=[31, 15],
                    kernel_size_small=5, imputation_use_mask_embedding=True,
                    ffn_ratio=1., drop_attn=.1, drop_path=.1, drop_ffn=0., drop_proj=0.,
                    drop_head=0., positional_encoding=False, cosine_attention=False,
                    qkv_bias=True, head_params_shared=True, SACA=False)
    if name == "helix":
        return dict(n_features=SIDE**2, d_pe=16, d_feature_embed=1, d_model=capacity,
                    n_heads=8, n_layers=2, dropout=.1)
    if name == "imputeformer":
        return dict(num_nodes=SIDE**2, input_dim=2, output_dim=1, learnable_embedding_dim=96,
                    windows=DAYS, dim_proj=capacity)
    if name == "cnn":
        return dict(patch_side=SIDE)
    raise ValueError(name)


class CenterPrediction(nn.Module):
    def __init__(self, name, capacity):
        super().__init__()
        settings = architecture_settings(name, capacity)
        self.name = name
        constructors = {"helix": BackboneHELIX, "imputeformer": ImputeFormerModel,
                        "cnn": CNNModernTCN}
        self.model = T1(SimpleNamespace(**settings)) if name == "t1" else constructors[name](**settings)

    def forward(self, x, visible):
        if self.name == "t1":
            full = self.model(x, mask=visible)
        elif self.name == "imputeformer":
            full = self.model(x.unsqueeze(-1), visible.unsqueeze(-1)).squeeze(-1)
        elif self.name == "cnn":
            return self.model(x, visible)
        else:
            full = self.model(x, visible)
        return full[:, :, CENTER]
