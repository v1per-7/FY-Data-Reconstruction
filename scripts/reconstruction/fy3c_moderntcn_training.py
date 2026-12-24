"""FY-3C adapter for the pinned official ModernTCN imputation architecture.

Uses only the pixel's own time series. Loss follows the official imputation
experiment (MSE at artificially hidden observations); natural gaps have no labels.
Training control/masks/checkpoint selection reuse the SAITS experiment wrapper.
"""
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from official_moderntcn.model import ModernTCN
from fy3c.models.cnn import architecture
from fy3c_saits_training import SAITSPilot


class ModernTCNAdapter(nn.Module):
    def __init__(self, **config):
        super().__init__()
        # Call the core class directly: the upstream general Model wrapper has
        # a tuple-valued c_in; no modification to the imputation core is needed.
        self.backbone = ModernTCN(**config)

    def reconstruct(self, inputs):
        mask = inputs["missing_mask"]
        if (mask.sum(dim=1) == 0).any():
            raise ValueError("ModernTCN requires at least one visible value per input window")
        x = inputs["X"] * mask
        return self.backbone(x.permute(0, 2, 1), mask=mask)

    def forward(self, inputs, stage="train"):
        reconstruction = self.reconstruct(inputs)
        hidden = inputs["indicating_mask"].bool()
        if not hidden.any():
            raise ValueError("Training batch has no artificial holdout targets")
        mse = (reconstruction[hidden] - inputs["X_holdout"][hidden]).square().mean()
        return {"reconstruction_loss": mse.new_zeros(()), "imputation_loss": mse}

    def impute(self, inputs):
        reconstruction = self.reconstruct(inputs)
        out = torch.where(inputs["missing_mask"].bool(), inputs["X"], reconstruction)
        return out, reconstruction


class ModernTCNPilot(SAITSPilot):
    def __init__(self, *, n_steps, saving_path, seed, device="cuda:0",
                 epochs=20, patience=5, batch_size=64, batch_guard=None):
        self.model_name = "Official ModernTCN (masked MSE)"
        self.device = torch.device(device)
        self.batch_size, self.epochs, self.patience = batch_size, epochs, patience
        self.mask_rate, self.training_mask_mode = 0.2, "random"
        self.block_lengths, self.core_steps = (3, 7, 14), 31
        self.batch_guard = batch_guard
        self.masking_counts = dict(random=0, block=0, fallback_random=0)
        self.rng = np.random.default_rng(seed)
        self.output, self.checkpoints = Path(saving_path).parent, Path(saving_path)
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self.architecture = architecture(n_steps)
        self.net = ModernTCNAdapter(**self.architecture).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)
        self.best_epoch, self.best_validation_mae = 0, float("inf")
        self.history = []
        self.normalization_mean, self.normalization_std = 0., 1.
        self._started = time.time()
        self.status_file = self.output / "status.json"
        self._status("initialized", parameters=sum(p.numel() for p in self.net.parameters()))
