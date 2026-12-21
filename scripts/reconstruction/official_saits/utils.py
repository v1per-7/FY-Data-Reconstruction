# Masked MAE copied from WenjieDu/SAITS modeling/utils.py (MIT).
import torch


def masked_mae_cal(inputs, target, mask):
    return torch.sum(torch.abs(inputs - target) * mask) / (torch.sum(mask) + 1e-9)
