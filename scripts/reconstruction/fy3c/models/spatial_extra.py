"""Same-day spatial refinements for frozen V3. Inputs never include hidden targets."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..features import time_bounds
from ..observations import composite


def neighbors(raw, rows, days):
    """Return [point,25,10] features from 91 days of masked daily values."""
    x = composite(raw)
    visible = np.isfinite(x)
    y = np.nan_to_num(x)
    joint = visible & visible[:,:,12:13]
    n = joint.sum(1)
    sd_diff = y - y[:,:,12:13]
    bias = (sd_diff*joint).sum(1)/n.clip(1)
    sd = np.sqrt(((sd_diff-bias[:,None,:])**2*joint).sum(1)/n.clip(1))
    left,right = time_bounds(joint)
    l,r = left[rows,days],right[rows,days]
    a = np.where(l<0,r,l).clip(0,90)
    b = np.where(r==91,l,r).clip(0,90)
    pos = np.arange(25)
    u = sd_diff[rows[:,None],a,pos]
    v = sd_diff[rows[:,None],b,pos]
    local = u+(v-u)*(days[:,None]-a)/(b-a).clip(1)
    valid = visible[rows,days] & (n[rows]>=2) & (pos!=12)
    value = y[rows,days]
    dr,dc = pos//5-2,pos%5-2
    feats = np.stack([value-local, value-bias[rows], value, bias[rows]/.08,
                      sd[rows]/.05, np.log1p(n[rows])/4, (r-l)/91,
                      np.broadcast_to(dr/2,valid.shape),np.broadcast_to(dc/2,valid.shape),
                      np.broadcast_to(np.hypot(dr,dc)/3,valid.shape)],axis=-1)
    return np.where(valid[...,None],feats,0.).astype("f"), valid


class PartialConv(nn.Module):
    def __init__(self, a,b):
        super().__init__()
        self.conv = nn.Conv2d(a,b,3,bias=False)
        self.bias = nn.Parameter(torch.zeros(1,b,1,1))
        self.register_buffer("ones",torch.ones(1,1,3,3))

    def forward(self,x,m):
        count = F.conv2d(m,self.ones)
        valid = (count>0).float()
        z = self.conv(x*m)*(9/count.clamp_min(1)) + self.bias
        return F.silu(z)*valid,valid


class Refine(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
        if mode=="attention":
            self.query = nn.Sequential(nn.Linear(13,24),nn.SiLU(),nn.Linear(24,16))
            self.key = nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,16))
            self.gate = nn.Sequential(nn.Linear(15,16),nn.SiLU(),nn.Linear(16,1))
            nn.init.constant_(self.gate[-1].bias,-2.)
        elif mode=="partial":
            self.first = PartialConv(10,16)
            self.second = PartialConv(16,16)
            self.head = nn.Sequential(nn.Linear(29,16),nn.SiLU(),nn.Linear(16,1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        else:
            raise ValueError(mode)

    def forward(self,f,m,context,base):
        q = torch.cat((context,base[:,None]/.3),1)
        rel = (f[:,:,:3]-base[:,None,None])/.05
        z = torch.cat((rel,f[:,:,3:]),2).clamp(-6,6)
        if self.mode=="attention":
            logit = (self.key(z)*self.query(q)[:,None,:]).sum(-1)/4
            weights = torch.softmax(logit.masked_fill(~m,-1e5),1)*m
            candidate = (weights[...,None]*rel[:,:,:2]).sum(1)
            alpha = torch.sigmoid(self.gate(torch.cat((q,candidate),1))).squeeze(1)
            delta = alpha*candidate.mean(1)*.05
        else:
            image = z.transpose(1,2).reshape(-1,10,5,5)
            h,mask = self.first(image,m.reshape(-1,1,5,5).float())
            h,_ = self.second(h,mask)
            delta = .05*torch.tanh(self.head(torch.cat((q,h.flatten(1)),1))).squeeze(1)
        return torch.where(m.any(1),base+delta,base)
