# -*- coding: utf-8 -*-
import torch
import torch.nn as nn

class StaticMLP(nn.Module):
    def __init__(self,in_dim=20,hidden=64,out_dim=32,dropout=0.2):
        super().__init__(); self.net=nn.Sequential(nn.Linear(in_dim,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,out_dim),nn.GELU())
    def forward(self,x): return self.net(x)

class FusionHead(nn.Module):
    def __init__(self,in_dim,hidden=128,dropout=0.2):
        super().__init__(); self.net=nn.Sequential(nn.Linear(in_dim,hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,1))
    def forward(self,x): return self.net(x).squeeze(-1)

class PositionalEncodingLearned(nn.Module):
    def __init__(self,length,d_model):
        super().__init__(); self.pos=nn.Parameter(torch.zeros(1,length,d_model)); nn.init.trunc_normal_(self.pos,std=0.02)
    def forward(self,x): return x+self.pos[:,:x.size(1)]

