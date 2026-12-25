# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from .common import StaticMLP,FusionHead

class CNN1DRegressor(nn.Module):
    def __init__(self,p):
        super().__init__(); c1,c2=p["cnn_channels"]; k=p["kernel_size"]; d=p["dropout"]
        self.temporal=nn.Sequential(nn.Conv1d(24,c1,k,padding=k//2),nn.BatchNorm1d(c1),nn.GELU(),nn.Dropout(d),nn.Conv1d(c1,c2,k,padding=k//2),nn.BatchNorm1d(c2),nn.GELU(),nn.AdaptiveAvgPool1d(1))
        self.static=StaticMLP(20,p["static_hidden"],p["static_emb"],d); self.head=FusionHead(c2+p["static_emb"],p["fusion_hidden"],d)
    def forward(self,xt,xs):
        zt=self.temporal(xt.transpose(1,2)).squeeze(-1); zs=self.static(xs); return self.head(torch.cat([zt,zs],1))

