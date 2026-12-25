# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from .common import StaticMLP,FusionHead

class CNNLSTMLFRegressor(nn.Module):
    def __init__(self,p):
        super().__init__(); d=p["dropout"]; c=p["cnn_channels"]; k=p["kernel_size"]
        self.conv=nn.Sequential(nn.Conv1d(24,c,k,padding=k//2),nn.BatchNorm1d(c),nn.GELU(),nn.Dropout(d))
        self.lstm=nn.LSTM(c,p["hidden_size"],num_layers=p["num_layers"],batch_first=True,dropout=d if p["num_layers"]>1 else 0)
        self.static=StaticMLP(20,p["static_hidden"],p["static_emb"],d); self.head=FusionHead(p["hidden_size"]+p["static_emb"],p["fusion_hidden"],d)
    def forward(self,xt,xs):
        z=self.conv(xt.transpose(1,2)).transpose(1,2); z,_=self.lstm(z); zt=z.mean(1); zs=self.static(xs); return self.head(torch.cat([zt,zs],1))

