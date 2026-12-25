# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from .common import StaticMLP,FusionHead

class LSTMRegressor(nn.Module):
    def __init__(self,p):
        super().__init__(); d=p["dropout"]
        self.lstm=nn.LSTM(24,p["hidden_size"],num_layers=p["num_layers"],batch_first=True,dropout=d if p["num_layers"]>1 else 0)
        self.static=StaticMLP(20,p["static_hidden"],p["static_emb"],d); self.head=FusionHead(p["hidden_size"]+p["static_emb"],p["fusion_hidden"],d)
    def forward(self,xt,xs):
        out,_=self.lstm(xt); zt=out.mean(1); zs=self.static(xs); return self.head(torch.cat([zt,zs],1))

