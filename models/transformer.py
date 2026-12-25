# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from .common import StaticMLP,FusionHead,PositionalEncodingLearned

class TransformerRegressor(nn.Module):
    def __init__(self,p):
        super().__init__(); d=p["dropout"]; dm=p["d_model"]
        self.proj=nn.Linear(24,dm); self.pos=PositionalEncodingLearned(20,dm)
        layer=nn.TransformerEncoderLayer(dm,p["nhead"],p["dim_ff"],d,batch_first=True,norm_first=True,activation="gelu")
        self.enc=nn.TransformerEncoder(layer,p["num_layers"]); self.static=StaticMLP(20,p["static_hidden"],p["static_emb"],d)
        self.head=FusionHead(dm+p["static_emb"],p["fusion_hidden"],d)
    def forward(self,xt,xs):
        zt=self.enc(self.pos(self.proj(xt))).mean(1); zs=self.static(xs); return self.head(torch.cat([zt,zs],1))

