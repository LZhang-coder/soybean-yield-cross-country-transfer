# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from .common import StaticMLP,FusionHead,PositionalEncodingLearned

class CNNTransformerLFRegressor(nn.Module):
    def __init__(self,p):
        super().__init__(); d=p["dropout"]; c=p["cnn_channels"]; dm=p["d_model"]; k=p["kernel_size"]
        self.conv=nn.Sequential(nn.Conv1d(24,c,k,padding=k//2),nn.BatchNorm1d(c),nn.GELU(),nn.Dropout(d),nn.Conv1d(c,dm,k,padding=k//2),nn.GELU())
        self.pos=PositionalEncodingLearned(20,dm)
        layer=nn.TransformerEncoderLayer(dm,p["nhead"],p["dim_ff"],d,batch_first=True,norm_first=True,activation="gelu")
        self.enc=nn.TransformerEncoder(layer,p["num_layers"]); self.static=StaticMLP(20,p["static_hidden"],p["static_emb"],d)
        self.head=FusionHead(dm+p["static_emb"],p["fusion_hidden"],d)
    def forward(self,xt,xs):
        z=self.conv(xt.transpose(1,2)).transpose(1,2); zt=self.enc(self.pos(z)).mean(1); zs=self.static(xs); return self.head(torch.cat([zt,zs],1))

