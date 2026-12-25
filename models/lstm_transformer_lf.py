# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from .common import StaticMLP,FusionHead,PositionalEncodingLearned

class LSTMTransformerLFRegressor(nn.Module):
    def __init__(self,p):
        super().__init__(); d=p["dropout"]; lh=p["lstm_hidden"]; dm=p["d_model"]
        self.lstm=nn.LSTM(24,lh,num_layers=p["lstm_layers"],batch_first=True,dropout=d if p["lstm_layers"]>1 else 0)
        self.proj=nn.Identity() if lh==dm else nn.Linear(lh,dm); self.pos=PositionalEncodingLearned(20,dm)
        layer=nn.TransformerEncoderLayer(dm,p["nhead"],p["dim_ff"],d,batch_first=True,norm_first=True,activation="gelu")
        self.enc=nn.TransformerEncoder(layer,p["transformer_layers"]); self.static=StaticMLP(20,p["static_hidden"],p["static_emb"],d)
        self.head=FusionHead(dm+p["static_emb"],p["fusion_hidden"],d)
    def forward(self,xt,xs):
        z,_=self.lstm(xt); z=self.enc(self.pos(self.proj(z))).mean(1); zs=self.static(xs); return self.head(torch.cat([z,zs],1))

