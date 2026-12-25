# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from .common import FusionHead

class CNNLSTMEFRegressor(nn.Module):
    def __init__(self,p):
        super().__init__(); d=p["dropout"]; c=p["cnn_channels"]; k=p["kernel_size"]
        self.conv=nn.Sequential(nn.Conv1d(44,c,k,padding=k//2),nn.BatchNorm1d(c),nn.GELU(),nn.Dropout(d))
        self.lstm=nn.LSTM(c,p["hidden_size"],num_layers=p["num_layers"],batch_first=True,dropout=d if p["num_layers"]>1 else 0)
        self.head=FusionHead(p["hidden_size"],p["hidden_size"],d)
    def forward(self,xt,xs):
        xs_rep=xs.unsqueeze(1).expand(-1,xt.size(1),-1); x=torch.cat([xt,xs_rep],2)
        z=self.conv(x.transpose(1,2)).transpose(1,2); z,_=self.lstm(z); return self.head(z.mean(1))

