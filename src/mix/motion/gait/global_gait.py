import math

import torch

from torch import nn

class GlobalGaitEncoder(nn.Module):
    def __init__(self, width=128, layers=3, heads=4, feedforward=512):
        super().__init__()
        self.heads = heads
        layer = nn.TransformerEncoderLayer(width, heads, feedforward,
                    dropout=0., activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers,
                    norm=nn.LayerNorm(width), enable_nested_tensor=False)
        for block in self.encoder.layers:
            for parameter in block.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

    def forward(self, features, valid):
        b,t,d = features.shape
        live = valid.bool()
        positions = torch.arange(t, device=features.device, dtype=features.dtype).view(t,1)
        frequency = torch.exp(torch.arange(0,d,2,device=features.device,
                            dtype=features.dtype)*(-math.log(10000.)/d))
        encoding = torch.zeros(t,d,device=features.device,dtype=features.dtype)
        encoding[:,0::2] = torch.sin(positions*frequency)
        encoding[:,1::2] = torch.cos(positions*frequency)
        x = (features+encoding)*live[...,None]
        segment = (~live).long().cumsum(1)
        allowed = live[:,:,None] & live[:,None,:] & (segment[:,:,None]==segment[:,None,:])
        allowed = allowed | ((~live)[:,:,None] & torch.eye(t,device=x.device,dtype=torch.bool)[None])
        blocked = (~allowed).repeat_interleave(self.heads,dim=0)
        return self.encoder(x, mask=blocked)*live[...,None]
