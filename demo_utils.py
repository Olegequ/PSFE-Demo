"""Shared routines for the LES demonstration."""

import torch
from torch import nn


KERNELS = (15,9,5)
REYNOLDS = 3900
TIME_SCALE = .25


def initialize_identity(model):
    # Recover x from a paired PReLU applied to (x, -x).
    convolutions = [layer for layer in model.msfe.layers if isinstance(layer,nn.Conv2d)]
    signs = model.lower.new_tensor([1.,-1.,1.,-1.])
    weights = signs/2.5
    with torch.no_grad():
        for layer in convolutions:
            layer.weight.zero_()
            layer.bias.zero_()
            c = layer.kernel_size[0]//2
            if layer.in_channels == 3:
                layer.weight[:,0,c,c] = signs.repeat(3)
            elif layer.out_channels == 3:
                layer.weight[:,:,c,c] = weights
            else:
                layer.weight[:,:,c,c] = (signs[:,None]*weights).repeat(3,1)


def native_tile(model, grid, starts, time, side):
    dx,dy = grid.anchor_spacing
    sx,sy = grid.factors
    offsets = [torch.arange(-model.halo,(side-1)*factor+model.halo+1,device=time.device)*spacing
               for factor,spacing in zip(grid.factors,grid.spacing)]
    x = grid.starts[0] + dx*starts[:,0,None,None] + offsets[0][None,:,None]
    y = grid.starts[1] + dy*starts[:,1,None,None] + offsets[1][None,None,:]
    xyz = torch.stack(torch.broadcast_tensors(x,y,time[:,None,None]),dim=-1)
    features = model.encode(xyz).permute(0,3,1,2).contiguous()
    return model._predict_msfe(features,False)[:,::sx,::sy]
