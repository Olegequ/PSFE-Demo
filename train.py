"""Fit a LES PSFE correction with a differentiable observation-derived initial field."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import spline_filter
import torch
from torch import nn

from psfe.grid import PCPE
from psfe.model import ModelSpec, PSFE
from psfe.physics import tile_residual
from demo_utils import KERNELS, REYNOLDS, TIME_SCALE, initialize_identity, native_tile


class SplineField(nn.Module):
    def __init__(self, coefficients, origin, step):
        super().__init__()
        self.register_buffer('coefficients',torch.as_tensor(coefficients,dtype=torch.float32))
        self.register_buffer('origin',torch.as_tensor(origin,dtype=torch.float32))
        self.register_buffer('step',torch.as_tensor(step,dtype=torch.float32))

    def forward(self, points):
        coordinate = (points-self.origin)/self.step
        base = torch.floor(coordinate.detach()).to(torch.long)
        r = coordinate-base
        weights = torch.stack(((1-r)**3, 4-6*r*r+3*r**3, 1+3*r+3*r*r-3*r**3, r**3),dim=-1)/6
        grid_shape = self.coefficients.shape[:3]
        offsets = torch.arange(-1,3,device=points.device)
        indices = []
        for axis,n in enumerate(grid_shape):
            folded = (base[...,axis,None]+offsets) % (2*n-2)
            indices.append(torch.minimum(folded,2*n-2-folded))
        a,b,c = indices
        node = ((a[..., :,None,None]*grid_shape[1]+b[...,None,:,None])*grid_shape[2]+c[...,None,None,:])
        wx,wy,wt = weights.unbind(dim=-2)
        coeff = self.coefficients.reshape(-1,3).index_select(0,node.flatten()).reshape(*node.shape,3)
        basis = wx[..., :,None,None]*wy[...,None,:,None]*wt[...,None,None,:]
        return (coeff*basis[...,None]).sum(dim=(-4,-3,-2))


class PriorAssistedPSFE(PSFE):
    def __init__(self, spec, field):
        super().__init__(spec)
        self.field = field
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)
        initialize_identity(self)

    def encode(self, points):
        return self.field(points)+super().encode(points)


def load_assisted(checkpoint, device):
    spec = ModelSpec(**checkpoint['spec'])
    state = checkpoint['state_dict']
    field = SplineField(*(state[f'field.{key}'] for key in ('coefficients','origin','step')))
    model = PriorAssistedPSFE(spec,field).to(device=device,dtype=torch.float32)
    model.load_state_dict(state)
    return model


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=80)
    args=parser.parse_args(argv)
    if args.steps<1:
        parser.error('--steps must be positive.')
    torch.manual_seed(11)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rng=np.random.default_rng(11)
    with np.load(args.teacher,allow_pickle=False) as source:
        x,y,anchors,labels,values,times = (
            source[k] for k in ('x','y','anchors','observations','fields','times'))
        frame,target = int(source['frame']),float(source['target_time'])
        measured_ids = source['observed_frame_ids'].tolist()
        support = source['support_ids'].tolist()
    assert np.min(abs(times-target))>1e-9
    grid=PCPE.from_axes((x,y),target_spacing=.5*.026830364336913937)
    origin=(float(x[0]),float(y[0]),float(times[0]/TIME_SCALE))
    bounds=(float(x[-1]),float(y[-1]),float(times[-1]/TIME_SCALE))
    spec=ModelSpec(('u','v','p'),grid.spacing,origin,bounds,KERNELS,activation='prelu',learn_closure=True)
    step=(*grid.anchor_spacing,float((times[-1]-times[0])/(len(times)-1)/TIME_SCALE))
    coeffs=np.stack([spline_filter(v,order=3,mode='mirror')
                     for v in values.transpose(1,2,0,3).transpose(3,0,1,2)],axis=-1)
    model=PriorAssistedPSFE(spec,SplineField(coeffs,origin,step)).to(device='cuda',dtype=torch.float32)
    optimizer=torch.optim.Adam(model.parameters(),lr=5e-6)
    fields=np.zeros((2,len(x),len(y),3),dtype=np.float32)
    fields[:,anchors[:,None],anchors]=labels
    sensors=torch.as_tensor(np.isin(np.arange(len(x)),anchors),device='cuda')
    labels_gpu=torch.as_tensor(fields,device='cuda')
    scale=torch.as_tensor(labels.std(axis=(0,1,2)),device='cuda')
    side=12
    offsets=torch.arange(side,device='cuda')
    ends=torch.tensor([origin[-1],bounds[-1]],device='cuda')
    endpoint=torch.arange(2,device='cuda')
    args.out.mkdir(parents=True,exist_ok=False)
    meta=dict(spec=asdict(spec),grid=asdict(grid),frame=frame,target_time=target,model_type='prior_assisted',
              time_scale=TIME_SCALE,observed_frame_ids=measured_ids,support_ids=support,steps=args.steps)
    torch.save({**meta,'state_dict':model.state_dict()},args.out/'prior.pt')
    with (args.out/'loss.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(('step','observation_mse','continuity_mse','momentum_mse','closure_mse'))
        for update in range(1,args.steps+1):
            optimizer.zero_grad(set_to_none=True)
            starts=torch.as_tensor(rng.integers(0,len(x)-side+1,size=(2,2)),device='cuda')
            i,j=(starts[:,d,None]+offsets for d in (0,1))
            prediction=native_tile(model,grid,starts,ends,side)
            truth=labels_gpu[endpoint[:,None,None],i[:,:,None],j[:,None,:]]
            mask=sensors[i][:,:,None] & sensors[j][:,None,:]
            label=((prediction[mask]-truth[mask])/scale).square().mean()
            axes=tuple(torch.as_tensor(a,device='cuda',dtype=torch.float32)
                       for a in grid.tile_axes(grid.random_tile((6,6),rng)))
            instant=rng.uniform(origin[-1],bounds[-1])
            terms=tile_residual(model,axes,instant,1/REYNOLDS,'momentum')
            continuity,momentum,closure=(terms[k].square().mean() for k in ('continuity','momentum','closure'))
            loss=label+.1*(continuity+momentum+.1*closure)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
            optimizer.step()
            row=(update,label.item(),continuity.item(),momentum.item(),closure.item())
            writer.writerow(row)
            if update==1 or update%20==0 or update==args.steps:
                stream.flush()
                print(f'Prior-assisted step {update}: data={row[1]:.5g}, momentum={row[3]:.5g}',flush=True)
    torch.save({**meta,'state_dict':model.state_dict()},args.out/'model.pt')
    (args.out/'run.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
