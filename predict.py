"""Reconstruct the target of a prior-assisted LES checkpoint without reference data."""

import argparse
from pathlib import Path

import numpy as np
import torch

from train import load_assisted
from psfe.data import FlowData
from psfe.grid import PCPE
from psfe.training import reconstruct_grid


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    checkpoint=torch.load(args.model,weights_only=True,map_location='cpu')
    model=load_assisted(checkpoint,args.device)
    grid=PCPE(**checkpoint['grid'])
    axes=tuple(start+spacing*np.arange(n)
               for start,spacing,n in zip(grid.starts,grid.anchor_spacing,grid.anchor_shape))
    instant, frame=checkpoint['target_time'],checkpoint['frame']
    mask=np.ones(grid.anchor_shape,dtype=bool)
    data=FlowData(axes,np.array([instant/checkpoint['time_scale']]),None,model.spec.fields,mask,~mask,np.array([frame]))
    result,_=reconstruct_grid(model,data,grid,[0],1,(48,48))
    if not np.isfinite(result).all():
        raise FloatingPointError('Reconstruction contains nonfinite values.')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,x=axes[0][2:-2],y=axes[1][2:-2],frame_ids=[frame],times=[instant],
                        fields=result[:,2:-2,2:-2],field_names=model.spec.fields)
    print(f'Reconstructed frame {frame} at t={instant:g} s.')


if __name__=='__main__':
    main()
