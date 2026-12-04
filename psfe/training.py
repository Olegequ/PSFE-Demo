"""Algorithm 1: supervised losses, PDE collocation, Adam, and reconstruction."""

import csv
import json
from itertools import product
import math

import numpy as np
import torch

from .model import CLOSURE_NAMES
from .physics import point_vorticity_residual, tile_residual


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def tensor(a,model):
    return torch.as_tensor(a,dtype=model.lower.dtype,device=model.lower.device)


def _labeled_backward(model,data,indices,batch_size,weight,rng,kind):
    frames,nodes=indices
    n=min(len(nodes),batch_size)
    if not n or not weight:
        return 0.0
    ids=rng.choice(len(nodes),n,replace=False)
    frames,nodes=frames[ids],nodes[ids]
    fields=data.fields.reshape(len(data.times),-1,model.fields)
    channels = [data.names.index(name) for name in data.dc_fields] if kind=="dc" and data.dc_fields else slice(None)
    block=max(1,model.spec.max_patch_points//model.offsets[...,0].numel())
    total=0.0
    for start in range(0,n,block):
        f,y=frames[start:start+block],nodes[start:start+block]
        # IC/DC/BC supervise only the flow fields.
        output=model(tensor(data.coordinates(f,y),model))
        loss=(output[...,channels]-tensor(fields[f,y][...,channels],model)).square().sum()/n
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite supervised loss.")
        (weight*loss).backward()
        total+=float(loss.detach())
    return total


def _physics_backward(model,data,grid,viscosity,equation,train,args,rng):
    axes=mask=original=None
    for _ in range(512):
        tile=grid.random_tile(args.tile_size,rng)
        mask_np=grid.fluid_mask(tile,data.fluid)
        if mask_np.any():
            axes=tuple(tensor(a,model) for a in grid.tile_axes(tile))
            mask=torch.as_tensor(mask_np,device=model.lower.device)
            original=torch.as_tensor(grid.anchor_mask(tile),device=model.lower.device)&mask
            break
    if axes is None:
        raise ValueError("No fluid collocation nodes were found in sampled tiles.")
    losses={}
    n_total=int(mask.sum())
    n_original=int(original.sum())
    for frame in rng.choice(train,min(len(train),args.time_batch),replace=False):
        residual=tile_residual(model,axes,data.times[frame],viscosity,equation)
        eq=torch.zeros_like(residual["continuity"])
        for key,value in residual.items():
            cost=value.square()
            if cost.ndim>model.dim:
                cost=cost.sum(dim=-1)
            if key=="curl":
                eq=eq+args.curl_weight*cost
            elif key=="closure":
                eq=eq+args.closure_weight*cost
            else:
                eq=eq+cost
            losses[key]=losses.get(key,0.0)+float(cost[mask].mean().detach())
        if args.expanded_weight is None:
            eq_loss=eq[mask].mean()
        else:
            # Separate averages over the old and new anchors, Eq. (18).
            added=mask & ~original
            eq_loss=eq[original].sum()/max(1,n_original)
            eq_loss=eq_loss+args.expanded_weight*eq[added].sum()/max(1,n_total-n_original)
        if not torch.isfinite(eq_loss):
            raise FloatingPointError("Nonfinite physics loss.")
        (args.eq_weight*eq_loss/min(len(train),args.time_batch)).backward()
        losses["eq"]=losses.get("eq",0.0)+float(eq_loss.detach())
    return {key:value/min(len(train),args.time_batch) for key,value in losses.items()}, n_total, n_original


def _graded_physics_backward(model, data, layout, budget, viscosity, train, args, rng):
    space, original, factors = layout.sample(budget, rng)
    frames = rng.choice(train, min(len(train), args.time_batch), replace=False)
    points_per_frame, anchor_count = len(space), int(original.sum())
    scale = np.full(points_per_frame, 1 / points_per_frame)
    if args.expanded_weight is not None:
        scale = np.where(original, 1 / max(1, anchor_count),
                         args.expanded_weight / max(1, points_per_frame - anchor_count))
    scale = tensor(scale, model)
    space = tensor(space, model)
    block = max(1, model.spec.max_patch_points // model.offsets[..., 0].numel())
    sums = space.new_zeros(4)
    for frame in frames:
        time = torch.full_like(space[:, :1], float(data.times[frame]))
        points = torch.cat((space, time), dim=-1)
        for start in range(0, points_per_frame, block):
            chunk = slice(start, start + block)
            r = point_vorticity_residual(model, points[chunk], viscosity)
            continuity, vorticity, curl = (r[k].square() for k in ("continuity", "vorticity", "curl"))
            eq = ((continuity + vorticity + args.curl_weight * curl) * scale[chunk]).sum()
            (args.eq_weight / len(frames) * eq).backward()
            sums += torch.stack((continuity.sum(), vorticity.sum(), curl.sum(), eq)).detach()

    sums /= len(frames)
    sums[:3] /= points_per_frame
    losses = dict(zip(("continuity", "vorticity", "curl", "eq"), sums.tolist()))
    if not np.isfinite(losses["eq"]):
        raise FloatingPointError("Nonfinite graded PCPE physics loss.")
    pairs, frequencies = np.unique(factors, axis=0, return_counts=True)
    counts = {f"pcpe_points_{layout.factor_label(pair)}": int(count) for pair, count in zip(pairs, frequencies)}
    return losses, points_per_frame, anchor_count, counts


def train_model(model,data,grid,sets,train,args,viscosity,equation,output, *, layout=None, point_budget=None):
    rng=np.random.default_rng(args.seed+1)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.decay_every,gamma=args.decay)
    weights={"ic":args.ic_weight,"dc":args.dc_weight,"bc":args.bc_weight}
    columns=["step","lr","total","ic","dc","bc","eq","continuity","vorticity","curl","momentum","closure",
             "gradient_norm","tile_points","tile_anchors"]
    level_counts = {}
    if layout is not None:
        level_counts = {f"pcpe_points_{layout.factor_label(pair)}": 0 for pair in layout.cells_by_factor()}
        columns.extend(level_counts)
    with (output/"loss.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        model.train()
        for step in range(1,args.steps+1):
            optimizer.zero_grad(set_to_none=True)
            losses={key:_labeled_backward(model,data,idx,args.batch_size,weights[key],rng,key)
                    for key,idx in sets.items()}
            eq, points, anchors = {}, 0, 0
            sampled_counts = level_counts
            if args.eq_weight:
                if layout is None:
                    eq, points, anchors = _physics_backward(model,data,grid,viscosity,equation,train,args,rng)
                else:
                    eq, points, anchors, counts = _graded_physics_backward(
                        model, data, layout, point_budget, viscosity, train, args, rng
                    )
                    sampled_counts = {**level_counts, **counts}
            losses.update(eq)
            # This measures the norm without clipping and also checks finite gradients.
            magnitude=float(torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True))
            total=sum(weights[k]*losses[k] for k in weights)+args.eq_weight*losses.get("eq",0.0)
            record={"step":step,"lr":optimizer.param_groups[0]["lr"],"total":total,"gradient_norm":magnitude,
                    "tile_points":points,"tile_anchors":anchors,**sampled_counts,**losses}
            optimizer.step()
            scheduler.step()
            writer.writerow(record)
            if step==1 or step%args.print_every==0 or step==args.steps:
                print(f"{step:>7}/{args.steps}  loss={total:.6g}  Eq={losses.get('eq',0.0):.6g}  |grad|={magnitude:.6g}",flush=True)
                stream.flush()
            if args.tolerance and magnitude<args.tolerance:
                stream.flush()
                break
    return record


@torch.no_grad()
def reconstruct_grid(model,data,grid,frames,stride,block_shape, *, include_closure=False):
    """Reconstruct export nodes with the model's fixed physical stencil."""
    model.eval()
    channels=model.fields+len(CLOSURE_NAMES) if include_closure and model.spec.learn_closure else model.fields
    # Only use shared convolutions on a lattice whose interior spacing matches the halo.
    if stride>1 or (model.spec.kernels and tuple(model.spec.spacing) != grid.spacing):
        ids=tuple(np.arange(0,n,stride) for n in data.shape)
        xyz=np.meshgrid(*ids,indexing="ij")
        flat=np.ravel_multi_index(tuple(x.ravel() for x in xyz),data.shape)
        shape=tuple(map(len,ids))
        frames_out=[]
        batch=max(1,model.spec.max_patch_points//model.offsets[...,0].numel())
        for frame in frames:
            blocks=[]
            for i in range(0,len(flat),batch):
                points=data.coordinates(np.full(len(flat[i:i+batch]),frame),flat[i:i+batch])
                blocks.append(model(tensor(points,model),include_closure=include_closure).cpu().numpy())
            frames_out.append(np.concatenate(blocks).reshape(*shape,channels))
        return np.asarray(frames_out,dtype=np.float32),ids
    indices=tuple(np.arange(0,n,stride) for n in data.shape)
    shape=tuple(map(len,indices))
    predictions=np.empty((len(frames),*shape,channels),dtype=np.float32)
    max_side=int(math.floor(model.spec.max_patch_points**(1/model.dim)))-2*model.halo
    block_shape=tuple(max(1,min(b,(max_side-1)//f+1)) for b,f in zip(block_shape,grid.factors))
    for starts in product(*(range(0,n,b) for n,b in zip(shape,block_shape))):
        block=tuple(slice(i,min(i+b,n)) for i,b,n in zip(starts,block_shape,shape))
        intervals=tuple(slice(ind[s.start]*f,ind[s.stop-1]*f+1) for ind,s,f in zip(indices,block,grid.factors))
        axes=tuple(tensor(a,model) for a in grid.tile_axes(intervals))
        pick=tuple(slice(None,None,stride*f) for f in grid.factors)
        for j,frame in enumerate(frames):
            core=model.from_lattice(model.tile_lattice(axes,data.times[frame]),include_closure=include_closure)
            predictions[(j,*block,slice(None))]=core[pick].cpu().numpy()
    return predictions,indices


def field_metrics(pred,reference,mask,names):
    error=(pred[:,mask,:]-reference[:,mask,:]).astype(np.float64)
    ref=reference[:,mask,:].astype(np.float64)
    if not mask.any():
        raise ValueError("No fluid nodes in evaluation sample. Reduce --eval-stride.")
    out={}
    for j,name in enumerate(names):
        e,r=error[...,j],ref[...,j]
        norm=float(np.linalg.norm(r))
        out[name]={"mae":float(np.abs(e).mean()),
                   "relative_l2":float(np.linalg.norm(e)/norm) if norm else None}
    return out


def save_evaluation(model,data,grid,raw,test,units,args,output):
    if args.skip_eval:
        return
    pred,indices=reconstruct_grid(model,data,grid,test,args.eval_stride,args.eval_block,
                                  include_closure=model.spec.learn_closure)
    extra={}
    if model.spec.learn_closure:
        extra={"closure_star":pred[...,model.fields:],"closure_field_names":np.asarray(CLOSURE_NAMES)}
        pred=pred[...,:model.fields]
    selection=np.ix_(test,*indices)
    ref=data.fields[selection]
    mask=data.fluid[np.ix_(*indices)]
    values=units.restore_fields(pred,data.names)
    np.savez_compressed(output/"predictions.npz",fields=values,field_names=np.array(data.names),
                        t=raw.times[test],frame_ids=raw.frame_ids[test],fluid_mask=mask,
                        **{k:a[i] for k,a,i in zip("xyz",raw.axes,indices)},**extra)
    write_json(output/"metrics.json",{
        "frames":raw.frame_ids[test].tolist(),"stride":args.eval_stride,
        "nondimensional":field_metrics(pred,ref,mask,data.names),
        "source_units":field_metrics(values,raw.fields[selection],mask,data.names),
        "per_frame":[field_metrics(pred[i:i+1],ref[i:i+1],mask,data.names) for i in range(len(test))],
    })
