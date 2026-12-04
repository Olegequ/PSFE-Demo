"""Flow fields, units, and disjoint supervised/test sets."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .grid import axis_spacing


FIELDS = {
    "hit": ("u","v","omega"),
    "cylinder": ("u","v","p"),
    "des2d": ("u","v","p"),
    "des3d": ("u","v","w","p"),
}


@dataclass
class FlowData:
    axes: tuple
    times: np.ndarray
    fields: np.ndarray
    names: tuple
    fluid: np.ndarray
    bc_mask: np.ndarray
    frame_ids: np.ndarray
    dc_fields: tuple = ()

    @property
    def shape(self):
        return tuple(map(len,self.axes))

    def check(self):
        for axis in self.axes:
            if not np.isfinite(axis).all():
                raise ValueError("Spatial coordinates must be finite.")
            axis_spacing(axis)
        if self.times.ndim!=1 or len(self.times)<3 or not np.isfinite(self.times).all() or not (np.diff(self.times)>0).all():
            raise ValueError("Provide at least three strictly increasing time snapshots.")
        if self.fields.shape!=(len(self.times),*self.shape,len(self.names)):
            raise ValueError("Fields must be stored as [time,x,y,(z),channels].")
        if self.fluid.shape!=self.shape or self.bc_mask.shape!=self.shape or not self.fluid.any():
            raise ValueError("The geometry and boundary masks must match the spatial grid.")
        if not np.isfinite(self.fields[:,self.fluid | self.bc_mask,:]).all():
            raise ValueError("All values at available fluid or boundary nodes must be finite.")
        if any(name not in self.names for name in self.dc_fields) or len(set(self.dc_fields))!=len(self.dc_fields):
            raise ValueError("DC fields must be unique members of field_names.")
        return self

    def coordinates(self, frame, flat):
        pos = np.unravel_index(flat,self.shape)
        return np.column_stack([a[i] for a,i in zip(self.axes,pos)]+[self.times[frame]])


@dataclass(frozen=True)
class Units:
    """Reference scales in source units. The network and PDE use starred variables."""

    length: float = 1.0
    speed: float = 1.0
    density: float = 1.0
    pressure_reference: float = 0.0

    def __post_init__(self):
        quantities=(self.length,self.speed,self.density,self.pressure_reference)
        if not np.isfinite(quantities).all() or min(quantities[:3])<=0:
            raise ValueError("Reference length, speed and density must be positive and finite.")

    def transform(self,data):
        fields = data.fields.copy()
        d=len(data.axes)
        fields[...,:d] /= self.speed
        if data.names[-1]=="p":
            fields[...,-1] = (fields[...,-1]-self.pressure_reference)/(self.density*self.speed**2)
        else:
            fields[...,-1] *= self.length/self.speed
        return FlowData(tuple(a/self.length for a in data.axes),
                        (data.times-data.times[0])*(self.speed/self.length),
                        fields,data.names,data.fluid,data.bc_mask,data.frame_ids,data.dc_fields)

    def restore_fields(self,fields,names):
        out=fields.copy()
        out[...,:-1] *= self.speed
        if names[-1]=="p":
            out[...,-1]=out[...,-1]*(self.density*self.speed**2)+self.pressure_reference
        else:
            out[...,-1] *= self.speed/self.length
        return out


def curl(velocity,axes,periodic=False,use_axis_coordinates=False):
    """Curl of a reference snapshot for scale estimation or vorticity targets."""
    dim=len(axes)
    spacing=tuple(axis_spacing(a) for a in axes)

    def derivative(component,axis):
        values=velocity[...,component]
        if periodic:
            wave=2*np.pi*np.fft.fftfreq(values.shape[axis],d=spacing[axis])
            shape=[1]*dim
            shape[axis]=len(wave)
            return np.fft.ifft(1j*wave.reshape(shape)*np.fft.fft(values,axis=axis),axis=axis).real
        coordinates=axes[axis] if use_axis_coordinates else spacing[axis]
        return np.gradient(values,coordinates,axis=axis,edge_order=min(2,len(axes[axis])-1))

    z=derivative(1,0)-derivative(0,1)
    if dim==2:
        return z
    return np.stack((derivative(2,1)-derivative(1,2),derivative(0,2)-derivative(2,0),z),axis=-1)


def load_npz(path,case):
    names=FIELDS[case]
    keys=("x","y","z") if case=="des3d" else ("x","y")
    with np.load(path,allow_pickle=False) as z:
        axes=tuple(np.asarray(z[k],dtype=np.float64) for k in keys)
        if any(axis.ndim!=1 for axis in axes):
            raise ValueError("Each coordinate axis must be 1D.")
        times=np.asarray(z["t"],dtype=np.float64)
        fields=np.asarray(z["fields"],dtype=np.float32)
        shape=tuple(map(len,axes))
        fluid=np.asarray(z["fluid_mask"],dtype=bool) if "fluid_mask" in z else np.ones(shape,dtype=bool)
        bc=np.asarray(z["bc_mask"],dtype=bool) if "bc_mask" in z else np.zeros(shape,dtype=bool)
        input_names = tuple(z["field_names"].astype(str)) if "field_names" in z else names[:fields.shape[-1]]
        observed = tuple(z["dc_field_names"].astype(str)) if "dc_field_names" in z else input_names
        if not observed or any(name not in input_names for name in observed):
            raise ValueError("dc_field_names must select measured fields, excluding fields derived from dense data.")
        if case=="hit" and input_names==("u","v") and fields.shape[-1]==2:
            omega=np.stack([curl(f,axes,periodic=True) for f in fields]).astype(fields.dtype)
            fields=np.concatenate((fields,omega[...,None]),axis=-1)
            input_names=names
        if input_names!=names:
            raise ValueError(f"Expected field_names={names}; received {input_names}.")
    return FlowData(axes,times,fields,names,fluid,bc,np.arange(len(times)),observed).check()


def load_deck_csv(path,dt,first_step=0,last_step=None,stride=1,time_offset=0.0):
    if dt is None or not np.isfinite(dt) or dt<=0 or not np.isfinite(time_offset):
        raise ValueError("Deck CSV filenames have step IDs, not times. Supply a verified positive --dt.")
    if stride<1 or first_step<0 or (last_step is not None and last_step<first_step):
        raise ValueError("Invalid CSV step range.")
    channels=(("plot u_transformer","Velocity[i]"),("plot v_transformer","Velocity[j]"),("plot p_transformer","Pressure"))
    files=[]
    for sub,name in channels:
        pattern=re.compile(re.escape(name)+r"_step(\d+)\.csv",re.I)
        found={}
        for f in (Path(path)/sub).glob("*.csv"):
            m=pattern.fullmatch(f.name)
            if m:
                step=int(m.group(1))
                if step in found:
                    raise ValueError(f"Duplicate step {step} for {name}.")
                found[step]=f
        files.append(found)
    steps=sorted(i for i in files[0] if i>=first_step and (last_step is None or i<=last_step) and (i-first_step)%stride==0)
    if len(steps)<3 or any(set(steps)-f.keys() for f in files):
        raise ValueError("Need at least three CSV frames with matching u, v and p step IDs.")
    axes=coords=None
    frames=[]
    for step in steps:
        fields=[]
        for (_,name),channel in zip(channels,files):
            file=channel[step]
            with file.open(encoding="utf-8-sig") as stream:
                header=stream.readline().strip().split(",")
                columns=tuple(header.index(k) for k in ("X","Y",name))
                rows=np.loadtxt(stream,delimiter=",",usecols=columns,ndmin=2)
            ordered=rows[np.lexsort((rows[:,1],rows[:,0]))]
            if coords is None:
                axes=(np.unique(ordered[:,0]),np.unique(ordered[:,1]))
                coords=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,2)
            if ordered.shape[0]!=len(coords) or not np.array_equal(ordered[:,:2],coords):
                raise ValueError(f"{file} does not match the reference Cartesian grid.")
            fields.append(ordered[:,2].reshape(*(len(a) for a in axes)))
        frames.append(np.stack(fields,axis=-1).astype(np.float32))
    shape=tuple(map(len,axes))
    return FlowData(axes,np.array(steps,dtype=float)*dt+time_offset,np.stack(frames),
                    FIELDS["des2d"],np.ones(shape,dtype=bool),np.zeros(shape,dtype=bool),
                    np.asarray(steps)).check()


def analytic_flow(coords,viscosity,equation):
    """Exact 2D Taylor–Green or 3D ABC decay, used for numerical validation."""
    # Works with NumPy arrays and torch Tensor methods.
    x,y,t=coords[...,0],coords[...,1],coords[...,-1]
    if isinstance(coords,np.ndarray):
        sin,cos,exp,stack=np.sin,np.cos,np.exp,lambda a:np.stack(a,axis=-1)
    else:
        import torch
        sin,cos,exp,stack=torch.sin,torch.cos,torch.exp,lambda a:torch.stack(a,dim=-1)
    if coords.shape[-1]==4:
        z=coords[...,2]
        decay=exp(-viscosity*t)
        u,v,w=decay*(sin(z)+cos(y)),decay*(sin(x)+cos(z)),decay*(sin(y)+cos(x))
        return stack((u,v,w,-0.5*(u*u+v*v+w*w)))
    decay=exp(-2*viscosity*t)
    u,v=decay*sin(x)*cos(y),-decay*cos(x)*sin(y)
    w=2*decay*sin(x)*sin(y) if equation=="vorticity" else 0.25*(cos(2*x)+cos(2*y))*decay**2
    return stack((u,v,w))


def demo_data(case,viscosity,points,frames):
    if points<4 or frames<3:
        raise ValueError("Demo needs at least 4 points per axis and 3 frames.")
    dim=3 if case=="des3d" else 2
    axis=np.linspace(0,2*np.pi,points,endpoint=False)
    axes=(axis,)*dim
    times=np.linspace(0,1,frames)
    lattice=np.stack(np.meshgrid(*axes,times,indexing="ij"),axis=-1)
    fields=analytic_flow(lattice,viscosity,"vorticity" if case=="hit" else "momentum")
    shape=tuple(map(len,axes))
    return FlowData(axes,times,np.moveaxis(fields,-2,0).astype(np.float32),FIELDS[case],
                    np.ones(shape,dtype=bool),np.zeros(shape,dtype=bool),np.arange(frames)).check()


def observation_sets(data,holdout_stride,observations,seed):
    """Make fixed IC/DC/BC indices and hold out entire snapshots."""
    if holdout_stride<1 or observations<0:
        raise ValueError("Holdout stride must be positive and observations nonnegative.")
    test=np.arange(1,len(data.times)-1,holdout_stride)
    train=np.setdiff1d(np.arange(len(data.times)),test)
    rng=np.random.default_rng(seed)
    fluid=np.flatnonzero(data.fluid)
    boundary=np.flatnonzero(data.bc_mask)
    interior=np.flatnonzero(data.fluid & ~data.bc_mask)
    count=min(observations,len(interior))
    dc=np.stack([rng.choice(interior,count,replace=False) for _ in train[1:]])
    ic=(np.zeros(len(fluid),dtype=int),fluid)
    dc=(np.repeat(train[1:],count),dc.reshape(-1))
    bc=(np.repeat(train[1:],len(boundary)),np.tile(boundary,len(train)-1))
    return {"ic":ic,"dc":dc,"bc":bc},train,test
