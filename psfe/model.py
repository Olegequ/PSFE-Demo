"""Figure 3: coordinates -> FC field estimates -> serial MSFE -> field values."""

from dataclasses import dataclass
from itertools import islice
import math

import torch
from torch import nn


CLOSURE_NAMES = ("F_u", "F_v")


@dataclass(frozen=True)
class ModelSpec:
    fields: tuple
    spacing: tuple
    lower: tuple
    upper: tuple
    kernels: tuple = (13, 7, 3)
    width: int = 128
    depth: int = 6
    channels: int = 4
    activation: str = "prelu"
    periodic: bool = False
    max_patch_points: int = 65536
    learn_closure: bool = False


class MSFE(nn.Module):
    """Three spatial convolutions per field, with no inter-field mixing."""

    def __init__(self, dim, fields, kernels, channels, activation):
        super().__init__()
        conv = nn.Conv2d if dim == 2 else nn.Conv3d
        hidden = fields * channels
        layers = []
        for incoming, side in zip((fields, hidden, hidden), kernels):
            layers.append(conv(incoming, hidden, side, groups=fields))
            layers.append(nn.PReLU(hidden) if activation == "prelu" else nn.GELU())
        # Fig. 3's output is one prediction per branch after the small kernel.
        layers.append(conv(hidden, fields, 1, groups=fields))
        self.layers = nn.Sequential(*layers)

    def forward(self, fields, *, return_features=False):
        if not return_features:
            return self.layers(fields)
        for layer in islice(self.layers, len(self.layers)-1):
            fields = layer(fields)
        return self.layers[-1](fields), fields


class PSFE(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.dim = len(spec.spacing)
        if self.dim not in (2, 3) or len(spec.lower) != self.dim+1 or len(spec.upper) != self.dim+1:
            raise ValueError("Expected 2D or 3D coordinates followed by time.")
        if any(not math.isfinite(x) or x <= 0 for x in spec.spacing):
            raise ValueError("Grid spacings must be positive and finite.")
        if spec.kernels and (len(spec.kernels) != 3 or any(k < 1 or k%2!=1 for k in spec.kernels)):
            raise ValueError("MSFE requires three positive odd kernel side lengths.")
        if spec.width < 1 or spec.depth < 1 or spec.channels < 1 or spec.max_patch_points < 1:
            raise ValueError("Invalid network sizes.")
        if spec.activation not in ("prelu", "gelu"):
            raise ValueError("MSFE activation must be prelu or gelu.")
        if spec.learn_closure and (self.dim != 2 or tuple(spec.fields) != ("u", "v", "p")):
            raise ValueError("The closure head requires the 2D momentum fields [u,v,p].")
        self.fields = len(spec.fields)
        self.halo = sum(k//2 for k in spec.kernels)
        if (2*self.halo+1)**self.dim > spec.max_patch_points:
            raise ValueError("One MSFE stencil exceeds --max-patch-points. Increase it or reduce the kernels.")
        lower, upper = torch.tensor(spec.lower, dtype=torch.float64), torch.tensor(spec.upper, dtype=torch.float64)
        if not torch.isfinite(lower).all() or not torch.isfinite(upper).all() or not (upper > lower).all():
            raise ValueError("Coordinate bounds must be finite and strictly increasing.")
        self.register_buffer("lower", lower)
        self.register_buffer("span", upper-lower)
        self.register_buffer("spacing", torch.tensor(spec.spacing,dtype=torch.float64))
        inputs = 2*self.dim+1 if spec.periodic else self.dim+1
        layers = []
        for _ in range(spec.depth):
            layers.extend((nn.Linear(inputs, spec.width), nn.GELU()))
            inputs = spec.width
        layers.append(nn.Linear(inputs, self.fields))
        self.fc = nn.Sequential(*layers)
        self.msfe = MSFE(self.dim,self.fields,spec.kernels,spec.channels,spec.activation) if spec.kernels else nn.Identity()
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d, nn.Conv3d)):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.closure_head = None
        if spec.learn_closure:
            features = self.fields * spec.channels if spec.kernels else spec.width
            self.closure_head = nn.Linear(features, len(CLOSURE_NAMES))
            # Start with the uncorrected momentum operator.
            nn.init.zeros_(self.closure_head.weight)
            nn.init.zeros_(self.closure_head.bias)
        axis = torch.arange(-self.halo,self.halo+1,dtype=torch.float64)
        offsets = torch.stack(torch.meshgrid(*([axis]*self.dim),indexing="ij"),dim=-1)
        self.register_buffer("offsets", offsets*self.spacing, persistent=False)

    def _coordinate_features(self, points):
        scaled = (points-self.lower)/self.span
        if self.spec.periodic:
            phase = 2*math.pi*scaled[...,:self.dim]
            return torch.cat((phase.sin(),phase.cos(),2*scaled[...,-1:]-1),dim=-1)
        return 2*scaled-1

    def encode(self, points):
        return self.fc(self._coordinate_features(points))

    def forward(self, points, *, include_closure=False):
        """Predict flow fields at query centers, optionally followed by F_u*, F_v*."""
        if points.ndim != 2 or points.shape[-1] != self.dim+1:
            raise ValueError("Expected rows [x,y,(z),t].")
        if not self.spec.kernels:
            return self._predict_fc(points, include_closure)
        block = max(1,self.spec.max_patch_points//self.offsets[...,0].numel())
        return torch.cat([self._predict_patches(q, include_closure) for q in points.split(block)],dim=0)

    def _predict_fc(self, points, include_closure):
        if not include_closure or self.closure_head is None:
            return self.encode(points)
        features = self._coordinate_features(points)
        for layer in islice(self.fc, len(self.fc)-1):
            features = layer(features)
        return torch.cat((self.fc[-1](features),self.closure_head(features)),dim=-1)

    def _predict_msfe(self, raw, include_closure):
        if not include_closure or self.closure_head is None:
            return self.msfe(raw).movedim(1,-1)
        flow, features = self.msfe(raw, return_features=True)
        closure = self.closure_head(features.movedim(1,-1))
        return torch.cat((flow.movedim(1,-1),closure),dim=-1)

    def _predict_patches(self, points, include_closure):
        shape = (-1,) + (1,)*self.dim
        space = points[:,:self.dim].reshape(*shape,self.dim) + self.offsets
        time = points[:,-1].reshape(*shape,1).expand(*space.shape[:-1],1)
        raw = self.encode(torch.cat((space,time),dim=-1)).movedim(-1,1).contiguous()
        return self._predict_msfe(raw, include_closure).flatten(1)

    def tile_lattice(self, axes, time):
        """Materialize FC coordinates, including the complete convolution halo."""
        if self.halo:
            axes = tuple(
                torch.cat((a[0]+d*torch.arange(-self.halo,0,device=a.device,dtype=a.dtype),
                           a,
                           a[-1]+d*torch.arange(1,self.halo+1,device=a.device,dtype=a.dtype)))
                for a,d in zip(axes,self.spacing)
            )
        space = torch.stack(torch.meshgrid(*axes,indexing="ij"),dim=-1)
        t = torch.as_tensor(time,dtype=space.dtype,device=space.device).expand(*space.shape[:-1],1)
        return torch.cat((space,t),dim=-1)

    def from_lattice(self,lattice, *, include_closure=False):
        """Predict a tile with the same output ordering as the pointwise path."""
        if not self.spec.kernels:
            return self._predict_fc(lattice, include_closure)
        raw = self.encode(lattice).movedim(-1,0).unsqueeze(0).contiguous()
        return self._predict_msfe(raw, include_closure).squeeze(0)
