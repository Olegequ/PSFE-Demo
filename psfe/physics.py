"""Strong-form residuals evaluated by AD through the complete PSFE mapping."""

import torch
from torch.func import jvp


def derivatives(field, origin, dim):
    """Differentiate the field under a common translation of its stencil.

    Each output retains its own coordinate derivative. A reverse derivative
    of the sum of outputs w.r.t. independent stencil coordinates would mix
    neighboring output contributions.
    """
    dirs = torch.eye(dim+1,dtype=origin.dtype,device=origin.device)
    value = field(origin)
    first = []
    diagonal = []
    for axis,direction in enumerate(dirs.unbind()):
        def derivative(shift):
            return jvp(field,(shift,),(direction,))[1]
        if axis < dim:
            grad, second = jvp(derivative,(origin,),(direction,))
            diagonal.append(second)
        else:
            grad = derivative(origin)
        first.append(grad)
    return value, first, diagonal


def field_residual(field, origin, dim, viscosity, equation, *, closure=None):
    """Return unweighted residuals, with any closure on the momentum RHS."""
    if closure is not None and (equation != "momentum" or dim != 2):
        raise ValueError("The closure term applies to 2D momentum only.")
    values, grad, diagonal = derivatives(field,origin,dim)
    velocity = values[...,:dim]
    divergence = sum(grad[d][...,d] for d in range(dim))
    if equation == "vorticity":
        if dim != 2 or values.shape[-1] != 3:
            raise ValueError("Vorticity transport expects [u,v,omega] in 2D.")
        advection = sum(velocity[...,d]*grad[d][...,2] for d in range(dim))
        laplacian = sum(t[...,2] for t in diagonal)
        transport = grad[-1][...,2] + advection - viscosity*laplacian
        curl_consistency = values[...,2] - (grad[0][...,1]-grad[1][...,0])
        return {"continuity":divergence,"vorticity":transport,"curl":curl_consistency}
    if equation != "momentum" or values.shape[-1] != dim+1:
        raise ValueError("Momentum expects velocity components followed by pressure.")
    advective = sum(velocity[...,d:d+1]*grad[d][...,:dim] for d in range(dim))
    pressure = torch.stack([grad[d][...,dim] for d in range(dim)],dim=-1)
    laplacian = sum(t[...,:dim] for t in diagonal)
    momentum = grad[-1][...,:dim] + advective + pressure - viscosity*laplacian
    if closure is not None:
        if closure.shape != momentum.shape:
            raise ValueError("Expected one [F_u,F_v] pair per momentum residual.")
        momentum = momentum - closure
    return {"continuity":divergence,"momentum":momentum}


def tile_residual(model, axes, time, viscosity, equation):
    lattice = model.tile_lattice(axes,time)
    shift = torch.zeros(model.dim+1,dtype=lattice.dtype,device=lattice.device)
    # The RHS needs closure values at the tile centers. Only flow fields need AD.
    closure = None
    if model.spec.learn_closure:
        closure = model.from_lattice(lattice,include_closure=True)[...,model.fields:]
    terms = field_residual(lambda s:model.from_lattice(lattice+s),shift,model.dim,viscosity,equation,
                           closure=closure)
    if closure is not None:
        terms["closure"] = closure
    return terms


def point_vorticity_residual(model, points, viscosity):
    """Evaluate the HIT equation at arbitrary centers with the unchanged MSFE stencil."""
    shift = points.new_zeros(model.dim + 1)
    return field_residual(lambda s: model(points + s), shift, model.dim, viscosity, "vorticity")
