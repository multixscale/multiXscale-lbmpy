import pytest

import pystencils as ps
import numpy as np
import sympy as sp

from lbmpy import (
    Stencil,
    LBStencil,
    LBMConfig,
    relaxation_rate_from_lattice_viscosity,
    Method,
    ForceModel,
)
from lbmpy.lattice import (
    Lattice,
    SetEquilibrium,
    ExportMacroscopics,
    PeriodicStream,
    Advance,
    Collide,
    GridAlignedHBB,
)


@pytest.mark.parametrize(
    "stencil", [Stencil.D2Q9, Stencil.D3Q15, Stencil.D3Q19, Stencil.D3Q27]
)
def test_fully_periodic(stencil):
    stencil = LBStencil(stencil)
    patch = ps.grids.Patch("P", (1,) * stencil.D, num_cells=(4,) * stencil.D)
    f = Lattice("f", stencil, patch.cells)

    density = ps.grids.TensorField("density", patch.cells, ())
    velocity = ps.grids.TensorField("velocity", patch.cells, (stencil.D,))

    F = sp.symbols(f"F_:{stencil.D}")
    omega = sp.symbols("omega")

    lbm_config = LBMConfig(
        stencil=stencil, relaxation_rate=omega, compressible=True, force=F
    )

    collide = Collide(f, lbm_config)
    collide_op = ps.flow.Operator(collide)
    advance = Advance(f)

    init_pdfs = ps.flow.Operator(
        SetEquilibrium(f, collide.method, 1.0, (0,) * stencil.D)
    )
    export_observables = ps.flow.Operator(
        ExportMacroscopics(f, collide.method, density, velocity)
    )
    periodic_stream = PeriodicStream(f, (True,) * stencil.D)

    data = ps.grids.PatchData(
        patch, {F: (0.005,) * stencil.D, omega: 1.0}, fields=[f, density, velocity]
    )

    init_pdfs(data)

    for t in range(10):
        export_observables(data)
        collide_op(data)
        advance(data)
        periodic_stream(data)

        np.testing.assert_allclose(data[density], 1.0)
        np.testing.assert_allclose(data[velocity], t * 0.005, atol=1e-14, rtol=0.0)


@pytest.mark.parametrize("stencil", [Stencil.D2Q9, Stencil.D3Q19, Stencil.D3Q27])
def test_force_driven_channel(stencil):
    stencil = LBStencil(stencil)

    N = (4,) * (stencil.D - 1) + (32,)
    Ω = ps.grids.Patch("Ω", N, num_cells=N)
    f = Lattice("f", stencil, Ω.cells)

    density = ps.grids.TensorField("density", Ω.cells, ())
    velocity = ps.grids.TensorField("velocity", Ω.cells, (f.stencil.D,))
    ref_velocity = ps.grids.TensorField("ref_velocity", Ω.cells, (f.stencil.D,))

    nu, u_max, a_x = sp.symbols("nu, u_max, a_x")

    R = Ω.extents[-1] / 2
    a_x = 2 * u_max * nu / R**2

    @ps.flow.operator
    def poiseuille_analytical(_eq):
        r = ps.symbols("r")

        _eq.let[r] = sp.Abs(Ω.cell_center()[-1] - R)

        _eq.store[density()] = 1
        _eq.store[velocity(0)] = a_x / (2 * nu) * (R**2 - r**2)
        _eq.store[velocity(1)] = 0
        if stencil.D == 3:
            _eq.store[velocity(2)] = 0

    lbm_config = LBMConfig(
        stencil=f.stencil,
        method=Method.TRT,
        force_model=ForceModel.GUO,
        force=(a_x, 0, 0),
        relaxation_rate=relaxation_rate_from_lattice_viscosity(nu),
        compressible=True,
    )

    collide = Collide(f, lbm_config)
    collide_op = ps.flow.Operator(collide)
    advance_f = Advance(f)

    xy_slice = (slice(None, None),) * (stencil.D - 1)

    @ps.flow.operator(iteration_slice=xy_slice + (0,))
    def noslip_bottom():
        return ps.flow.subgraph(GridAlignedHBB(f, (0,) * (stencil.D - 1) + (-1,)))

    @ps.flow.operator(iteration_slice=xy_slice + (-1,))
    def noslip_top():
        return ps.flow.subgraph(GridAlignedHBB(f, (0,) * (stencil.D - 1) + (1,)))

    Ω_data = ps.grids.PatchData(
        Ω,
        {
            nu: 1.0 / 6.0,
            u_max: 0.025,
        },
        fields=[f, density, velocity, ref_velocity],
    )

    init_pdfs = ps.flow.Operator(SetEquilibrium(f, collide.method, density, velocity))
    export_macros = ps.flow.Operator(
        ExportMacroscopics(f, collide.method, density, velocity)
    )
    periodicStream = PeriodicStream(f, (True,) * (stencil.D - 1) + (False,))

    poiseuille_analytical(Ω_data)
    poiseuille_analytical(Ω_data, velocity=Ω_data[ref_velocity])
    init_pdfs(Ω_data)

    for _ in range(10):
        collide_op(Ω_data)
        advance_f(Ω_data)
        periodicStream(Ω_data)
        noslip_top(Ω_data)
        noslip_bottom(Ω_data)
        export_macros(Ω_data)

    np.testing.assert_allclose(
        Ω_data[velocity], Ω_data[ref_velocity], rtol=1e-4, atol=1e-6
    )
