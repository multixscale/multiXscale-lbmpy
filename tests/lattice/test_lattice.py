import pytest

import pystencils as ps
import numpy as np

from lbmpy import Stencil, LBStencil
from lbmpy.lattice import Lattice


def test_lattice_properties():
    f = Lattice("f", Stencil.D3Q19)

    assert f.name == "f"
    assert f.stencil == LBStencil(Stencil.D3Q19)
    assert f.grid is None
    assert f.spatial_rank == 3
    assert f.layout == ps.grids.MemoryLayout.NUMPY
    assert f.dtype == ps.numeric_t

    f2 = Lattice("f", Stencil.D3Q19)
    assert f == f2

    f3 = Lattice("f", Stencil.D3Q19, layout="fzyx")
    assert f != f3

    patch = ps.grids.Patch("P", (1, 1))
    g = Lattice("g", "D2Q9", grid=patch.cells, dtype="float32", layout="zyxf")
    assert g.grid == ps.grids.PatchGrid(patch, ps.grids.VariablePlacement.CELLS)
    assert g.stencil == LBStencil(Stencil.D2Q9)
    assert g.dtype == ps.create_type("float32")
    assert g.layout == ps.grids.MemoryLayout.ZYXF

    assert g.t != f.t

    with pytest.raises(ValueError):
        #   Mismatch between stencil and grid dimensions
        patch = ps.grids.Patch("P", (1, 1))
        g = Lattice("g", "D3Q7", grid=patch.vertices)


ARRAY_MODULES = [(np, "numpy")]

try:
    import cupy as cp

    ARRAY_MODULES.append((cp, "cupy"))
except ImportError:
    ...


@pytest.mark.parametrize(
    "array_module", [t[0] for t in ARRAY_MODULES], ids=[t[1] for t in ARRAY_MODULES]
)
def test_lattice_arrays(array_module):
    xp = array_module

    f = Lattice("f", Stencil.D3Q19)
    f_arr = f.create_ndarray(array_module, (8, 10, 12), dtype=np.float32)

    xp.testing.assert_array_equal(
        f_arr, xp.zeros((9, 11, 13, 19), dtype=np.float32), strict=True
    )

    f_view = f.view_ndarray(f_arr)
    assert f_view.shape == (8, 10, 12, 19)
    f_arr[0, 0, 0, :] = xp.arange(19.0)
    xp.testing.assert_array_equal(f_view[0, 0, 0, :], xp.arange(19.0))

    f = Lattice("f", Stencil.D2Q9, layout="fortran", dtype=np.float64)
    f_arr = f.create_ndarray(array_module, (14, 10))
    f_arr_expected = xp.zeros((15, 11, 9), dtype=np.float64, order="F")

    xp.testing.assert_array_equal(f_arr, f_arr_expected, strict=True)
    assert f_arr.strides == f_arr_expected.strides

    f_view = f.view_ndarray(f_arr)
    assert f_view.shape == (14, 10, 9)
    f_arr[0, 0, :] = xp.arange(9.0)
    xp.testing.assert_array_equal(f_view[0, 0, :], xp.arange(9.0))

    f = Lattice("f", Stencil.D3Q27, layout="fzyx", dtype=np.float16)
    f_arr = f.create_ndarray(array_module, (8, 10, 12))
    f_arr_expected = xp.zeros(
        (
            27,
            13,
            11,
            9,
        ),
        dtype=np.float16,
    ).transpose(3, 2, 1, 0)

    xp.testing.assert_array_equal(f_arr, f_arr_expected, strict=True)
    assert f_arr.strides == f_arr_expected.strides


def test_patch_data_registration():
    stencil = LBStencil(Stencil.D3Q19)
    P = ps.grids.Patch("P", (1,) * stencil.D, num_cells=(4,) * stencil.D)
    f = Lattice("f", stencil, grid=P.cells)
    g = Lattice("g", stencil, grid=P.vertices)
    P_data = ps.grids.PatchData(P, fields=[f, g])

    assert f.t in P_data
    assert P_data[f.t] == 0

    assert isinstance(P_data[f], np.ndarray)
    assert P_data[f].shape == (5, 5, 5, 19)

    assert g.t in P_data
    assert P_data[g.t] == 0

    assert isinstance(P_data[g], np.ndarray)
    assert P_data[g].shape == (6, 6, 6, 19)


@pytest.mark.parametrize("stencil", [Stencil.D2Q9, Stencil.D3Q19, Stencil.D3Q27])
def test_streaming(stencil):
    stencil = LBStencil(stencil)

    P = ps.grids.Patch("P", (1,) * stencil.D, num_cells=(8,) * stencil.D)
    f = Lattice("f", stencil, P.cells)

    pops = ps.grids.TensorField("pops", P.cells, (stencil.Q,))

    P_data = ps.grids.PatchData(P, fields=[f, pops])

    set_islice = (slice(2, -2),) * stencil.D

    @ps.flow.operator(ispace=P.cells[set_islice])
    def set_initial(_eq):
        _eq.store[f.post(...)] = range(1, stencil.Q + 1)

    set_initial(P_data)
    P_data[f.t] += 1

    @ps.flow.operator
    def get_streamed(_eq):
        for i in range(stencil.Q):
            _eq.store[pops(i)] = f(i)

    get_streamed(P_data)

    for i, ci in enumerate(stencil):
        streamed_slice = tuple(slice(2 + cix, -2 + cix) for cix in ci) + (i,)
        np.testing.assert_equal(
            P_data[pops][streamed_slice],
            np.full((4,) * stencil.D, i + 1, dtype=P_data.default_dtype),
        )
