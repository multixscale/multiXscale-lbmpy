import pystencils as ps
import sympy as sp

from pystencils.sympyextensions.integer_functions import int_rem
from pystencils.stencil import offset_to_direction_string
from pystencils.grids import PatchData, PatchSlice

from .lattice import Lattice


class Advance:
    r"""Execute the streaming step on a given lattice via Esoteric Twist timestep advancement.

    The `Advance` operation switches a lattice from a post-collision state
    (which must previously have been established by a collision operator by writing to ``f.post``)
    to the next time-step's pre-collision state, effectively evaluating the streaming operation of the LBM:

    .. math::

        f_i (\boldsymbol{x} + \boldsymbol{c_i}) = f^{\ast}_i (\boldsymbol{x})

    **Usage:**
    `Advance` should be executed immediately after a collision operator on the given lattice :math:`\boldsymbol{f}`.
    Invoke this operation on the patch that holds the data of :math:`\boldsymbol{f}`:

    .. code-block::

        f = Lattice(Ω)
        advance = Advance(f)

        Ω_data = PatchData(Ω, ..., fields=[f])

        #   Perform advancement
        advance(Ω_data)

    **Esoteric Twist:** Since `Lattice` internally uses the Esoteric Twist streaming pattern :cite:`Geier2017EsoTwist`,
    `Advance` only switches an internal timestep counter between even and odd,
    and is therefore a nearly zero-cost operation.

    Args:
        lattice: The lattice on which streaming will be performed
    """

    def __init__(self, lattice: Lattice):
        self._lattice = lattice

    def __call__(self, pdata: PatchData):
        pdata[self._lattice.t] = (pdata[self._lattice.t] + 1) & 1


class PeriodicStream:
    """Apply periodic boundary conditions as an extension to the streaming step.

    **Usage:** Apply to a `PatchData <pystencils.grids.patch_data.PatchData>` container holding
    the respective lattice data, directly after the `Advance` operation:

    .. code-block::

        periodic_stream = PeriodicStream(f, (True, False))

        #   Integration Loop

        for _ in range(steps):
            collide(Ω_data)
            advance_f(Ω_data)
            periodic_stream(Ω_data)

    Args:
        lattice: Lattice on which periodic streaming is applied
        periodic: Tuple indicating which spatial directions are periodic
        gen_config: Code generator configuration for the periodicity handling kernels
    """

    def __init__(
        self,
        lattice: Lattice,
        periodic: tuple[bool, ...],
        *,
        gen_config: ps.CreateKernelConfig | None = None,
    ):
        if len(periodic) != lattice.stencil.D:
            raise ValueError(
                "Length of `periodic` argument did not match lattice dimensionality"
            )

        self._lattice = lattice
        self._periodic = periodic

        if gen_config is None:
            gen_config = ps.CreateKernelConfig()
        self._config = gen_config

        self._handlers = self._derive_handlers()

    def __call__(self, *args, **kwargs):
        for handler in self._handlers:
            handler(*args, **kwargs)

    def _derive_handlers(self) -> tuple[ps.flow.Operator, ...]:
        f = self._lattice
        stencil = f.stencil
        dim = stencil.D
        ctrs = ps.DEFAULTS.spatial_counters[:dim]
        this_cell = ctrs
        limits = f.get_iteration_limits().bounds
        grid = f.grid

        def swap_direction(_eq, velocity, neighbor_image):
            q = stencil.index(velocity)
            q_inverse = stencil.inverse_index(velocity)

            _eq.store[f.at[neighbor_image](q, t=f.t)] = f.post_at[this_cell](
                q, t=f.t - 1
            )
            _eq.store[f.at[this_cell](q_inverse, t=f.t)] = f.post_at[neighbor_image](
                q_inverse, t=f.t - 1
            )

        handlers = []

        def handler_name(ci):
            return f"handle_{offset_to_direction_string(ci)}"

        def direction_handler(
            primary: int, ci: tuple[int, ...], include_corners: tuple[bool, ...]
        ):
            neigh_image = list(ctrs)
            neigh_image[primary] = ci[primary] - 1

            condition = sp.true
            for ix, cix in enumerate(ci):
                if ix != primary and cix != 0:
                    if cix > 0:
                        subcond = ctrs[ix] < limits[ix] - cix
                        neigh_image[ix] = int_rem(ctrs[ix] + cix, limits[ix])
                    else:
                        subcond = ctrs[ix] >= -ci[ix]
                        neigh_image[ix] = int_rem(
                            limits[ix] + ctrs[ix] + cix,
                            limits[ix],
                        )

                    if include_corners[ix]:
                        subcond = sp.Or(self._periodic[ix], subcond)
                    condition = sp.And(condition, subcond)

            @ps.flow.guarded_block(condition, name=handler_name(ci))
            def handle_direction(_eq):
                swap_direction(_eq, ci, tuple(neigh_image))

            return handle_direction

        faces = [ci for ci in stencil if sum(int(cix != 0) for cix in ci) == 1]
        edges = [ci for ci in stencil if sum(int(cix != 0) for cix in ci) == 2]
        corners = [ci for ci in stencil if sum(int(cix != 0) for cix in ci) == 3]

        if self._periodic[0]:
            x_faces = [ci for ci in faces if ci[0] > 0]
            xy_edges = (
                [ci for ci in edges if ci[0] > 0 and ci[1] != 0] if dim > 1 else []
            )
            xz_edges = (
                [ci for ci in edges if ci[0] > 0 and ci[2] != 0] if dim > 2 else []
            )

            x_corners = [ci for ci in corners if ci[0] > 0] if dim > 2 else []

            x_slice = PatchSlice(
                grid, (slice(-1, None),) + (slice(0, None),) * (dim - 1)
            )

            @ps.flow.operator(config=self._config, ispace=x_slice)
            def handle_x_periodicity():
                return tuple(
                    direction_handler(0, ci, (False, True, True))
                    for ci in x_faces + xy_edges + xz_edges + x_corners
                )

            handlers.append(handle_x_periodicity)

        if dim > 1 and self._periodic[1]:
            y_faces = [ci for ci in faces if ci[1] > 0]
            yx_edges = [ci for ci in edges if ci[1] > 0 and ci[0] != 0]
            yz_edges = (
                [ci for ci in edges if ci[1] > 0 and ci[2] != 0] if dim > 2 else []
            )

            y_corners = [ci for ci in corners if ci[1] > 0] if dim > 2 else []

            y_slice = PatchSlice(
                grid,
                (
                    slice(0, None),
                    slice(-1, None),
                )
                + (slice(0, None),) * (dim - 2),
            )

            @ps.flow.operator(config=self._config, ispace=y_slice)
            def handle_y_periodicity():
                return tuple(
                    [
                        direction_handler(1, ci, (False, False, False))
                        for ci in y_faces + yx_edges
                    ]
                    + [
                        direction_handler(1, ci, (False, False, True))
                        for ci in yz_edges + y_corners
                    ]
                )

            handlers.append(handle_y_periodicity)

        if dim > 2 and self._periodic[2]:
            z_faces = [ci for ci in faces if ci[2] > 0]
            z_edges = [ci for ci in edges if ci[2] > 0 and (ci[0] != 0 or ci[1] != 0)]
            z_corners = [ci for ci in corners if ci[2] > 0]

            z_slice = PatchSlice(
                grid,
                (
                    slice(0, None),
                    slice(0, None),
                    slice(-1, None),
                ),
            )

            @ps.flow.operator(config=self._config, ispace=z_slice)
            def handle_z_periodicity():
                return tuple(
                    direction_handler(2, ci, (False, False, False))
                    for ci in z_faces + z_edges + z_corners
                )

            handlers.append(handle_z_periodicity)

        return tuple(handlers)
