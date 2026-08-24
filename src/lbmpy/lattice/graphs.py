from typing import overload

import sympy as sp
import pystencils as ps

from ..creationfunctions import create_lb_collision_rule, LBMConfig
from ..methods import (
    LbmCollisionRule,
    AbstractLbMethod,
    AbstractConservedQuantityComputation,
)

from .lattice import Lattice


class Collide(ps.flow.Flowgraph):
    r"""Apply an LBM collision operator to a `Lattice`.

    `Collide` performs an LBM collision operation on each node :math:`\boldsymbol{x}`
    of a given `Lattice` :math:`\boldsymbol{f}`.
    It reads the pre-collision state :math:`\boldsymbol{f}(\boldsymbol{x})`,
    evaluates the collision operator,
    and then writes back the post-collision state :math:`\boldsymbol{f}^{\ast}(\boldsymbol{x})` to the same lattice:

    .. math::

        \boldsymbol{f}^{\ast}(\boldsymbol{x}) = \Omega \left( \boldsymbol{f}(\boldsymbol{x}) \right).

    The collision operator can be an instance of `LbmCollisionRule` (as produced by ``create_lb_collision_rule``);
    otherwise, `Collide` can receive an `LBMConfig` object which it passes to ``create_lb_collision_rule`` internally.

    `Collide` is a `pystencils.flow` flowgraph. To use it, either convert it directly
    to an `Operator <pystencils.flow.operator.Operator>`, or embed it as a subgraph into a larger operator.

    When running a simulation, an operator performing LB collision via `Collide` should be immediately followed
    by the streaming step, using the `Advance` operator.
    """

    @overload
    def __init__(  # noqa: E704
        self,
        lattice: Lattice,
        lbm_config: LBMConfig | None = None,
        /,
        *,
        name: str | None = None,
    ): ...

    @overload
    def __init__(  # noqa: E704
        self,
        lattice: Lattice,
        collision: LbmCollisionRule,
        /,
        *,
        name: str | None = None,
    ): ...

    def __init__(
        self,
        lattice: Lattice,
        config_or_collision: LBMConfig | LbmCollisionRule | None = None,
        /,
        *,
        name: str | None = None,
    ):
        col: LbmCollisionRule

        match config_or_collision:
            case LbmCollisionRule():
                col = config_or_collision
            case _:
                col = create_lb_collision_rule(
                    lbm_config=config_or_collision,
                )

        if col.method.stencil != lattice.stencil:
            raise ValueError("Lattice stencil did not match LB method stencil")

        self._lattice = lattice
        self._collision_rule = col
        self._method: AbstractLbMethod = col.method

        f_pre = self._method.pre_collision_pdf_symbols
        f_post = self._method.post_collision_pdf_symbols

        @ps.flow.block
        def read_pdfs(_eq):
            _eq.export[f_pre] = lattice(...)

        collide = ps.flow.subgraph(ps.flow.ac2flow(col), preds=[read_pdfs])

        @ps.flow.block(preds=[collide])
        def write_pdfs(_eq):
            _eq.store[lattice.post(...)] = f_post

        if name is None:
            name = f"collide_{collide.name}"

        super().__init__(ps.flow.Bottom([write_pdfs]), name=name)

    @property
    def collision_rule(self) -> LbmCollisionRule:
        return self._collision_rule

    @property
    def method(self) -> AbstractLbMethod:
        return self._method


class SetEquilibrium(ps.flow.Flowgraph):
    """Initialize a `Lattice` to equilibrium state.

    `SetEquilibrium` is a `pystencils.flow` flowgraph. To use it, either convert it directly
    to an `Operator <pystencils.flow.operator.Operator>`, or embed it as a subgraph into a larger operator.

    Args:
        lattice: Lattice that should be initialized
        method: LB method object or collision rule
        density: expression or scalar field that provides the density
        velocity: tuple of expressions or vector field that defined the velocity
        name: Optional, name of the `SetEquilibrium` graph
    """

    def __init__(
        self,
        lattice: Lattice,
        method: AbstractLbMethod | Collide | LbmCollisionRule,
        density: sp.Expr | ps.grids.TensorField,
        velocity: tuple[sp.Expr, ...] | ps.grids.TensorField,
        *,
        name: str | None = None,
    ):
        if isinstance(method, Collide | LbmCollisionRule):
            method = method.method

        if lattice.stencil != method.stencil:
            raise ValueError("Lattice stencil did not match LB method stencil")

        self._lattice = lattice
        self._method = method
        self._density = density
        self._velocity = velocity

        cqc: AbstractConservedQuantityComputation = (
            self._method.conserved_quantity_computation
        )

        equi_input = cqc.equilibrium_input_equations_from_init_values(  # type: ignore
            density=(
                density() if isinstance(density, ps.grids.TensorField) else density
            ),
            velocity=(
                tuple(velocity(c) for c in range(velocity.tensor_shape[0]))
                if isinstance(velocity, ps.grids.TensorField)
                else velocity
            ),
            force_substitution=False,
        )

        equi = ps.flow.ac2flow(
            self._method.get_equilibrium(conserved_quantity_equations=equi_input),  # type: ignore
            name="equilibrium",
        )

        @ps.flow.block(preds=[equi])
        def write_pdfs(_eq):
            f_eq = self._method.post_collision_pdf_symbols
            _eq.store[self._lattice(...)] = f_eq

        if name is None:
            name = f"SetEquilibrium_{equi.name}"

        super().__init__(ps.flow.Bottom([write_pdfs]), name=name)


class ExportMacroscopics(ps.flow.Flowgraph):
    """Export macroscopic observables from a lattice.

    `ExportMacroscopics` is a `pystencils.flow` flowgraph. To use it, either convert it directly
    to an `Operator <pystencils.flow.operator.Operator>`, or embed it as a subgraph into a larger operator.

    Args:
        lattice: Lattice from which observables are exported
        method: LB method object or collision rule
        density: scalar field to store the density
        velocity: vector field to store the velocity
        name: Optional, name of the `ExportMacroscopics` graph
    """

    def __init__(
        self,
        lattice: Lattice,
        method: AbstractLbMethod | Collide | LbmCollisionRule,
        density: ps.grids.TensorField,
        velocity: ps.grids.TensorField,
        *,
        name: str | None = None,
    ):
        if isinstance(method, Collide | LbmCollisionRule):
            method = method.method

        if lattice.stencil != method.stencil:
            raise ValueError("Lattice stencil did not match LB method stencil")

        self._lattice = lattice
        self._method = method
        self._density = density
        self._velocity = velocity

        cqc: AbstractConservedQuantityComputation = (
            self._method.conserved_quantity_computation
        )

        rho = sp.Symbol("rho")
        u = sp.symbols(f"u_:{self._lattice.stencil.D}")
        f_pre = self._method.pre_collision_pdf_symbols

        @ps.flow.block
        def read_pdfs(_eq):
            _eq.export[f_pre] = self._lattice(...)

        output_spec = {"density": rho, "velocity": u}

        output_eqs = ps.flow.ac2flow(
            cqc.output_equations_from_pdfs(f_pre, output_spec), preds=[read_pdfs]
        )

        @ps.flow.block(preds=[output_eqs])
        def write_macros(_eq):
            _eq.store[density()] = rho
            _eq.store[tuple(velocity(i) for i in range(velocity.tensor_shape[0]))] = u

        if name is None:
            name = f"ExportMacroscopics_{output_eqs.name}"

        super().__init__(ps.flow.Bottom([write_macros]), name=name)


class GridAlignedHBB(ps.flow.Flowgraph):
    r"""Zero-velocity halfway bounce-back boundary condition.

    Implements the resting-wall version of the standard halfway bounce-back boundary
    condition (see :cite:`lbm_book`, section 5.3.3.3) with a fixed wall normal:

    .. math::

        f_{\bar{i}} (\boldsymbol{x}, t) = f^{\ast}_{i} (\boldsymbol{x}, t - 1).

    .. note::

        This boundary condition graph is useful mostly for grid-aligned walls,
        e.g. at the edges of a channel.
        For obstacles with more irregular geometry, use a sparse linkwise boundary operator
        instead.

    **Usage** Evaluate this graph on the outermost layer of fluid sites touching
    a wall or obstacle oriented according to ``wall_orientation``,
    after `advancement <Advance>` but before the next collision step.

    Args:
        lattice: Lattice to which to apply the boundary condition
        wall_orientation: Normal vector pointing from the fluid to the wall
        name: Name of this flowgraph
    """

    def __init__(
        self,
        lattice: Lattice,
        wall_orientation: tuple[int, ...],
        *,
        name: str | None = None,
    ):
        if len(wall_orientation) != lattice.stencil.D:
            raise ValueError(
                f"Wrong dimensionality of wall_orientation: Expected {lattice.stencil.D}"
            )

        self._lattice = lattice
        self._wall_orientation = wall_orientation

        stencil = lattice.stencil
        c_normal = wall_orientation

        def wall_aligned(c):
            for c_i, c_n_i in zip(c, c_normal):
                if c_n_i != 0 and c_i != c_n_i:
                    return False
            return True

        @ps.flow.block
        def bounce_back(_eq):
            for i, c_i in enumerate(stencil):
                if wall_aligned(c_i):
                    i_inverse = stencil.inverse_index(c_i)
                    _eq.store[lattice(i_inverse)] = lattice[c_i](i)

        super().__init__(ps.flow.Bottom([bounce_back]), name=name)
