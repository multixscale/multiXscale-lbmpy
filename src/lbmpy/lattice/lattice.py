from __future__ import annotations

from typing import SupportsIndex, cast, Generic, TypeVar, overload
from types import ModuleType, EllipsisType

import numpy as np
import sympy as sp

from sympy.printing import StrPrinter
from sympy.printing.latex import LatexPrinter

from pystencils.grids.protocols import (
    IField,
    FieldBufferSpec,
    IterationLimits,
    CreateNdArray,
    ViewNdArray,
    TArray,
    IFieldAccess,
)
from pystencils.grids.patch import PatchGrid
from pystencils.grids.patch_data import PatchData, SupportsFieldAdded
from pystencils.grids import MemoryLayout
from pystencils.sympyextensions import DynamicType, is_constant
from pystencils.sympyextensions.atom_proxy import AtomProxy
from pystencils.sympyextensions.integer_functions import bitwise_and
from pystencils.types import UserTypeSpec, create_numeric_type, PsNumericType
from pystencils import DEFAULTS, TypedSymbol

from pystencils.stencil import direction_string_to_offset

from ..stencils import Stencil, LBStencil
from ..velocityspace.standardstencils import StandardStencil


class LatticeAccessBase(sp.Expr, IFieldAccess):
    _pre_or_post: bool  # true = pre, false = post
    _absolute: bool = False

    def __new__(
        cls,
        lattice: Lattice | AtomProxy[Lattice],
        spatial_offsets: tuple[SupportsIndex | sp.Basic, ...] | sp.Tuple,
        population_idx: SupportsIndex | sp.Basic,
        timestep: SupportsIndex | sp.Basic,
    ):
        if not isinstance(lattice, AtomProxy):
            lattice = AtomProxy(lattice)

        spatial_offsets = sp.sympify(spatial_offsets)
        population_idx = sp.sympify(population_idx)
        timestep = sp.sympify(timestep)

        if not is_constant(population_idx):
            raise NotImplementedError("Non-constant population indices are not supported yet")

        if len(spatial_offsets) != lattice.get().spatial_rank:
            raise IndexError(
                f"Invalid number of spatial offsets: {len(spatial_offsets)}. Expected {lattice.get().spatial_rank}"
            )

        try:
            if int(population_idx) < 0 or int(population_idx) >= lattice.get().stencil.Q:  # type: ignore
                raise IndexError(f"PDF index out of range: {population_idx}")
        except TypeError:
            pass

        obj: LatticeAccessBase = super().__new__(
            cls, lattice, spatial_offsets, population_idx, timestep
        )

        return obj

    #   Args

    @property
    def _lattice_proxy(self) -> AtomProxy[Lattice]:
        return cast(AtomProxy[Lattice], self._args[0])

    @property
    def _spatial_offsets(self) -> sp.Tuple:
        return cast(sp.Tuple, self._args[1])

    @property
    def _pdf_index(self) -> sp.Basic:
        return cast(sp.Basic, self._args[2])

    @property
    def _timestep(self) -> sp.Basic:
        return cast(sp.Basic, self._args[3])

    #   Properties

    @property
    def lattice(self) -> Lattice:
        return self._lattice_proxy.get()

    @property
    def field(self) -> IField:
        return self.lattice

    @property
    def offsets(self) -> sp.Tuple:
        """Offsets relative to the current iteration point of this access"""
        return self._spatial_offsets

    @property
    def pdf_index(self) -> sp.Basic:
        return self._pdf_index

    @property
    def timestep(self) -> sp.Basic:
        return self._timestep

    @classmethod
    def is_pre_collision(cls) -> bool:
        return cls._pre_or_post

    @classmethod
    def is_post_collision(cls) -> bool:
        return not cls._pre_or_post

    #   IFieldAccess

    def get_buffer_indices(self) -> tuple[sp.Basic, ...]:
        i = int(self._pdf_index)  # FIXME: non-constant pdf index
        i_inverse = self.lattice.stencil.inverse_index(self.lattice.stencil[i])

        ci = self.lattice.stencil[int(self._pdf_index)]
        acc_offsets = [
            ox + sp.Max(0, (-cix if self.is_pre_collision() else cix))
            for ox, cix in zip(self.offsets, ci)
        ]

        if not self._absolute:
            acc_offsets = [
                ctr + ox for ctr, ox in zip(DEFAULTS.spatial_counters, acc_offsets)
            ]

        is_ts_odd = bitwise_and(self._timestep, sp.Integer(1))

        if self.is_pre_collision():
            acc_idx = i + is_ts_odd * (i_inverse - i)
        else:
            acc_idx = i_inverse + is_ts_odd * (i - i_inverse)

        return tuple(acc_offsets) + (acc_idx,)

    #   Printing

    def _sympystr(self, printer: StrPrinter) -> str:
        offsets = ", ".join((printer._print(ox) for ox in self.offsets))
        index = printer._print(self.pdf_index)
        time = (
            f", t={printer._print(self._timestep)}"
            if self._timestep != self.lattice.t
            else ""
        )
        variant = ".post" if self.is_post_collision() else ""
        if self._absolute:
            variant = "x" + variant
        return f"{self.lattice.name}{variant}[{offsets}]({index}{time})"

    def _latex(self, printer: LatexPrinter):
        offsets = printer._print(self.offsets)
        index = printer._print(self.pdf_index)
        time = (
            f"({printer._print(self._timestep)})"
            if self._timestep != self.lattice.t
            else ""
        )
        lattice_name = self.lattice._latexname()
        variant = r"\mathrm{post}" if self.is_post_collision() else ""
        if self._absolute:
            variant = "x" + variant
        return rf"{lattice_name}_{{{offsets}}}^{{{variant}{time}, {index}}}"


class LatticeAccessPre(LatticeAccessBase):
    _pre_or_post = True


class AbsoluteLatticeAccessPre(LatticeAccessPre):
    _absolute = True


class LatticeAccessPost(LatticeAccessBase):
    _pre_or_post = False


class AbsoluteLatticeAccessPost(LatticeAccessPost):
    _absolute = True


LatticeAccess_T = TypeVar("LatticeAccess_T", bound=LatticeAccessBase)


class _GetitemProxy(Generic[LatticeAccess_T]):
    def __init__(
        self,
        lattice: Lattice,
        view_class: type[LatticeAccess_T],
        offsets: tuple[SupportsIndex | sp.Basic, ...],
    ):
        self._lattice = lattice
        self._view_class = view_class
        self._offsets = offsets

    @overload
    def __call__(  # noqa: E704
        self,
        idx: int | sp.Basic | str,
        *,
        t: SupportsIndex | sp.Basic | None = None,
    ) -> LatticeAccess_T: ...

    @overload
    def __call__(  # noqa: E704
        self,
        idx: EllipsisType,
        *,
        t: SupportsIndex | sp.Basic | None = None,
    ) -> tuple[LatticeAccess_T, ...]: ...

    def __call__(
        self,
        idx: int | sp.Basic | str | EllipsisType,
        *,
        t: SupportsIndex | sp.Basic | None = None,
    ) -> LatticeAccess_T | tuple[LatticeAccess_T, ...]:
        if t is None:
            t = self._lattice.timestep_symbol

        if isinstance(idx, EllipsisType):
            return tuple(self(i, t=t) for i in range(self._lattice.stencil.Q))

        if isinstance(idx, str):
            idx = self._lattice.stencil.index(
                tuple(direction_string_to_offset(idx, dim=self._lattice.stencil.D))
            )

        return self._view_class(self._lattice, self._offsets, idx, t)


class LatticeAccessProxy(Generic[LatticeAccess_T]):
    def __init__(self, lattice: Lattice, view_class: type[LatticeAccess_T]):
        self._lattice = lattice
        self._view_class = view_class

    @overload
    def __call__(  # noqa: E704
        self,
        idx: int | sp.Basic | str,
        *,
        t: SupportsIndex | sp.Basic | None = None,
    ) -> LatticeAccess_T: ...

    @overload
    def __call__(  # noqa: E704
        self,
        idx: EllipsisType,
        *,
        t: SupportsIndex | sp.Basic | None = None,
    ) -> tuple[LatticeAccess_T, ...]: ...

    def __call__(
        self,
        idx: int | sp.Basic | str | EllipsisType,
        *,
        t: SupportsIndex | sp.Basic | None = None,
    ) -> LatticeAccess_T | tuple[LatticeAccess_T, ...]:
        offsets = (0,) * self._lattice.stencil.D
        return self[offsets](idx, t=t)

    def __getitem__(self, offsets) -> _GetitemProxy[LatticeAccess_T]:
        return _GetitemProxy(self._lattice, self._view_class, offsets)


class Lattice(
    CreateNdArray, ViewNdArray, SupportsFieldAdded, IField, LatticeAccessProxy
):
    r"""Discrete particle distribution field for the lattice Boltzmann method.

    The `Lattice` class provides an algebraic representation of the discrete particle distribution fields
    that form the basis of the lattice Boltzmann method. Its structure is defined by its *stencil*,
    which prescribes its spatial dimensionality and the velocity set of the LBM discretization scheme.
    Lattices are created either free-standing,
    or attached to the cells or vertices of a `Patch <pystencils.grids.patch.Patch>`.

    **Pre- and Post-Collision**
    Depending on the simulation state, each site of a `Lattice` can be in one of two states:
    *regular* (also *pre-collision*) or *post-collision*.
    In the regular state, populations can be accessed via the ``f[offsets, ...](i)`` syntax
    (see also `TensorField <pystencils.grids.tensor_field.TensorField>`).
    To access post-collision populations, the special syntax ``f.post[offsets](i)`` must be used.
    A site transitions from regular to post-collision when a collision operator
    writes to `f.post <Lattice.post>` (overwriting the pre-collision populations in memory).
    Complementarily, the LBM streaming operation transitions sites back to the regular state
    (which becomes the pre-collision state of the next time step).
    This usually happens via the `Advance` operator.

    **Esoteric Twist**
    The `Lattice` class has in-place streaming via the Esoteric Twist pattern :cite:`Geier2017EsoTwist` baked in.
    Per site, regular (``f(i)``) and post-collision (``f.post(i)``) populations are stored in the same memory
    according to the rules of EsoTwist. The alternating access scheme is controlled by a timestep counter (`Lattice.t`),
    which switches between ``0`` and ``1`` at runtime. The switch is performed by the `Advance` operator,
    which performs streaming as a zero-cost operation.

    """

    def __init__(
        self,
        name: str,
        stencil: str | Stencil | StandardStencil,
        grid: PatchGrid | None = None,
        *,
        dtype: UserTypeSpec | DynamicType = DynamicType.NUMERIC_TYPE,
        layout: str | MemoryLayout = MemoryLayout.NUMPY,
        timestep_symbol: TypedSymbol | None = None,
    ):
        self._name = name

        if isinstance(stencil, str):
            stencil = Stencil[stencil.upper()]
        if isinstance(stencil, Stencil):
            stencil = cast(StandardStencil, LBStencil(stencil))

        if not isinstance(stencil, StandardStencil):
            raise NotImplementedError("Lattice does not yet support non-standard stencils")

        self._stencil: StandardStencil = stencil

        if grid is not None:
            if grid.patch.dimensionality != self._stencil.D:
                raise ValueError(
                    "Stencil dimensionality did not match grid dimensionality"
                )

        self._grid = grid

        self._dtype = (
            dtype if isinstance(dtype, DynamicType) else create_numeric_type(dtype)
        )
        self._layout = (
            layout if isinstance(layout, MemoryLayout) else MemoryLayout[layout.upper()]
        )

        if timestep_symbol is None:
            timestep_symbol = TypedSymbol(f"t_{self._name}", DynamicType.INDEX_TYPE)

        self._timestep_symbol = timestep_symbol

        self._buffer_spec = self._create_buffer_spec()
        self._iteration_limits = self._create_iteration_limits()

        LatticeAccessProxy.__init__(self, self, LatticeAccessPre)

    @property
    def stencil(self) -> StandardStencil:
        """Velocity set of this lattice"""
        return self._stencil

    @property
    def spatial_rank(self) -> int:
        """Dimensionality of the spatial index space"""
        return self._stencil.D

    @property
    def layout(self) -> MemoryLayout:
        """Memory layout of runtime buffers"""
        return self._layout

    @property
    def timestep_symbol(self) -> TypedSymbol:
        """Timestep symbol; used to store the current EsoTwist parity."""
        return self._timestep_symbol

    @property
    def t(self) -> TypedSymbol:
        """See `Lattice.timestep_symbol`."""
        return self._timestep_symbol

    #   IField

    @property
    def name(self) -> str:
        """The lattice's name"""
        return self._name

    @property
    def dtype(self) -> PsNumericType | DynamicType:
        """Lattice data type"""
        return self._dtype

    @property
    def grid(self) -> PatchGrid | None:
        """This lattice's parent patch grid"""
        return self._grid

    def get_buffer_spec(self) -> FieldBufferSpec:
        return self._buffer_spec

    def get_iteration_limits(self) -> IterationLimits:
        return self._iteration_limits

    #   CreateNdArray

    def create_ndarray(
        self,
        array_module: ModuleType,
        spatial_shape: tuple[int, ...],
        *,
        dtype: type[np.generic] | np.dtype | None = None,
        **kwargs,
    ):
        if len(spatial_shape) != self._stencil.D:
            raise ValueError(
                f"Invalid spatial shape: Must have length {self._stencil.D}"
            )

        if dtype is None:
            dtype = CreateNdArray.resolve_dtype(self._dtype)

        # add esotwist streaming halo
        shape = tuple(ni + 1 for ni in spatial_shape) + (self._stencil.Q,)

        permute_axes = self._layout.linearization_order(
            self.spatial_rank + 1, self.spatial_rank
        )[::-1]

        return CreateNdArray.xp_zeros_with_layout(
            array_module, shape, permute_axes, dtype, **kwargs
        )

    #   ViewNdArray

    def view_ndarray(self, arr: TArray) -> TArray:
        idx = (slice(0, -1),) * self._stencil.D + (slice(0, None),)
        return arr[idx]  # type: ignore

    #   SupportsAfterAddField

    def _patchdata_field_added(self, pdata: PatchData):
        pdata[self._timestep_symbol] = 0

    #   Access

    @property
    def post(self) -> LatticeAccessProxy[LatticeAccessPost]:
        """Access post-collision populations relative to the current site.

        Usage:

        .. code-block::

            #   Access the post-collision population at index `i` at the current site
            f.post(i)

            #   Access the post-collision population at index `i` at the north-eastern neighbor
            f.post[1, 1](i)
        """
        return LatticeAccessProxy(self, LatticeAccessPost)

    @property
    def at(self) -> LatticeAccessProxy[AbsoluteLatticeAccessPre]:
        """Access regular populations at an absolute site index.

        Usage:

        .. code-block::

            #   Get population `i` at site `(x, y)`
            f.at[x, y](i)
        """
        return LatticeAccessProxy(self, AbsoluteLatticeAccessPre)

    @property
    def post_at(self) -> LatticeAccessProxy[AbsoluteLatticeAccessPost]:
        """Access post-collision populations at an absolute site index.

        Usage:

        .. code-block::

            #   Get population `i` at site `(x, y)`
            f.post_at[x, y](i)
        """
        return LatticeAccessProxy(self, AbsoluteLatticeAccessPost)

    #   PRIVATE

    def _args(self) -> tuple:
        return (
            self._name,
            self._stencil,
            self._dtype,
            self._grid,
            self._layout,
            self._timestep_symbol,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Lattice):
            return False

        return self._args() == other._args()

    def __hash__(self) -> int:
        return hash((type(self),) + self._args())

    def _create_buffer_spec(self) -> FieldBufferSpec:
        ptr_name = DEFAULTS.field_pointer_name(self._name)

        shape: tuple[TypedSymbol | int, ...] = tuple(
            TypedSymbol(
                DEFAULTS.field_shape_name(self._name, coord), DynamicType.INDEX_TYPE
            )
            for coord in range(self._stencil.D)
        ) + (self._stencil.Q,)

        strides: tuple[TypedSymbol | int, ...] = tuple(
            (
                TypedSymbol(
                    DEFAULTS.field_stride_name(self._name, coord),
                    DynamicType.INDEX_TYPE,
                )
            )
            for coord in range(len(shape))
        )

        return FieldBufferSpec(self._dtype, ptr_name, shape, strides)

    def _create_iteration_limits(self) -> IterationLimits:
        lin_order = self._layout.linearization_order(self._stencil.D, self._stencil.D)

        return IterationLimits(
            self._buffer_spec.shape[: self._stencil.D], lin_order[::-1]
        )

    def __str__(self) -> str:
        return f"{self._name}({self._stencil.name}): {self._dtype}[{self._stencil.D}]"

    def __repr__(self) -> str:
        return (
            f"Lattice({repr(self._name)}, {repr(self._stencil)}, "
            f"dtype={repr(self._dtype)}, layout={repr(self._layout)})"
        )

    def _latexname(self) -> str:
        #   Underscores mess up latex printing, so replace them
        return r"\operatorname{" + self._name.replace("_", "-") + "}"

    def _repr_latex_(self) -> str:
        image = rf"\mathrm{{{self._stencil.name}}}"

        if self._grid is not None:
            loc = self._grid.placement.name.lower()
            domain = rf"\mathsf{{{loc}}} \left({self._grid.patch.name}\right)"
        else:
            domain = rf"\mathbb{{Z}}^{self._stencil.D}"

        return rf"${self._latexname()} : {domain} \to {image}$"
