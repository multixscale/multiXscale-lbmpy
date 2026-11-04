import pystencils as ps
import sympy as sp
from .base import PopulationSpaceBase
from lbmpy import LBStencil
from lbmpy.equilibrium import GenericDiscreteEquilibrium
from lbmpy.forcemodels import AbstractForceModel


class PopulationSpaceBGK(PopulationSpaceBase):
    def __init__(
        self,
        stencil: LBStencil,
        feq: GenericDiscreteEquilibrium,
        lattice_viscosity: sp.Expr | float,
        force_model: AbstractForceModel = None,
        simplify: bool = True,
    ):
        super().__init__(
            stencil=stencil,
            method="bgk",
            feq=feq,
            lattice_viscosity=lattice_viscosity,
            force_model=force_model,
            simplify=simplify,
        )

    @property
    def fneq_symbols(self):
        return self.bgk_neq_symbols

    def get_neq_assignments(self) -> list[ps.Assignment]:
        return self._get_bgk_neq_assignments()
