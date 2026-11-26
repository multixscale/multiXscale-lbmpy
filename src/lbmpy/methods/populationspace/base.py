import abc

import sympy as sp
import pystencils as ps

from lbmpy import LBStencil
from lbmpy.methods import AbstractLbMethod, LbmCollisionRule
from lbmpy.methods.conservedquantitycomputation import DensityVelocityComputation
from lbmpy.equilibrium import GenericDiscreteEquilibrium

from lbmpy.forcemodels import AbstractForceModel

from .simplifications import simplify_assignments_list, reorder_collision_rule


class PopulationSpaceBase(AbstractLbMethod):

    weights = None
    relaxation_rates = None
    _alpha = sp.Number(2)

    def __new__(cls, *args, **kwargs):
        if cls is PopulationSpaceBase:
            raise TypeError("Cannot create a generic PopulationSpaceBase instance.")
        return super().__new__(cls)

    def __init__(
        self,
        stencil: LBStencil,
        method: str,
        feq: GenericDiscreteEquilibrium,
        lattice_viscosity: sp.Expr | float,
        force_model: AbstractForceModel,
        simplify: bool,
    ):

        super().__init__(stencil)
        self._method_type = method
        self._equilibrium = feq
        self._isothermal = stencil.theta.is_Number
        if not self.isothermal:
            raise NotImplementedError("Non-isothermal simulations are unsupported.")

        self._force_model = force_model
        self._simplify = simplify

        self._nu = lattice_viscosity
        self._tau = self._nu / self.stencil.theta

        self._f_eq_symbols = sp.symbols(f"f_eq_:{self.stencil.Q}")
        self._bgk_neq_symbols = sp.symbols(f"f_neq_:{self.stencil.Q}")

        self._cqc = DensityVelocityComputation(
            stencil,
            compressible=self.equilibrium.compressible,
            zero_centered=self.equilibrium.deviation_only,
            force_model=force_model,
        )

        # Ignore: For API compatibility with PSM methods
        self._fraction_field = None

    @property
    def method_type(self):
        return self._method_type

    @property
    def equilibrium(self):
        return self._equilibrium

    @property
    def isothermal(self):
        return self._isothermal

    @property
    def force_model(self):
        return self._force_model

    @property
    def simplify(self):
        return self._simplify

    @property
    def lattice_viscosity(self):
        return self._nu

    @property
    def relaxation_time(self):
        return self._tau

    @property
    def second_order_relaxation_frequency(self):
        return self.alpha * self.beta

    @property
    def first_order_relaxation_frequency(self):
        return 1 / self.relaxation_time

    @property
    def beta(self):
        beta = 1 / ((2 * self.relaxation_time) + 1)
        return beta

    @property
    def alpha(self):
        return self._alpha

    @property
    def feq_symbols(self):
        return self._f_eq_symbols

    @property
    def feq_symbolic_vector(self):
        return sp.Matrix(self.feq_symbols)

    @property
    def bgk_neq_symbols(self):
        return self._bgk_neq_symbols

    @property
    def fneq_symbolic_vector(self):
        return sp.Matrix(self.fneq_symbols)

    @property
    def bgk_neq_symbolic_expressions(self):
        return sp.Matrix(self.pre_collision_pdf_symbols) - self.feq_symbolic_vector

    @property
    def conserved_quantity_computation(self):
        return self._cqc

    @property
    def fraction_field(self):
        return self._fraction_field

    @property
    @abc.abstractmethod
    def fneq_symbols(self):
        """Subclasses of PopulationSpaceBase must define their respective fneq_symbols."""

    @abc.abstractmethod
    def get_neq_assignments(self) -> list[ps.Assignment]:
        """Subclasses of PopulationSpaceBase must return their respective non-equilibrium assignments list"""

    def _get_bgk_neq_assignments(self) -> list[ps.Assignment]:
        neq_assignments = [
            ps.Assignment(fneq, fneq_expr)
            for fneq, fneq_expr in zip(
                self.bgk_neq_symbols, self.bgk_neq_symbolic_expressions
            )
        ]
        return neq_assignments

    def get_equilibrium(self, conserved_quantity_equations):
        ac = self._derive_collision(
            cq_eqs=conserved_quantity_equations,
            rrate=sp.S.One,
        )
        return ac.new_without_subexpressions()

    def get_collision_rule(self, **kwargs):
        cq_eqs = self._cqc.equilibrium_input_equations_from_pdfs(
            self.pre_collision_pdf_symbols
        )
        cr = self._derive_collision(cq_eqs=cq_eqs)
        if self.simplify:
            cr = reorder_collision_rule(cr)
        return cr

    def _derive_collision(
        self,
        cq_eqs: ps.AssignmentCollection,
        rrate: sp.Expr | None = None,
    ) -> ps.AssignmentCollection:
        # relaxation rate assignments
        if rrate is None:
            rrate = self.alpha * self.beta

        one_minus_omega = sp.symbols("omo") if self.simplify else (1 - rrate)
        rrate_assignment = []

        # assignments list of the conserved quantity equations
        cq_eqs_assignments = cq_eqs.all_assignments

        # equilibrium assignments
        # (product form equilibria are left as-is while others are expanded)
        feq_in_product_form = getattr(self.equilibrium, "product_form", False)
        eq_assignments = []

        eq_assignments += [
            ps.Assignment(f_i, eq_i if feq_in_product_form else eq_i.expand())
            for f_i, eq_i in zip(
                self.feq_symbols, self._equilibrium.discrete_populations
            )
        ]

        # non-equilibrium assignments
        neq_assignments = self.get_neq_assignments()

        if self.simplify:
            rrate_assignment = [ps.Assignment(one_minus_omega, 1 - rrate)]
            eq_assignments = simplify_assignments_list(
                assignments=eq_assignments,
                assignments_prefix="f_eq_",
                subexpr_symbol="eq_subexpr_",
                stencil=self.stencil,
                product_equilibrium_assignments=feq_in_product_form,
            )
            neq_assignments = simplify_assignments_list(
                assignments=neq_assignments,
                assignments_prefix="f_neq_",
                subexpr_symbol="neq_subexpr_",
            )
            cq_eqs_assignments = simplify_assignments_list(
                assignments=cq_eqs_assignments,
                subexpr_symbol="cq_subexpr_",
            )

        # subexpressions
        subexprs = []
        subexprs += cq_eqs_assignments
        subexprs += rrate_assignment
        subexprs += eq_assignments
        subexprs += neq_assignments

        # regularized relaxation
        relaxation = (
            self.feq_symbolic_vector + one_minus_omega * self.fneq_symbolic_vector
        )

        # main assignments
        mains = [
            ps.Assignment(f_i, r_i)
            for f_i, r_i in zip(self.post_collision_pdf_symbols, relaxation)
        ]

        # create collision rule
        cr = LbmCollisionRule(
            self,
            mains,
            subexpressions=subexprs,
        )

        # sort collision rule
        cr.topological_sort()
        return cr
