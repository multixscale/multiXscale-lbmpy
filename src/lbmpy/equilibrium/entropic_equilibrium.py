import sympy as sp
from .generic_discrete_equilibrium import GenericDiscreteEquilibrium
from lbmpy.enums import Stencil


class D2Q9GuidedEquilibrium(GenericDiscreteEquilibrium):
    r"""
    Fourth order accurate D2Q9 Guided Equilibrium.
    """

    def __init__(self, stencil, rho=sp.Symbol("rho"), u=sp.symbols("u_:2")):
        if not Stencil[stencil.name] == Stencil.D2Q9:
            raise ValueError("Guided equilibrium is only valid for the D2Q9 lattice")

        self._rho = rho
        self._u = u
        self._theta = stencil.theta
        self._order = 4

        pdfs = tuple([self.get_fi_eq(c) for c in stencil])

        super().__init__(
            stencil=stencil,
            equilibrium_pdfs=pdfs,
            zeroth_order_moment_symbol=rho,
            first_order_moment_symbols=u,
        )

    @property
    def deviation_only(self):
        return False

    @property
    def compressible(self):
        return True

    @property
    def density(self):
        return self._rho

    @property
    def velocity(self):
        return self._u

    @property
    def theta(self):
        return self._theta

    @property
    def product_form(self):
        return True

    @property
    def order(self):
        return self._order

    def get_fi_eq(self, c):
        expr = sp.prod(
            [
                sp.Rational((1 - 2 * ci**2), 2 ** (ci**2))
                * (ci**2 - 1 + ci * ui + ui**2 + self.theta)
                for ci, ui in zip(c, self.velocity)
            ]
        )
        expr *= self.density
        return expr

    def _repr_html_(self):
        def stylized_bool(b):
            return "&#10003;" if b else "&#10007;"

        html = f"""
        <div style="max-height: 150pt; overflow-y: auto;">
        <table style="border:none; width: 100%">
            <tr>
                <th colspan="3" style="text-align: left">
                    Fourth order D2Q9 Guided Equilibrium
                </th>
                <td>Compressible: {stylized_bool(self.compressible)}</td>
                <td>Deviation Only: {stylized_bool(self.deviation_only)}</td>
                <td>Temperature: ${sp.latex(self.theta)}$</td>
            </tr>
        """

        pdfs = self.discrete_populations
        for f, eq in zip(sp.symbols(f"f_:{len(pdfs)}"), pdfs):
            html += f'<tr><td colspan="6" style="text-align: left;"> ${f} = {sp.latex(eq)}$ </td></tr>'

        html += "</table></div>"

        return html
