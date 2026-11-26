import sympy as sp
import pystencils as ps
from collections import Counter
from lbmpy import LBStencil


def fold_variable(
    collection: ps.AssignmentCollection, var: sp.Expr
) -> ps.AssignmentCollection:
    def fold_expressions(expressions: dict) -> dict:
        folded_exprs_dict = dict()
        for symbol, assignment in expressions.items():
            folded_expr = sp.S("0")
            for expr in sp.Add.make_args(assignment):
                if expr.is_Mul and var in expr.args:
                    modified_expr = expr / var
                    modified_symbols.update(
                        modified_expr.free_symbols & assignment_symbols
                    )
                    folded_expr += modified_expr
                else:
                    folded_expr += expr
            folded_exprs_dict[symbol] = folded_expr
        return folded_exprs_dict

    assignment_symbols = set(
        {assignment.lhs for assignment in collection.all_assignments}
    )

    modified_symbols = set()

    main_assignments_dict = collection.main_assignments_dict
    folded_mainexprs = fold_expressions(main_assignments_dict)
    main_assignments_dict.update(folded_mainexprs)

    subexpressions_dict = collection.subexpressions_dict
    folded_subexprs = fold_expressions(subexpressions_dict)
    subexpressions_dict.update(folded_subexprs)

    symbol_assignments = dict(
        {
            a.lhs: (a.rhs * var)
            for a in collection.all_assignments
            if a.lhs in modified_symbols
        }
    )
    subexpressions_dict.update(symbol_assignments)

    modified_collection = collection.copy()
    modified_collection.set_main_assignments_from_dict(main_assignments_dict)
    modified_collection.set_sub_expressions_from_dict(subexpressions_dict)

    return modified_collection


def extract_shared_terms(
    ac: ps.AssignmentCollection, assignment_prefix: str = None
) -> ps.AssignmentCollection:
    # isolate relevant assignments
    ra = [a for a in ac.all_assignments if a.lhs.name.startswith(assignment_prefix)]
    # split expression rhs to isolate multiplier
    split_ra_rhs = list()
    for assignment in ra:
        rhs = assignment.rhs.expand()
        terms = [term.as_coeff_Mul() for term in sp.Add.make_args(rhs)]
        split_ra_rhs.append(terms)

    # count number of times a term is repeated in all expressions
    counts = Counter(r for terms in split_ra_rhs for _, r in terms)
    # sort counts by ascending order of velocity polynomial degree
    degree = lambda expr: sum(expr.as_powers_dict().values())
    counts = sorted(counts.items(), key=lambda item: degree(item[0]))

    # lookup table housing {shared_expression: subexpression_symbol}
    gen = ac.subexpression_symbol_generator
    shared_expr = dict()
    for expr, n in counts:
        if n > 1 and not expr.is_Atom:
            shared_expr[expr] = next(gen)

    # shared expression assignments
    # each shared expression tries to reuse a previously defined subexpression symbol
    shared_expr_a = list()
    for expr, symbol in shared_expr.items():
        rhs = expr
        for factor in sp.Mul.make_args(expr):
            base = factor.base if factor.is_Pow else factor
            if base.is_Symbol and (expr / base) in shared_expr:
                rhs = base * shared_expr[expr / base]
                break
        shared_expr_a.append(ps.Assignment(symbol, rhs))

    # rewrite ra in terms of shared symbols
    new_ra = dict()
    for assignment, terms in zip(ra, split_ra_rhs):
        new_rhs = sp.Add(
            *[const * shared_expr.get(expr, expr) for const, expr in terms]
        )
        new_ra[assignment.lhs] = ps.Assignment(assignment.lhs, new_rhs)

    # get the new main and subexpression assignments
    mains = [new_ra.get(expr.lhs, expr) for expr in ac.main_assignments]
    subexprs = [new_ra.get(expr.lhs, expr) for expr in ac.subexpressions]

    insert_idx = min(
        (idx for idx, expr in enumerate(subexprs) if expr.lhs in new_ra),
        default=len(subexprs),
    )

    ordered_subexprs = subexprs[:insert_idx] + shared_expr_a + subexprs[insert_idx:]
    return ac.copy(mains, ordered_subexprs)


def fix_subexpression_numbering(
    ac: ps.AssignmentCollection, subexprs_symbol: str
) -> ps.AssignmentCollection:
    gen = ps.simp.assignment_collection.SymbolGen(symbol=subexprs_symbol)
    renamed_vars = dict()
    for expr in ac.subexpressions:
        if expr.lhs.name.startswith(f"{subexprs_symbol}_"):
            renamed_vars[expr.lhs] = next(gen)

    new_subexprs = [
        ps.Assignment(
            renamed_vars.get(expr.lhs, expr.lhs), expr.rhs.xreplace(renamed_vars)
        )
        for expr in ac.subexpressions
    ]

    new_mains = [
        ps.Assignment(expr.lhs, expr.rhs.xreplace(renamed_vars))
        for expr in ac.main_assignments
    ]

    new_ac = ac.copy(new_mains, new_subexprs)
    new_ac.subexpression_symbol_generator = gen
    return new_ac


def exploit_stencil_symmetry(
    ac: ps.AssignmentCollection, assignments_prefix: str, stencil: LBStencil
) -> ps.AssignmentCollection:

    simplify = any(
        [assignments_prefix.startswith("f_eq"), assignments_prefix.startswith("f_neq")]
    )

    if not simplify:
        return ac

    all_assignments_dict = dict(
        {assignment.lhs: assignment.rhs for assignment in ac.all_assignments}
    )

    w_prefix, wo_prefix = dict(), dict()
    for symbol, assignment in all_assignments_dict.items():
        target_dict = (
            w_prefix if symbol.name.startswith(assignments_prefix) else wo_prefix
        )
        target_dict[symbol] = assignment

    gen = ac.subexpression_symbol_generator

    additional_subexprs = dict()
    for idx, ci in enumerate(stencil):
        inv_idx = stencil.inverse_index(ci)
        if inv_idx > idx:
            symbol = sp.symbols(f"{assignments_prefix}{idx}")
            opp_symbol = sp.symbols(f"{assignments_prefix}{inv_idx}")

            # common subexpression in assignments of opposing stencil directions
            cs = (w_prefix[symbol] + w_prefix[opp_symbol]) / 2
            # remaining subexpression in assignments of opposing stencil directions
            rs = (w_prefix[symbol] - w_prefix[opp_symbol]) / 2

            # new symbols for the common and remaining symbols
            cs_sym, rs_sym = next(gen), next(gen)

            # collect the new symbols and common/remaining subexpressions
            additional_subexprs[cs_sym] = sp.expand(cs)
            additional_subexprs[rs_sym] = sp.expand(rs)

            # represent the orginal expressions in terms of new symbols
            w_prefix[symbol] = cs_sym + rs_sym
            w_prefix[opp_symbol] = cs_sym - rs_sym

    # collect all relevant old and new assignments
    all_assignments = dict({**wo_prefix, **additional_subexprs, **w_prefix})

    # isolate main assignment symbols (if any)
    main_assignment_symbols = set(
        {assignment.lhs for assignment in ac.main_assignments}
    )
    # create main assignments list
    mains = list(
        [
            ps.Assignment(symbol, rhs)
            for symbol, rhs in all_assignments.items()
            if symbol in main_assignment_symbols
        ]
    )
    # create subexpression assignments list
    subexpressions = list(
        [
            ps.Assignment(symbol, rhs)
            for symbol, rhs in all_assignments.items()
            if symbol not in main_assignment_symbols
        ]
    )

    return ac.copy(mains, subexpressions)


def get_subexpr_symbol_generator(
    assignments: list[ps.Assignment],
    subexpr_symbol: str,
) -> ps.simp.assignment_collection.SymbolGen:
    ctr = sum(expr.lhs.name.startswith(f"{subexpr_symbol}_") for expr in assignments)
    gen = (
        None
        if subexpr_symbol is None
        else ps.simp.assignment_collection.SymbolGen(symbol=subexpr_symbol, ctr=ctr)
    )
    return gen


def simplify_assignments_list(
    assignments: list[ps.Assignment],
    assignments_prefix: str = None,
    subexpr_symbol: str = None,
    stencil: LBStencil = None,
    collect_variables: list[sp.Expr] = None,
    product_equilibrium_assignments: bool = False,
) -> list[ps.Assignment]:
    gen = get_subexpr_symbol_generator(assignments, subexpr_symbol)
    ac = ps.AssignmentCollection([], assignments, subexpression_symbol_generator=gen)
    subexpr_symbol = ac.subexpression_symbol_generator._symbol
    if product_equilibrium_assignments:
        ac = postprocess_assignments_collection(ac, subexpr_symbol)
    else:
        ac = simplify_assignments_collection(
            ac,
            assignments_prefix,
            subexpr_symbol,
            stencil,
            collect_variables,
        )
    return ac.all_assignments


def preprocess_assignments_collection(
    collection: ps.AssignmentCollection,
    subexpr_symbol: str,
) -> ps.AssignmentCollection:

    collection_subexpr_symbol = collection.subexpression_symbol_generator._symbol
    if collection_subexpr_symbol != subexpr_symbol:
        collection = ps.AssignmentCollection(
            collection.main_assignments,
            collection.subexpressions,
            subexpression_symbol_generator=ps.simp.assignment_collection.SymbolGen(
                symbol=subexpr_symbol
            ),
        )
    ac = ps.simp.add_subexpressions_for_divisions(collection)
    ac = ps.simp.add_subexpressions_for_constants(ac)
    return ac


def postprocess_assignments_collection(
    collection: ps.AssignmentCollection,
    subexpr_symbol: str,
) -> ps.AssignmentCollection:
    ac = ps.simp.sympy_cse(collection)
    skip = {
        assignment.lhs
        for assignment in ac.subexpressions
        if not assignment.lhs.name.startswith(subexpr_symbol)
    }
    ac = ps.simp.insert_aliases(ac, skip=skip)
    ac = ps.simp.insert_symbol_times_minus_one(ac, skip=skip)
    ac = fix_subexpression_numbering(ac, subexpr_symbol)
    return ac


def simplify_assignments_collection(
    collection: ps.AssignmentCollection,
    assignments_prefix: str = None,
    subexpr_symbol: str = None,
    stencil: LBStencil = None,
    collect_variables: list[sp.Expr] = None,
) -> ps.AssignmentCollection:

    if subexpr_symbol is None:
        subexpr_symbol = collection.subexpression_symbol_generator._symbol
    ac = preprocess_assignments_collection(collection, subexpr_symbol)

    if collect_variables is None:
        collect_variables = [sp.symbols("rho"), sp.symbols("delta_rho")]

    for var in collect_variables:
        ac = ps.simp.apply_on_all_subexpressions(lambda expr: sp.collect(expr, var))(ac)
        ac = fold_variable(ac, var)

    if assignments_prefix is not None:
        ac = extract_shared_terms(ac, assignments_prefix)
        if stencil is not None:
            ac = exploit_stencil_symmetry(ac, assignments_prefix, stencil)

    ac = postprocess_assignments_collection(ac, subexpr_symbol)
    return ac


def reorder_collision_rule(ac: ps.AssignmentCollection) -> ps.AssignmentCollection:
    subexpr_syms_needed_per_main_assignment = [
        set(ac.new_filtered([main_assignment_lhs]).subexpressions_dict)
        for main_assignment_lhs in ac.main_assignments_dict
    ]

    subexpr_syms_needed_by_all_main_assignments = set.intersection(
        *subexpr_syms_needed_per_main_assignment
    )

    syms_to_reorder = (
        set.union(*subexpr_syms_needed_per_main_assignment)
        - subexpr_syms_needed_by_all_main_assignments
    )

    common_subexprs = [
        assignment
        for assignment in ac.subexpressions
        if assignment.lhs not in syms_to_reorder
    ]

    common_subexprs_syms = {assignment.lhs for assignment in common_subexprs}
    mains = []
    for main_assignment, subexpr_syms_needed in zip(
        ac.main_assignments, subexpr_syms_needed_per_main_assignment
    ):
        missing_subexpr_syms = subexpr_syms_needed - common_subexprs_syms
        mains += [
            assignment
            for assignment in ac.subexpressions
            if assignment.lhs in missing_subexpr_syms
        ]
        mains.append(main_assignment)
        common_subexprs_syms |= missing_subexpr_syms

    return ac.copy(mains, common_subexprs)
