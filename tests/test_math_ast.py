from fractions import Fraction
import random

import pytest
import sympy

from math_ast import (
    Add,
    Assumptions,
    Divide,
    Equality,
    Group,
    MathSyntaxError,
    Multiply,
    Negate,
    Number,
    Power,
    SquareRoot,
    Subtract,
    Variable,
    apply,
    canonical_form,
    evaluate,
    parse,
    to_source,
)


@pytest.mark.parametrize(
    "source",
    [
        "1 + 2",
        "x - (y - 3)",
        "2*(x + 1)",
        "x / (y + 1)",
        "x^2 + 2*x + 1",
        "sqrt(b^2 - 4*a*c)",
        "sqrt(b^2 - 4ac)",
        "(-b ± sqrt(b^2 - 4*a*c)) / (2*a)",
        "x = (1/2)",
        "-1/2",
        "√(16) + 2",
    ],
)
def test_expressions_round_trip_through_parse_and_print(source):
    expression = parse(source)
    assert parse(to_source(expression)) == expression


def test_parser_rejects_malformed_and_chained_equality():
    with pytest.raises(MathSyntaxError):
        parse("x +")
    with pytest.raises(MathSyntaxError, match="Chained equalities"):
        parse("x = y = z")
    with pytest.raises(MathSyntaxError, match="Unexpected character"):
        parse("x @ y")
    with pytest.raises(MathSyntaxError, match="denominator cannot be zero"):
        parse("1/0")


def test_adjacent_letters_are_implicit_products_and_subscript_names_survive():
    assert parse("4ac") == parse("4 * a * c")
    assert parse("x_1 + x_2") == Add(Variable("x_1"), Variable("x_2"))


def test_exact_evaluation_and_domain_errors():
    assert evaluate(parse("1/3 + 1/6")) == Fraction(1, 2)
    assert evaluate(parse("sqrt(81) + 2^3")) == 17
    assert evaluate(parse("(x + 2) * 3"), {"x": 4}) == 18
    assert evaluate(parse("x = 4"), {"x": 4}) is True
    with pytest.raises(ValueError, match="Division by zero"):
        evaluate(parse("1 / 0"))
    with pytest.raises(ValueError, match="zero power"):
        evaluate(parse("0^0"))
    with pytest.raises(ValueError, match="negative"):
        evaluate(parse("sqrt(-1)"))
    with pytest.raises(ValueError, match="not rational"):
        evaluate(parse("sqrt(2)"))
    with pytest.raises(ValueError, match="two possible values"):
        evaluate(parse("x ± 1"), {"x": 2})


def test_canonical_form_normalizes_associative_commutative_operations():
    assert canonical_form(parse("x + (y + z)")) == canonical_form(
        parse("(z + x) + y")
    )
    assert canonical_form(parse("x * (y * z)")) == canonical_form(
        parse("(z * x) * y")
    )
    assert canonical_form(parse("x = y")) == canonical_form(parse("y = x"))


def test_canonical_form_combines_and_expands_bounded_polynomials():
    assert canonical_form(parse("x + x")) == "2 * x"
    assert canonical_form(parse("x / 2 + x / 2")) == "x"
    assert canonical_form(parse("(x + 1) * (x + 2)")) == canonical_form(
        parse("x^2 + 3*x + 2")
    )
    assert canonical_form(parse("(x + 1)^2 = 0")) == canonical_form(
        parse("x^2 + 2*x + 1 = 0")
    )
    assert canonical_form(parse("sqrt(4)")) == "2"


def test_polynomial_canonicalization_falls_back_for_unsupported_or_large_forms():
    expression = parse("(x + y)^33")
    canonical = canonical_form(expression)
    assert parse(canonical) == expression
    assert canonical_form(parse("x / y")) == "x / y"

    wide_expression = parse(
        "(a+b)*(c+d)*(e+f)*(g+h)*(i+j)*(k+l)*(m+n)*(o+p)*(q+r)"
    )
    wide_canonical = canonical_form(wide_expression)
    assert wide_canonical.count(" * ") == 8
    assert canonical_form(parse(wide_canonical)) == wide_canonical


def test_local_rules_are_named_and_reject_invalid_preconditions():
    expression = parse("x + 0")
    result = apply("add_zero", expression)
    assert result.accepted
    assert result.rule == "add_zero"
    assert result.expression == Variable("x")

    rejected = apply("multiply_one", expression)
    assert not rejected.accepted
    assert rejected.expression == expression
    assert rejected.reason

    bad_location = apply("add_zero", expression, ("missing",))
    assert not bad_location.accepted
    assert "not a child" in bad_location.reason


@pytest.mark.parametrize(
    ("rule", "source", "expected"),
    [
        ("subtract_zero", "x - 0", "x"),
        ("subtract_zero", "0 - x", "-x"),
        ("multiply_one", "1 * x", "x"),
        ("multiply_zero", "x * 0", "0"),
        ("divide_one", "x / 1", "x"),
    ],
)
def test_arithmetic_identity_rules(rule, source, expected):
    result = apply(rule, parse(source))
    assert result.accepted
    assert result.rule == rule
    assert parse(to_source(result.expression)) == parse(expected)


def test_multiply_zero_does_not_hide_an_undefined_expression():
    result = apply("multiply_zero", parse("0 * (1 / 0)"))
    assert not result.accepted
    assert "domain" in result.reason

    unknown_root = apply("multiply_zero", parse("0 * sqrt(x)"))
    assert not unknown_root.accepted
    assert "domain" in unknown_root.reason

    nonnegative_root = apply(
        "multiply_zero",
        parse("0 * sqrt(x)"),
        assumptions=Assumptions(nonnegative={"x"}),
    )
    assert nonnegative_root.accepted


@pytest.mark.parametrize(
    ("rule", "expression"),
    [
        ("evaluate_constants", "x + 1"),
        ("add_zero", "x + 1"),
        ("subtract_zero", "x - 1"),
        ("multiply_one", "x * 2"),
        ("multiply_zero", "x * 2"),
        ("divide_one", "x / 2"),
        ("commute_add", "x * 2"),
        ("commute_multiply", "x + 2"),
        ("distribute", "x + 2"),
        ("add_to_both_sides", "x + 2"),
        ("subtract_from_both_sides", "x + 2"),
        ("multiply_both_sides", "x + 2"),
        ("divide_both_sides", "x + 2"),
        ("not_a_rule", "x + 2"),
    ],
)
def test_inapplicable_rules_return_a_rejection_reason(rule, expression):
    result = apply(rule, parse(expression))
    assert not result.accepted
    assert result.reason


def test_rules_can_target_a_nested_expression():
    expression = parse("(x + 0) * 2")
    result = apply("add_zero", expression, ("left", "expression"))
    assert result.accepted
    assert result.expression == parse("(x) * 2")


def test_rule_api_rejects_non_ast_arguments_and_invalid_assumptions():
    with pytest.raises(TypeError, match="Rule argument"):
        apply("add_to_both_sides", parse("x = 1"), argument=2)
    with pytest.raises(TypeError, match="Assumptions"):
        apply(
            "multiply_both_sides",
            parse("x = 1"),
            argument=Variable("a"),
            assumptions="a",
        )


def test_equation_rules_preserve_equation_and_enforce_nonzero_conditions():
    equation = parse("x = 6")
    add_result = apply("add_to_both_sides", equation, argument=Number(2))
    assert add_result.accepted
    assert add_result.rule == "add_to_both_sides"
    for value in range(-5, 6):
        assert evaluate(equation, {"x": value}) == evaluate(
            add_result.expression, {"x": value}
        )

    balanced = apply("subtract_from_both_sides", equation, argument=Number(2))
    assert balanced.accepted
    assert balanced.expression == parse("x - 2 = 6 - 2")
    for value in range(-5, 6):
        assert evaluate(equation, {"x": value}) == evaluate(
            balanced.expression, {"x": value}
        )

    zero = apply("divide_both_sides", equation, argument=Number(0))
    assert not zero.accepted
    assert zero.reason == "Cannot divide both sides by zero."
    zero_product = apply(
        "multiply_both_sides", equation, argument=Number(0)
    )
    assert not zero_product.accepted
    assert "not reversible" in zero_product.reason

    unknown = apply("multiply_both_sides", equation, argument=Variable("a"))
    assert not unknown.accepted
    assert "nonzero" in unknown.reason

    assumed = apply(
        "multiply_both_sides",
        equation,
        argument=Variable("a"),
        assumptions=(name for name in ("a",)),
    )
    assert assumed.accepted
    root_factor = apply(
        "divide_both_sides",
        equation,
        argument=parse("sqrt(x)"),
        assumptions=Assumptions(nonzero={"x"}, nonnegative={"x"}),
    )
    assert root_factor.accepted

    multiplied = apply(
        "multiply_both_sides", equation, argument=Number(2)
    )
    assert multiplied.accepted
    for value in range(-5, 6):
        assert evaluate(equation, {"x": value}) == evaluate(
            multiplied.expression, {"x": value}
        )

    divided = apply(
        "divide_both_sides", equation, argument=Number(2)
    )
    assert divided.accepted
    for value in range(-5, 6):
        assert evaluate(equation, {"x": value}) == evaluate(
            divided.expression, {"x": value}
        )

    not_equation = apply("add_to_both_sides", parse("x + 1"), argument=Number(2))
    assert not not_equation.accepted
    assert not_equation.reason


def test_distribution_and_constant_evaluation():
    expression = parse("2 * (x + 3)")
    distributed = apply("distribute", expression)
    assert distributed.accepted
    assert evaluate(expression, {"x": 5}) == evaluate(
        distributed.expression, {"x": 5}
    )
    nested_groups = apply("distribute", parse("2 * (((x + 3)))"))
    assert nested_groups.accepted

    folded = apply("evaluate_constants", parse("(2 + 3) * 4"))
    assert folded.accepted
    assert folded.expression == Number(20)

    invalid_root = apply("evaluate_constants", parse("sqrt(-4)"))
    assert not invalid_root.accepted
    assert "negative" in invalid_root.reason


@pytest.mark.parametrize(
    ("source", "expected_reason"),
    [
        ("1 / 0", "division by zero"),
        ("sqrt(-4)", "negative"),
        ("0^0", "zero"),
        ("0^-1", "negative exponent"),
    ],
)
def test_constant_evaluation_rejects_undefined_domains(source, expected_reason):
    result = apply("evaluate_constants", parse(source))

    assert not result.accepted
    assert result.reason
    assert expected_reason in result.reason.lower()


def test_equation_division_requires_a_nonzero_assumption():
    equation = parse("x = 6")
    factor = Variable("a")
    rejected = apply("divide_both_sides", equation, argument=factor)
    assert not rejected.accepted
    assert "nonzero" in rejected.reason

    accepted = apply(
        "divide_both_sides",
        equation,
        argument=factor,
        assumptions=Assumptions(nonzero={"a"}),
    )
    assert accepted.accepted
    assert accepted.rule == "divide_both_sides"


@pytest.mark.parametrize(
    "rule",
    [
        "add_to_both_sides",
        "subtract_from_both_sides",
        "multiply_both_sides",
        "divide_both_sides",
    ],
)
def test_equation_rules_reject_missing_arguments(rule):
    result = apply(rule, parse("x = 1"))

    assert not result.accepted
    assert result.reason
    assert "requires an expression argument" in result.reason


def _sympy_expression(expression, symbols):
    if isinstance(expression, Number):
        return sympy.Rational(
            expression.value.numerator, expression.value.denominator
        )
    if isinstance(expression, Variable):
        return symbols.setdefault(expression.name, sympy.Symbol(expression.name))
    if isinstance(expression, Group):
        return _sympy_expression(expression.expression, symbols)
    if isinstance(expression, Negate):
        return -_sympy_expression(expression.operand, symbols)
    if isinstance(expression, Add):
        return _sympy_expression(expression.left, symbols) + _sympy_expression(
            expression.right, symbols
        )
    if isinstance(expression, Subtract):
        return _sympy_expression(expression.left, symbols) - _sympy_expression(
            expression.right, symbols
        )
    if isinstance(expression, Multiply):
        return _sympy_expression(expression.left, symbols) * _sympy_expression(
            expression.right, symbols
        )
    if isinstance(expression, Divide):
        return _sympy_expression(expression.numerator, symbols) / _sympy_expression(
            expression.denominator, symbols
        )
    if isinstance(expression, Power):
        return _sympy_expression(expression.base, symbols) ** _sympy_expression(
            expression.exponent, symbols
        )
    if isinstance(expression, SquareRoot):
        return sympy.sqrt(_sympy_expression(expression.radicand, symbols))
    if isinstance(expression, Equality):
        return sympy.Eq(
            _sympy_expression(expression.left, symbols),
            _sympy_expression(expression.right, symbols),
        )
    raise TypeError(f"Unsupported oracle expression: {expression!r}")


def _random_expression(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        if rng.random() < 0.45:
            return Variable(rng.choice(("x", "y")))
        return Number(rng.randint(1, 7))
    operation = rng.choice(
        (Add, Subtract, Multiply, Divide, Power, Negate, SquareRoot, Group)
    )
    if operation is Negate:
        return Negate(_random_expression(rng, depth - 1))
    if operation is SquareRoot:
        return SquareRoot(Number(rng.choice((1, 4, 9, 16, 25))))
    if operation is Group:
        return Group(_random_expression(rng, depth - 1))
    left = _random_expression(rng, depth - 1)
    if operation is Power:
        right = Number(rng.randint(0, 3))
    elif operation is Divide:
        right = Number(rng.randint(1, 7))
    else:
        right = _random_expression(rng, depth - 1)
    return operation(left, right) if operation is not Divide else Divide(left, right)


def test_200_random_expression_evaluations_match_sympy():
    rng = random.Random(20261130)
    checked = 0
    while checked < 200:
        expression = _random_expression(rng, 3)
        values = {"x": rng.randint(1, 5), "y": rng.randint(1, 5)}
        try:
            actual = evaluate(expression, values)
        except ValueError:
            continue
        symbols = {}
        oracle = _sympy_expression(expression, symbols).subs({
            symbols[name]: value for name, value in values.items()
            if name in symbols
        })
        expected = sympy.Rational(actual.numerator, actual.denominator)
        assert sympy.simplify(oracle - expected) == 0
        checked += 1


def test_200_random_equality_evaluations_match_sympy():
    rng = random.Random(20261202)
    checked = 0
    for _ in range(200):
        left = _random_expression(rng, 2)
        right = _random_expression(rng, 2)
        equality = Equality(left, right)
        symbols = {}
        oracle = sympy.Eq(
            _sympy_expression(left, symbols),
            _sympy_expression(right, symbols),
        )
        for value in (-5, -1, 0, 1, 5):
            values = {"x": value, "y": -value}
            try:
                actual = evaluate(equality, values)
            except ValueError:
                continue
            substituted = oracle.subs({
                symbols[name]: assigned for name, assigned in values.items()
                if name in symbols
            })
            assert bool(sympy.simplify(substituted)) is actual
            checked += 1
    assert checked >= 800


def test_200_random_rewrite_results_match_sympy_values():
    rng = random.Random(20261201)
    expected_rules = {
        "evaluate_constants",
        "add_zero",
        "subtract_zero",
        "multiply_one",
        "multiply_zero",
        "divide_one",
        "commute_add",
        "commute_multiply",
        "distribute",
        "add_to_both_sides",
        "subtract_from_both_sides",
        "multiply_both_sides",
        "divide_both_sides",
    }
    for case_number in range(200):
        variable = Variable("x")
        first = Number(rng.randint(-9, 9))
        second = Number(rng.randint(-9, 9))
        factor = Number(rng.choice((-5, -3, -1, 1, 2, 4, 7)))
        cases = [
            ("commute_add", Add(variable, first), None),
            ("commute_multiply", Multiply(variable, first), None),
            ("distribute", Multiply(factor, Add(variable, first)), None),
            ("distribute", Multiply(Add(variable, first), factor), None),
            ("distribute", Multiply(factor, Subtract(variable, first)), None),
            ("distribute", Multiply(Subtract(variable, first), factor), None),
            ("add_zero", Add(variable, Number(0)), None),
            ("subtract_zero", Subtract(variable, Number(0)), None),
            ("multiply_one", Multiply(Number(1), variable), None),
            ("multiply_zero", Multiply(Number(0), variable), None),
            ("divide_one", Divide(variable, Number(1)), None),
            ("evaluate_constants", Add(first, second), None),
            (
                "add_to_both_sides",
                Equality(Add(variable, first), second),
                factor,
            ),
            (
                "subtract_from_both_sides",
                Equality(Add(variable, first), second),
                factor,
            ),
            (
                "multiply_both_sides",
                Equality(Add(variable, first), second),
                factor,
            ),
            (
                "divide_both_sides",
                Equality(Add(variable, first), second),
                factor,
            ),
        ]
        assert {rule for rule, _, _ in cases} == expected_rules
        if case_number < len(cases):
            rule, expression, argument = cases[case_number]
        else:
            rule, expression, argument = rng.choice(cases)
        result = apply(rule, expression, argument=argument)
        assert result.accepted
        assert result.rule == rule
        symbols = {}
        before_expression = _sympy_expression(expression, symbols)
        after_expression = _sympy_expression(result.expression, symbols)
        for value in (-7, -1, 0, 1, 7):
            values = {"x": value}
            assert evaluate(expression, values) == evaluate(
                result.expression, values
            )
            substitutions = {
                symbols[name]: assigned for name, assigned in values.items()
                if name in symbols
            }
            before = before_expression.subs(substitutions)
            after = after_expression.subs(substitutions)
            if isinstance(expression, Equality):
                assert bool(sympy.simplify(before)) is bool(
                    sympy.simplify(after)
                )
            else:
                assert sympy.simplify(before - after) == 0
