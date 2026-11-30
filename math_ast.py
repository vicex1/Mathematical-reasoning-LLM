from dataclasses import dataclass, fields, replace
from fractions import Fraction
from math import isqrt
import re


class MathSyntaxError(ValueError):
    pass


@dataclass(frozen=True)
class Number:
    value: Fraction

    def __init__(self, value):
        object.__setattr__(self, "value", Fraction(value))


@dataclass(frozen=True)
class Variable:
    name: str


@dataclass(frozen=True)
class Group:
    expression: "Expr"


@dataclass(frozen=True)
class Negate:
    operand: "Expr"


@dataclass(frozen=True)
class SquareRoot:
    radicand: "Expr"


@dataclass(frozen=True)
class Add:
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class Subtract:
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class Multiply:
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class Divide:
    numerator: "Expr"
    denominator: "Expr"


@dataclass(frozen=True)
class Power:
    base: "Expr"
    exponent: "Expr"


@dataclass(frozen=True)
class PlusMinus:
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class Equality:
    left: "Expr"
    right: "Expr"


Expr = (
    Number
    | Variable
    | Group
    | Negate
    | SquareRoot
    | Add
    | Subtract
    | Multiply
    | Divide
    | Power
    | PlusMinus
    | Equality
)
_EXPR_TYPES = (
    Number,
    Variable,
    Group,
    Negate,
    SquareRoot,
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
    PlusMinus,
    Equality,
)

_TOKEN_PATTERN = re.compile(
    r"\s*(?:(?P<number>\d+(?:/\d+)?)|"
    r"(?P<identifier>[A-Za-z_][A-Za-z0-9_]*)|"
    r"(?P<operator>\*\*|[+\-*/^=±√()]))"
)


class _Parser:
    _BINDING_POWER = {
        "=": (1, 2),
        "±": (3, 4),
        "+": (10, 11),
        "-": (10, 11),
        "*": (20, 21),
        "/": (20, 21),
        "implicit*": (20, 21),
        "^": (30, 30),
        "**": (30, 30),
    }

    def __init__(self, source):
        self.tokens = []
        cursor = 0
        while cursor < len(source):
            if not source[cursor:].strip():
                break
            match = _TOKEN_PATTERN.match(source, cursor)
            if not match:
                raise MathSyntaxError(
                    f"Unexpected character at position {cursor}: "
                    f"{source[cursor]!r}"
                )
            kind = match.lastgroup
            value = match.group(kind)
            if (
                kind == "identifier"
                and value != "sqrt"
                and "_" not in value
            ):
                self.tokens.extend(("identifier", character) for character in value)
            else:
                self.tokens.append((kind, value))
            cursor = match.end()
        self.tokens.append(("end", ""))
        self.index = 0

    def peek(self):
        return self.tokens[self.index]

    def take(self):
        token = self.peek()
        self.index += 1
        return token

    def parse(self):
        if self.peek()[0] == "end":
            raise MathSyntaxError("Expression cannot be empty")
        expression = self.parse_expression()
        if self.peek()[0] != "end":
            raise MathSyntaxError(f"Unexpected token: {self.peek()[1]!r}")
        return expression

    def parse_expression(self, minimum_binding_power=0):
        kind, token = self.take()
        if kind == "number":
            try:
                left = Number(Fraction(token))
            except ZeroDivisionError as error:
                raise MathSyntaxError(
                    "Rational literal denominator cannot be zero"
                ) from error
        elif kind == "identifier":
            if token == "sqrt" and self.peek() == ("operator", "("):
                self.take()
                radicand = self.parse_expression()
                self.expect(")")
                left = SquareRoot(radicand)
            else:
                left = Variable(token)
        elif kind == "operator" and token == "(":
            left = Group(self.parse_expression())
            self.expect(")")
        elif kind == "operator" and token == "-":
            operand = self.parse_expression(25)
            left = (
                Number(-operand.value)
                if isinstance(operand, Number)
                else Negate(operand)
            )
        elif kind == "operator" and token == "+":
            left = self.parse_expression(25)
        elif kind == "operator" and token == "√":
            if self.peek() == ("operator", "("):
                self.take()
                radicand = self.parse_expression()
                self.expect(")")
            else:
                radicand = self.parse_expression(25)
            left = SquareRoot(radicand)
        else:
            raise MathSyntaxError(f"Expected an expression, got {token!r}")

        while True:
            next_kind, next_token = self.peek()
            implicit = next_kind in {"number", "identifier"} or (
                next_kind == "operator" and next_token == "("
            )
            operator = "implicit*" if implicit else next_token
            if next_kind == "operator" and next_token in {"√"}:
                operator = "implicit*"
                implicit = True
            if operator not in self._BINDING_POWER:
                break
            left_binding_power, right_binding_power = self._BINDING_POWER[
                operator
            ]
            if left_binding_power < minimum_binding_power:
                break
            if not implicit:
                self.take()
            right = self.parse_expression(right_binding_power)
            if operator in {"^", "**"}:
                left = Power(left, right)
            elif operator == "±":
                left = PlusMinus(left, right)
            elif operator == "=":
                if isinstance(left, Equality):
                    raise MathSyntaxError("Chained equalities are not supported")
                left = Equality(left, right)
            elif operator in {"*", "implicit*"}:
                left = Multiply(left, right)
            elif operator == "/":
                left = Divide(left, right)
            elif operator == "+":
                left = Add(left, right)
            else:
                left = Subtract(left, right)
        return left

    def expect(self, expected):
        if self.peek() != ("operator", expected):
            raise MathSyntaxError(f"Expected {expected!r}, got {self.peek()[1]!r}")
        self.take()


def parse(source):
    if not isinstance(source, str):
        raise TypeError("Expression source must be a string")
    return _Parser(source).parse()


def _precedence(expression):
    if isinstance(expression, Equality):
        return 1
    if isinstance(expression, PlusMinus):
        return 3
    if isinstance(expression, (Add, Subtract)):
        return 10
    if isinstance(expression, (Multiply, Divide)):
        return 20
    if isinstance(expression, (Negate,)):
        return 25
    if isinstance(expression, Power):
        return 30
    return 40


def _format(expression, parent_precedence=0, side=None, parent_type=None):
    if isinstance(expression, Number):
        value = expression.value
        text = str(value.numerator)
        if value.denominator != 1:
            text += f"/{value.denominator}"
    elif isinstance(expression, Variable):
        text = expression.name
    elif isinstance(expression, Group):
        text = f"({_format(expression.expression)})"
    elif isinstance(expression, Negate):
        operand = _format(expression.operand, _precedence(expression))
        text = f"-{operand}"
    elif isinstance(expression, SquareRoot):
        text = f"sqrt({_format(expression.radicand)})"
    else:
        operators = {
            Add: "+",
            Subtract: "-",
            Multiply: "*",
            Divide: "/",
            Power: "^",
            PlusMinus: "±",
            Equality: "=",
        }
        operator = operators[type(expression)]
        if isinstance(expression, Divide):
            left_expr, right_expr = expression.numerator, expression.denominator
        elif isinstance(expression, Power):
            left_expr, right_expr = expression.base, expression.exponent
        else:
            left_expr, right_expr = expression.left, expression.right
        precedence = _precedence(expression)
        right_precedence = precedence + (
            1 if not isinstance(expression, Power) else 0
        )
        left_text = _format(left_expr, precedence, "left", type(expression))
        right_text = _format(
            right_expr, right_precedence, "right", type(expression)
        )
        text = f"{left_text} {operator} {right_text}"

    precedence = _precedence(expression)
    needs_parentheses = precedence < parent_precedence
    if (
        not needs_parentheses
        and side == "right"
        and precedence == parent_precedence
        and parent_type in {Subtract, Divide}
    ):
        needs_parentheses = True
    if (
        not needs_parentheses
        and side == "left"
        and precedence == parent_precedence
        and parent_type is Power
    ):
        needs_parentheses = True
    return f"({text})" if needs_parentheses else text


def to_source(expression):
    if not isinstance(expression, _EXPR_TYPES):
        raise TypeError(f"Not a math expression: {expression!r}")
    return _format(expression)


def _normalise(expression):
    if isinstance(expression, Group):
        return _normalise(expression.expression)
    if isinstance(expression, (Number, Variable)):
        return expression
    if isinstance(expression, Negate):
        operand = _normalise(expression.operand)
        if isinstance(operand, Number):
            return Number(-operand.value)
        return Negate(operand)
    if isinstance(expression, SquareRoot):
        return SquareRoot(_normalise(expression.radicand))
    if isinstance(expression, Equality):
        sides = sorted(
            (_normalise(expression.left), _normalise(expression.right)),
            key=to_source,
        )
        return Equality(*sides)
    if isinstance(expression, (Add, Multiply)):
        node_type = type(expression)
        terms = []

        def collect(node):
            if isinstance(node, Group):
                collect(node.expression)
                return
            if isinstance(node, node_type):
                collect(node.left)
                collect(node.right)
            else:
                terms.append(_normalise(node))

        collect(expression)
        terms.sort(key=to_source)
        result = terms[0]
        for term in terms[1:]:
            result = node_type(result, term)
        return result
    return replace(
        expression,
        **{
            field.name: _normalise(getattr(expression, field.name))
            for field in fields(expression)
        },
    )


_MAX_POLYNOMIAL_DEGREE = 32
_MAX_POLYNOMIAL_TERMS = 256


def _polynomial_add(left, right, right_sign=1):
    result = left.copy()
    for monomial, coefficient in right.items():
        result[monomial] = result.get(monomial, Fraction(0)) + (
            right_sign * coefficient
        )
        if result[monomial] == 0:
            del result[monomial]
    return result if len(result) <= _MAX_POLYNOMIAL_TERMS else None


def _polynomial_multiply(left, right):
    result = {}
    for left_monomial, left_coefficient in left.items():
        for right_monomial, right_coefficient in right.items():
            powers = dict(left_monomial)
            for name, exponent in right_monomial:
                powers[name] = powers.get(name, 0) + exponent
            if sum(powers.values()) > _MAX_POLYNOMIAL_DEGREE:
                return None
            monomial = tuple(sorted(powers.items()))
            result[monomial] = (
                result.get(monomial, Fraction(0))
                + left_coefficient * right_coefficient
            )
            if result[monomial] == 0:
                del result[monomial]
            if len(result) > _MAX_POLYNOMIAL_TERMS:
                return None
    return result


def _polynomial(expression):
    if isinstance(expression, Group):
        return _polynomial(expression.expression)
    if isinstance(expression, Number):
        return {(): expression.value}
    if isinstance(expression, Variable):
        return {((expression.name, 1),): Fraction(1)}
    if isinstance(expression, Negate):
        value = _polynomial(expression.operand)
        return (
            {monomial: -coefficient for monomial, coefficient in value.items()}
            if value is not None
            else None
        )
    if isinstance(expression, (Add, Subtract, Multiply)):
        left = _polynomial(expression.left)
        right = _polynomial(expression.right)
        if left is None or right is None:
            return None
        if isinstance(expression, Add):
            return _polynomial_add(left, right)
        if isinstance(expression, Subtract):
            return _polynomial_add(left, right, right_sign=-1)
        return _polynomial_multiply(left, right)
    if isinstance(expression, Divide):
        numerator = _polynomial(expression.numerator)
        denominator = _polynomial(expression.denominator)
        if (
            numerator is None
            or denominator is None
            or set(denominator) != {()}
            or denominator[()] == 0
        ):
            return None
        return {
            monomial: coefficient / denominator[()]
            for monomial, coefficient in numerator.items()
        }
    if isinstance(expression, Power):
        exponent = (
            expression.exponent.value
            if isinstance(expression.exponent, Number)
            else None
        )
        base = _polynomial(expression.base)
        if (
            base is None
            or exponent is None
            or exponent.denominator != 1
            or exponent < 0
            or exponent > _MAX_POLYNOMIAL_DEGREE
        ):
            return None
        if exponent == 0:
            if set(base) != {()} or base[()] == 0:
                return None
            return {(): Fraction(1)}
        result = {(): Fraction(1)}
        for _ in range(exponent.numerator):
            result = _polynomial_multiply(result, base)
            if result is None:
                return None
        return result
    constant = _constant_value(expression)
    return {(): constant} if constant is not None else None


def _format_polynomial(polynomial):
    if not polynomial:
        return "0"
    terms = sorted(
        polynomial.items(),
        key=lambda item: (
            sum(exponent for _, exponent in item[0]),
            item[0],
        ),
    )
    rendered = []
    for monomial, coefficient in terms:
        factors = [
            name if exponent == 1 else f"{name}^{exponent}"
            for name, exponent in monomial
        ]
        magnitude = abs(coefficient)
        if not factors or magnitude != 1:
            factors.insert(0, to_source(Number(magnitude)))
        term = " * ".join(factors)
        if not rendered:
            rendered.append(f"-{term}" if coefficient < 0 else term)
        else:
            sign = "-" if coefficient < 0 else "+"
            rendered.append(f" {sign} {term}")
    return "".join(rendered)


def canonical_form(expression):
    if not isinstance(expression, _EXPR_TYPES):
        raise TypeError(f"Not a math expression: {expression!r}")
    if isinstance(expression, Equality):
        left = _polynomial(expression.left)
        right = _polynomial(expression.right)
        if left is not None and right is not None:
            sides = sorted((_format_polynomial(left), _format_polynomial(right)))
            return f"{sides[0]} = {sides[1]}"
        normalised = _normalise(expression)
        return f"{to_source(normalised.left)} = {to_source(normalised.right)}"
    polynomial = _polynomial(expression)
    if polynomial is not None:
        return _format_polynomial(polynomial)
    return to_source(_normalise(expression))


def _as_fraction(value):
    if isinstance(value, Number):
        return value.value
    if isinstance(value, bool):
        raise ValueError("Boolean values are not numeric expressions")
    return Fraction(value)


def evaluate(expression, variables=None):
    variables = variables or {}
    if isinstance(expression, Number):
        return expression.value
    if isinstance(expression, Variable):
        if expression.name not in variables:
            raise ValueError(f"No value supplied for variable {expression.name!r}")
        return _as_fraction(variables[expression.name])
    if isinstance(expression, Group):
        return evaluate(expression.expression, variables)
    if isinstance(expression, Negate):
        return -evaluate(expression.operand, variables)
    if isinstance(expression, SquareRoot):
        radicand = evaluate(expression.radicand, variables)
        if radicand < 0:
            raise ValueError("Square root is undefined for negative values")
        numerator_root = isqrt(radicand.numerator)
        denominator_root = isqrt(radicand.denominator)
        if (
            numerator_root**2 != radicand.numerator
            or denominator_root**2 != radicand.denominator
        ):
            raise ValueError("Square root is not rational")
        return Fraction(numerator_root, denominator_root)
    if isinstance(expression, Add):
        return evaluate(expression.left, variables) + evaluate(
            expression.right, variables
        )
    if isinstance(expression, Subtract):
        return evaluate(expression.left, variables) - evaluate(
            expression.right, variables
        )
    if isinstance(expression, Multiply):
        return evaluate(expression.left, variables) * evaluate(
            expression.right, variables
        )
    if isinstance(expression, Divide):
        denominator = evaluate(expression.denominator, variables)
        if denominator == 0:
            raise ValueError("Division by zero")
        return evaluate(expression.numerator, variables) / denominator
    if isinstance(expression, Power):
        base = evaluate(expression.base, variables)
        exponent = evaluate(expression.exponent, variables)
        if exponent.denominator != 1:
            raise ValueError("Only integer exponents are supported")
        if base == 0 and exponent == 0:
            raise ValueError("Zero to the zero power is undefined")
        if base == 0 and exponent < 0:
            raise ValueError("Zero cannot be raised to a negative exponent")
        return base ** exponent.numerator
    if isinstance(expression, Equality):
        return evaluate(expression.left, variables) == evaluate(
            expression.right, variables
        )
    if isinstance(expression, PlusMinus):
        raise ValueError("Plus-minus expressions have two possible values")
    raise TypeError(f"Not a math expression: {expression!r}")


@dataclass(frozen=True)
class RuleResult:
    rule: str
    location: tuple[str, ...]
    accepted: bool
    expression: Expr
    reason: str | None = None


@dataclass(frozen=True)
class Assumptions:
    nonzero: frozenset[str] = frozenset()
    nonnegative: frozenset[str] = frozenset()

    def __init__(self, nonzero=(), nonnegative=()):
        object.__setattr__(self, "nonzero", _variable_names(nonzero))
        object.__setattr__(self, "nonnegative", _variable_names(nonnegative))


def _variable_names(names):
    if isinstance(names, str):
        raise TypeError("Assumptions must contain variable names, not a string")
    try:
        names = frozenset(names)
    except TypeError as error:
        raise TypeError("Assumptions must be an iterable of variable names") from error
    if not all(isinstance(name, str) for name in names):
        raise TypeError("Assumptions must contain only variable names")
    return names


def _children(expression):
    if isinstance(expression, (Add, Subtract, Multiply, PlusMinus, Equality)):
        return {"left": expression.left, "right": expression.right}
    if isinstance(expression, Divide):
        return {
            "numerator": expression.numerator,
            "denominator": expression.denominator,
        }
    if isinstance(expression, Power):
        return {"base": expression.base, "exponent": expression.exponent}
    if isinstance(expression, (Group, Negate)):
        key = "expression" if isinstance(expression, Group) else "operand"
        return {key: getattr(expression, key)}
    if isinstance(expression, SquareRoot):
        return {"radicand": expression.radicand}
    return {}


def _at_path(expression, path):
    current = expression
    for part in path:
        children = _children(current)
        if part not in children:
            raise KeyError(f"{part!r} is not a child of {type(current).__name__}")
        current = children[part]
    return current


def _replace_at_path(expression, path, replacement):
    if not path:
        return replacement
    part, *remaining = path
    children = _children(expression)
    if part not in children:
        raise KeyError(f"{part!r} is not a child of {type(expression).__name__}")
    return replace(
        expression,
        **{part: _replace_at_path(children[part], remaining, replacement)},
    )


def _constant_value(expression):
    try:
        value = evaluate(expression)
    except (ValueError, ZeroDivisionError):
        return None
    return value if isinstance(value, Fraction) else None


def _known_nonzero(expression, assumptions):
    value = _constant_value(expression)
    if value is not None:
        return value != 0
    if isinstance(expression, Variable):
        return expression.name in assumptions.nonzero
    if isinstance(expression, Group):
        return _known_nonzero(expression.expression, assumptions)
    if isinstance(expression, Negate):
        return _known_nonzero(expression.operand, assumptions)
    if isinstance(expression, SquareRoot):
        return (
            _known_defined(expression, assumptions)
            and _known_nonzero(expression.radicand, assumptions)
        )
    if isinstance(expression, Multiply):
        return _known_nonzero(expression.left, assumptions) and _known_nonzero(
            expression.right, assumptions
        )
    if isinstance(expression, Divide):
        return _known_nonzero(
            expression.numerator, assumptions
        ) and _known_nonzero(expression.denominator, assumptions)
    if isinstance(expression, Power):
        exponent = _constant_value(expression.exponent)
        if exponent == 0:
            return _known_nonzero(expression.base, assumptions)
        return (
            exponent is not None
            and _known_nonzero(expression.base, assumptions)
        )
    return False


def _known_nonnegative(expression, assumptions):
    value = _constant_value(expression)
    if value is not None:
        return value >= 0
    if isinstance(expression, Variable):
        return expression.name in assumptions.nonnegative
    if isinstance(expression, Group):
        return _known_nonnegative(expression.expression, assumptions)
    if isinstance(expression, SquareRoot):
        return _known_defined(expression, assumptions)
    if isinstance(expression, Add):
        return _known_nonnegative(
            expression.left, assumptions
        ) and _known_nonnegative(expression.right, assumptions)
    if isinstance(expression, Power):
        exponent = _constant_value(expression.exponent)
        return (
            exponent is not None
            and exponent.denominator == 1
            and exponent.numerator % 2 == 0
            and _known_defined(expression, assumptions)
        )
    return False


def _known_defined(expression, assumptions):
    if isinstance(expression, (Number, Variable)):
        return True
    if isinstance(expression, Group):
        return _known_defined(expression.expression, assumptions)
    if isinstance(expression, Negate):
        return _known_defined(expression.operand, assumptions)
    if isinstance(expression, SquareRoot):
        return _known_nonnegative(expression.radicand, assumptions)
    if isinstance(expression, (Add, Subtract, Multiply, PlusMinus, Equality)):
        return _known_defined(expression.left, assumptions) and _known_defined(
            expression.right, assumptions
        )
    if isinstance(expression, Divide):
        return (
            _known_defined(expression.numerator, assumptions)
            and _known_defined(expression.denominator, assumptions)
            and _known_nonzero(expression.denominator, assumptions)
        )
    if isinstance(expression, Power):
        exponent = _constant_value(expression.exponent)
        return (
            exponent is not None
            and exponent.denominator == 1
            and _known_defined(expression.base, assumptions)
            and _known_defined(expression.exponent, assumptions)
            and (
                exponent > 0
                or _known_nonzero(expression.base, assumptions)
            )
        )
    return False


def _reject(rule, location, expression, reason):
    return RuleResult(rule, location, False, expression, reason)


def _apply_local(rule, target, argument, assumptions):
    if rule == "evaluate_constants":
        if isinstance(target, Divide) and _constant_value(target.denominator) == 0:
            return None, "Cannot evaluate a division by zero."
        if isinstance(target, SquareRoot):
            radicand = _constant_value(target.radicand)
            if radicand is not None and radicand < 0:
                return None, "Square root is undefined for negative values."
        if isinstance(target, Power):
            base = _constant_value(target.base)
            exponent = _constant_value(target.exponent)
            if base == 0 and exponent == 0:
                return None, "Zero to the zero power is undefined."
            if base == 0 and exponent is not None and exponent < 0:
                return None, "Zero cannot be raised to a negative exponent."
        value = _constant_value(target)
        if value is None:
            return None, "The selected expression is not an evaluable constant."
        return Number(value), None
    if rule == "add_zero" and isinstance(target, Add):
        if isinstance(target.left, Number) and target.left.value == 0:
            return target.right, None
        if isinstance(target.right, Number) and target.right.value == 0:
            return target.left, None
        return None, "Addition has no zero operand."
    if rule == "subtract_zero" and isinstance(target, Subtract):
        if isinstance(target.right, Number) and target.right.value == 0:
            return target.left, None
        if isinstance(target.left, Number) and target.left.value == 0:
            return Negate(target.right), None
        return None, "Subtraction does not have a zero identity in this position."
    if rule == "multiply_one" and isinstance(target, Multiply):
        if isinstance(target.left, Number) and target.left.value == 1:
            return target.right, None
        if isinstance(target.right, Number) and target.right.value == 1:
            return target.left, None
        return None, "Multiplication has no one operand."
    if rule == "multiply_zero" and isinstance(target, Multiply):
        if isinstance(target.left, Number) and target.left.value == 0:
            if _known_defined(target.right, assumptions):
                return Number(0), None
            return None, "The other factor's domain is not established."
        if isinstance(target.right, Number) and target.right.value == 0:
            if _known_defined(target.left, assumptions):
                return Number(0), None
            return None, "The other factor's domain is not established."
        return None, "Multiplication has no zero operand."
    if rule == "divide_one" and isinstance(target, Divide):
        if isinstance(target.denominator, Number) and target.denominator.value == 1:
            return target.numerator, None
        return None, "The denominator is not one."
    if rule in {"commute_add", "commute_multiply"}:
        node_type = Add if rule == "commute_add" else Multiply
        if isinstance(target, node_type):
            return node_type(target.right, target.left), None
        return None, f"{rule} requires a {node_type.__name__} expression."
    if rule == "distribute" and isinstance(target, Multiply):
        left_factor = target.left
        while isinstance(left_factor, Group):
            left_factor = left_factor.expression
        right_factor = target.right
        while isinstance(right_factor, Group):
            right_factor = right_factor.expression
        if isinstance(left_factor, (Add, Subtract)):
            return type(left_factor)(
                Multiply(left_factor.left, target.right),
                Multiply(left_factor.right, target.right),
            ), None
        if isinstance(right_factor, (Add, Subtract)):
            return type(right_factor)(
                Multiply(target.left, right_factor.left),
                Multiply(target.left, right_factor.right),
            ), None
        return None, "Distribution requires an additive factor."
    if rule in {
        "add_to_both_sides",
        "subtract_from_both_sides",
        "multiply_both_sides",
        "divide_both_sides",
    }:
        if not isinstance(target, Equality):
            return None, f"{rule} requires an equality at the selected location."
        if argument is None:
            return None, f"{rule} requires an expression argument."
        if rule in {"multiply_both_sides", "divide_both_sides"} and not (
            _known_nonzero(argument, assumptions)
        ):
            if _constant_value(argument) == 0:
                if rule == "divide_both_sides":
                    return None, "Cannot divide both sides by zero."
                return None, (
                    "Multiplying both sides by zero is not reversible."
                )
            return None, (
                "A nonzero condition for the factor is required; "
                "provide it as an assumption."
            )
        if rule == "add_to_both_sides":
            return Equality(
                Add(target.left, argument), Add(target.right, argument)
            ), None
        if rule == "subtract_from_both_sides":
            return Equality(
                Subtract(target.left, argument),
                Subtract(target.right, argument),
            ), None
        if rule == "multiply_both_sides":
            return Equality(
                Multiply(target.left, argument),
                Multiply(target.right, argument),
            ), None
        return Equality(
            Divide(target.left, argument), Divide(target.right, argument)
        ), None
    return None, f"Unknown or inapplicable rule: {rule!r}."


def apply(rule, expression, location=(), argument=None, assumptions=()):
    if not isinstance(rule, str):
        raise TypeError("Rule name must be a string")
    if not isinstance(expression, _EXPR_TYPES):
        raise TypeError("Expression must be an AST node")
    if not isinstance(location, (tuple, list)) or not all(
        isinstance(part, str) for part in location
    ):
        raise TypeError("Location must be a tuple or list of child names")
    if argument is not None and not isinstance(argument, _EXPR_TYPES):
        raise TypeError("Rule argument must be an AST node")
    if not isinstance(assumptions, Assumptions):
        assumptions = Assumptions(nonzero=assumptions)
    location = tuple(location)
    try:
        target = _at_path(expression, location)
    except KeyError as error:
        return _reject(rule, location, expression, str(error))
    replacement, reason = _apply_local(
        rule, target, argument, assumptions
    )
    if reason is not None:
        return _reject(rule, location, expression, reason)
    return RuleResult(
        rule,
        location,
        True,
        _replace_at_path(expression, location, replacement),
    )
