import enum
import math
import random
from dataclasses import dataclass
from typing import Callable, Optional


# Primitive
class Arity(enum.IntEnum):
    """Арность операции: константа, переменная, унарная либо бинарная."""
    CONST = 0
    VAR = 1
    UNARY = 2
    BINARY = 3


@dataclass(eq=False)
class Primitive:
    key: str
    arity: Arity
    apply: Callable
    symbol: str = ''

    def __reduce__(self):
        return (_operation_by_key, (self.key,))


def _identity(x):
    return x


def _safe_divide(x, y):
    return x / y if y != 0 else x / 1e-6


_OPERATION_SPEC = (
    ('NUMBER',         'number',   Arity.CONST,  _identity, ''),
    ('IDENTITY',       'variable', Arity.VAR,    _identity, ''),
    ('PLUS',           '+',        Arity.BINARY, lambda x, y: x + y, '+'),
    ('MINUS',          '-',        Arity.BINARY, lambda x, y: x - y, '-'),
    ('MULTIPLICATION', '*',        Arity.BINARY, lambda x, y: x * y, '*'),
    ('DIVISION',       '/',        Arity.BINARY, _safe_divide, '/'),
    ('SIN',            'sin',      Arity.UNARY,  math.sin, 'sin'),
    ('COS',            'cos',      Arity.UNARY,  math.cos, 'cos'),
    ('SQUARE',         'square',   Arity.UNARY,  lambda x: x * x, 'square'),
    ('SQRT_ABS',       'sqrt_abs', Arity.UNARY,  lambda x: math.sqrt(abs(x)), 'sqrt_abs'),
    ('LOG_ABS',        'log_abs',  Arity.UNARY,  lambda x: math.log(abs(x) + 1e-6), 'log_abs'),
    ('NEG',            'neg',      Arity.UNARY,  lambda x: -x, 'neg'),
)

_REGISTRY: dict = {}


def _operation_by_key(key: str) -> 'Primitive':
    return _REGISTRY[key]


class Primitives:

    @classmethod
    def by_arity(cls, arity: Arity) -> list:
        return [op for op in _REGISTRY.values() if op.arity is arity]

    @classmethod
    def unary_operations(cls) -> list:
        return cls.by_arity(Arity.UNARY)

    @classmethod
    def binary_operations(cls) -> list:
        return cls.by_arity(Arity.BINARY)


for _name, _key, _kind, _fn, _sym in _OPERATION_SPEC:
    _operation = Primitive(key=_key, arity=_kind, apply=_fn, symbol=_sym)
    _REGISTRY[_key] = _operation
    setattr(Primitives, _name, _operation)


class TreeNode:

    def __init__(self,
                 operation: Primitive,
                 left:  Optional['TreeNode'] = None,
                 right: Optional['TreeNode'] = None,
                 value=None) -> None:
        self.operation = operation
        self.left = left
        self.right = right
        self.value = value

    def is_const(self) -> bool:
        return self.operation.arity is Arity.CONST

    def is_var(self) -> bool:
        return self.operation.arity is Arity.VAR

    def is_unary_op(self) -> bool:
        return self.operation.arity is Arity.UNARY

    def is_binary_op(self) -> bool:
        return self.operation.arity is Arity.BINARY


    def evaluate(self, point: dict) -> float:
        operation = self.operation
        if operation.arity is Arity.CONST:
            return self.value
        if operation.arity is Arity.VAR:
            return point[self.value]
        operands = [child.evaluate(point)
                    for child in (self.left, self.right) if child is not None]
        return operation.apply(*operands)


    def depth(self) -> int:
        if self.is_const() or self.is_var():
            return 1
        if self.is_unary_op():
            depth_left = self.left.depth() if self.left is not None else 0
            return depth_left + 1
        depth_left  = self.left.depth()  if self.left  is not None else 0
        depth_right = self.right.depth() if self.right is not None else 0
        return max(depth_left, depth_right) + 1

    def node_count(self) -> int:
        total = 1
        if self.left  is not None:
            total += self.left.node_count()
        if self.right is not None:
            total += self.right.node_count()
        return total


    def reduce(self, tol: float = 0.001) -> bool:
        if self.is_const():
            self.value = round(self.value * 1000) / 1000

        if self._fold_unary_constant():
            return True
        if self._fold_binary_constant():
            return True
        if self._apply_identity_rules(tol):
            return True

        changed = False
        if self.left is not None:
            left_changed = self.left.reduce(tol)
            changed = changed or left_changed
        if self.right is not None:
            right_changed = self.right.reduce(tol)
            changed = changed or right_changed
        return changed

    def _fold_unary_constant(self) -> bool:
        if self.is_unary_op() and self.left is not None and self.left.is_const():
            self.value = self.evaluate({})
            self.operation = Primitives.NUMBER
            self.left = None
            return True
        return False

    def _fold_binary_constant(self) -> bool:
        if (self.is_binary_op()
                and self.left  is not None and self.left.is_const()
                and self.right is not None and self.right.is_const()):
            self.value = self.evaluate({})
            self.operation = Primitives.NUMBER
            self.left = self.right = None
            return True
        return False

    def _apply_identity_rules(self, tol: float) -> bool:
        if not self.is_binary_op():
            return False
        lc, rc = self.left, self.right
        if lc is None or rc is None:
            return False
        op = self.operation

        if lc.is_var() and rc.is_var() and lc.value == rc.value:
            if op == Primitives.DIVISION:
                self._set_constant(1)
                return True
            if op == Primitives.MINUS:
                self._set_constant(0)
                return True

        if (rc.is_const() and abs(rc.value - 1) < tol
                and op in (Primitives.MULTIPLICATION, Primitives.DIVISION)):
            self._replace_with(lc)
            self.reduce(tol)
            return True

        if (lc.is_const() and abs(lc.value - 1) < tol
                and op == Primitives.MULTIPLICATION):
            self._replace_with(rc)
            self.reduce(tol)
            return True

        return False

    def _set_constant(self, val: float) -> None:
        self.value = val
        self.operation = Primitives.NUMBER
        self.left = self.right = None

    def _replace_with(self, src: 'TreeNode') -> None:
        self.operation = src.operation
        self.value     = src.value
        self.left      = src.left
        self.right     = src.right


    def __str__(self) -> str:
        if self.is_const() or self.is_var():
            return str(self.value)
        symbol = self.operation.symbol
        left_s = str(self.left) if self.left is not None else 'None'
        right_s = str(self.right) if self.right is not None else 'None'
        if self.is_unary_op():
            return f'{symbol}({left_s})'
        return f'({left_s} {symbol} {right_s})'

    def __repr__(self) -> str:
        return str(self)


class Formula:
    _CONST_LOW:  float = -10.0
    _CONST_HIGH: float =  10.0

    @classmethod
    def random_constant(cls) -> float:
        span = cls._CONST_HIGH - cls._CONST_LOW
        return cls._CONST_LOW + random.random() * span

    @classmethod
    def random_operation(cls, only_binary: bool = False) -> Primitive:
        if only_binary or random.random() < 0.75:
            return random.choice(Primitives.binary_operations())
        pool = Primitives.binary_operations() + Primitives.unary_operations()
        return random.choice(pool)

    @classmethod
    def random_tree(cls, max_height: int, variables: list) -> 'Formula':
        root = TreeNode(cls.random_operation(only_binary=True))
        queue = [root]

        while queue:
            node = queue.pop(0)

            if node.is_const():
                node.value = cls.random_constant()
                continue
            if node.is_var():
                node.value = random.choice(variables)
                continue

            height_exceeded = root.depth() >= max_height

            if node.is_unary_op():
                node.left = TreeNode(cls.random_operation())
                if height_exceeded:
                    node.left = None
                else:
                    queue.append(node.left)

            elif node.is_binary_op():
                node.left  = TreeNode(cls.random_operation())
                node.right = TreeNode(cls.random_operation())
                if height_exceeded:
                    node.left = node.right = None
                else:
                    queue.extend([node.left, node.right])

        for pending in cls._collect_pending_leaves(root):
            if random.random() > 0.5:
                pending.operation = Primitives.NUMBER
                pending.value = cls.random_constant()
            else:
                pending.operation = Primitives.IDENTITY
                pending.value = random.choice(variables)

        return cls(root=root, variables=variables)

    @staticmethod
    def _collect_pending_leaves(root: TreeNode) -> list:
        pending = []

        def _walk(node: TreeNode) -> None:
            if node.is_const() or node.is_var():
                return
            if node.is_unary_op():
                if node.left is None:
                    pending.append(node)
                else:
                    _walk(node.left)
            elif node.is_binary_op():
                if node.left is None:
                    pending.append(node)
                else:
                    _walk(node.left)
                if node.right is not None:
                    _walk(node.right)

        _walk(root)
        return pending

    def __init__(self, root: TreeNode, variables: list) -> None:
        self.root      = root
        self.variables = variables


    def evaluate(self, point: dict) -> float:
        try:
            val = self.root.evaluate(point)
            if not isinstance(val, (int, float)):
                return float('inf')
            if math.isnan(val) or math.isinf(val):
                return float('inf')
            return float(val)
        except Exception:
            return float('inf')


    def reduce(self) -> None:
        while self.root.reduce():
            pass


    def node_count(self) -> int:
        return self.root.node_count()


    def __str__(self) -> str:
        return str(self.root)

    def __repr__(self) -> str:
        return str(self)
