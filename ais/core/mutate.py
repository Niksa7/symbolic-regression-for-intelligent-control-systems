import copy
import random
from typing import Callable, Optional

from ais.core.expression import Formula, TreeNode, Primitives


class Hypermutator:
    def __init__(self, expression: Formula,
                 max_tree_height: Optional[int] = None) -> None:

        self.expression = copy.deepcopy(expression)
        self.max_tree_height = max_tree_height
        self.mutations = [
            self.mutate_number,
            self.mutate_number,
            self.mutate_number,
            self.mutate_variable,
            self.mutate_unary,
            self.mutate_binary,
            self.mutate_subtree,
        ]

    def mutate(self) -> Formula:
        chosen = random.choice(self.mutations)
        chosen()
        return self.expression


    def mutate_number(self) -> None:
        node = self._choose(lambda n: n.is_const())
        if node is None:
            return
        roll = random.random()
        if roll < 0.33:
            node.value = (random.random() - 0.5) * 20
        elif roll < 0.66:
            scale = max(abs(node.value) * 0.1, 1.0)
            node.value += random.gauss(0, scale)
        else:
            node.value += (random.random() - 0.5) * 0.2

    def mutate_variable(self) -> None:
        node = self._choose(lambda n: n.is_var())
        if node is not None:
            node.value = random.choice(self.expression.variables)

    def mutate_unary(self) -> None:
        node = self._choose(lambda n: n.is_unary_op())
        if node is not None:
            node.operation = random.choice(Primitives.unary_operations())

    def mutate_binary(self) -> None:
        node = self._choose(lambda n: n.is_binary_op())
        if node is not None:
            node.operation = random.choice(Primitives.binary_operations())

    def mutate_subtree(self) -> None:
        candidates = []
        root = self.expression.root

        def traverse(node: TreeNode, depth: int) -> None:
            if node is not root and node.depth() > 1:
                candidates.append((node, depth))
            if node.left is not None:
                traverse(node.left, depth + 1)
            if node.right is not None:
                traverse(node.right, depth + 1)

        traverse(root, 1)
        if not candidates:
            return

        node, depth = random.choice(candidates)
        cap = self.max_tree_height if self.max_tree_height is not None else root.depth()
        new_height = max(1, cap - depth + 1)
        subtree = Formula.random_tree(new_height, self.expression.variables)
        node.operation = subtree.root.operation
        node.value = subtree.root.value
        node.left = subtree.root.left
        node.right = subtree.root.right


    def _iter_nodes(self):
        stack = [self.expression.root]
        while stack:
            node = stack.pop()
            yield node
            if node.right is not None:
                stack.append(node.right)
            if node.left is not None:
                stack.append(node.left)

    def _choose(self, predicate: Callable[[TreeNode], bool]) -> Optional[TreeNode]:
        candidates = [node for node in self._iter_nodes() if predicate(node)]
        if not candidates:
            return None
        return random.choice(candidates)
