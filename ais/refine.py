import copy
import math
from typing import List, Tuple

from ais.core.expression import Formula, TreeNode


def collect_number_nodes(node: TreeNode, out: List[TreeNode]) -> None:
    if node is None:
        return
    if node.is_const():
        out.append(node)
        return
    collect_number_nodes(node.left, out)
    collect_number_nodes(node.right, out)


def refine_constants(expression: Formula, train_values: List[tuple],
                     max_iter: int = 200, ftol: float = 1e-6) -> Tuple[Formula, float, int]:
    expr = copy.deepcopy(expression)
    nodes: List[TreeNode] = []
    collect_number_nodes(expr.root, nodes)
    n = len(nodes)

    def rmse_with(theta) -> float:
        for node, v in zip(nodes, theta):
            node.value = float(v)
        sum_sq = 0.0
        count = 0
        for vd, y in train_values:
            try:
                p = expr.evaluate(vd)
            except Exception:
                return float('inf')
            if not isinstance(p, (int, float)) or math.isinf(p) or math.isnan(p):
                return float('inf')
            d = p - y
            sum_sq += d * d
            count += 1
        return math.sqrt(sum_sq / count) if count else float('inf')

    if n == 0:
        return expr, rmse_with([]), 0

    try:
        from scipy.optimize import minimize
    except ImportError:
        return expr, rmse_with([nd.value for nd in nodes]), n

    theta0 = [nd.value for nd in nodes]
    result = minimize(rmse_with, theta0, method='Nelder-Mead',
                      options={'maxiter': max_iter, 'xatol': 1e-4,
                               'fatol': ftol, 'adaptive': True})

    rmse_init = rmse_with(theta0)
    rmse_opt = float(result.fun)
    if rmse_opt < rmse_init:
        for node, v in zip(nodes, result.x):
            node.value = float(v)
        return expr, rmse_opt, n

    for node, v in zip(nodes, theta0):
        node.value = float(v)
    return expr, rmse_init, n
