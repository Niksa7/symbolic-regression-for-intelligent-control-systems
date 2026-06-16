import copy
import time

from ais.core import (ImmuneOptimizer, AISConfig,
                      Hypermutator, LocalExchanger)
from ais.core.expression import Formula


class BasicHypermutator(Hypermutator):
    def __init__(self, expression, max_tree_height=None):
        self.expression = copy.deepcopy(expression)
        self.max_tree_height = max_tree_height
        self.mutations = [self.mutate_subtree]


class BasicImmuneOptimizer(ImmuneOptimizer):
    def iterate(self):
        N = self.config.population_size
        n_select = N // 2

        selected_scored = self.scored[:n_select]
        new_scored = list(selected_scored)

        H = self.config.max_depth
        for _, antibody in selected_scored:
            mutator = BasicHypermutator(antibody, max_tree_height=H)
            mutator.mutate()
            new_scored.append((self._rmse(mutator.expression), mutator.expression))

        while len(new_scored) < N:
            expr = Formula.random_tree(self.config.max_depth, self.variables)
            new_scored.append((self._rmse(expr), expr))

        new_scored.sort(key=lambda t: t[0])
        self.scored = new_scored[:N]
        self.lymphocytes = [e for _, e in self.scored]


def fit_basic_ais(train_values, variables, seed,
                  population=200, iterations=150, max_height=4,
                  accuracy=0.05, progress=True):
    cfg = AISConfig()
    cfg.population_size = population
    cfg.iteration_budget = iterations
    cfg.exchange_interval = 999999
    cfg.max_depth = max_height
    cfg.immigrants_share = 0.0  # в базовой версии иммигрантов нет

    def gen():
        return [Formula.random_tree(max_height, variables) for _ in range(5)]

    exchanger = LocalExchanger(gen)
    history = []
    t0 = time.time()
    if progress:
        print(f"    [basic seed={seed}] start: pop={population}, iters={iterations}, "
              f"h={max_height}, n_train={len(train_values)}", flush=True)

    last_print_t = [t0]
    last_print_i = [0]

    def progress_cb(i, total, err):
        now = time.time()
        if (i == 1 or i % 5 == 0 or i == total or now - last_print_t[0] >= 5.0):
            di = i - last_print_i[0]
            dt = now - last_print_t[0]
            rate = (dt / di) if di > 0 else 0.0
            print(f"    [basic seed={seed}] iter {i:3d}/{total}  RMSE={err:.4f}  "
                  f"t={now - t0:.1f}s  ({rate:.2f}s/iter)", flush=True)
            last_print_t[0] = now
            last_print_i[0] = i

    system = BasicImmuneOptimizer(train_values, variables, exchanger, cfg, seed=seed)
    expr = system.optimize(accuracy=accuracy, history=history,
                        callback=progress_cb if progress else None,
                        patience=25, min_delta=1e-3)
    elapsed = time.time() - t0

    return {
        'expression': expr,
        'expression_str': str(expr),
        'history': history,
        'elapsed_sec': elapsed,
        'n_nodes': expr.root.node_count(),
        'height': expr.root.depth(),
    }