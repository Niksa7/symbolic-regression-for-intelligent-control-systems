import copy
import math
import random
from typing import Callable, List, Optional

from ais.core.expression import Formula
from ais.core.fitness import AffinityFunction
from ais.core.mutate import Hypermutator


class ImmuneOptimizer:
    def __init__(self, exact_values, variables, exchanger, config, seed=None) -> None:
        if seed is not None:
            random.seed(seed)

        self.exact_values = exact_values
        self.variables = variables
        self.fitness_function = AffinityFunction(exact_values)
        self.exchanger = exchanger
        self.config = config

        self._fitness_cache = {}

        exprs = [Formula.random_tree(config.max_depth, variables)
                 for _ in range(config.population_size)]
        self.scored = sorted(((self._score(e), e) for e in exprs), key=lambda t: t[0])
        self.lymphocytes = [e for _, e in self.scored]

        self.exchanger.publish(self.lymphocytes[:])

        if seed is None:
            random.seed()

    def _rmse(self, expression: Formula) -> float:
        key = str(expression)
        cached = self._fitness_cache.get(key)
        if cached is not None:
            return cached
        value = self.fitness_function.loss(expression)
        self._fitness_cache[key] = value
        return value

    def _score(self, expression: Formula) -> float:
        if expression.root.depth() > self.config.max_depth:
            return float('inf')
        rmse = self._rmse(expression)
        lam = getattr(self.config, 'parsimony_lambda', 0.0)
        if lam <= 0 or not math.isfinite(rmse):
            return rmse
        return rmse + lam * expression.root.node_count()

    def _best_rmse(self) -> float:
        if not self.scored:
            return float('inf')
        return self._rmse(self.scored[0][1])


    def optimize(self, accuracy: float = 0.001,
              history: Optional[List[float]] = None,
              callback: Optional[Callable[[int, int, float], None]] = None,
              patience: Optional[int] = None,
              min_delta: float = 1e-4) -> Formula:
        total = self.config.iteration_budget
        self._best_seen = float('inf')
        self._stagnant = 0

        for i in range(total):
            self._evolve_once(i)
            error = self._best_rmse()
            if history is not None:
                history.append(error)
            if callback is not None:
                callback(i + 1, total, error)
            if error <= accuracy:
                break
            if self._is_stagnating(error, patience, min_delta):
                break

        return self._best_simplified()

    def _evolve_once(self, i: int) -> None:
        period = self.config.exchange_interval
        if i != 0 and i % period == 0:
            self.migrate()
        else:
            self.iterate()

    def _is_stagnating(self, error: float, patience: Optional[int],
                       min_delta: float) -> bool:
        if patience is None or not math.isfinite(error):
            return False
        if error < self._best_seen - min_delta:
            self._best_seen = error
            self._stagnant = 0
            return False
        self._stagnant += 1
        return self._stagnant >= patience

    def _best_simplified(self) -> Formula:
        best = copy.deepcopy(self.scored[0][1])
        best.reduce()
        return best

    def iterate(self) -> None:
        N = self.config.population_size
        n_select = N // 2
        n_elite = max(2, N // 20)                       
        share = getattr(self.config, 'immigrants_share', 0.1)
        n_immigrants = max(0, int(round(N * share)))
        k_tour = getattr(self.config, 'tournament_k', 0)

        if k_tour and k_tour >= 2:
            selected_scored = []
            for _ in range(n_select):
                contestants = random.sample(self.scored, min(k_tour, len(self.scored)))
                contestants.sort(key=lambda t: t[0])
                selected_scored.append(contestants[0])
        else:
            selected_scored = self.scored[:n_select]

        elite = sorted(self.scored[:max(n_elite, 1)], key=lambda t: t[0])[:n_elite]
        new_scored = list(elite)

        H = self.config.max_depth

        for _, antibody in elite:
            mutator = Hypermutator(antibody, max_tree_height=H)
            mutator.mutate_number()
            new_scored.append((self._score(mutator.expression), mutator.expression))

        for rank, (_, antibody) in enumerate(selected_scored, start=1):
            n_mutations = max(1, math.ceil(3 * rank / max(1, n_select)))
            mutator = Hypermutator(antibody, max_tree_height=H)
            for _ in range(n_mutations):
                mutator.mutate()
            new_scored.append((self._score(mutator.expression), mutator.expression))

        for _ in range(n_immigrants):
            expr = Formula.random_tree(self.config.max_depth, self.variables)
            new_scored.append((self._score(expr), expr))

        new_scored.sort(key=lambda t: t[0])
        self.scored = new_scored[:N]
        self.lymphocytes = [e for _, e in self.scored]

    def migrate(self) -> None:
        self.exchanger.publish(self.lymphocytes[:])
        others = self.exchanger.receive()
        extra_scored = [(self._score(e), e) for e in others]
        merged = self.scored + extra_scored
        merged.sort(key=lambda t: t[0])
        self.scored = merged[:self.config.population_size]
        self.lymphocytes = [e for _, e in self.scored]

    def fittest(self) -> Formula:
        return self.scored[0][1]
