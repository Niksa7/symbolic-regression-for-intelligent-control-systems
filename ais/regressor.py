import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from ais.core.config import AISConfig
from ais.core.expression import Formula
from ais.core.exchange import LocalExchanger
from ais.core.immune_system import ImmuneOptimizer


DEFAULTS = {
    'population': 200,
    'iterations': 150,
    'max_height': 5,
    'immigrants_share': 0.1,
    'parsimony_lambda': 0.01,
    'tournament_k': 3,
    'refine_constants': True,
    'accuracy': 0.05,
    'patience': 25,
    'min_delta': 1e-3,
}


@dataclass
class FitResult:

    expression: Formula
    expression_str: str
    history: List[float] = field(default_factory=list)
    elapsed_sec: float = 0.0
    n_nodes: int = 0
    height: int = 0
    rmse_before_refine: float = float('inf')
    rmse_after_refine: float = float('inf')
    refine_n_consts: int = 0


class SymbolicRegressor:

    def __init__(self,
                 population: int = DEFAULTS['population'],
                 iterations: int = DEFAULTS['iterations'],
                 max_height: int = DEFAULTS['max_height'],
                 immigrants_share: float = DEFAULTS['immigrants_share'],
                 parsimony_lambda: float = DEFAULTS['parsimony_lambda'],
                 tournament_k: int = DEFAULTS['tournament_k'],
                 refine_constants: bool = DEFAULTS['refine_constants'],
                 accuracy: float = DEFAULTS['accuracy'],
                 patience: Optional[int] = DEFAULTS['patience'],
                 min_delta: float = DEFAULTS['min_delta'],
                 seed: Optional[int] = None) -> None:
        self.population = population
        self.iterations = iterations
        self.max_height = max_height
        self.immigrants_share = immigrants_share
        self.parsimony_lambda = parsimony_lambda
        self.tournament_k = tournament_k
        self.refine_constants = refine_constants
        self.accuracy = accuracy
        self.patience = patience
        self.min_delta = min_delta
        self.seed = seed

        self.result_: Optional[FitResult] = None
        self.expression_: Optional[Formula] = None

    def _build_config(self) -> AISConfig:
        return AISConfig(
            population_size=self.population,
            iteration_budget=self.iterations,
            exchange_interval=10 ** 9,  
            max_depth=self.max_height,
            immigrants_share=self.immigrants_share,
            parsimony_lambda=self.parsimony_lambda,
            tournament_k=self.tournament_k,
        )

    def fit(self, train_values: List[tuple], variables: List[str],
            on_iteration: Optional[Callable[[int, int, float], None]] = None) -> FitResult:

        config = self._build_config()

        def generator():
            return [Formula.random_tree(self.max_height, variables) for _ in range(5)]

        exchanger = LocalExchanger(generator)
        system = ImmuneOptimizer(train_values, variables, exchanger, config, seed=self.seed)

        history: List[float] = []
        start = time.time()
        expr = system.optimize(accuracy=self.accuracy, history=history,
                             callback=on_iteration,
                             patience=self.patience, min_delta=self.min_delta)

        rmse_before = history[-1] if history else float('inf')
        rmse_after = rmse_before
        n_consts = 0
        if self.refine_constants:
            from ais.refine import refine_constants
            try:
                expr, rmse_after, n_consts = refine_constants(expr, train_values)
            except Exception:
                rmse_after = rmse_before

        result = FitResult(
            expression=expr,
            expression_str=str(expr),
            history=history,
            elapsed_sec=time.time() - start,
            n_nodes=expr.root.node_count(),
            height=expr.root.depth(),
            rmse_before_refine=rmse_before,
            rmse_after_refine=rmse_after,
            refine_n_consts=n_consts,
        )
        self.result_ = result
        self.expression_ = expr
        return result

    def predict(self, vars_dict: dict) -> float:
        if self.expression_ is None:
            raise RuntimeError("Регрессор не обучен: сначала вызовите fit().")
        return self.expression_.evaluate(vars_dict)
