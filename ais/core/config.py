import json
from dataclasses import dataclass, asdict


_DEFAULTS = {
    'population_size': 100,
    'iteration_budget': 100,
    'exchange_interval': 25,
    'max_depth': 4,
    'immigrants_share': 0.1,
    'parsimony_lambda': 0.0,
    'tournament_k': 0,
}


@dataclass
class AISConfig:

    population_size: int = _DEFAULTS['population_size']
    iteration_budget: int = _DEFAULTS['iteration_budget']
    exchange_interval: int = _DEFAULTS['exchange_interval']
    max_depth: int = _DEFAULTS['max_depth']
    immigrants_share: float = _DEFAULTS['immigrants_share']
    parsimony_lambda: float = _DEFAULTS['parsimony_lambda']
    tournament_k: int = _DEFAULTS['tournament_k']

    @classmethod
    def from_json(cls, path: str) -> 'AISConfig':
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        known = {k: data[k] for k in _DEFAULTS if k in data}
        return cls(**known)

    def store(self, path: str) -> None:
        with open(path, mode='w', encoding='utf-8') as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)
