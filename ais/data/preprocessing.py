import math
import random
from typing import Dict, List, Optional, Tuple


def feature_stats(values: List[tuple]) -> Dict[str, Tuple[float, float]]:
    if not values:
        return {}
    keys = list(values[0][0].keys())
    stats = {}
    for key in keys:
        column = [vd[key] for vd, _ in values]
        mean = sum(column) / len(column)
        var = sum((x - mean) ** 2 for x in column) / max(1, len(column) - 1)
        stats[key] = (mean, math.sqrt(var))
    return stats


def add_gaussian_noise(values: List[tuple], sigma: float,
                       stats: Dict[str, Tuple[float, float]],
                       seed: Optional[int] = None) -> List[tuple]:
    rng = random.Random(seed)
    noisy_values = []
    for vd, y in values:
        noisy = {}
        for key, v in vd.items():
            std = stats.get(key, (0.0, 1.0))[1]
            noisy[key] = v + rng.gauss(0.0, sigma * std)
        noisy_values.append((noisy, y))
    return noisy_values


def split_by_quantile(values: List[tuple], var: str, q: float) -> Tuple[List[tuple], List[tuple]]:
    ordered = sorted(values, key=lambda t: t[0][var])
    cutoff = int(len(ordered) * q)
    return ordered[:cutoff], ordered[cutoff:]
