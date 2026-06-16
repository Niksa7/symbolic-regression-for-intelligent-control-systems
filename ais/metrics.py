import math
from typing import Callable, Dict, List


def _collect(predict_fn: Callable, values: List[tuple]):
    preds, actuals = [], []
    for vd, y in values:
        p = predict_fn(vd)
        if isinstance(p, (int, float)) and math.isfinite(p):
            preds.append(float(p))
            actuals.append(float(y))
    return actuals, preds


def rmse(actuals: List[float], preds: List[float]) -> float:
    n = len(actuals)
    if n == 0:
        return float('inf')
    return math.sqrt(sum((a - p) ** 2 for a, p in zip(actuals, preds)) / n)


def r2(actuals: List[float], preds: List[float]) -> float:
    n = len(actuals)
    if n == 0:
        return 0.0
    mean_y = sum(actuals) / n
    ss_tot = sum((a - mean_y) ** 2 for a in actuals)
    ss_res = sum((a - p) ** 2 for a, p in zip(actuals, preds))
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


def compute_metrics(predict_fn: Callable, values: List[tuple]) -> Dict[str, float]:
    actuals, preds = _collect(predict_fn, values)
    n = len(actuals)
    if n == 0:
        return {'rmse': float('inf'), 'r2': 0.0, 'n_used': 0, 'n_total': len(values)}
    return {
        'rmse': rmse(actuals, preds),
        'r2': r2(actuals, preds),
        'n_used': n,
        'n_total': len(values),
    }
