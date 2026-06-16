import math

from ais.core.expression import Formula


class AffinityFunction:

    def __init__(self, exact_values: list) -> None:
        self.exact_values = exact_values

    def loss(self, expression: Formula) -> float:
        try:
            sum_sq = 0.0
            n = len(self.exact_values)
            for variables, value in self.exact_values:
                predicted = expression.evaluate(variables)
                if math.isinf(predicted) or math.isnan(predicted):
                    return float('inf')
                diff = predicted - value
                sum_sq += diff * diff
            return math.sqrt(sum_sq / n)
        except Exception:
            return float('inf')
