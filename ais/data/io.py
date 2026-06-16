import random
from typing import Callable, List, Tuple


class DatasetIO:

    @classmethod
    def read_dataset(cls, filename: str) -> Tuple[List[str], List[tuple]]:
        with open(filename) as src:
            lines = [line for line in src.read().splitlines() if line.strip()]

        variables = lines[0].split()
        dataset = []
        for line in lines[1:]:
            *features, target = (float(token) for token in line.split())
            dataset.append((dict(zip(variables, features)), target))
        return variables, dataset

    @classmethod
    def write_dataset(cls, filename: str, variables: List[str], function: Callable,
                     points_number: int,
                     min_point: float = -5.0, max_point: float = 5.0) -> None:
        span = max_point - min_point
        rows = [' '.join(variables)]
        for _ in range(points_number):
            args = {name: random.random() * span + min_point for name in variables}
            target = function(*args.values())
            cells = [str(args[name]) for name in variables] + [str(target)]
            rows.append(' '.join(cells))

        with open(filename, 'w') as out:
            out.write('\n'.join(rows) + '\n')
