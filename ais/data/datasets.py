import os
import random
from typing import List, Optional, Tuple

from ais.data.io import DatasetIO

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
DATA_DIR = os.path.join(_PROJECT_ROOT, 'data')


_CCPP_TRAIN = os.path.join(DATA_DIR, 'ccpp_train.txt')
_CCPP_TEST = os.path.join(DATA_DIR, 'ccpp_test.txt')
_HVAC_TRAIN = os.path.join(DATA_DIR, 'hvac_5var_test.txt')
_HVAC_TEST = os.path.join(DATA_DIR, 'hvac_5var_train.txt')

def load_hvac() -> Tuple[List[str], List[tuple], List[tuple]]:
    variables, train_values = DatasetIO.read_dataset(_HVAC_TRAIN)
    _, test_values = DatasetIO.read_dataset(_HVAC_TEST)
    return variables, train_values, test_values


def load_ccpp(max_train: Optional[int] = None, max_test: Optional[int] = None,
              seed: int = 0) -> Tuple[List[str], List[tuple], List[tuple]]:
    if not os.path.exists(_CCPP_TRAIN):
        raise FileNotFoundError(
            f"Файл {_CCPP_TRAIN} не найден. Сформируйте датасет CCPP перед запуском."
        )
    variables, train_values = DatasetIO.read_dataset(_CCPP_TRAIN)
    _, test_values = DatasetIO.read_dataset(_CCPP_TEST)

    if max_train is not None and len(train_values) > max_train:
        train_values = random.Random(seed).sample(train_values, max_train)
    if max_test is not None and len(test_values) > max_test:
        test_values = random.Random(seed + 1).sample(test_values, max_test)

    return variables, train_values, test_values


DATASETS = {
    'hvac': {
        'loader': load_hvac,
        'title': 'UCI Energy Efficiency — Heating Load',
        'target_units': 'кВт·ч/м²',
    },
    'ccpp': {
        'loader': load_ccpp,
        'title': 'UCI Combined Cycle Power Plant — Electrical Power',
        'target_units': 'МВт',
    },
}


def load_dataset(name: str, **kwargs) -> Tuple[List[str], List[tuple], List[tuple]]:
    if name not in DATASETS:
        available = ', '.join(repr(k) for k in DATASETS)
        raise ValueError(f"Неизвестный датасет: {name!r}. Доступны: {available}")
    return DATASETS[name]['loader'](**kwargs)
