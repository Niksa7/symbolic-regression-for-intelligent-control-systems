# Эксперименты — варианты запуска

Все команды выполняются из корня проекта.

---

## Десктоп-приложение (Tkinter GUI)

```bash
python main.py
```
Окно с выбором датасета и параметров ИИС, живым прогрессом, графиками и экспортом JSON.

---

## Основная демонстрация (консоль)

```bash
python run_main.py
```
Запускает ИИС на датасете UCI HVAC, выводит метрики и сохраняет PNG-графики в `results/`.

---

## Задача 1 — Сравнительный анализ методов

**Smoke-тест (быстрая проверка, ~2 мин):**
```bat
python -m experiments.exp1_comparison --smoke
```

**Полный прогон (все методы, 10 перезапусков):**
```bat
python -m experiments.exp1_comparison
```

**Без gplearn:**
```bat
python -m experiments.exp1_comparison --skip-gplearn
```

**Только ИИС-методы (без ML-базелайнов):**
```bat
python -m experiments.exp1_comparison --skip-ml --skip-gplearn
```

**Только ИИС + poly_ridge (без ITEA/FFX):**
```bat
python -m experiments.exp1_comparison --skip-gplearn --skip-itea --skip-ffx
```

**Кастомные параметры:**
```bat
python -m experiments.exp1_comparison --restarts 5 --population 300 --iterations 200
```

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--restarts` | 10 | Число независимых прогонов |
| `--population` | 200 | Размер популяции ИИС |
| `--iterations` | 100 | Максимум итераций ИИС |
| `--max-height` | 5 | Максимальная высота дерева |
| `--gp-population` | 500 | Размер популяции gplearn |
| `--gp-generations` | 15 | Число поколений gplearn |
| `--smoke` | — | pop=80, iters=30, restarts=2, gp-pop=100 |
| `--skip-gplearn` | — | Пропустить gplearn |
| `--skip-ml` | — | Пропустить linear_reg, poly_ridge, ITEA, FFX |
| `--skip-itea` | — | Пропустить ITEA |
| `--skip-ffx` | — | Пропустить FFX |

Артефакты: `results/practice/task1_comparison/results.json`, `boxplot.png`, `best_modified_ais.pkl`.

---

## Задача 2.1 — Робастность к гауссову шуму

**Smoke-тест:**
```bat
python -m experiments.exp2_noise --smoke
```

**Полный прогон:**
```bat
python -m experiments.exp2_noise
```

**Кастомные уровни шума:**
```bat
python -m experiments.exp2_noise --sigmas 0.0 0.05 0.10 0.15 0.20
```

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--sigmas` | 0.0 0.05 0.10 0.20 | Уровни шума (доля std признака) |
| `--restarts` | 5 | Прогонов на уровень |
| `--population` | 200 | Популяция ИИС |
| `--iterations` | 150 | Итерации ИИС |
| `--smoke` | — | restarts=2, iters=30, pop=80, sigmas=[0, 0.1] |

Артефакты: `results/practice/task2_robustness/noise.json`, `noise.png`.

---

## Задача 2.2 — Сдвиг распределения

**Smoke-тест:**
```bat
python -m experiments.exp2_shift --smoke
```

**Полный прогон:**
```bat
python -m experiments.exp2_shift
```

**Кастомные признаки и квантиль:**
```bat
python -m experiments.exp2_shift --features x3 x5 --quantile 0.75 --seed 7
```

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--features` | x3 x5 | Признаки для сдвига |
| `--quantile` | 0.8 | Граница разбивки train/shifted-test |
| `--population` | 200 | Популяция ИИС |
| `--iterations` | 150 | Итерации ИИС |
| `--seed` | 0 | Seed |
| `--smoke` | — | Быстрый режим |

Артефакты: `results/practice/task2_robustness/shift.json`, `shift.png`.

---

## Задача 2.3 — Чувствительность к гиперпараметрам

**Smoke-тест:**
```bat
python -m experiments.exp2_hyperparams --smoke
```

**Полный прогон (все 4 параметра):**
```bat
python -m experiments.exp2_hyperparams
```

**Только отдельные параметры:**
```bat
python -m experiments.exp2_hyperparams --params population iterations
python -m experiments.exp2_hyperparams --params max_height
python -m experiments.exp2_hyperparams --params immigrants_share
```

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--params` | population iterations max_height immigrants_share | Какие параметры свипировать |
| `--repeats` | 3 | Повторов на точку |
| `--smoke` | — | Меньше точек, repeats=2 |

Артефакты: `results/practice/task2_robustness/hyperparams.json`, PNG-графики для каждого параметра.

---

## Задача 2.4 — Чувствительность модели по входам

**Smoke-тест:**
```bat
python -m experiments.exp2_input_sens --smoke
```

**Полный прогон** (использует лучшее выражение из задачи 1):
```bat
python -m experiments.exp2_input_sens
```

**Переобучить ИИС (если pkl задачи 1 отсутствует):**
```bat
python -m experiments.exp2_input_sens --seed 3 --population 200 --iterations 150
```

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--eps` | 0.01 | Шаг численной производной (доля std признака) |
| `--seed` | 0 | Seed для обучения, если pkl не найден |
| `--population` | 200 | Популяция ИИС |
| `--iterations` | 150 | Итерации ИИС |
| `--smoke` | — | Быстрый режим |

Артефакты: `results/practice/task2_robustness/input_sens.json`, `input_sens.png`.

---

## Задача 3 — Интерпретируемость

**Smoke-тест:**
```bat
python -m experiments.exp3_interpret --smoke
```

**Полный прогон:**
```bat
python -m experiments.exp3_interpret
```

**С кастомным числом замеров тайминга:**
```bat
python -m experiments.exp3_interpret --bench-n 50000
```

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--bench-n` | 10000 | Число замеров для микробенчмарка предсказания |
| `--seed` | 0 | Seed для обучения, если pkl задачи 1 не найден |
| `--population` | 200 | Популяция ИИС |
| `--iterations` | 150 | Итерации ИИС |
| `--smoke` | — | Быстрый режим |

Артефакты: `results/practice/task3_interpretability/summary.json`, `simplification.txt`, `importance.png`, `timing.json`.

---

## Датасет CCPP — Combined Cycle Power Plant (UCI)

**Данные:** 9 568 почасовых измерений с ТЭС (2006–2011).  
**Входы:** AT (температура), V (вакуум), AP (давление), RH (влажность).  
**Цель:** PE — мощность в МВт.  
**Split:** 70 / 30 → 6 697 train / 2 871 test (воспроизводимо, seed=42).

Файлы `data/ccpp_train.txt` и `data/ccpp_test.txt` создаются автоматически при первом запуске. Если нужно пересоздать вручную, удалите файлы и запустите любой скрипт ниже.

**Smoke-тест (500 train, 2 метода, ~1 мин):**
```bat
python -m experiments.exp_ccpp --smoke --skip-gplearn --skip-ml
```

**Smoke со всеми методами:**
```bat
python -m experiments.exp_ccpp --smoke
```

**Полный прогон с субвыборкой (1000 train, ~10 мин):**
```bat
python -m experiments.exp_ccpp --max-train 1000 --restarts 10
```

**Полный прогон на всех данных (~30–40 мин):**
```bat
python -m experiments.exp_ccpp --restarts 10
```

**Только ИИС-методы (без ML-базелайнов и gplearn):**
```bat
python -m experiments.exp_ccpp --skip-gplearn --skip-ml
```

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--restarts` | 10 | Число независимых прогонов |
| `--population` | 200 | Популяция ИИС |
| `--iterations` | 100 | Максимум итераций ИИС |
| `--max-height` | 5 | Максимальная высота дерева |
| `--max-train` | None (6697) | Субвыборка из train для ускорения |
| `--max-test` | None (2871) | Субвыборка из test |
| `--gp-population` | 500 | Популяция gplearn |
| `--gp-generations` | 50 | Поколений gplearn |
| `--skip-gplearn` | — | Пропустить gplearn |
| `--skip-ml` | — | Пропустить linear_reg, poly_ridge, FFX |
| `--skip-ffx` | — | Пропустить FFX |
| `--smoke` | — | restarts=2, pop=80, iters=30, max-train=500, gp-pop=200, gp-gens=10 |

> **По скорости:** полные 6697 train-точек в 13× медленнее, чем HVAC (518 точек).  
> При `--max-train 500` скорость сопоставима с HVAC.

Артефакты: `results/practice/ccpp_comparison/results.json`, `boxplot.png`, `best_modified_ais.pkl`.

---

## Рекомендованный порядок запуска (полный прогон практики)

```bat
REM 1. Сравнительный анализ — формирует best_modified_ais.pkl для задач 2.4 и 3
python -m experiments.exp1_comparison --skip-itea

REM 2. Задачи 2.х — независимые, можно запускать в любом порядке
python -m experiments.exp2_noise
python -m experiments.exp2_shift
python -m experiments.exp2_hyperparams
python -m experiments.exp2_input_sens

REM 3. Интерпретируемость — использует pkl из задачи 1
python -m experiments.exp3_interpret
```

> **Важно:** `exp2_input_sens` и `exp3_interpret` ищут `best_modified_ais.pkl` в
> `results/practice/task1_comparison/`. Если файл отсутствует, они обучают ИИС
> заново с дефолтными параметрами.
