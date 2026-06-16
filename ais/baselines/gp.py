import time
import math


def fit_gplearn(train_values, variables, seed,
                population_size=2000, generations=20, max_height=4,
                parsimony_coefficient=0.001, progress=True):

    try:
        from gplearn.genetic import SymbolicRegressor
    except ImportError as e:
        raise ImportError(
            "gplearn не установлен. Добавь его в requirements.txt и установи."
        ) from e
    import numpy as np

    X_train = np.array([[vd[v] for v in variables] for vd, _ in train_values])
    y_train = np.array([y for _, y in train_values])

    function_set = ('add', 'sub', 'mul', 'div',
                    'sin', 'cos', 'sqrt', 'log', 'neg', 'abs')
    init_depth = (2, max_height)

    est = SymbolicRegressor(
        population_size=population_size,
        generations=generations,
        function_set=function_set,
        init_depth=init_depth,
        parsimony_coefficient=parsimony_coefficient,
        random_state=seed,
        verbose=1 if progress else 0,
        n_jobs=1,
    )

    t0 = time.time()
    if progress:
        print(f"    [gplearn seed={seed}] start: pop={population_size}, "
              f"gens={generations}, h={max_height}, n_train={len(train_values)}",
              flush=True)
    est.fit(X_train, y_train)
    elapsed = time.time() - t0
    if progress:
        print(f"    [gplearn seed={seed}] done in {elapsed:.1f}s", flush=True)

    program = est._program
    expression_str = str(program)

    n_nodes = getattr(program, 'length_', None) or len(program.program)
    height = program.depth_ if hasattr(program, 'depth_') else None

    def predict(vars_dict):
        x = np.array([[vars_dict[v] for v in variables]])
        try:
            y = est.predict(x)[0]
            return float(y) if math.isfinite(y) else float('inf')
        except Exception:
            return float('inf')

    preds_train = est.predict(X_train)
    rmse_train = float(np.sqrt(((preds_train - y_train) ** 2).mean()))

    return {
        'expression': None,
        'predict': predict,
        'expression_str': expression_str,
        'history': [rmse_train],
        'elapsed_sec': elapsed,
        'n_nodes': n_nodes,
        'height': height,
    }