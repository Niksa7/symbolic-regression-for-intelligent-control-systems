"""
Методы:
  fit_polynomial_ridge  — PolynomialFeatures(d=2) + Ridge
  fit_itea              — ITEA Interaction-Transformation EA
  fit_ffx               — FFX Fast Function Extraction
"""

import time
import math

try:
    import sklearn.metrics as _skm
    if not hasattr(_skm, '_itea_compat_patched'):
        _orig_mse = _skm.mean_squared_error

        def _mse_compat(*a, squared=True, **kw):
            r = _orig_mse(*a, **kw)
            return r if squared else r ** 0.5

        _skm.mean_squared_error = _mse_compat
        _skm._itea_compat_patched = True
except Exception:
    pass


def _to_xy(values, variables):
    import numpy as np
    X = np.array([[vd[v] for v in variables] for vd, _ in values])
    y = np.array([y for _, y in values])
    return X, y

# Обычная МНК-регрессия
def fit_linear(train_values, variables, seed,
               progress=True, **_):

    try:
        from sklearn.linear_model import LinearRegression
        import numpy as np
    except ImportError as exc:
        raise ImportError("scikit-learn не установлен: pip install scikit-learn") from exc

    X_train, y_train = _to_xy(train_values, variables)
    if progress:
        print(f"    [linear_reg] start: n_train={len(train_values)}", flush=True)

    t0 = time.time()
    est = LinearRegression()
    est.fit(X_train, y_train)
    elapsed = time.time() - t0

    preds = est.predict(X_train)
    rmse_train = float(np.sqrt(((preds - y_train) ** 2).mean()))
    coef_str = ' + '.join(
        f'{c:.4f}*{v}' for c, v in zip(est.coef_, variables)
    ) + f' + {est.intercept_:.4f}'

    if progress:
        print(f"    [linear_reg] done in {elapsed:.3f}s  RMSE_train={rmse_train:.4f}",
              flush=True)

    def predict(vars_dict):
        x = np.array([[vars_dict[v] for v in variables]])
        try:
            val = est.predict(x)[0]
            return float(val) if math.isfinite(val) else float('inf')
        except Exception:
            return float('inf')

    return {
        'expression': None,
        'predict': predict,
        'expression_str': coef_str,
        'history': [rmse_train],
        'elapsed_sec': elapsed,
        'n_nodes': len(variables) + 1,  # n коэффициентов + свободный член
        'height': None,
    }



# Polynomial Ridge
def fit_polynomial_ridge(train_values, variables, seed,
                          degree=2, alpha=1.0, progress=True, **_):

    try:
        from sklearn.preprocessing import PolynomialFeatures
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        import numpy as np
    except ImportError as exc:
        raise ImportError("scikit-learn не установлен: pip install scikit-learn") from exc

    X_train, y_train = _to_xy(train_values, variables)
    if progress:
        print(f"    [poly_ridge] start: d={degree}, α={alpha}, "
              f"n_train={len(train_values)}", flush=True)

    t0 = time.time()
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=degree, include_bias=True)),
        ('ridge', Ridge(alpha=alpha)),
    ])
    pipe.fit(X_train, y_train)
    elapsed = time.time() - t0

    n_features = pipe.named_steps['poly'].n_output_features_
    preds = pipe.predict(X_train)
    rmse_train = float(np.sqrt(((preds - y_train) ** 2).mean()))

    if progress:
        print(f"    [poly_ridge] done in {elapsed:.2f}s  "
              f"RMSE_train={rmse_train:.4f}  n_features={n_features}", flush=True)

    def predict(vars_dict):
        x = np.array([[vars_dict[v] for v in variables]])
        try:
            val = pipe.predict(x)[0]
            return float(val) if math.isfinite(val) else float('inf')
        except Exception:
            return float('inf')

    return {
        'expression': None,
        'predict': predict,
        'expression_str': f'PolynomialRidge(d={degree}, alpha={alpha})',
        'history': [rmse_train],
        'elapsed_sec': elapsed,
        'n_nodes': n_features,
        'height': None,
    }



# ITEA
def fit_itea(train_values, variables, seed,
             popsize=100, gens=100, progress=True, **_):

    try:
        from itea.regression import ITEA_regressor
    except ImportError as exc:
        raise ImportError("itea не установлен: pip install itea") from exc
    import numpy as np

    X_train, y_train = _to_xy(train_values, variables)
    if progress:
        print(f"    [itea seed={seed}] start: pop={popsize}, gens={gens}, "
              f"n_train={len(train_values)}", flush=True)

    t0 = time.time()
    est = ITEA_regressor(
        popsize=popsize,
        gens=gens,
        random_state=seed,
        verbose=progress,
        labels=list(variables),
    )
    est.fit(X_train, y_train)
    elapsed = time.time() - t0

    expression_str = str(est.bestsol_)
    preds = est.predict(X_train)
    rmse_train = float(np.sqrt(((preds - y_train) ** 2).mean()))

    if progress:
        print(f"    [itea seed={seed}] done in {elapsed:.1f}s  "
              f"RMSE_train={rmse_train:.4f}", flush=True)

    def predict(vars_dict):
        x = np.array([[vars_dict[v] for v in variables]])
        try:
            val = est.predict(x)[0]
            return float(val) if math.isfinite(val) else float('inf')
        except Exception:
            return float('inf')

    # Число IT-слагаемых в лучшем выражении
    try:
        n_nodes = len(est.bestsol_.it)
    except Exception:
        try:
            n_nodes = len(str(est.bestsol_).split('+'))
        except Exception:
            n_nodes = None

    return {
        'expression': None,
        'predict': predict,
        'expression_str': expression_str,
        'history': [rmse_train],
        'elapsed_sec': elapsed,
        'n_nodes': n_nodes,
        'height': None,
    }


# FFX
def fit_ffx(train_values, variables, seed, progress=True, **_):

    try:
        import ffx as _ffx
    except ImportError as exc:
        raise ImportError("ffx не установлен: pip install ffx") from exc
    import numpy as np

    X_train, y_train = _to_xy(train_values, variables)
    if progress:
        print(f"    [ffx] start: n_train={len(train_values)}", flush=True)

    t0 = time.time()
    predict_fn = None
    expression_str = 'FFX'
    n_nodes = None

    if hasattr(_ffx, 'FFXRegressor'):
        est = _ffx.FFXRegressor()
        est.fit(X_train, y_train)
        preds = est.predict(X_train)
        try:
            expression_str = est.model_.str2(list(variables))
            n_nodes = est.model_.numBases()
        except Exception:
            expression_str = str(est)

        def _pred_new(vars_dict):
            x = np.array([[vars_dict[v] for v in variables]])
            try:
                val = est.predict(x)[0]
                return float(val) if math.isfinite(val) else float('inf')
            except Exception:
                return float('inf')

        predict_fn = _pred_new

    else:
        models = _ffx.run(X_train, y_train, X_train, y_train, list(variables))
        # Парето-фронт; выбирается модель с наименьшей ошибкой (last = most complex)
        best = min(models, key=lambda m: getattr(m, 'test_rms', float('inf')))
        expression_str = str(best)
        try:
            n_nodes = best.numBases()
        except Exception:
            pass
        preds = np.array([
            best.simulate(np.array([vd[v] for v in variables]))
            for vd, _ in train_values
        ])

        def _pred_old(vars_dict):
            x = np.array([vars_dict[v] for v in variables])
            try:
                val = best.simulate(x)
                return float(val) if math.isfinite(val) else float('inf')
            except Exception:
                return float('inf')

        predict_fn = _pred_old

    elapsed = time.time() - t0
    rmse_train = float(np.sqrt(((preds - y_train) ** 2).mean()))

    if progress:
        print(f"    [ffx] done in {elapsed:.2f}s  RMSE_train={rmse_train:.4f}",
              flush=True)

    return {
        'expression': None,
        'predict': predict_fn,
        'expression_str': expression_str,
        'history': [rmse_train],
        'elapsed_sec': elapsed,
        'n_nodes': n_nodes,
        'height': None,
    }