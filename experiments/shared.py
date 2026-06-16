import os
import sys
import io
import json
import time


for _stream_name in ('stdout', 'stderr'):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, 'buffer'):
        try:
            setattr(sys, _stream_name,
                    io.TextIOWrapper(_stream.buffer, encoding='utf-8',
                                     errors='replace', line_buffering=True,
                                     write_through=True))
        except Exception:
            pass


_PARENT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

from ais.core.config import AISConfig
from ais.core.immune_system import ImmuneOptimizer
from ais.core.exchange import LocalExchanger
from ais.core.expression import Formula
from ais.data import (load_hvac, load_ccpp, load_dataset, DATA_DIR,  # noqa: F401
                      feature_stats, add_gaussian_noise, split_by_quantile)
from ais.metrics import compute_metrics  # noqa: F401


PROJECT_ROOT = _PARENT
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results', 'practice')


DEFAULT_CFG = {
    'population': 200,
    'iterations': 150,
    'max_height': 5,
    'accuracy': 0.05,
    'immigrants_share': 0.1,
    'parsimony_lambda': 0.01,
    'tournament_k': 3,
    'refine_constants': True,
    'patience': 25,        
    'min_delta': 1e-3,     
}



def expression_predictor(expr):
    def predict(vars_dict):
        return expr.evaluate(vars_dict)
    return predict


def count_nodes(node):
    if node is None:
        return 0
    return 1 + count_nodes(node.left) + count_nodes(node.right)



def fit_modified_ais(train_values, variables, seed,
                     population=None, iterations=None, max_height=None,
                     accuracy=None, immigrants_share=None,
                     parsimony_lambda=None, tournament_k=None,
                     refine=None, verbose=False, progress=True, callback=None):
    cfg = AISConfig()
    cfg.population_size = population if population is not None else DEFAULT_CFG['population']
    cfg.iteration_budget = iterations if iterations is not None else DEFAULT_CFG['iterations']
    cfg.exchange_interval = 999999
    cfg.max_depth = max_height if max_height is not None else DEFAULT_CFG['max_height']
    cfg.immigrants_share = (
        immigrants_share if immigrants_share is not None else DEFAULT_CFG['immigrants_share']
    )
    cfg.parsimony_lambda = (
        parsimony_lambda if parsimony_lambda is not None else DEFAULT_CFG['parsimony_lambda']
    )
    cfg.tournament_k = (
        tournament_k if tournament_k is not None else DEFAULT_CFG['tournament_k']
    )
    do_refine = refine if refine is not None else DEFAULT_CFG['refine_constants']

    def gen():
        return [Formula.random_tree(cfg.max_depth, variables) for _ in range(5)]

    exchanger = LocalExchanger(gen)
    history = []
    t0 = time.time()
    if progress:
        print(f"    [seed={seed}] start: pop={cfg.population_size}, "
              f"iters={cfg.iteration_budget}, h={cfg.max_depth}, "
              f"refine={do_refine}, n_train={len(train_values)}", flush=True)

    last_print_t = [t0]
    last_print_i = [0]

    def progress_cb(i, total, err):
        if callback is not None:
            callback(i, total, err)
        if progress:
            now = time.time()
            if (i == 1 or i % 5 == 0 or i == total or now - last_print_t[0] >= 5.0):
                di = i - last_print_i[0]
                dt = now - last_print_t[0]
                rate = (dt / di) if di > 0 else 0.0
                print(f"    [seed={seed}] iter {i:3d}/{total}  RMSE={err:.4f}  "
                      f"t={now - t0:.1f}s  ({rate:.2f}s/iter)", flush=True)
                last_print_t[0] = now
                last_print_i[0] = i

    system = ImmuneOptimizer(train_values, variables, exchanger, cfg, seed=seed)
    acc = accuracy if accuracy is not None else DEFAULT_CFG['accuracy']
    expr = system.optimize(accuracy=acc, history=history,
                        callback=progress_cb if (progress or callback is not None) else None,
                        patience=DEFAULT_CFG['patience'], min_delta=DEFAULT_CFG['min_delta'])

    rmse_before = history[-1] if history else float('inf')
    rmse_after = rmse_before
    n_consts = 0
    if do_refine:
        try:
            t_refine = time.time()
            from ais.refine import refine_constants
            expr, rmse_after, n_consts = refine_constants(expr, train_values)
            if progress:
                print(f"    [seed={seed}] refine: {n_consts} const, "
                      f"RMSE {rmse_before:.4f} → {rmse_after:.4f}, "
                      f"t={time.time() - t_refine:.1f}s", flush=True)
        except Exception as e:
            if verbose or progress:
                print(f"    [seed={seed}] [refine_constants пропущена: {e}]", flush=True)
            rmse_after = rmse_before

    elapsed = time.time() - t0
    result = {
        'expression': expr,
        'expression_str': str(expr),
        'history': history,
        'elapsed_sec': elapsed,
        'n_nodes': count_nodes(expr.root),
        'height': expr.root.depth(),
        'rmse_before_refine': rmse_before,
        'rmse_after_refine': rmse_after,
        'refine_n_consts': n_consts,
    }
    if verbose:
        delta = ''
        if do_refine and rmse_after < rmse_before:
            delta = f" (refine: {rmse_before:.4f} → {rmse_after:.4f})"
        print(f"  seed={seed} RMSE={rmse_after:.4f} t={elapsed:.1f}s{delta} "
              f"expr={result['expression_str']}")
    return result


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def task_dir(task_name):
    return ensure_dir(os.path.join(RESULTS_DIR, task_name))


def save_json(out_dir, name, payload):
    path = os.path.join(out_dir, name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)
    return path


def _json_default(obj):
    return str(obj)


def save_expression(out_dir, name, expr):
    import pickle
    path = os.path.join(out_dir, name)
    with open(path, 'wb') as f:
        pickle.dump(expr, f)
    return path


def load_expression(path):
    import pickle
    with open(path, 'rb') as f:
        return pickle.load(f)
