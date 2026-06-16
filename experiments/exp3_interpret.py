import argparse
import copy
import math
import os
import sys
import random
import time


from experiments.shared import (load_hvac, expression_predictor,
                             fit_modified_ais, compute_metrics,
                             task_dir, save_json, load_expression, count_nodes)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--bench-n', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--population', type=int, default=200)
    p.add_argument('--iterations', type=int, default=150)
    p.add_argument('--smoke', action='store_true')
    return p.parse_args()


def get_expression(args, variables, train):
    pkl = os.path.join(task_dir('task1_comparison'), 'best_modified_ais.pkl')
    if os.path.exists(pkl):
        try:
            expr = load_expression(pkl)
            print(f"  Загружено выражение из {pkl}")
            return expr
        except Exception as e:
            print(f"  Не удалось загрузить {pkl} ({e}); обучаю заново.")
    else:
        print("  best_modified_ais.pkl не найден — делаю одиночный fit_modified_ais.")
    iters = 30 if args.smoke else args.iterations
    pop = 80 if args.smoke else args.population
    res = fit_modified_ais(train, variables, seed=args.seed,
                           population=pop, iterations=iters)
    return res['expression']


def simplify_summary(expr):
    before = {
        'expression': str(expr),
        'n_nodes': count_nodes(expr.root),
        'height': expr.root.depth(),
    }
    expr_simpl = copy.deepcopy(expr)
    expr_simpl.reduce()
    after = {
        'expression': str(expr_simpl),
        'n_nodes': count_nodes(expr_simpl.root),
        'height': expr_simpl.root.depth(),
    }
    return before, after, expr_simpl


def permutation_importance(expr, test, variables, repeats=5, seed=0):
    predict_fn = expression_predictor(expr)
    base = compute_metrics(predict_fn, test)['rmse']
    rng = random.Random(seed)
    out = {}
    for var in variables:
        deltas = []
        col = [vd[var] for vd, _ in test]
        for _ in range(repeats):
            shuffled = col[:]
            rng.shuffle(shuffled)
            permuted = [({**vd, var: shuffled[i]}, y) for i, (vd, y) in enumerate(test)]
            rmse_perm = compute_metrics(predict_fn, permuted)['rmse']
            deltas.append(rmse_perm - base)
        out[var] = sum(deltas) / len(deltas)
    return base, out


def timing_microbenchmark(expr, test, variables, n=10000):
    predict_fn = expression_predictor(expr)
    pts = [vd for vd, _ in test]
    if not pts:
        return None
    samples = []
    block = 100
    iters = max(1, n // block)
    # Прогрев
    for vd in pts[:5]:
        predict_fn(vd)
    for i in range(iters):
        vd = pts[i % len(pts)]
        t0 = time.perf_counter()
        for _ in range(block):
            predict_fn(vd)
        t1 = time.perf_counter()
        samples.append((t1 - t0) / block)
    samples.sort()
    median = samples[len(samples) // 2]
    return {
        'n_blocks': len(samples),
        'block_size': block,
        'median_us': median * 1e6,
        'min_us': samples[0] * 1e6,
        'max_us': samples[-1] * 1e6,
    }


def make_plot(out_dir, importance):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    items = sorted(importance.items(), key=lambda kv: -kv[1])
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(labels, values, color='seagreen')
    ax.set_ylabel('Δ RMSE при перемешивании')
    ax.set_title('Permutation importance входов')
    ax.grid(True, alpha=0.3, axis='y')
    path = os.path.join(out_dir, 'importance.png')
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def main():
    args = parse_args()
    variables, train, test = load_hvac()
    out_dir = task_dir('task3_interpretability')

    expr = get_expression(args, variables, train)

    before, after, expr_simpl = simplify_summary(expr)
    with open(os.path.join(out_dir, 'simplification.txt'), 'w', encoding='utf-8') as f:
        f.write("ДО упрощения:\n")
        f.write(f"  выражение: {before['expression']}\n")
        f.write(f"  узлов: {before['n_nodes']}\n")
        f.write(f"  высота: {before['height']}\n\n")
        f.write("ПОСЛЕ Formula.reduce():\n")
        f.write(f"  выражение: {after['expression']}\n")
        f.write(f"  узлов: {after['n_nodes']}\n")
        f.write(f"  высота: {after['height']}\n")
    print(f"\nУпрощение: {before['n_nodes']} → {after['n_nodes']} узлов, "
          f"{before['height']} → {after['height']} высота")

    # Permutation importance
    base_rmse, importance = permutation_importance(expr_simpl, test, variables, seed=args.seed)
    print(f"\nPermutation importance (base RMSE={base_rmse:.4f}):")
    for k, v in sorted(importance.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: Δ={v:+.4f}")
    plot_path = make_plot(out_dir, importance)
    if plot_path:
        print(f"  PNG: {plot_path}")

    # Timing
    tm = timing_microbenchmark(expr_simpl, test, variables, n=args.bench_n)
    print(f"\nВремя одного предсказания: median={tm['median_us']:.2f} мкс "
          f"(min={tm['min_us']:.2f}, max={tm['max_us']:.2f})")
    save_json(out_dir, 'timing.json', tm)

    save_json(out_dir, 'summary.json', {
        'before': before,
        'after': after,
        'permutation_importance': importance,
        'base_rmse_test': base_rmse,
        'timing_us': tm,
    })
    print(f"\nАртефакты: {out_dir}/")


if __name__ == '__main__':
    main()
