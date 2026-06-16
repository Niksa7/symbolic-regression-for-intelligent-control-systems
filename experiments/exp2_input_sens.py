import argparse
import math
import os
import sys


from experiments.shared import (load_hvac, fit_modified_ais, expression_predictor,
                             feature_stats, task_dir, save_json,
                             load_expression)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--eps', type=float, default=0.01,
                   help='Шаг как доля std_j.')
    p.add_argument('--seed', type=int, default=0,
                   help='Только если pkl нет — для одиночного прогона.')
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


def numerical_sensitivity(expr, test, variables, stats, eps=0.01):
    predict = expression_predictor(expr)

    base_preds = []
    for vd, _ in test:
        p = predict(vd)
        if isinstance(p, (int, float)) and math.isfinite(p):
            base_preds.append(p)
        else:
            base_preds.append(None)

    valid_idx = [i for i, p in enumerate(base_preds) if p is not None]
    if not valid_idx:
        return {v: float('nan') for v in variables}

    valid_preds = [base_preds[i] for i in valid_idx]
    mean_p = sum(valid_preds) / len(valid_preds)
    var_p = sum((p - mean_p) ** 2 for p in valid_preds) / max(1, len(valid_preds) - 1)
    std_p = math.sqrt(var_p) if var_p > 0 else 1.0

    out = {}
    for var in variables:
        std_j = stats.get(var, (0.0, 1.0))[1]
        if std_j == 0:
            out[var] = 0.0
            continue
        h = eps * std_j
        diffs = []
        for i in valid_idx:
            vd, _ = test[i]
            vd_pert = dict(vd)
            vd_pert[var] = vd[var] + h
            p_pert = predict(vd_pert)
            if isinstance(p_pert, (int, float)) and math.isfinite(p_pert):
                diffs.append((p_pert - base_preds[i]) / h)
        if not diffs:
            out[var] = float('nan')
            continue
        rms = math.sqrt(sum(d * d for d in diffs) / len(diffs))
        out[var] = rms * std_j / std_p
    return out


def make_plot(out_dir, sens):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    items = sorted(sens.items(), key=lambda kv: -kv[1] if kv[1] == kv[1] else 0)
    labels = [k for k, _ in items]
    values = [v if v == v else 0.0 for _, v in items]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(labels, values, color='steelblue')
    ax.set_ylabel('нормированная чувствительность')
    ax.set_title('Чувствительность модели по входам')
    ax.grid(True, alpha=0.3, axis='y')
    path = os.path.join(out_dir, 'input_sens.png')
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def main():
    args = parse_args()
    variables, train, test = load_hvac()
    out_dir = task_dir('task2_robustness')

    expr = get_expression(args, variables, train)
    stats = feature_stats(train)
    sens = numerical_sensitivity(expr, test, variables, stats, eps=args.eps)

    print("\nЧувствительность по входам:")
    for k in variables:
        print(f"  {k}: {sens[k]:.4f}")

    save_json(out_dir, 'input_sens.json', {
        'expression': str(expr),
        'eps': args.eps,
        'sensitivity': sens,
    })
    plot = make_plot(out_dir, sens)
    if plot:
        print(f"PNG: {plot}")


if __name__ == '__main__':
    main()
