"""
python -m experiments.exp1_comparison
"""
import os
import sys
import argparse


from experiments.shared import (load_hvac, compute_metrics, expression_predictor,
                             fit_modified_ais, task_dir, save_json,
                             save_expression)
from ais.baselines.clonalg import fit_basic_ais


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--restarts', type=int, default=10)
    p.add_argument('--population', type=int, default=200)
    p.add_argument('--iterations', type=int, default=100)
    p.add_argument('--max-height', type=int, default=5)
    p.add_argument('--gp-population', type=int, default=500,
                   help='Размер популяции gplearn (default: 500)')
    p.add_argument('--gp-generations', type=int, default=15,
                   help='Число поколений gplearn (default: 15)')
    p.add_argument('--smoke', action='store_true',
                   help='Быстрый прогон: restarts=2, iters=30, pop=80, gp-pop=100')
    p.add_argument('--skip-gplearn', action='store_true',
                   help='Не запускать gplearn (если он не установлен).')
    p.add_argument('--skip-ml', action='store_true',
                   help='Пропустить все ML-базелайны (poly_ridge, ITEA, FFX).')
    p.add_argument('--skip-itea', action='store_true',
                   help='Пропустить ITEA (если пакет не установлен).')
    p.add_argument('--skip-ffx', action='store_true',
                   help='Пропустить FFX (если пакет не установлен).')
    p.add_argument('--itea-popsize', type=int, default=100,
                   help='Размер популяции ITEA (default: 100).')
    p.add_argument('--itea-gens', type=int, default=100,
                   help='Число поколений ITEA (default: 100).')
    return p.parse_args()


def run_method(name, fit_fn, train, test, variables, restarts, **fit_kwargs):

    runs = []
    expressions = []
    print(f"\n=== {name} ({restarts} перезапусков) ===", flush=True)
    for seed in range(restarts):
        print(f"  --- restart {seed + 1}/{restarts} (seed={seed}) ---", flush=True)
        res = fit_fn(train, variables, seed=seed, **fit_kwargs)
        if 'predict' in res and res['predict'] is not None:
            predict_fn = res['predict']
        else:
            predict_fn = expression_predictor(res['expression'])
        m_train = compute_metrics(predict_fn, train)
        m_test = compute_metrics(predict_fn, test)
        runs.append({
            'seed': seed,
            'rmse_train': m_train['rmse'],
            'rmse_test': m_test['rmse'],
            'r2_train': m_train['r2'],
            'r2_test': m_test['r2'],
            'n_nodes': res['n_nodes'],
            'height': res['height'],
            'elapsed_sec': res['elapsed_sec'],
            'expression': res['expression_str'],
        })
        expressions.append(res.get('expression'))  # None для gplearn
        print(f"  seed={seed:2d}  RMSE_test={m_test['rmse']:7.4f}  "
              f"R²_test={m_test['r2']:6.3f}  nodes={res['n_nodes']}  "
              f"t={res['elapsed_sec']:.1f}s")
    return runs, expressions


def aggregate(runs):
    keys = ['rmse_train', 'rmse_test', 'r2_train', 'r2_test', 'n_nodes', 'elapsed_sec']
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if r[k] is not None]
        if not vals:
            out[k + '_mean'] = None
            out[k + '_std'] = None
            continue
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)
        out[k + '_mean'] = m
        out[k + '_std'] = var ** 0.5
    return out


def wilcoxon_pvalues(results_by_method, key='rmse_test'):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return {'note': 'scipy не установлен — тест Уилкоксона пропущен'}
    methods = list(results_by_method.keys())
    out = {}
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            xa = [r[key] for r in results_by_method[a]]
            xb = [r[key] for r in results_by_method[b]]
            n = min(len(xa), len(xb))
            try:
                stat, p = wilcoxon(xa[:n], xb[:n])
                out[f"{a}_vs_{b}"] = {'statistic': float(stat), 'p_value': float(p)}
            except Exception as e:
                out[f"{a}_vs_{b}"] = {'error': str(e)}
    return out


def make_boxplot(out_dir, results_by_method, key='rmse_test'):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [!] matplotlib не установлен, boxplot пропущен.")
        return None

    labels = list(results_by_method.keys())
    data = [[r[key] for r in results_by_method[m]] for m in labels]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data, labels=labels, showmeans=True)
    ax.set_ylabel(key)
    ax.set_title(f'Сравнение методов по {key} (n={len(data[0])})')
    ax.grid(True, alpha=0.3, axis='y')
    path = os.path.join(out_dir, 'boxplot.png')
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def main():
    args = parse_args()
    if args.smoke:
        args.restarts = 2
        args.population = 80
        args.iterations = 30
        args.gp_population = 100
        args.gp_generations = 3
        args.itea_popsize = 30
        args.itea_gens = 5

    variables, train, test = load_hvac()
    out_dir = task_dir('task1_comparison')

    results = {}       
    expressions = {}   

    results['modified_ais'], expressions['modified_ais'] = run_method(
        'modified_ais', fit_modified_ais, train, test, variables, args.restarts,
        population=args.population, iterations=args.iterations,
        max_height=args.max_height,
    )

    results['basic_ais'], expressions['basic_ais'] = run_method(
        'basic_ais', fit_basic_ais, train, test, variables, args.restarts,
        population=args.population, iterations=args.iterations,
        max_height=args.max_height,
    )

    if not args.skip_ml:
        from ais.baselines.classical import (fit_linear, fit_polynomial_ridge,
                                           fit_itea, fit_ffx)

        results['linear_reg'], expressions['linear_reg'] = run_method(
            'linear_reg', fit_linear, train, test, variables, args.restarts,
        )

        results['poly_ridge'], expressions['poly_ridge'] = run_method(
            'poly_ridge', fit_polynomial_ridge, train, test, variables, args.restarts,
        )

        if not args.skip_itea:
            try:
                results['itea'], expressions['itea'] = run_method(
                    'itea', fit_itea, train, test, variables, args.restarts,
                    popsize=args.itea_popsize, gens=args.itea_gens,
                )
            except (ImportError, Exception) as e:
                print(f"\n[!] ITEA пропущен: {e}")

        if not args.skip_ffx:
            try:
                results['ffx'], expressions['ffx'] = run_method(
                    'ffx', fit_ffx, train, test, variables, args.restarts,
                )
            except (ImportError, Exception) as e:
                print(f"\n[!] FFX пропущен: {e}")

    if not args.skip_gplearn:
        try:
            from ais.baselines.gp import fit_gplearn
            results['gplearn'], expressions['gplearn'] = run_method(
                'gplearn', fit_gplearn, train, test, variables, args.restarts,
                population_size=args.gp_population,
                generations=args.gp_generations,
                max_height=args.max_height,
            )
        except ImportError as e:
            print(f"\n[!] gplearn недоступен ({e}); раздел пропущен.")


    payload = {
        'config': vars(args),
        'methods': {m: {'runs': runs, 'aggregate': aggregate(runs)}
                    for m, runs in results.items()},
        'wilcoxon_rmse_test': wilcoxon_pvalues(results),
    }
    json_path = save_json(out_dir, 'results.json', payload)
    print(f"\nСохранено: {json_path}")

    def _fmt_nodes(mean, std):
        if mean is None:
            return f"{'N/A':>11}"
        return f"{mean:>5.1f} ± {std:>3.1f}"

    print(f"\n{'Метод':<16} {'RMSE_test':>16} {'R²_test':>14} {'узлов':>11} {'время, с':>12}")
    print('-' * 75)
    for m, runs in results.items():
        agg = aggregate(runs)
        print(f"{m:<16} "
              f"{agg['rmse_test_mean']:>8.4f} ± {agg['rmse_test_std']:>5.4f}  "
              f"{agg['r2_test_mean']:>6.3f} ± {agg['r2_test_std']:>4.3f}  "
              f"{_fmt_nodes(agg['n_nodes_mean'], agg['n_nodes_std'])}  "
              f"{agg['elapsed_sec_mean']:>5.1f} ± {agg['elapsed_sec_std']:>4.1f}")

    boxplot = make_boxplot(out_dir, results)
    if boxplot:
        print(f"Boxplot: {boxplot}")

    if 'modified_ais' in results:
        best_run_idx = min(range(len(results['modified_ais'])),
                           key=lambda i: results['modified_ais'][i]['rmse_test'])
        best_run = results['modified_ais'][best_run_idx]
        best_expr = expressions['modified_ais'][best_run_idx]
        if best_expr is not None:
            save_expression(out_dir, 'best_modified_ais.pkl', best_expr)
        save_json(out_dir, 'best_modified_ais.json', {
            'seed': best_run['seed'],
            'expression': best_run['expression'],
            'rmse_test': best_run['rmse_test'],
            'r2_test': best_run['r2_test'],
            'n_nodes': best_run['n_nodes'],
            'height': best_run['height'],
        })
        print(f"\nЛучшее выражение (seed={best_run['seed']}) сохранено в {out_dir}/")


if __name__ == '__main__':
    main()
