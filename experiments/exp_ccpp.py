"""
  python -m experiments.exp_ccpp --smoke
  python -m experiments.exp_ccpp --max-train 1000 --restarts 5
  python -m experiments.exp_ccpp                          
"""

import os
import sys
import argparse


from experiments.shared import (load_dataset, compute_metrics, expression_predictor,
                              fit_modified_ais, task_dir, save_json, save_expression)
from ais.baselines.clonalg import fit_basic_ais
from experiments.exp1_comparison import (run_method, aggregate,
                                       wilcoxon_pvalues, make_boxplot)


def parse_args():
    p = argparse.ArgumentParser(
        description='Сравнение методов СР на датасете CCPP',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--restarts', type=int, default=10,
                   help='Число независимых прогонов на метод')
    p.add_argument('--population', type=int, default=200)
    p.add_argument('--iterations', type=int, default=100)
    p.add_argument('--max-height', type=int, default=5)
    p.add_argument('--max-train', type=int, default=None,
                   help='Максимум строк train (субвыборка для ускорения). '
                        'None = все 6697 строк')
    p.add_argument('--max-test', type=int, default=None,
                   help='Максимум строк test для оценки. None = все 2871')
    p.add_argument('--gp-population', type=int, default=500)
    p.add_argument('--gp-generations', type=int, default=50)
    p.add_argument('--skip-gplearn', action='store_true')
    p.add_argument('--skip-ml', action='store_true',
                   help='Пропустить linear_reg, poly_ridge, FFX')
    p.add_argument('--skip-ffx', action='store_true')
    p.add_argument('--smoke', action='store_true',
                   help='Быстрый прогон: restarts=2, pop=80, iters=30, '
                        'max-train=500, gp-pop=200, gp-gens=10')
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke:
        args.restarts = 2
        args.population = 80
        args.iterations = 30
        args.gp_population = 200
        args.gp_generations = 10
        if args.max_train is None:
            args.max_train = 500

    variables, train, test = load_dataset(
        'ccpp',
        max_train=args.max_train,
        max_test=args.max_test,
    )
    print(f"CCPP: train={len(train)}, test={len(test)}, vars={list(variables)}")

    out_dir = task_dir('ccpp_comparison')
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
        from ais.baselines.classical import fit_linear, fit_polynomial_ridge, fit_ffx

        results['linear_reg'], expressions['linear_reg'] = run_method(
            'linear_reg', fit_linear, train, test, variables, args.restarts,
        )
        results['poly_ridge'], expressions['poly_ridge'] = run_method(
            'poly_ridge', fit_polynomial_ridge, train, test, variables, args.restarts,
        )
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
        'dataset': 'ccpp',
        'config': vars(args),
        'n_train': len(train),
        'n_test': len(test),
        'variables': list(variables),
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
        best_idx = min(range(len(results['modified_ais'])),
                       key=lambda i: results['modified_ais'][i]['rmse_test'])
        best_run = results['modified_ais'][best_idx]
        best_expr = expressions['modified_ais'][best_idx]
        if best_expr is not None:
            save_expression(out_dir, 'best_modified_ais.pkl', best_expr)
        save_json(out_dir, 'best_modified_ais.json', {
            'seed': best_run['seed'],
            'expression': best_run['expression'],
            'rmse_test': best_run['rmse_test'],
            'r2_test': best_run['r2_test'],
            'n_nodes': best_run['n_nodes'],
        })
        print(f"\nЛучшее выражение modified_ais (seed={best_run['seed']}):")
        print(f"  {best_run['expression']}")
        print(f"  RMSE_test={best_run['rmse_test']:.4f}  R²={best_run['r2_test']:.3f}")


if __name__ == '__main__':
    main()
