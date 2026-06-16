import argparse
import os
import sys


from experiments.shared import (load_hvac, compute_metrics, expression_predictor,
                             fit_modified_ais, feature_stats, add_gaussian_noise,
                             task_dir, save_json)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--sigmas', type=float, nargs='+',
                   default=[0.0, 0.05, 0.10, 0.20])
    p.add_argument('--restarts', type=int, default=5)
    p.add_argument('--population', type=int, default=200)
    p.add_argument('--iterations', type=int, default=150)
    p.add_argument('--smoke', action='store_true',
                   help='Быстрый прогон: restarts=2, iters=30, pop=80, sigmas=[0,0.1]')
    return p.parse_args()


def make_plot(out_dir, sigmas, mean_rmse, std_rmse):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(sigmas, mean_rmse, yerr=std_rmse, marker='o', capsize=4)
    ax.set_xlabel('σ (доля std признака)')
    ax.set_ylabel('RMSE_test')
    ax.set_title('Робастность к гауссову шуму на входах')
    ax.grid(True, alpha=0.3)
    path = os.path.join(out_dir, 'noise.png')
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def main():
    args = parse_args()
    if args.smoke:
        args.restarts = 2
        args.iterations = 30
        args.population = 80
        args.sigmas = [0.0, 0.1]

    variables, train, test = load_hvac()
    out_dir = task_dir('task2_robustness')

    stats = feature_stats(train)

    results = []
    for sigma in args.sigmas:
        per_sigma = []
        print(f"\n--- σ = {sigma} ---")
        for seed in range(args.restarts):
            train_noisy = add_gaussian_noise(train, sigma, stats, seed=10_000 + seed)
            res = fit_modified_ais(train_noisy, variables, seed=seed,
                                   population=args.population,
                                   iterations=args.iterations)
            predict_fn = expression_predictor(res['expression'])
            m_test = compute_metrics(predict_fn, test)
            per_sigma.append({
                'seed': seed,
                'rmse_test': m_test['rmse'],
                'r2_test': m_test['r2'],
                'expression': res['expression_str'],
            })
            print(f"  seed={seed}  RMSE_test={m_test['rmse']:.4f}  R²_test={m_test['r2']:.3f}")
        results.append({'sigma': sigma, 'runs': per_sigma})

    sigmas_x, mean_rmse, std_rmse = [], [], []
    for r in results:
        vals = [run['rmse_test'] for run in r['runs']]
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1)
        sigmas_x.append(r['sigma'])
        mean_rmse.append(m)
        std_rmse.append(var ** 0.5)
        r['rmse_test_mean'] = m
        r['rmse_test_std'] = var ** 0.5

    json_path = save_json(out_dir, 'noise.json', {
        'config': vars(args),
        'levels': results,
    })
    plot_path = make_plot(out_dir, sigmas_x, mean_rmse, std_rmse)
    print(f"\nJSON: {json_path}")
    if plot_path:
        print(f"PNG:  {plot_path}")


if __name__ == '__main__':
    main()
