import argparse
import os
import sys
import random


from experiments.shared import (load_hvac, compute_metrics, expression_predictor,
                             fit_modified_ais, split_by_quantile,
                             task_dir, save_json)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--features', nargs='+', default=['x1', 'x4'])
    p.add_argument('--quantile', type=float, default=0.8)
    p.add_argument('--population', type=int, default=200)
    p.add_argument('--iterations', type=int, default=150)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--smoke', action='store_true')
    return p.parse_args()


def make_plot(out_dir, table):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    features = [row['feature'] for row in table]
    in_rmse = [row['in_dist']['rmse'] for row in table]
    sh_rmse = [row['shifted']['rmse'] for row in table]
    x = range(len(features))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar([i - width / 2 for i in x], in_rmse, width, label='in-distribution')
    ax.bar([i + width / 2 for i in x], sh_rmse, width, label='shifted')
    ax.set_xticks(list(x))
    ax.set_xticklabels(features)
    ax.set_ylabel('RMSE')
    ax.set_title('Сдвиг распределения по признакам (in-dist vs shifted)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    path = os.path.join(out_dir, 'shift.png')
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def main():
    args = parse_args()
    if args.smoke:
        args.iterations = 30
        args.population = 80

    variables, train_full, test_full = load_hvac()
    all_values = train_full + test_full

    out_dir = task_dir('task2_robustness')
    table = []
    for feature in args.features:
        if feature not in variables:
            print(f"[!] {feature} нет в {variables}, пропускаю.")
            continue
        low, high = split_by_quantile(all_values, feature, args.quantile)

        rng = random.Random(123)
        low_shuffled = low[:]
        rng.shuffle(low_shuffled)
        cut = int(len(low_shuffled) * 0.85)
        train = low_shuffled[:cut]
        in_dist_test = low_shuffled[cut:]
        shifted_test = high

        print(f"\n--- {feature}: train={len(train)} in-dist={len(in_dist_test)} shifted={len(shifted_test)} ---")
        res = fit_modified_ais(train, variables, seed=args.seed,
                               population=args.population, iterations=args.iterations)
        predict_fn = expression_predictor(res['expression'])
        m_in = compute_metrics(predict_fn, in_dist_test)
        m_sh = compute_metrics(predict_fn, shifted_test)
        print(f"  in-dist:  RMSE={m_in['rmse']:.4f}  R²={m_in['r2']:.3f}")
        print(f"  shifted:  RMSE={m_sh['rmse']:.4f}  R²={m_sh['r2']:.3f}")
        print(f"  expr: {res['expression_str']}")
        table.append({
            'feature': feature,
            'split_sizes': {
                'train': len(train),
                'in_dist': len(in_dist_test),
                'shifted': len(shifted_test),
            },
            'expression': res['expression_str'],
            'in_dist': m_in,
            'shifted': m_sh,
        })

    json_path = save_json(out_dir, 'shift.json', {
        'config': vars(args),
        'results': table,
    })
    plot_path = make_plot(out_dir, table)
    print(f"\nJSON: {json_path}")
    if plot_path:
        print(f"PNG:  {plot_path}")


if __name__ == '__main__':
    main()
