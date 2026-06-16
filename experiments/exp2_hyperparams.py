import argparse
import os
import sys


from experiments.shared import (load_hvac, compute_metrics, expression_predictor,
                             fit_modified_ais, task_dir, save_json,
                             DEFAULT_CFG)


SWEEPS = {
    'population': [50, 100, 200, 300],
    'iterations': [50, 100, 150, 200],
    'max_height': [3, 4, 5],
    'immigrants_share': [0.0, 0.1, 0.2],
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--smoke', action='store_true',
                   help='Быстрый прогон: меньше точек, repeats=2.')
    p.add_argument('--params', nargs='+',
                   default=list(SWEEPS.keys()),
                   help='Какие параметры свипировать.')
    return p.parse_args()


def run_sweep(param, values, base_cfg, train, test, variables, repeats):
    rows = []
    for v in values:
        cfg = dict(base_cfg)
        cfg[param] = v
        per_value = []
        for seed in range(repeats):
            res = fit_modified_ais(train, variables, seed=seed, **cfg)
            predict_fn = expression_predictor(res['expression'])
            m_test = compute_metrics(predict_fn, test)
            per_value.append({
                'seed': seed,
                'rmse_test': m_test['rmse'],
                'r2_test': m_test['r2'],
                'elapsed_sec': res['elapsed_sec'],
                'n_nodes': res['n_nodes'],
            })
        rmse_mean = sum(x['rmse_test'] for x in per_value) / len(per_value)
        time_mean = sum(x['elapsed_sec'] for x in per_value) / len(per_value)
        var = sum((x['rmse_test'] - rmse_mean) ** 2 for x in per_value) / max(1, len(per_value) - 1)
        rows.append({
            'value': v,
            'rmse_test_mean': rmse_mean,
            'rmse_test_std': var ** 0.5,
            'time_mean_sec': time_mean,
            'runs': per_value,
        })
        print(f"  {param}={v}: RMSE={rmse_mean:.4f}±{var**0.5:.4f}  t={time_mean:.1f}s")
    return rows


def make_plot(out_dir, param, rows):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    xs = [r['value'] for r in rows]
    rmse = [r['rmse_test_mean'] for r in rows]
    err = [r['rmse_test_std'] for r in rows]
    t = [r['time_mean_sec'] for r in rows]

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.errorbar(xs, rmse, yerr=err, marker='o', color='steelblue',
                 label='RMSE_test', capsize=4)
    ax1.set_xlabel(param)
    ax1.set_ylabel('RMSE_test', color='steelblue')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(xs, t, marker='s', color='darkorange', label='время, с')
    ax2.set_ylabel('время, с', color='darkorange')

    fig.suptitle(f'Чувствительность к {param}')
    path = os.path.join(out_dir, f'hyperparams_{param}.png')
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def main():
    args = parse_args()
    if args.smoke:
        args.repeats = 2
        for k in SWEEPS:
            SWEEPS[k] = SWEEPS[k][:2]

    variables, train, test = load_hvac()
    out_dir = task_dir('task2_robustness')

    base = {
        'population': DEFAULT_CFG['population'],
        'iterations': DEFAULT_CFG['iterations'] if not args.smoke else 30,
        'max_height': DEFAULT_CFG['max_height'],
        'immigrants_share': DEFAULT_CFG['immigrants_share'],
    }
    if args.smoke:
        base['population'] = 80

    sweeps_out = {}
    for param in args.params:
        if param not in SWEEPS:
            print(f"[!] неизвестный параметр {param}, пропускаю")
            continue
        print(f"\n=== sweep {param} ===")
        rows = run_sweep(param, SWEEPS[param], base, train, test, variables, args.repeats)
        sweeps_out[param] = rows
        plot = make_plot(out_dir, param, rows)
        if plot:
            print(f"  PNG: {plot}")

    json_path = save_json(out_dir, 'hyperparams.json', {
        'base': base, 'sweeps': sweeps_out,
    })
    print(f"\nJSON: {json_path}")


if __name__ == '__main__':
    main()
