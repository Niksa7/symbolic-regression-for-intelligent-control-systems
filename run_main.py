import os
import sys
import io
import time
import math
import argparse

import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from ais import SymbolicRegressor, load_hvac
from ais.metrics import rmse as rmse_score, r2 as r2_score

PLOT_DIR = 'results'
BAR_WIDTH = 38


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--population', type=int, default=300)
    p.add_argument('--iterations', type=int, default=150)
    p.add_argument('--max-height', type=int, default=5)
    p.add_argument('--accuracy', type=float, default=0.05)
    p.add_argument('--restarts', type=int, default=10)
    p.add_argument('--no-plots', action='store_true')
    p.add_argument('--no-lr', action='store_true', help='Не считать линейную регрессию.')
    p.add_argument('--no-refine', action='store_true', help='Без доводки констант.')
    return p.parse_args()


def print_bar(iteration, total, rmse, elapsed, best_rmse, improved):
    pct = iteration / total
    filled = int(BAR_WIDTH * pct)
    bar = '#' * filled + '-' * (BAR_WIDTH - filled)
    eta = (elapsed / iteration * (total - iteration)) if iteration > 0 else 0
    tag = ' *' if improved else '  '
    sys.stdout.write(f"\r  [{bar}] {iteration:3d}/{total}"
                     f"  RMSE={rmse:7.4f}  best={best_rmse:7.4f}"
                     f"  {elapsed:5.1f}s  ETA {eta:4.0f}s{tag}")
    sys.stdout.flush()


def run_once(args, variables, train_values, run_id, total_runs):
    print(f"\n  --- Запуск {run_id}/{total_runs} ---")
    best_rmse = [float('inf')]
    t0 = time.time()

    def callback(iteration, total, rmse):
        elapsed = time.time() - t0
        improved = rmse < best_rmse[0] * 0.97
        if improved:
            best_rmse[0] = rmse
        print_bar(iteration, total, rmse, elapsed, best_rmse[0], improved)

    regressor = SymbolicRegressor(
        population=args.population, iterations=args.iterations,
        max_height=args.max_height, accuracy=args.accuracy,
        refine_constants=not args.no_refine, seed=run_id,
    )
    result = regressor.fit(train_values, variables, on_iteration=callback)
    sys.stdout.write('\n')
    print(f"  Готово за {result.elapsed_sec:.1f}с  |  итоговый RMSE={result.rmse_after_refine:.4f}")
    return result


def compute_predictions(expr, values):
    preds, actuals = [], []
    for vd, y_true in values:
        y_pred = expr.evaluate(vd)
        if not math.isinf(y_pred) and not math.isnan(y_pred):
            preds.append(y_pred)
            actuals.append(y_true)
    return actuals, preds


def linear_regression(train_values, test_values):
    X_tr = np.array([[1.0] + [vd[k] for k in sorted(vd)] for vd, _ in train_values])
    y_tr = np.array([y for _, y in train_values])
    X_te = np.array([[1.0] + [vd[k] for k in sorted(vd)] for vd, _ in test_values])
    y_te = np.array([y for _, y in test_values])
    w, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)

    def _rmse(a, p): return math.sqrt(((a - p) ** 2).mean())
    def _r2(a, p):
        ss = ((a - a.mean()) ** 2).sum()
        return 1 - ((a - p) ** 2).sum() / ss if ss > 0 else 0.0

    return (_rmse(y_tr, X_tr @ w), _rmse(y_te, X_te @ w),
            _r2(y_tr, X_tr @ w), _r2(y_te, X_te @ w), w)


def make_plots(history_best, train_actuals, train_preds,
               test_actuals, test_preds, expression_str):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("\n  [!] matplotlib не установлен, графики пропущены.")
        return

    os.makedirs(PLOT_DIR, exist_ok=True)
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle('AIS Symbolic Regression — HVAC Heating Load', fontsize=14, fontweight='bold')
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(range(1, len(history_best) + 1), history_best,
             color='steelblue', linewidth=1.8, label='RMSE (train)')
    ax1.set_xlabel('Итерация'); ax1.set_ylabel('RMSE')
    ax1.set_title('Кривая сходимости алгоритма AIS'); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, max(2, len(history_best)))

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.scatter(train_actuals, train_preds, alpha=0.5, s=18, color='steelblue', label='Train')
    mn, mx = min(min(train_actuals), min(train_preds)), max(max(train_actuals), max(train_preds))
    ax2.plot([mn, mx], [mn, mx], 'r--', linewidth=1.2, label='Идеал')
    ax2.set_title(f'Pred vs Actual (train)\nR² = {r2_score(train_actuals, train_preds):.3f}')
    ax2.set_xlabel('Реальное Y1'); ax2.set_ylabel('Предсказанное'); ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 0])
    residuals_train = [p - a for a, p in zip(train_actuals, train_preds)]
    ax3.scatter(train_actuals, residuals_train, alpha=0.5, s=18, color='orange')
    ax3.axhline(0, color='red', linewidth=1.2, linestyle='--')
    ax3.set_title('Остатки (train)'); ax3.set_xlabel('Реальное Y1'); ax3.set_ylabel('Pred − Actual'); ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.scatter(test_actuals, test_preds, alpha=0.5, s=18, color='green', label='Test')
    mn, mx = min(min(test_actuals), min(test_preds)), max(max(test_actuals), max(test_preds))
    ax4.plot([mn, mx], [mn, mx], 'r--', linewidth=1.2, label='Идеал')
    ax4.set_title(f'Pred vs Actual (test)\nR² = {r2_score(test_actuals, test_preds):.3f}')
    ax4.set_xlabel('Реальное Y1'); ax4.set_ylabel('Предсказанное'); ax4.legend(fontsize=8); ax4.grid(True, alpha=0.3)

    ax5 = fig.add_subplot(gs[1, 2])
    residuals_test = [p - a for a, p in zip(test_actuals, test_preds)]
    ax5.hist(residuals_test, bins=20, color='green', alpha=0.7, edgecolor='white')
    ax5.axvline(0, color='red', linewidth=1.5, linestyle='--')
    ax5.set_title('Распределение остатков (test)'); ax5.set_xlabel('Остаток'); ax5.set_ylabel('Кол-во'); ax5.grid(True, alpha=0.3)

    short = expression_str if len(expression_str) <= 100 else expression_str[:97] + '...'
    fig.text(0.5, 0.01, f'Найденное выражение: {short}', ha='center', fontsize=8,
             style='italic', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    path = os.path.join(PLOT_DIR, 'hvac_results.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    print(f"\n  Графики сохранены: {path}")
    plt.close()


def main():
    args = parse_args()
    variables, train_values, test_values = load_hvac()

    print("=" * 60)
    print(f"  Датасет      : UCI Energy Efficiency (HVAC)")
    print(f"  Переменные   : {variables}")
    print(f"  Train / Test : {len(train_values)} / {len(test_values)} точек")
    print(f"  Популяция    : {args.population}")
    print(f"  Итерации     : {args.iterations}  x  {args.restarts} перезапусков")
    print(f"  Высота дерева: {args.max_height}")
    print("=" * 60)

    if not args.no_lr:
        print("\n=== Линейная регрессия ===")
        lr_rmse_tr, lr_rmse_te, lr_r2_tr, lr_r2_te, lr_w = linear_regression(train_values, test_values)
        print(f"  RMSE train={lr_rmse_tr:.4f}  RMSE test={lr_rmse_te:.4f}")
        print(f"  R²   train={lr_r2_tr:.4f}  R²   test={lr_r2_te:.4f}")
        print(f"  Коэффициенты: {lr_w}")

    best_result = None
    best_train_rmse = float('inf')
    all_final_rmse = []
    for run_id in range(1, args.restarts + 1):
        result = run_once(args, variables, train_values, run_id, args.restarts)
        all_final_rmse.append(result.rmse_after_refine)
        if result.rmse_after_refine < best_train_rmse:
            best_train_rmse = result.rmse_after_refine
            best_result = result

    expr = best_result.expression
    train_actuals, train_preds = compute_predictions(expr, train_values)
    test_actuals, test_preds = compute_predictions(expr, test_values)

    print()
    print("=" * 60)
    print("  ЛУЧШИЙ РЕЗУЛЬТАТ (AIS)")
    print("=" * 60)
    print(f"  Выражение  : {best_result.expression_str}")
    print(f"  {'Метрика':<10} {'Train':>10}  {'Test':>10}")
    print(f"  {'-'*36}")
    print(f"  {'RMSE':<10} {rmse_score(train_actuals, train_preds):>10.4f}  "
          f"{rmse_score(test_actuals, test_preds):>10.4f}")
    print(f"  {'R²':<10} {r2_score(train_actuals, train_preds):>10.4f}  "
          f"{r2_score(test_actuals, test_preds):>10.4f}")
    print(f"  Итераций:  {len(best_result.history)}")
    print(f"  RMSE по запускам: min={min(all_final_rmse):.4f}  max={max(all_final_rmse):.4f}")
    print("=" * 60)

    if not args.no_plots:
        make_plots(best_result.history, train_actuals, train_preds,
                   test_actuals, test_preds, best_result.expression_str)


if __name__ == '__main__':
    main()
