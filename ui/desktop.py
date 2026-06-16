"""
python main.py
"""

import json
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from ais import SymbolicRegressor, compute_metrics
from ais.data import DATASETS, load_dataset


_POLL_MS = 80
_REDRAW_INTERVAL = 0.35
_CCPP_MAX_TRAIN = 1000


class SymbolicRegressionApp(tk.Tk):

    def __init__(self) -> None:
        super().__init__()
        self.title("Символьная регрессия — искусственная иммунная система")
        self.geometry("1080x680")
        self.minsize(960, 600)

        self._queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._running = False
        self._live_history: list[float] = []
        self._last_draw = 0.0
        self._result_payload: dict | None = None

        self._build_layout()


    def _build_layout(self) -> None:
        container = ttk.Frame(self, padding=8)
        container.pack(fill=tk.BOTH, expand=True)

        controls = ttk.Frame(container)
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        self._build_controls(controls)

        results = ttk.Frame(container)
        results.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self._build_results(results)

    def _build_controls(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Параметры алгоритма", padding=10)
        box.pack(fill=tk.Y)

        ttk.Label(box, text="Датасет").grid(row=0, column=0, sticky=tk.W, pady=3)
        self._dataset_titles = {meta['title']: name for name, meta in DATASETS.items()}
        self.var_dataset = tk.StringVar(value=next(iter(self._dataset_titles)))
        ttk.Combobox(box, textvariable=self.var_dataset, state="readonly",
                     values=list(self._dataset_titles), width=30
                     ).grid(row=0, column=1, columnspan=2, sticky=tk.EW, pady=3)

        self.var_population = tk.IntVar(value=200)
        self.var_iterations = tk.IntVar(value=150)
        self.var_max_height = tk.IntVar(value=5)
        self.var_seed = tk.IntVar(value=42)
        self._add_spin(box, 1, "Популяция", self.var_population, 20, 500, 10)
        self._add_spin(box, 2, "Итерации (макс.)", self.var_iterations, 10, 400, 10)
        self._add_spin(box, 3, "Высота дерева", self.var_max_height, 2, 7, 1)
        self._add_spin(box, 4, "Random seed", self.var_seed, 0, 9999, 1)

        ttk.Label(box, text="Доля иммигрантов").grid(row=5, column=0, sticky=tk.W, pady=3)
        self.var_immigrants = tk.DoubleVar(value=0.10)
        self.lbl_immigrants = ttk.Label(box, text="0.10", width=5)
        self.lbl_immigrants.grid(row=5, column=2, sticky=tk.E)
        ttk.Scale(box, from_=0.0, to=0.5, variable=self.var_immigrants,
                  command=lambda _v: self.lbl_immigrants.config(
                      text=f"{self.var_immigrants.get():.2f}")
                  ).grid(row=5, column=1, sticky=tk.EW, pady=3)

        self.var_refine = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Доводка констант (Нелдер–Мид)",
                        variable=self.var_refine
                        ).grid(row=6, column=0, columnspan=3, sticky=tk.W, pady=6)

        box.columnconfigure(1, weight=1)

        self.btn_run = ttk.Button(parent, text="Запустить", command=self._on_run)
        self.btn_run.pack(fill=tk.X, pady=(10, 4))

        self.progress = ttk.Progressbar(parent, mode="determinate", maximum=1.0)
        self.progress.pack(fill=tk.X, pady=2)

        self.var_status = tk.StringVar(value="Готов к запуску")
        ttk.Label(parent, textvariable=self.var_status, wraplength=240,
                  foreground="#555").pack(fill=tk.X, pady=2)

        self.btn_export = ttk.Button(parent, text="Сохранить результат (JSON)…",
                                     command=self._on_export, state=tk.DISABLED)
        self.btn_export.pack(fill=tk.X, pady=(10, 0))

    def _add_spin(self, parent: ttk.Frame, row: int, label: str,
                  var: tk.Variable, lo: int, hi: int, step: int) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=3)
        ttk.Spinbox(parent, from_=lo, to=hi, increment=step, textvariable=var,
                    width=10).grid(row=row, column=1, columnspan=2, sticky=tk.EW, pady=3)

    def _build_results(self, parent: ttk.Frame) -> None:
        self.figure = Figure(figsize=(7, 4.6), dpi=100)
        self.ax_conv = self.figure.add_subplot(2, 1, 1)
        self.ax_scatter = self.figure.add_subplot(2, 1, 2)
        self._reset_axes()
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        metrics = ttk.LabelFrame(parent, text="Метрики", padding=8)
        metrics.pack(fill=tk.X, pady=(6, 0))
        self.metric_vars = {key: tk.StringVar(value="—") for key in
                            ("rmse_train", "rmse_test", "r2_train", "r2_test",
                             "nodes", "height", "elapsed")}
        labels = [("RMSE train", "rmse_train"), ("RMSE test", "rmse_test"),
                  ("R² train", "r2_train"), ("R² test", "r2_test"),
                  ("Узлов", "nodes"), ("Высота", "height"), ("Время, с", "elapsed")]
        for col, (caption, key) in enumerate(labels):
            cell = ttk.Frame(metrics)
            cell.grid(row=0, column=col, padx=6)
            ttk.Label(cell, text=caption, foreground="#777").pack()
            ttk.Label(cell, textvariable=self.metric_vars[key],
                      font=("Segoe UI", 11, "bold")).pack()

        expr_box = ttk.LabelFrame(parent, text="Найденное выражение", padding=6)
        expr_box.pack(fill=tk.X, pady=(6, 0))
        self.txt_expr = tk.Text(expr_box, height=3, wrap=tk.WORD,
                                font=("Consolas", 9))
        self.txt_expr.pack(fill=tk.X)
        self.txt_expr.configure(state=tk.DISABLED)

    def _reset_axes(self) -> None:
        self.ax_conv.clear()
        self.ax_conv.set_title("Кривая сходимости")
        self.ax_conv.set_xlabel("Итерация")
        self.ax_conv.set_ylabel("RMSE (train)")
        self.ax_conv.grid(True, alpha=0.3)

        self.ax_scatter.clear()
        self.ax_scatter.set_title("Предсказание vs факт (test)")
        self.ax_scatter.set_xlabel("Факт")
        self.ax_scatter.set_ylabel("Предсказание")
        self.ax_scatter.grid(True, alpha=0.3)
        self.figure.tight_layout()

    def _on_run(self) -> None:
        if self._running:
            return
        try:
            params = self._collect_params()
        except (tk.TclError, ValueError):
            messagebox.showerror("Ошибка", "Проверьте корректность числовых параметров.")
            return

        self._running = True
        self._live_history = []
        self._result_payload = None
        self._last_draw = 0.0
        self.btn_run.config(state=tk.DISABLED)
        self.btn_export.config(state=tk.DISABLED)
        self.progress.config(value=0.0)
        self._reset_axes()
        self.canvas.draw_idle()
        self.var_status.set("Загрузка данных…")

        self._worker = threading.Thread(target=self._run_worker, args=(params,),
                                        daemon=True)
        self._worker.start()
        self.after(_POLL_MS, self._poll_queue)

    def _collect_params(self) -> dict:
        return {
            "dataset": self._dataset_titles[self.var_dataset.get()],
            "population": int(self.var_population.get()),
            "iterations": int(self.var_iterations.get()),
            "max_height": int(self.var_max_height.get()),
            "immigrants_share": float(self.var_immigrants.get()),
            "seed": int(self.var_seed.get()),
            "refine": bool(self.var_refine.get()),
        }

    def _run_worker(self, params: dict) -> None:
        try:
            load_kwargs = {}
            if params["dataset"] == "ccpp":
                load_kwargs = {"max_train": _CCPP_MAX_TRAIN}
            variables, train, test = load_dataset(params["dataset"], **load_kwargs)
            self._queue.put(("loaded", len(train), len(test)))

            regressor = SymbolicRegressor(
                population=params["population"], iterations=params["iterations"],
                max_height=params["max_height"], immigrants_share=params["immigrants_share"],
                refine_constants=params["refine"], seed=params["seed"],
            )

            def on_iteration(i: int, total: int, rmse: float) -> None:
                self._queue.put(("progress", i, total, rmse))

            result = regressor.fit(train, variables, on_iteration=on_iteration)

            m_train = compute_metrics(regressor.predict, train)
            m_test = compute_metrics(regressor.predict, test)
            test_actuals, test_preds = [], []
            for vd, y in test:
                p = regressor.predict(vd)
                if isinstance(p, (int, float)) and p == p and abs(p) != float("inf"):
                    test_actuals.append(float(y))
                    test_preds.append(float(p))

            payload = {
                "params": params,
                "dataset_title": DATASETS[params["dataset"]]["title"],
                "units": DATASETS[params["dataset"]]["target_units"],
                "expression": result.expression_str,
                "history": result.history,
                "metrics": {
                    "rmse_train": m_train["rmse"], "rmse_test": m_test["rmse"],
                    "r2_train": m_train["r2"], "r2_test": m_test["r2"],
                },
                "n_nodes": result.n_nodes, "height": result.height,
                "elapsed_sec": result.elapsed_sec,
                "test_actuals": test_actuals, "test_preds": test_preds,
            }
            self._queue.put(("done", payload))
        except Exception as exc:  # noqa: BLE001 — сообщаем пользователю любую ошибку
            self._queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _poll_queue(self) -> None:
        try:
            while True:
                msg = self._queue.get_nowait()
                self._handle_message(msg)
        except queue.Empty:
            pass
        if self._running:
            self.after(_POLL_MS, self._poll_queue)

    def _handle_message(self, msg: tuple) -> None:
        kind = msg[0]
        if kind == "loaded":
            _, n_train, n_test = msg
            self.var_status.set(f"Данные: {n_train} train / {n_test} test. Обучение…")
        elif kind == "progress":
            _, i, total, rmse = msg
            self._live_history.append(rmse)
            self.progress.config(value=i / total)
            self.var_status.set(f"Итерация {i}/{total}   RMSE = {rmse:.4f}")
            self._maybe_redraw_convergence()
        elif kind == "done":
            self._running = False
            self.progress.config(value=1.0)
            self._render_result(msg[1])
        elif kind == "error":
            self._running = False
            self.btn_run.config(state=tk.NORMAL)
            self.var_status.set("Ошибка при обучении")
            messagebox.showerror("Ошибка при обучении", msg[1])

    def _maybe_redraw_convergence(self) -> None:
        now = time.time()
        if now - self._last_draw < _REDRAW_INTERVAL:
            return
        self._last_draw = now
        self.ax_conv.clear()
        self.ax_conv.set_title("Кривая сходимости")
        self.ax_conv.set_xlabel("Итерация")
        self.ax_conv.set_ylabel("RMSE (train)")
        self.ax_conv.grid(True, alpha=0.3)
        self.ax_conv.plot(range(1, len(self._live_history) + 1),
                          self._live_history, color="steelblue", linewidth=1.6)
        self.canvas.draw_idle()

    def _render_result(self, payload: dict) -> None:
        self._result_payload = payload
        units = payload["units"]

        self.ax_conv.clear()
        self.ax_conv.set_title("Кривая сходимости")
        self.ax_conv.set_xlabel("Итерация")
        self.ax_conv.set_ylabel(f"RMSE (train), {units}")
        self.ax_conv.grid(True, alpha=0.3)
        history = payload["history"]
        self.ax_conv.plot(range(1, len(history) + 1), history,
                          color="steelblue", linewidth=1.6)

        self.ax_scatter.clear()
        self.ax_scatter.set_title("Предсказание vs факт (test)")
        self.ax_scatter.set_xlabel(f"Факт, {units}")
        self.ax_scatter.set_ylabel(f"Предсказание, {units}")
        self.ax_scatter.grid(True, alpha=0.3)
        actuals, preds = payload["test_actuals"], payload["test_preds"]
        if actuals:
            self.ax_scatter.scatter(actuals, preds, s=14, alpha=0.45, color="seagreen")
            lo, hi = min(min(actuals), min(preds)), max(max(actuals), max(preds))
            self.ax_scatter.plot([lo, hi], [lo, hi], "r--", linewidth=1.1)
        self.figure.tight_layout()
        self.canvas.draw_idle()

        m = payload["metrics"]
        self.metric_vars["rmse_train"].set(f"{m['rmse_train']:.3f}")
        self.metric_vars["rmse_test"].set(f"{m['rmse_test']:.3f}")
        self.metric_vars["r2_train"].set(f"{m['r2_train']:.3f}")
        self.metric_vars["r2_test"].set(f"{m['r2_test']:.3f}")
        self.metric_vars["nodes"].set(str(payload["n_nodes"]))
        self.metric_vars["height"].set(str(payload["height"]))
        self.metric_vars["elapsed"].set(f"{payload['elapsed_sec']:.1f}")

        self.txt_expr.configure(state=tk.NORMAL)
        self.txt_expr.delete("1.0", tk.END)
        self.txt_expr.insert("1.0", payload["expression"])
        self.txt_expr.configure(state=tk.DISABLED)

        self.var_status.set(
            f"Готово за {payload['elapsed_sec']:.1f} с   ·   "
            f"RMSE test = {m['rmse_test']:.3f} {units}   ·   R² test = {m['r2_test']:.3f}")
        self.btn_run.config(state=tk.NORMAL)
        self.btn_export.config(state=tk.NORMAL)


    def _on_export(self) -> None:
        if not self._result_payload:
            return
        seed = self._result_payload["params"]["seed"]
        dataset = self._result_payload["params"]["dataset"]
        path = filedialog.asksaveasfilename(
            defaultextension=".json", filetypes=[("JSON", "*.json")],
            initialfile=f"ais_{dataset}_seed{seed}.json")
        if not path:
            return
        export = {k: v for k, v in self._result_payload.items()
                  if k not in ("test_actuals", "test_preds")}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(export, f, ensure_ascii=False, indent=2)
        self.var_status.set(f"Результат сохранён: {os.path.basename(path)}")


def main() -> None:
    app = SymbolicRegressionApp()
    app.mainloop()


if __name__ == "__main__":
    main()
