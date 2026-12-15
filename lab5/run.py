"""
Запуск метода на тестовой функции: аргументы, значение функции, число вычислений, время.

    python run.py --func schwefel --seed 1
    python run.py --func schwefel --runs 30                 # серия запусков со статистикой
    python run.py --func schwefel --runs 30 --method ga     # компонент: ga, sa, greedy
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from components import genetic_algorithm, simulated_annealing
from functions import get_function
from optimizer import optimize

ROOT = Path(__file__).resolve().parent


def greedy(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """Тот же ГА, но потомок заменяет родителя только при улучшении (T почти 0): проверка роли отжига."""
    return optimize(f, bounds, max_nfe, seed, constraints, **{**params, "temp_scale": 1e-12})


METHODS = {"hybrid": optimize, "ga": genetic_algorithm, "sa": simulated_annealing, "greedy": greedy}


class BudgetExceeded(BaseException):
    pass


class CountedF:
    """Внешний счётчик вычислений (так же устроен счётчик на битве)."""

    def __init__(self, tf, max_nfe):
        self.tf, self.max_nfe, self.nfe = tf, max_nfe, 0
        self.first_success = 0

    def __call__(self, x):
        self.nfe += 1
        if self.nfe > self.max_nfe:
            raise BudgetExceeded("Превышен бюджет вычислений")
        v = self.tf(x)
        if self.first_success == 0 and self.tf.error(v) <= self.tf.eps:
            self.first_success = self.nfe
        return v


def run_once(tf, seed, nfe, method=optimize):
    cf = CountedF(tf, nfe)
    kw = {"constraints": list(tf.constraints)} if tf.constraints else {}
    t0 = time.perf_counter()
    res = method(cf, list(tf.bounds), max_nfe=nfe, seed=seed, **kw)
    elapsed = time.perf_counter() - t0
    x = np.clip(np.asarray(res["x"], dtype=float), tf.lower, tf.upper)
    fx = tf(x)                                   # независимый пересчёт значения
    e = tf.error(fx)
    diag = res.get("diagnostics", {})
    return {"func": tf.name, "seed": seed, "x1": float(x[0]), "x2": float(x[1]), "f": fx,
            "e": e, "success": bool(e <= tf.eps and tf.is_feasible(x)), "nfe": cf.nfe,
            "time_s": elapsed, "first_success_nfe": cf.first_success,
            "accepted": diag.get("accepted", 0), "worse_accepted": diag.get("worse_accepted", 0)}, res


def series(tf, method, runs=30, nfe=10_000, first_seed=1):
    method(tf, list(tf.bounds), max_nfe=min(200, nfe), seed=0)     # прогрев, не учитывается
    return [run_once(tf, s, nfe, method)[0] for s in range(first_seed, first_seed + runs)]


def summarize(rows):
    f = np.array([r["f"] for r in rows])
    le = np.log10(np.maximum([r["e"] for r in rows], 1e-12))
    return {"best": f.min(), "median": float(np.median(f)), "worst": f.max(),
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "median_lg_e": float(np.median(le)),
            "iqr_lg_e": float(np.quantile(le, 0.75) - np.quantile(le, 0.25)),
            "mean_time_s": float(np.mean([r["time_s"] for r in rows])),
            "median_time_s": float(np.median([r["time_s"] for r in rows])),
            "mean_nfe": float(np.mean([r["nfe"] for r in rows]))}


def save_csv(path, rows):
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="schwefel")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nfe", type=int, default=10_000)
    ap.add_argument("--runs", type=int, default=1, help="число запусков с зёрнами seed..seed+runs-1")
    ap.add_argument("--method", choices=METHODS, default="hybrid")
    a = ap.parse_args()
    tf = get_function(a.func)
    m = METHODS[a.method]

    if a.runs == 1:
        out, _ = run_once(tf, a.seed, a.nfe, m)
        rows = [out]
    else:
        rows = series(tf, m, a.runs, a.nfe, a.seed)
    for out in rows:
        print(f"seed={out['seed']:<3} x* = ({out['x1']:.6f}, {out['x2']:.6f})  f(x*) = {out['f']:.10g}  "
              f"NFE = {out['nfe']}  время = {out['time_s']:.4f} с  {'успех' if out['success'] else ''}")
    if a.runs == 1:
        print("JSON:", json.dumps({k: out[k] for k in ("func", "seed", "x1", "x2", "f", "nfe", "time_s")},
                                  ensure_ascii=False))
    else:
        s = summarize(rows)
        save_csv(ROOT / "results" / f"{a.method}_{a.func}_runs.csv", rows)
        print(f"\n{tf.title}: f* = {tf.f_star:.10g}")
        print(f"лучшее {s['best']:.10g} | медиана {s['median']:.10g} | худшее {s['worst']:.10g}")
        print("| Лучшее f | Медиана f | Худшее f | Доля успехов | Среднее время, с | Среднее NFE |")
        print("|---|---|---|---|---|---|")
        print(f"| {s['best']:.6g} | {s['median']:.6g} | {s['worst']:.6g} | {s['success_rate']:.2f} | "
              f"{s['mean_time_s']:.4f} | {s['mean_nfe']:.0f} |")
