"""
Рисунки и сравнение методов для отчёта. Создаёт в img/:
  surface.png, contour.png, convergence.png, boxplot.png
и в results/ таблицы запусков каждого метода.

    python demo.py --func schwefel --runs 30                 # сравнение с компонентами + рисунки
    python demo.py --func rosenbrock --runs 30 --only hybrid # один метод, без рисунков
"""
import argparse
import csv
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from components import genetic_algorithm, greedy_ga, simulated_annealing
from functions import get_function
from optimizer import optimize
from run import CountedF          # run.py остаётся таким, как в шаблоне

ROOT = Path(__file__).resolve().parent
METHODS = {"hybrid": optimize, "ga": genetic_algorithm, "sa": simulated_annealing, "greedy": greedy_ga}

def run_once(tf, seed, nfe, method=optimize):
    """Один запуск метода с внешним счётчиком вычислений (как в run.py)."""
    cf = CountedF(tf, nfe)
    kw = {"constraints": list(tf.constraints)} if tf.constraints else {}
    t0 = time.perf_counter()
    res = method(cf, list(tf.bounds), max_nfe=nfe, seed=seed, **kw)
    elapsed = time.perf_counter() - t0
    x = np.clip(np.asarray(res["x"], dtype=float), tf.lower, tf.upper)
    fx = tf(x)                                   # независимый пересчёт значения
    e = tf.error(fx)
    hist = np.asarray(res["history"], dtype=float)
    hit = np.nonzero(np.abs(hist - tf.f_star) / max(1.0, abs(tf.f_star)) <= tf.eps)[0]
    diag = res.get("diagnostics", {})
    return {"func": tf.name, "seed": seed, "x1": float(x[0]), "x2": float(x[1]), "f": fx,
            "e": e, "success": bool(e <= tf.eps and tf.is_feasible(x)), "nfe": cf.nfe,
            "time_s": elapsed, "first_success_nfe": int(hit[0]) + 1 if hit.size else 0,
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


LABELS = {"hybrid": "ГА + SA\n(гибрид)", "ga": "обычный ГА", "sa": "обычный SA",
          "greedy": "ГА без отжига\n(T≈0)"}


def grid(tf, n=401):
    x1 = np.linspace(*tf.bounds[0], n)
    x2 = np.linspace(*tf.bounds[1], n)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.array([tf(p) for p in np.column_stack((X1.ravel(), X2.ravel()))]).reshape(X1.shape)
    return X1, X2, Z


def plot_surface(tf, X1, X2, Z, out):
    fig = plt.figure(figsize=(8, 6), constrained_layout=True)
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X1, X2, Z, cmap="viridis", rcount=120, ccount=120, linewidth=0)
    ax.set(xlabel="x1", ylabel="x2", zlabel="f", title=f"Поверхность: {tf.title}")
    fig.savefig(out / "surface.png", dpi=150); plt.close(fig)


def plot_contour(tf, X1, X2, Z, res, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5), constrained_layout=True)
    traj = res["trajectory"]
    for ax, (nfe, name, pts) in zip(axes.flat, res["snapshots"]):
        cs = ax.contourf(X1, X2, Z, levels=30, cmap="viridis")
        path = np.array([p for k, p in traj if k <= nfe])
        ax.plot(path[:, 0], path[:, 1], color="white", lw=0.9, label="траектория рекорда")
        ax.scatter(pts[:, 0], pts[:, 1], s=14, color="#ffb347", edgecolor="k", lw=0.3,
                   label="особи", zorder=3)
        ax.scatter(*path[-1], marker="*", s=170, color="red", edgecolor="white", zorder=4,
                   label="лучшее на этот момент")
        for p in tf.x_star:
            ax.plot(*p, "wx", ms=8, mew=2)
        ax.set(xlim=tf.bounds[0], ylim=tf.bounds[1], xlabel="x1", ylabel="x2",
               title=f"{name}, NFE = {nfe}")
        ax.legend(loc="lower left", fontsize=7)
    fig.colorbar(cs, ax=axes.ravel().tolist(), shrink=0.8, label="f(x1, x2)")
    fig.savefig(out / "contour.png", dpi=150); plt.close(fig)


def plot_convergence(tf, res, out):
    h = np.array(res["history"], dtype=float)
    e = np.maximum((h - tf.f_star) / max(1, abs(tf.f_star)), 1e-12)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.semilogy(np.arange(1, len(e) + 1), e, lw=1.6, label="ошибка лучшего решения")
    for nfe, name in res["switches"]:
        if nfe > 0:
            ax.axvline(nfe, color="gray", ls="--", lw=1)
            ax.text(nfe, 0.97, f" {name}", rotation=90, va="top", ha="right", fontsize=8,
                    transform=ax.get_xaxis_transform(),
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.axhline(tf.eps, color="tab:red", ls=":", label="порог успеха ε = 1e-4")
    ax.set(xlabel="число вычислений f", ylabel="max(e, 1e-12)", title="Сходимость гибрида ГА + SA, seed = 1")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.savefig(out / "convergence.png", dpi=150); plt.close(fig)


def plot_box(tf, data, out, runs):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    names = list(data)
    ax.boxplot([np.log10(np.maximum([r["e"] for r in data[n]], 1e-12)) for n in names])
    ax.set_xticks(range(1, len(names) + 1), [LABELS[n] for n in names])
    ax.axhline(np.log10(tf.eps), color="tab:red", ls=":", label="порог успеха ε")
    ax.set(ylabel="lg(max(e, 1e-12))", title=f"Гибрид и компоненты, {runs} запусков, NFE = 10 000")
    ax.grid(axis="y", alpha=0.3); ax.legend()
    fig.savefig(out / "boxplot.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="schwefel")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--nfe", type=int, default=10_000)
    ap.add_argument("--only", choices=METHODS, help="запустить один метод, без сравнения и рисунков")
    a = ap.parse_args()
    tf = get_function(a.func)
    out = ROOT / "img"; out.mkdir(exist_ok=True)

    if a.only:
        rows = series(tf, METHODS[a.only], a.runs, a.nfe)
        save_csv(ROOT / "results" / f"{a.only}_{a.func}_runs.csv", rows)
        s = summarize(rows)
        print(f"{tf.title}: лучшее {s['best']:.6g} | медиана {s['median']:.6g} | худшее {s['worst']:.6g} | "
              f"доля успехов {s['success_rate']:.2f} | среднее время {s['mean_time_s']:.2f} с")
        raise SystemExit

    data, summary = {}, []
    for name, m in METHODS.items():
        rows = series(tf, m, a.runs, a.nfe)
        data[name] = rows
        save_csv(ROOT / "results" / f"{name}_{a.func}_runs.csv", rows)
        s = {"method": name, **summarize(rows)}
        s["median_first_success_nfe"] = float(np.median([r["first_success_nfe"] for r in rows
                                                         if r["success"]] or [0]))
        summary.append(s)
        print(s, flush=True)
    save_csv(ROOT / "results" / f"comparison_{a.func}.csv", summary)

    _, res = run_once(tf, 1, a.nfe, METHODS["hybrid"])      # seed 1 только для рисунков
    X1, X2, Z = grid(tf)
    plot_surface(tf, X1, X2, Z, out)
    plot_contour(tf, X1, X2, Z, res, out)
    plot_convergence(tf, res, out)
    plot_box(tf, data, out, a.runs)
    print("Рисунки сохранены в img/")
