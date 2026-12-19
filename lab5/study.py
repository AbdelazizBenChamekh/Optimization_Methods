"""
Самостоятельная часть: чувствительность гибрида к двум параметрам на функции Швефеля.
    python study.py
Создаёт img/sensitivity.png и results/sensitivity.csv (30 запусков на каждое значение).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import optimizer as OPT
from functions import get_function
from demo import ROOT, run_once, save_csv

GRID = {
    "pop_size": ([20, 40, 60, 100, 150], "Размер популяции"),
    "temp_scale": ([1e-12, 0.02, 0.05, 0.15, 0.5], "Масштаб начальной температуры T0 / разброс f"),
}

if __name__ == "__main__":
    tf = get_function("schwefel")
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, (name, (values, label)) in zip(axes, GRID.items()):
        rates = []
        for v in values:
            old = dict(OPT.DEFAULTS)
            OPT.DEFAULTS[name] = v
            try:
                res = [run_once(tf, s, 10_000)[0] for s in range(1, 31)]
            finally:
                OPT.DEFAULTS.clear(); OPT.DEFAULTS.update(old)
            sr = float(np.mean([r["success"] for r in res]))
            rates.append(sr)
            rows.append({"parameter": name, "value": v, "success_rate": sr,
                         "median_f": float(np.median([r["f"] for r in res])),
                         "worst_f": float(max(r["f"] for r in res))})
            print(rows[-1], flush=True)
        ax.plot(range(len(values)), rates, "o-")
        ax.set_xticks(range(len(values)), [str(v) for v in values])
        ax.set(xlabel=label, ylabel="доля успехов", ylim=(-0.05, 1.05))
        ax.grid(alpha=0.3)
    fig.savefig(ROOT / "img" / "sensitivity.png", dpi=150)
    save_csv(ROOT / "results" / "sensitivity.csv", rows)
