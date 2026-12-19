"""
Компоненты гибрида по отдельности (для сравнения при одинаковом бюджете):
  genetic_algorithm   - обычный ГА: те же операторы, потомки заменяют поколение целиком (элитизм 2);
  simulated_annealing - обычный отжиг из одной точки с тем же законом температуры и шага;
  greedy_ga           - гибрид с температурой почти 0 (потомок заменяет родителя только при улучшении).
Оба используют Budget из optimizer.py, поэтому вычисления считаются одинаково.
"""
from __future__ import annotations

import numpy as np

from optimizer import (Budget, DEFAULTS, blx_crossover, gauss_mutation, metropolis_accept,
                       optimize, tournament)


def genetic_algorithm(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    elite = params.get("elite", 2)
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    width = B.hi - B.lo
    n = int(min(p["pop_size"], max_nfe))
    pop = rng.uniform(B.lo, B.hi, size=(n, 2))
    fit = np.array([B.eval(x) for x in pop])
    rest0 = max(1, max_nfe - n)
    while B.left > 0:
        order = np.argsort(fit)
        new_pop, new_fit = [pop[k].copy() for k in order[:elite]], [fit[k] for k in order[:elite]]
        while len(new_pop) < n and B.left > 0:
            prog = (B.nfe - n) / rest0
            sigma = p["sigma_start"] * (p["sigma_end"] / p["sigma_start"]) ** prog * width
            a = pop[tournament(rng, fit, p["tournament"])]
            b = pop[tournament(rng, fit, p["tournament"])]
            child = blx_crossover(rng, a, b, p["blx_alpha"]) if rng.random() < p["p_cross"] else a.copy()
            child = B.clip(gauss_mutation(rng, child, sigma, p["p_mut"]))
            new_pop.append(child)
            new_fit.append(B.eval(child))
        if len(new_pop) < n:          # бюджет кончился посреди поколения
            break
        pop, fit = np.array(new_pop), np.array(new_fit)
    return B.result()


def simulated_annealing(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    n0 = params.get("n_init", 30)       # случайные точки для оценки T0 и выбора старта
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    width = B.hi - B.lo
    n0 = int(min(n0, max_nfe))
    pts = rng.uniform(B.lo, B.hi, size=(n0, 2))
    vals = np.array([B.eval(x) for x in pts])
    k = int(np.argmin(vals))
    x, fx = pts[k].copy(), vals[k]
    t0 = p["temp_scale"] * max(float(np.ptp(vals)), 1e-12)
    rest0 = max(1, max_nfe - n0)
    while B.left > 0:
        prog = (B.nfe - n0) / rest0
        temp = t0 * p["temp_ratio"] ** prog
        sigma = p["sigma_start"] * (p["sigma_end"] / p["sigma_start"]) ** prog * width
        y = B.clip(x + rng.normal(0.0, 1.0, 2) * sigma)
        fy = B.eval(y)
        ok, _ = metropolis_accept(rng, fy - fx, temp)
        if ok:
            x, fx = y, fy
    return B.result()


def greedy_ga(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """Контрольный вариант: та же схема «потомок против родителя», но без отжига (T ~ 0)."""
    return optimize(f, bounds, max_nfe, seed, constraints, **{**params, "temp_scale": 1e-12})
