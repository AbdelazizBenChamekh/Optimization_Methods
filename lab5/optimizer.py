"""
Гибридный метод оптимизации: генетический алгоритм + имитация отжига (ГА + SA), вариант № 2.
Автор: Бен Шамех Абделазиз, группа К3339.

Схема гибридизации - операторная: в ГА оператор замены родителя потомком заменён
критерием Метрополиса из имитации отжига с убывающей температурой.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         - np.ndarray shape (2,) - найденная точка
    f         - float - значение f(x)
    nfe       - int - число вычислений f
    history   - list[float] - лучшее значение после каждого вычисления f
    switches  - list[(int, str)] - отметки для графика сходимости
    snapshots - list[(int, str, np.ndarray)] - положения популяции
    trajectory - list[(int, np.ndarray)] - точки, в которых улучшался рекорд
    diagnostics - dict - счётчики принятых потомков (для отчёта)

Правила, которые соблюдает код:
  * ГА и отжиг написаны с нуля, только numpy; scipy.optimize и готовых метаэвристик нет;
  * functions.py не импортируется, известный минимум не используется;
  * внутри optimize нет печати и рисования;
  * все случайные числа берутся из rng = np.random.default_rng(seed);
  * каждое вычисление f идёт через Budget.eval, лишних вычислений нет.
"""
from __future__ import annotations

import math

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    pop_size=100,       # размер популяции
    tournament=3,       # размер турнира при выборе второго родителя
    p_cross=0.9,        # вероятность скрещивания
    blx_alpha=0.3,      # параметр BLX-alpha
    p_mut=0.3,          # вероятность мутации одного гена
    sigma_start=0.10,   # начальный шаг мутации, доля ширины области
    sigma_end=1e-6,     # конечный шаг мутации, доля ширины области
    temp_scale=0.05,    # T0 = temp_scale * (разброс f в начальной популяции)
    temp_ratio=1e-14,   # T_end / T0
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.trajectory = []            # (nfe, x) в моменты улучшения рекорда

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
            self.trajectory.append((self.nfe, x.copy()))
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots,
                "trajectory": self.trajectory}


# ------------------------------------------------------------- операторы ГА
def tournament(rng, fit, size):
    """Индекс победителя турнира: лучший из size случайных особей."""
    idx = rng.integers(0, len(fit), size=size)
    return int(idx[np.argmin(fit[idx])])


def blx_crossover(rng, a, b, alpha):
    """BLX-alpha: каждый ген берётся равномерно из интервала, расширенного на alpha*d."""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    d = hi - lo
    return rng.uniform(lo - alpha * d, hi + alpha * d)


def gauss_mutation(rng, x, sigma, p_mut):
    """Гауссова мутация каждого гена с вероятностью p_mut (sigma - вектор по координатам)."""
    mask = rng.random(x.size) < p_mut
    return x + mask * rng.normal(0.0, 1.0, x.size) * sigma


# ------------------------------------------------------------- оператор отжига
def metropolis_accept(rng, delta, temperature):
    """Критерий Метрополиса: улучшение принимается всегда, ухудшение - с вероятностью exp(-delta/T)."""
    if delta <= 0:
        return True, False
    z = delta / temperature
    if z > 700:                     # exp(-z) < 1e-300, случайное число не расходуем
        return False, False
    return bool(rng.random() < math.exp(-z)), True


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    width = B.hi - B.lo
    n = int(min(p["pop_size"], max_nfe))

    # начальная популяция
    pop = rng.uniform(B.lo, B.hi, size=(n, 2))
    fit = np.array([B.eval(x) for x in pop])
    spread = float(np.ptp(fit[np.isfinite(fit)])) if np.isfinite(fit).any() else 0.0
    t0 = p["temp_scale"] * max(spread, 1e-12)
    B.stage("старт: ГА + Метрополис")
    B.snap("начальная популяция", pop)

    rest0 = max(1, max_nfe - n)
    snap_at = [n + rest0 / 3, n + 2 * rest0 / 3]
    snaps_done = 0
    cooled = False
    attempts = accepted = worse_accepted = 0

    while B.left > 0:
        sweep_worse = sweep_total = 0
        for i in range(n):
            if B.left <= 0:
                break
            prog = (B.nfe - n) / rest0
            temp = t0 * p["temp_ratio"] ** prog
            sigma = p["sigma_start"] * (p["sigma_end"] / p["sigma_start"]) ** prog * width

            # родители: особь i и победитель турнира
            a = pop[i]
            b = pop[tournament(rng, fit, p["tournament"])]
            child = blx_crossover(rng, a, b, p["blx_alpha"]) if rng.random() < p["p_cross"] else a.copy()
            child = B.clip(gauss_mutation(rng, child, sigma, p["p_mut"]))

            fc = B.eval(child)
            ok, was_worse = metropolis_accept(rng, fc - fit[i], temp)
            attempts += 1
            sweep_total += 1
            if ok:
                pop[i], fit[i] = child, fc
                accepted += 1
                if was_worse:
                    worse_accepted += 1
                    sweep_worse += 1

            if snaps_done < 2 and B.nfe >= snap_at[snaps_done]:
                B.snap(f"популяция, {snaps_done + 1}/3 бюджета" if snaps_done == 0 else "популяция, 2/3 бюджета", pop)
                snaps_done += 1

        # момент, когда ухудшения почти перестают приниматься
        if not cooled and sweep_total == n and sweep_worse / n < 0.01:
            B.stage("ухудшения почти не принимаются")
            cooled = True

    B.snap("конечная популяция", pop)
    res = B.result()
    res["diagnostics"] = {"attempts": attempts, "accepted": accepted,
                          "worse_accepted": worse_accepted, "t0": t0}
    return res
