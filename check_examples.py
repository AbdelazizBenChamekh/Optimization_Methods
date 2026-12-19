"""
Пересчёт ручных примеров 1 из методических указаний (самостоятельная работа, EXERCISES.md, раздел 1)
и чисел, на которые опираются ответы на вопросы для самопроверки (раздел 2).

    python check_examples.py
"""
import math
from math import exp, gamma, pi, sin

import numpy as np

np.set_printoptions(precision=6, suppress=True)


def head(s):
    print(f"\n== {s}")


head("1.1 ГА")
f = np.array([(x - 11) ** 2 for x in (5, 12, 3, 9)], float)
phi = 1 / (1 + f)
print("f", f, "phi", phi, "рулетка", phi / phi.sum(), "ранговая", np.array([2, 4, 1, 3]) / 10)
print("1101 =", int("1101", 2), (13 - 11) ** 2, "| 1000 =", int("1000", 2), (8 - 11) ** 2, "| 1011 =", int("1011", 2))
a, b = np.array([1, 2.]), np.array([3, 1.])
print("арифметическое", 0.25 * a + 0.75 * b, "BLX-0.3", np.minimum(a, b) - 0.3 * abs(a - b), np.maximum(a, b) + 0.3 * abs(a - b))
print("p ~ f (так выбирать нельзя):", f / f.sum())
for s in (1, 2, 3):
    print("турнир s =", s, ": лучшая из 4 попадает", 1 - (1 - 1 / 4) ** s, ", из 100:", 1 - (1 - 1 / 100) ** s)

head("1.2 SA")
for T in (10, 1, 0.1):
    print("T =", T, [f"{exp(-d / T):.3g}" for d in (1, 5)])
print("геометрическое", 10 * 0.95 ** 10, 10 * 0.95 ** 50, "больцмановское", 10 / math.log(11), 10 / math.log(1001))

head("1.3 Поиск с запретами")
ft = [5, 3, 4, 6, 2, 1, 3, 7, 4, 0, 6]


def tabu(x, tenure, steps):
    tl, path, best = {}, [x], x
    for t in range(steps):
        nb = [y for y in (x - 1, x + 1) if 0 <= y <= 10 and tl.get(y, -1) < t]
        if not nb:
            path.append("нет разрешённых соседей")
            break
        y = min(nb, key=lambda z: ft[z])
        tl[x] = t + tenure
        x = y
        path.append(x)
        best = x if ft[x] < ft[best] else best
    return path, best, ft[best]


for ten in (0, 1, 3):
    print("срок", ten, tabu(0, ten, 14))

head("1.4 ACO")
d, tau = np.array([2, 4, 5.]), np.array([1, 2, 1.])
w = tau * (1 / d) ** 2
print("p", w / w.sum(), "обновление AB", 0.5 * 1 + 10 / 12, "при alpha=0", (1 / d) ** 2 / ((1 / d) ** 2).sum())
k, q = 30, 0.1
wl = np.exp(-(np.arange(k)) ** 2 / (2 * q * q * k * k))
p = wl / wl.sum()
print("ACO_R", p[[0, 1, 2, 4, 9]], "пять лучших", p[:5].sum())

head("1.5 ABC")
fv = np.array([0.5, 2, 10, -1])
fit = np.array([1 / (1 + t) if t >= 0 else 1 + abs(t) for t in fv])
print("v =", 1 + (-0.5) * (1 - 3), "fit", fit, "p", fit / fit.sum())

head("1.6 Bees")
print(2 * 10 + 3 * 4 + 15, 10000 // 47)

head("1.7 PSO")
x, v, pb, g = np.array([2, 1.]), np.array([.5, -.5]), np.array([1.5, 1]), np.array([0, 0.])
r1, r2 = np.array([.4, .8]), np.array([.6, .2])
vn = 0.7 * v + 1.5 * r1 * (pb - x) + 1.5 * r2 * (g - x)
print("v", vn, "x", x + vn)
print("устойчивость x_{t+1} = (1+w-phi) x_t - w x_{t-1}, phi = c1 = c2:")
for w_, c in ((0.7, 1.5), (0.7, 3.0), (0.7, 3.5), (1.1, 1.5)):
    M = np.array([[1 + w_ - c, -w_], [1, 0]])
    print("  w", w_, "c", c, "спектральный радиус", round(max(abs(np.linalg.eigvals(M))), 3))

head("1.8 DE")
vm = np.array([1, 1.]) + 0.5 * (np.array([3, 0.]) - np.array([2, 2.]))
xi = np.array([0, 0.5])
print("мутант", vm)
for r, jr in (((0.3, 0.95), 1), ((0.95, 0.95), 0), ((0.95, 0.95), None)):
    print(r, "j_rand", jr, np.array([vm[j] if (r[j] < 0.9 or j == jr) else xi[j] for j in range(2)]))

head("1.9 Леви")
beta = 1.5
su = (gamma(1 + beta) * sin(pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
rng = np.random.default_rng(2026)
n = 100_000
Lv = rng.normal(0, su, n) / np.abs(rng.normal(0, 1, n)) ** (1 / beta)
Gs = rng.normal(0, 1, n)
print("sigma_u", su)
print("Леви:", np.mean(abs(Lv) > 3), np.quantile(abs(Lv), .99), "| Гаусс:", np.mean(abs(Gs) > 3), np.quantile(abs(Gs), .99))

head("1.10 Острова")
print(3 * 30, 10000 // 90, 10000 // 90 // 10)

head("1.11 Нелдер–Мид")
fn = lambda p: p[0] ** 2 + 2 * p[1] ** 2
S = [np.array(s, float) for s in ((1, 1), (2, 1), (1, 2))]
c = (S[0] + S[1]) / 2
xr = c + (c - S[2])
print([fn(s) for s in S], c, xr, fn(xr), "растяжение", c + 2 * (c - S[2]), fn(c + 2 * (c - S[2])),
      "внешнее сжатие", c + .5 * (xr - c), fn(c + .5 * (xr - c)))
print("вырожденный симплекс на y = 0, минимум в y = 1:")
fd = lambda p: p[0] ** 2 + (p[1] - 1) ** 2
S = [np.array(s, float) for s in ((0, 0), (1, 0), (2, 0))]
for _ in range(6):
    S.sort(key=fd)
    c = (S[0] + S[1]) / 2
    xr = c + (c - S[2])
    xe = c + 2 * (c - S[2])
    if fd(xr) < fd(S[0]):
        S[2] = xe if fd(xe) < fd(xr) else xr
    elif fd(xr) < fd(S[1]):
        S[2] = xr
    else:
        S[2] = c + 0.5 * (S[2] - c)
print("  y-координаты вершин:", [float(s[1]) for s in S])

head("1.12 Метод ломаных")
g = lambda x: math.sin(x) + math.sin(10 * x / 3)
Lc = 6.0
pts = [(2.7, g(2.7)), (7.5, g(7.5))]
for it in range(1, 7):
    pts.sort()
    rec = min(p[1] for p in pts)
    best = None
    for (x0, g0), (x1, g1) in zip(pts, pts[1:]):
        xh = (x0 + x1) / 2 - (g1 - g0) / (2 * Lc)
        gh = (g0 + g1) / 2 - Lc * (x1 - x0) / 2
        if best is None or gh < best[1]:
            best = (xh, gh)
    print(it, round(best[0], 4), round(best[1], 3), "рекорд до итерации", round(rec, 4))
    pts.append((best[0], g(best[0])))

head("1.13 Лагранж и штраф")
print(np.linalg.solve(np.array([[2, 0, 1], [0, 2, 1], [1, 1, 0.]]), np.array([0, 0, 1.])))
for mu in (1, 10, 1000, 1e6):
    t = mu / (1 + 2 * mu)
    print("mu", mu, "x =", t, "число обусловленности", 1 + 2 * mu)

head("1.14 Стыблинского–Танга")
h = lambda t: 0.5 * (t ** 4 - 16 * t ** 2 + 5 * t)
print([h(t) for t in range(-5, 6)], 11 * 11, 2 * 11)

head("1.15 Градиент Розенброка")
rb = lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
x0 = np.array([-1.2, 1.])
print("аналитический", np.array([-400 * x0[0] * (x0[1] - x0[0] ** 2) - 2 * (1 - x0[0]), 200 * (x0[1] - x0[0] ** 2)]))
print("численный", np.array([(rb(x0 + 1e-6 * e) - rb(x0 - 1e-6 * e)) / 2e-6 for e in np.eye(2)]))
