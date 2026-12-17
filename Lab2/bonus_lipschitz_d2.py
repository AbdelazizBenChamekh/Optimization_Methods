"""
Бонус к лабораторной №2: константа Липшица через вторую производную.

Запуск:
    python bonus_lipschitz_d2.py                      # пример: x + sin(3.14159*x) на [-2, 2]
    python bonus_lipschitz_d2.py "<f(x)>" <a> <b>     # своя функция

Принцип. Для гладкой функции L = max |W'(x)| на [a, b]. Модуль непрерывной W'
на отрезке достигает максимума либо на концах, либо во внутренней точке, где
W' имеет экстремум, то есть где W''(x) = 0. Значит, достаточно проверить
конечное число точек: концы a, b и корни уравнения W''(x) = 0.

Файл лежит рядом с lab2.py и использует его функцию lipschitz_second_derivative.
"""

import sys

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

import lab2


def explain(expr, a, b, save_path=None, show=True):
    L, info = lab2.lipschitz_second_derivative(expr, a, b)
    W = lab2.make_function(expr)

    x = sp.Symbol("x")
    d1 = sp.lambdify(x, parse_expr(info["W'"], local_dict={"x": x}), "numpy")

    print(f"W(x)   = {expr}")
    first, second = info["W'"], info["W''"]
    print("W'(x)  =", first)
    print("W''(x) =", second)
    print(f"\nкандидаты на максимум |W'| на [{a}, {b}]: концы и корни W'' = 0\n")
    head = "|W'(x)|"
    print(f"{'x':>12}  {head:>12}")
    for c in info["critical"]:
        mark = "   <- максимум" if abs(c - info["argmax"]) < 1e-12 else ""
        print(f"{c:12.6f}  {abs(float(d1(c))):12.6f}{mark}")

    Lg = lab2.lipschitz_grid(W, a, b)
    print(f"\nL через 2-ю производную = {L:.6f}")
    print(f"L по сетке с запасом 1.2 = {Lg:.6f}  (завышена в {Lg / L:.2f} раза)")

    # график W'(x): видно, что максимум |W'| лежит среди выбранных кандидатов
    xs = np.linspace(a, b, 2000)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(xs, d1(xs) * np.ones_like(xs), "b-", label="W'(x)")
    ax.axhline(L, color="red", ls="--", label=f"L = {L:.4f}")
    ax.axhline(-L, color="red", ls="--")
    cx = np.array(info["critical"])
    ax.scatter(cx, [float(d1(c)) for c in cx], color="green", zorder=5,
               label="концы отрезка и нули W''")
    ax.set_xlabel("x")
    ax.set_title("Поиск max |W'| через вторую производную")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return L


if __name__ == "__main__":
    args = (sys.argv[1], float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) == 4 \
        else ("x + sin(3.14159*x)", -2.0, 2.0)
    try:
        explain(*args)
    except Exception as err:
        print("Через вторую производную L найти не удалось: W'' не определена или не вычисляется")
        print("(так бывает у функций с изломом, например |x - 1|).")
        print("В lab2.py в этом случае используется оценка по сетке без гарантии точности.")
        print(f"Техническая причина: {str(err).splitlines()[0][:80]}")
