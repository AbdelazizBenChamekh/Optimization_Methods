"""Дополнительное задание к ЛР 1, вариант 2: двойственная и целочисленная задачи."""
from fractions import Fraction
from itertools import product

C = (1, 2, 3, 1)                       # W = x1 + 2x2 + 3x3 + x4 -> min
A = ((1, 2, 1, 0),
     (0, 1, 1, 1),
     (1, 0, 0, 1))
B = (7, 6, 2)
SIGNS = ("<=", "=", ">=")


def dot(a, b):
    return sum(p * q for p, q in zip(a, b))


def is_feasible(x):
    """Проверяет все три ограничения в точке x."""
    for row, sign, b in zip(A, SIGNS, B):
        left = dot(row, x)
        if (sign == "<=" and left > b) or (sign == ">=" and left < b) \
                or (sign == "=" and left != b):
            return False
    return True


def solve_integer():
    """Полный перебор. Из ограничений: x1 <= 7, x2 <= 3, x3 <= 6, x4 <= 6."""
    points = [x for x in product(range(8), range(4), range(7), range(7))
              if is_feasible(x)]
    best = min(dot(C, x) for x in points)
    return best, [x for x in points if dot(C, x) == best], len(points)


def solve_system(rows):
    """Метод Гаусса для строк [a1, a2, a3, b]; решение должно быть единственным."""
    m = [[Fraction(v) for v in row] for row in rows]
    for col in range(3):
        pivot = next((r for r in range(col, len(m)) if m[r][col] != 0), None)
        if pivot is None:
            raise ValueError("двойственное решение определяется не однозначно")
        m[col], m[pivot] = m[pivot], m[col]
        m[col] = [v / m[col][col] for v in m[col]]
        for r in range(len(m)):
            if r != col:
                m[r] = [a - m[r][col] * p for a, p in zip(m[r], m[col])]
    if any(m[r][3] != 0 for r in range(3, len(m))):
        raise ValueError("система несовместна")
    return [m[i][3] for i in range(3)]


def find_dual(x):
    """Находит y по условиям дополняющей нежёсткости."""
    rows = []
    # ограничение не активно -> соответствующий y равен нулю
    for i in range(3):
        if dot(A[i], x) != B[i]:
            rows.append([int(k == i) for k in range(3)] + [0])
    # x_j > 0 -> j-е двойственное ограничение выполняется как равенство
    for j in range(4):
        if x[j] > 0:
            rows.append([A[i][j] for i in range(3)] + [C[j]])
    return solve_system(rows)


def check_dual(y):
    """Знаки: y1 <= 0, y2 любой, y3 >= 0; ограничения: A^T y <= c."""
    columns = list(zip(*A))
    return y[0] <= 0 and y[2] >= 0 and all(dot(col, y) <= c
                                           for col, c in zip(columns, C))


def main():
    value, points, count = solve_integer()
    y = find_dual(points[0])
    dual_value = dot(B, y)
    print(f"Допустимых целочисленных точек: {count}")
    print(f"Оптимальные целочисленные точки: {points}")
    print(f"Минимум целочисленной задачи: {value}")
    print(f"Двойственная точка: ({', '.join(map(str, y))})")
    print(f"Значение двойственной задачи: {dual_value}")
    if check_dual(y) and dual_value == value:
        print("Значения совпали: решение оптимально и для непрерывной задачи")
    else:
        print("Оптимальность не подтверждена")


if __name__ == "__main__":
    main()
