import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

def f(x):
    return np.exp(np.sin(x))

# Линейный сплайн
#Делит отрезок [a, b] на подотрезки [x_i, x_{i+1}]
#На каждом из них строит прямую, соединяющую точки (x_i, y_i) и (x_{i+1}, y_{i+1})
#Для заданного x ищет, в каком подотрезке он находится, и вычисляет значение прямой
def linear_spline(x_nodes, y_nodes, x):
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            return (y_nodes[i + 1] - y_nodes[i]) / (x_nodes[i + 1] - x_nodes[i]) * (x - x_nodes[i]) + y_nodes[i]
    return None

# Параболический сплайн
# Параболы должны проходить через узлы:
# S_i(x_i) = y_i,\ S_i(x_{i+1}) = y_{i+1}
#  Производная должна быть непрерывна:
# S’i(x{i+1}) = S’{i+1}(x{i+1})
#  Чтобы система имела решение, вводится дополнительное условие c_0 = 0 (естественный сплайн)
#
# Далее идёт рекуррентное вычисление коэффициентов b_i, c_i:
#  Вычисляется b_i из интерполяции на участке
#  Затем из условия непрерывности производной находится следующий коэффициент c_{i+1}
def parabolic_spline(x_nodes, y_nodes):
    n = len(x_nodes)  # количество узлов
    h = np.diff(x_nodes)  # длины отрезков

    # Инициализация коэффициентов: a_i, b_i, c_i для i = 0..n-2
    a = np.copy(y_nodes[:-1])  # a_i = y_i
    c = np.zeros(n - 1)
    b = np.zeros(n - 1)

    # Дополнительное условие: c[0] = 0 (естественное)
    c[0] = 0.0

    # Рекуррентное вычисление коэффициентов
    for i in range(n - 2):
        # Из условия непрерывности производной в x_{i+1}:
        # S'_i(x_{i+1}) = S'_{i+1}(x_{i+1})
        # b_i + 2*c_i*h_i = b_{i+1}
        # Также из интерполяции на [x_{i+1}, x_{i+2}]:
        # y_{i+2} = a_{i+1} + b_{i+1}*h_{i+1} + c_{i+1}*h_{i+1}^2
        # Но a_{i+1} = y_{i+1}, и из предыдущего сегмента:
        # y_{i+1} = a_i + b_i*h_i + c_i*h_i^2 => b_i = (y_{i+1} - y_i - c_i*h_i^2)/h_i

        # Выразим b_i
        b[i] = (y_nodes[i + 1] - y_nodes[i] - c[i] * h[i] ** 2) / h[i]

        # Теперь из условия непрерывности производной:
        # b_{i+1} = b[i] + 2 * c[i] * h[i]
        b_next = b[i] + 2 * c[i] * h[i]

        # Из интерполяции на следующем отрезке:
        # y_{i+2} = y_{i+1} + b_next * h[i+1] + c[i+1] * h[i+1]^2
        # => c[i+1] = (y_{i+2} - y_{i+1} - b_next * h[i+1]) / (h[i+1]^2)
        c[i + 1] = (y_nodes[i + 2] - y_nodes[i + 1] - b_next * h[i + 1]) / (h[i + 1] ** 2)

    # Последний b вычисляем отдельно
    b[-1] = (y_nodes[-1] - y_nodes[-2] - c[-1] * h[-1] ** 2) / h[-1]

    return a, b, c

def eval_parabolic_spline(x_nodes, coeffs, x):
    a, b, c = coeffs
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            dx = x - x_nodes[i]
            return a[i] + b[i] * dx + c[i] * dx ** 2
    return None

# Кубический сплайн
def cubic_spline(x_nodes, y_nodes):
    n = len(x_nodes) - 1
    a = np.copy(y_nodes)
    h = np.diff(x_nodes)

    # Матрица для решения уравнений
    A = np.zeros((n - 1, n - 1))
    rhs = np.zeros(n - 1)

    for i in range(1, n):
        if i != n - 1:
            A[i - 1, i] = h[i]
        if i != 1:
            A[i - 1, i - 2] = h[i - 1]
        A[i - 1, i - 1] = 2 * (h[i - 1] + h[i])
        rhs[i - 1] = 3 * ((a[i + 1] - a[i]) / h[i] - (a[i] - a[i - 1]) / h[i - 1])

    c = np.zeros(n + 1)
    c[1:n] = np.linalg.solve(A, rhs)
    b = np.zeros(n)
    d = np.zeros(n)

    for i in range(n):
        b[i] = (a[i + 1] - a[i]) / h[i] - h[i] * (2 * c[i] + c[i + 1]) / 3
        d[i] = (c[i + 1] - c[i]) / (3 * h[i])

    return a[:-1], b, c[:-1], d

# Функция для вычисления значений кубического сплайна
def eval_cubic_spline(x_nodes, coeffs, x):
    a, b, c, d = coeffs
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            return (
                a[i] +
                b[i] * (x - x_nodes[i]) +
                c[i] * (x - x_nodes[i]) ** 2 +
                d[i] * (x - x_nodes[i]) ** 3
            )
    return None

# Основная часть программы
def main():
    # Интервал [a, b] длиной не менее 5
    a, b = 0, 5
    x_values = np.linspace(a, b, 1000)
    y_values = f(x_values)

    n = 25
    x_nodes = np.linspace(a, b, n)
    y_nodes = f(x_nodes)

    # Линейный сплайн
    y_linear_spline = np.array([linear_spline(x_nodes, y_nodes, x) for x in x_values])

    # Параболический сплайн
    parab_coeffs = parabolic_spline(x_nodes, y_nodes)
    y_parabolic_spline = np.array([eval_parabolic_spline(x_nodes, parab_coeffs, x) for x in x_values])

    # Кубический сплайн
    coeffs = cubic_spline(x_nodes, y_nodes)
    y_cubic_spline = np.array([eval_cubic_spline(x_nodes, coeffs, x) for x in x_values])

    # Погрешности
    linear_errors = np.abs(y_values - y_linear_spline)
    parabolic_errors = np.abs(y_values - y_parabolic_spline)
    cubic_errors = np.abs(y_values - y_cubic_spline)

    plt.figure(figsize=(14, 8))

    plt.subplot(2, 1, 1)
    plt.plot(x_values, y_linear_spline, 'b--', label='Линейный сплайн (S1(x))')
    plt.plot(x_values, y_parabolic_spline, 'm-.', label='Параболический сплайн (S2(x))')
    plt.plot(x_values, y_cubic_spline, 'g:', label='Кубический сплайн (S3(x))')
    plt.scatter(x_nodes, y_nodes, c='black', zorder=5, label='Узлы интерполяции')
    plt.title('Интерполяция функции сплайнами')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend(loc='upper right')
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(x_values, linear_errors, 'b--', label='Погрешность линейного сплайна')
    plt.plot(x_values, parabolic_errors, 'm-.', label='Погрешность параболического сплайна')
    plt.plot(x_values, cubic_errors, 'g:', label='Погрешность кубического сплайна')
    plt.title('Практические погрешности интерполяции')
    plt.xlabel('x')
    plt.ylabel('Погрешность')
    plt.legend(loc='upper right')
    plt.grid(True)

    max_linear_error = np.max(linear_errors)
    max_parabolic_error = np.max(parabolic_errors)
    max_cubic_error = np.max(cubic_errors)
    print(f"Максимальная погрешность линейного сплайна:     {max_linear_error:.5f}")
    print(f"Максимальная погрешность параболического сплайна: {max_parabolic_error:.5f}")
    print(f"Максимальная погрешность кубического сплайна:     {max_cubic_error:.5f}")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()