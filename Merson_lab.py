import numpy as np
import matplotlib.pyplot as plt

# 1. правая часть уравнения x' = f(t, x)
def f(t, x):
    return -x + (t + 1) * np.exp(-2 * t)


# 2. аналитическое решение - вбиваем посчитанное
def x_exact(t):
    return 2 * np.exp(-t) - (t + 2) * np.exp(-2 * t)

# Начальные условия
t0 = 0.0
x0 = 0.0
t_end = 1.0


# 3. МЕТОД МЕРСОНА — ОДИН ШАГ
def merson_step(t, x, h):
    """
    Один шаг метода Мерсона.
    Возвращает: x_new, delta (оценка локальной погрешности)
    """
    k1 = (h / 3) * f(t, x)
    k2 = (h / 3) * f(t + h / 3, x + k1)
    k3 = (h / 3) * f(t + h / 3, x + 0.5 * k1 + 0.5 * k2)
    k4 = (h / 3) * f(t + h / 2, x + (3/8) * k1 + (3/8) * k3)
    k5 = (h / 3) * f(t + h, x + (3/2) * k1 - (3/2) * k3 + 6 * k4)

    # Приближённое решение (4-й порядок)
    x_new = x + 0.5 * (k1 + 4 * k4 + k5)

    # Оценка локальной погрешности
    delta = k1 - (9/2) * k3 + 4 * k4 - (1/2) * k5

    return x_new, delta


# 4. ЧИСЛЕННОЕ РЕШЕНИЕ С ПОСТОЯННЫМ ШАГОМ
def merson_const_step(t0, x0, t_end, h):
    """Метод Мерсона с постоянным шагом h."""
    t_values = [t0]
    x_values = [x0]
    t = t0
    x = x0

    while t < t_end - 1e-12:
        if t + h > t_end:
            h = t_end - t  # последний шаг подгоняем
        x, _ = merson_step(t, x, h)
        t += h
        t_values.append(t)
        x_values.append(x)

    return np.array(t_values), np.array(x_values)


# 5. ЧИСЛЕННОЕ РЕШЕНИЕ С ПЕРЕМЕННЫМ ШАГОМ (контроль точности)
def merson_variable_step(t0, x0, t_end, h0, epsilon):
    """
    Метод Мерсона с контролем точности на шаге.
    h0  — начальный шаг
    epsilon — желаемая точность
    Правила:
      (5/32)*eps < delta < 5*eps  → принимаем шаг, переходим к следующему
      delta > 5*eps               → h := h/2, повторяем шаг
      delta < (5/32)*eps          → принимаем шаг, h := h*2
    """
    t_values = [t0]
    x_values = [x0]
    t = t0
    x = x0
    h = h0

    while t < t_end - 1e-12:
        if t + h > t_end:
            h = t_end - t

        x_new, delta = merson_step(t, x, h)
        delta_abs = abs(delta)

        if delta_abs > 5 * epsilon:
            # Точность не достигнута — уменьшаем шаг
            h = h / 2
        elif delta_abs < (5 / 32) * epsilon:
            # Точность избыточна — принимаем шаг и увеличиваем h
            t = t + h
            x = x_new
            t_values.append(t)
            x_values.append(x)
            h = h * 2
        else:
            # Точность в допустимых пределах — принимаем шаг
            t = t + h
            x = x_new
            t_values.append(t)
            x_values.append(x)

    return np.array(t_values), np.array(x_values)

# 6. ВЫЧИСЛЕНИЕ МАКСИМАЛЬНОЙ ОШИБКИ
def max_error(t_num, x_num, x_exact_func):
    """max |x_n - x(t_n)|"""
    errors = np.abs(x_num - x_exact_func(t_num))
    return np.max(errors), errors


# 7. ЗАПУСК И ПОСТРОЕНИЕ ГРАФИКОВ
if __name__ == "__main__":

    # --- Постоянный шаг ---
    h_const = 0.1
    t_const, x_const = merson_const_step(t0, x0, t_end, h_const)
    err_const, errors_const = max_error(t_const, x_const, x_exact)

    print("=" * 60)
    print("МЕТОД МЕРСОНА С ПОСТОЯННЫМ ШАГОМ (h = {})".format(h_const))
    print("=" * 60)
    print(f"{'t':>8} | {'x_числ':>14} | {'x_точн':>14} | {'ошибка':>12}")
    print("-" * 60)
    for ti, xi in zip(t_const, x_const):
        xe = x_exact(ti)
        print(f"{ti:8.4f} | {xi:14.8f} | {xe:14.8f} | {abs(xi-xe):12.2e}")
    print(f"\nМаксимальная ошибка: {err_const:.2e}")

    # --- Переменный шаг ---
    h0 = 0.1
    epsilon = 1e-5
    t_var, x_var = merson_variable_step(t0, x0, t_end, h0, epsilon)
    err_var, errors_var = max_error(t_var, x_var, x_exact)

    print("\n" + "=" * 60)
    print("МЕТОД МЕРСОНА С ПЕРЕМЕННЫМ ШАГОМ (eps = {})".format(epsilon))
    print("=" * 60)
    print(f"{'t':>8} | {'x_числ':>14} | {'x_точн':>14} | {'ошибка':>12}")
    print("-" * 60)
    for ti, xi in zip(t_var, x_var):
        xe = x_exact(ti)
        print(f"{ti:8.4f} | {xi:14.8f} | {xe:14.8f} | {abs(xi-xe):12.2e}")
    print(f"\nМаксимальная ошибка: {err_var:.2e}")
    print(f"Количество шагов: {len(t_var) - 1}")

    # --- Графики ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # График 1: Численное vs точное решение (постоянный шаг)
    t_fine = np.linspace(t0, t_end, 500)
    axes[0, 0].plot(t_fine, x_exact(t_fine), 'b-', linewidth=2, label='Точное решение')
    axes[0, 0].plot(t_const, x_const, 'ro--', markersize=6, label='Мерсон (h=const)')
    axes[0, 0].set_title('Метод Мерсона: постоянный шаг')
    axes[0, 0].set_xlabel('t')
    axes[0, 0].set_ylabel('x(t)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # График 2: Численное vs точное решение (переменный шаг)
    axes[0, 1].plot(t_fine, x_exact(t_fine), 'b-', linewidth=2, label='Точное решение')
    axes[0, 1].plot(t_var, x_var, 'go--', markersize=6, label='Мерсон (h=var)')
    axes[0, 1].set_title('Метод Мерсона: переменный шаг')
    axes[0, 1].set_xlabel('t')
    axes[0, 1].set_ylabel('x(t)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # График 3: Ошибка (постоянный шаг)
    axes[1, 0].plot(t_const, errors_const, 'r-o', markersize=5)
    axes[1, 0].axhline(y=err_const, color='r', linestyle='--', label=f'max = {err_const:.2e}')
    axes[1, 0].set_title('Погрешность (постоянный шаг)')
    axes[1, 0].set_xlabel('t')
    axes[1, 0].set_ylabel('|x_числ - x_точн|')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # График 4: Ошибка (переменный шаг)
    axes[1, 1].plot(t_var, errors_var, 'g-o', markersize=5)
    axes[1, 1].axhline(y=err_var, color='g', linestyle='--', label=f'max = {err_var:.2e}')
    axes[1, 1].set_title('Погрешность (переменный шаг)')
    axes[1, 1].set_xlabel('t')
    axes[1, 1].set_ylabel('|x_числ - x_точн|')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.show()