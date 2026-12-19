"""Численное решение системы Колмогорова для четырёх состояний.

Запуск примера: python functions/markov.py
Ввод своих данных: python functions/markov.py --interactive
"""

import argparse
import math
from dataclasses import dataclass

import numpy as np


# p[i][j] — вероятность выбора перехода из состояния i в состояние j.
# Суммарная интенсивность выхода из каждого состояния равна 1.
TRANSITIONS = [
    [0.0, 0.5, 0.3, 0.2],
    [0.4, 0.0, 0.1, 0.5],
    [0.3, 0.4, 0.0, 0.3],
    [0.2, 0.2, 0.6, 0.0],
]
INITIAL = [0.6, 0.1, 0.2, 0.1]
TIMES = [0, 0.5, 1, 2, 3, 5, 10]


def validate(transitions, initial):
    """Проверяем данные; некорректные вероятности не исправляем молча."""
    p = np.asarray(transitions, dtype=float)
    y0 = np.asarray(initial, dtype=float)
    if p.shape != (4, 4) or y0.shape != (4,):
        raise ValueError("Нужны матрица 4 x 4 и четыре начальные вероятности.")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(y0)):
        raise ValueError("Все вероятности должны быть конечными числами.")
    if np.any(p < 0) or np.any(p > 1) or np.any(y0 < 0) or np.any(y0 > 1):
        raise ValueError("Вероятности должны лежать от 0 до 1.")
    if np.any(np.diag(p) != 0):
        raise ValueError("На диагонали должны стоять нули: p[i][i] = 0.")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0):
        raise ValueError("Сумма вероятностей в каждой строке должна равняться 1.")
    if not np.isclose(y0.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("Сумма начальных вероятностей должна равняться 1.")
    return p.copy(), y0.copy()


def matrix_exponential(p, t):
    t = float(t)
    if not math.isfinite(t) or t < 0:
        raise ValueError("Время должно быть конечным неотрицательным числом.")
    identity = np.eye(4)
    if t == 0:
        return identity
    squarings = max(0, math.ceil(math.log2(t)))
    tau = math.ldexp(t, -squarings)
    power = identity.copy()
    weight = math.exp(-tau)
    result = weight * power
    for k in range(1, 100):
        power = power @ p.T
        weight *= tau / k
        result += weight * power

        if weight < 1e-17:
            break
    result /= result.sum(axis=0)
    for _ in range(squarings):
        result = result @ result
        result /= result.sum(axis=0)
    return result


@dataclass
class Mode:
    rate: float
    vector: np.ndarray
    frequency: float = 0.0
    imaginary: np.ndarray | None = None


class ModalSolution:
    """Базис из вещественных экспонент и пар exp(a*t) * (cos, sin)."""

    def __init__(self, matrix, initial):
        roots, vectors = np.linalg.eig(matrix)
        self.roots = roots
        self.modes = []
        columns = []
        indices = sorted(
            range(4),
            key=lambda i: (abs(roots[i].imag) > 1e-9, -roots[i].real),
        )
        for i in indices:
            root = roots[i]
            if root.imag < -1e-9:
                continue 
            vector = vectors[:, i].astype(complex)
            pivot = 0 if abs(vector[0]) > 1e-8 * max(abs(vector)) else np.argmax(abs(vector))
            vector /= vector[pivot]
            rate = 0.0 if abs(root.real) < 1e-12 else float(root.real)
            if abs(root.imag) <= 1e-9:
                mode = Mode(rate, vector.real)
                columns.append(mode.vector)
            else:
                mode = Mode(rate, vector.real, float(root.imag), vector.imag)
                columns.extend([mode.vector, mode.imaginary])
            self.modes.append(mode)

        if len(columns) != 4:
            raise ValueError("Не удалось построить четыре вещественных базисных решения.")
        self.basis = np.column_stack(columns)
        if np.linalg.cond(self.basis) > 1e8:
            raise ValueError("Базис вырожден или плохо обусловлен; возможны кратные корни.")
        self.constants = np.linalg.solve(self.basis, initial)

        for t in (0.0, 0.5, 2.0):
            y, derivative = self.evaluate(t, derivative=True)
            if not np.allclose(derivative, matrix @ y, atol=1e-8, rtol=1e-8):
                raise ValueError("Базис не прошёл проверку дифференциальной системы.")

    def evaluate(self, t, derivative=False):
        t = float(t)
        if not math.isfinite(t) or t < 0:
            raise ValueError("Время должно быть конечным неотрицательным числом.")
        value = np.zeros(4)
        slope = np.zeros(4)
        k = 0
        for mode in self.modes:
            exponential = math.exp(mode.rate * t)
            if mode.imaginary is None:
                term = self.constants[k] * mode.vector * exponential
                value += term
                slope += mode.rate * term
                k += 1
            else:
                c, d = self.constants[k:k + 2]
                cosine = c * mode.vector + d * mode.imaginary
                sine = -c * mode.imaginary + d * mode.vector
                cos_t = math.cos(mode.frequency * t)
                sin_t = math.sin(mode.frequency * t)
                value += exponential * (cosine * cos_t + sine * sin_t)
                slope += exponential * (
                    (mode.rate * cosine + mode.frequency * sine) * cos_t
                    + (mode.rate * sine - mode.frequency * cosine) * sin_t
                )
                k += 2
        return (value, slope) if derivative else value


class MarkovSolution:
    def __init__(self, transitions, initial):
        self.transitions, self.initial = validate(transitions, initial)
        self.matrix = self.transitions.T - np.eye(4)
        self.polynomial = np.poly(self.matrix).real
        self.roots = np.linalg.eigvals(self.matrix)
        self.modal = None
        self.modal_error = None
        try:
            self.modal = ModalSolution(self.matrix, self.initial)
        except (ValueError, np.linalg.LinAlgError) as error:
            self.modal_error = str(error)

    def at(self, t):
        return matrix_exponential(self.transitions, t) @ self.initial


def polynomial_text(coefficients):
    terms = []
    degree = len(coefficients) - 1
    for i, coefficient in enumerate(coefficients):
        if abs(coefficient) < 1e-10:
            continue
        power = degree - i
        variable = "" if power == 0 else ("delta" if power == 1 else f"delta^{power}")
        magnitude = abs(coefficient)
        body = variable if variable and abs(magnitude - 1) < 1e-10 else f"{magnitude:.9g}{'*' if variable else ''}{variable}"
        if terms:
            terms.append((" + " if coefficient >= 0 else " - ") + body)
        else:
            terms.append(("-" if coefficient < 0 else "") + body)
    return "".join(terms)


def print_report(solution, times):
    np.set_printoptions(precision=9, suppress=True, linewidth=120)
    print("Система P' = M @ P. Суммарные интенсивности выхода равны 1.")
    print("M =\n", solution.matrix)
    print("P(0) =", solution.initial)
    print("\nХарактеристическое уравнение:")
    print(polynomial_text(solution.polynomial), "= 0")
    print("\nКорни, найденные численно:")
    for root in sorted(solution.roots, key=lambda z: (-z.real, -z.imag)):
        if abs(root.imag) < 1e-9:
            print(f"  {root.real:.9f}")
        else:
            print(f"  {root.real:.9f} {root.imag:+.9f}i")

    modal = solution.modal
    if modal is None:
        print("\n", solution.modal_error)
        print("Используем P(t) = exp(M*t) @ P(0).")
        print("При кратных корнях могут понадобиться слагаемые t*exp(r*t).")
    else:
        notebook_case = (
            len(modal.modes) == 3
            and modal.modes[0].imaginary is None
            and modal.modes[0].rate == 0
            and modal.modes[1].imaginary is None
            and modal.modes[2].imaginary is not None
            and np.allclose(modal.basis[0], [1, 1, 1, 0], atol=1e-10, rtol=0)
        )
        names = ["A0", "B0", "C0", "D0"] if notebook_case else ["k1", "k2", "k3", "k4"]
        print("\nНачальные условия дают систему V @ k = P(0):")
        print("V =\n", modal.basis)
        print("k =", ", ".join(names))
        for name, constant in zip(names, modal.constants):
            print(f"{name} = {constant:.9f}")
        print("\nИтоговые функции:")
        formulas = [[] for _ in range(4)]
        k = 0
        for mode in modal.modes:
            if mode.imaginary is None:
                coefficients = modal.constants[k] * mode.vector
                for i in range(4):
                    term = f"{coefficients[i]:+.9f}"
                    if mode.rate != 0:
                        term += f"*exp({mode.rate:.9f}*t)"
                    formulas[i].append(term)
                k += 1
            else:
                c, d = modal.constants[k:k + 2]
                cosine = c * mode.vector + d * mode.imaginary
                sine = -c * mode.imaginary + d * mode.vector
                for i in range(4):
                    formulas[i].append(
                        f"+ exp({mode.rate:.9f}*t)*("
                        f"{cosine[i]:.9f}*cos({mode.frequency:.9f}*t) "
                        f"{sine[i]:+.9f}*sin({mode.frequency:.9f}*t))"
                    )
                k += 2
        for i, terms in enumerate(formulas):
            print(f"P{i}(t) = " + " ".join(terms).lstrip("+"))

    print("\nЗначения решения (через матричную экспоненту):")
    print(f"{'t':>10} {'P0':>13} {'P1':>13} {'P2':>13} {'P3':>13} {'Сумма':>13}")
    for t in times:
        y = solution.at(t)
        print(f"{t:10.4f} " + " ".join(f"{z:13.9f}" for z in [*y, y.sum()]))
        if modal is not None and not np.allclose(modal.evaluate(t), y, atol=1e-8, rtol=1e-8):
            print("  При этом времени формула теряет точность; используйте значение из таблицы.")
    print("\nПроверка P(0):", solution.at(0))


def read_numbers(prompt, count=None):
    while True:
        try:
            values = [float(x.replace(",", ".")) for x in input(prompt).split()]
            if not values or (count is not None and len(values) != count):
                raise ValueError()
            return values
        except ValueError:
            print("Введите числа через пробел; десятичный разделитель — точка или запятая.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", action="store_true", help="ввести свои данные")
    args = parser.parse_args()
    p, y0, times = TRANSITIONS, INITIAL, TIMES
    if args.interactive:
        p = np.zeros((4, 4))
        for i in range(4):
            destinations = [j for j in range(4) if j != i]
            labels = " ".join(f"p{i}{j}" for j in destinations)
            p[i, destinations] = read_numbers(f"{labels}: ", 3)
        y0 = read_numbers("P0(0) P1(0) P2(0) P3(0): ", 4)
        times = read_numbers("Моменты времени t >= 0: ")
    try:
        if any(not math.isfinite(t) or t < 0 for t in times):
            raise ValueError("Все моменты времени должны быть конечными и неотрицательными.")
        print_report(MarkovSolution(p, y0), times)
    except (ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
