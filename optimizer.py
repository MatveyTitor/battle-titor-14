from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    swarm_size=30,     # размер роя 
    w_start=0.9,       # начальная инерция
    w_end=0.4,         # конечная инерция
    c1=1.7,            # когнитивный коэффициент (диапазон 1.5–2)
    c2=1.7,            # социальный коэффициент
    vmax_frac=0.15,    # лимит скорости, доля ширины области (10–20 %)
    t0_scale=1.0,      # множитель T0 
    cool_decades=3.0,  # T_end = T0 * 10^(-cool_decades) — насколько остывает рой
    metropolis=True,   # оператор SA: лидер может ухудшаться по Метрополису
    sa_only=False,     # режим «только SA»: 30 независимых цепей отжига
    sa_sigma_frac=0.05,# шаг цепи SA, доля ширины области (при T = T0)
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Все вычисления — через eval."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        """Подготовка счётчика: запоминает целевую функцию, границы области,
        ограничения и лимит вычислений; история и рекорды стартуют пустыми."""
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []

    @property
    def left(self) -> int:
        """Сколько вычислений f осталось до конца бюджета (max_nfe - nfe).

        Все циклы методов работают, пока left > 0, поэтому бюджет
        не может быть превышен."""
        return self.max_nfe - self.nfe

    def clip(self, x):
        """Проекция точки на область поиска: каждая координата зажимается
        в свой диапазон [lo, hi]. Так ни одна пробная точка не выходит
        за границы области."""
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        """Суммарное нарушение ограничений: сумма max(0, g(x)) по всем g.

        Ноль для допустимой точки; чем больше, тем сильнее нарушение."""
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Единая точка вызова f: бюджет, штраф за ограничения, рекорды.

        Увеличивает nfe и возвращает fx + penalty * violation(x)
        (чистое fx для допустимой точки); inf, если бюджет исчерпан.
        Среди допустимых точек обновляет рекорд best_x / best_f и
        дописывает лучшее значение в history для графика сходимости.
        Любое другое обращение к f в методе запрещено."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        """Отметка переключения этапа: (nfe, название) попадает в switches
        и рисуется вертикальной линией на графике сходимости."""
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        """Снимок положения роя: (nfe, подпись, точки (n, 2)) попадает
        в snapshots и рисуется на contour-графике в demo.py."""
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        """Итоговый словарь ответа optimize: лучшая допустимая точка и её f,
        nfe, история, переключения и снимки роя. Если допустимых точек
        не нашлось вовсе, возвращается центр области."""
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots}


# ------------------------------------------------------------- компоненты гибрида
def _init_temperature(B: Budget, values, p):
    """T0 по разбросу начальных значений f (методичка, раздел SA).

    При таком T0 типичное ухудшение (порядка разброса) принимается
    с вероятностью exp(-1) ~ 0.37: в начале рой свободно гуляет.
    """
    spread = float(np.std(values))
    if spread <= 0:
        spread = max(1e-9, abs(float(np.mean(values))) + 1.0)
    return p["t0_scale"] * spread


def _cooling_factor(n_iter_est, p):
    """q геометрического охлаждения: T_end = T0 * 10^(-cool_decades).

    q считается от расчётного числа итераций K, поэтому масштаб охлаждения
    адаптируется к бюджету (при 300 итерациях и при 30 они разные).
    """
    if n_iter_est <= 1:
        return 1.0
    return 10.0 ** (-p["cool_decades"] / n_iter_est)


def pso_sa_stage(B: Budget, rng, n, p):
    """Основной этап: PSO, в котором глобальный лидер принимается по Метрополису.

    Лидер (g, fg) может ухудшаться — это оператор SA внутри PSO.
    Лучшее решение за всю историю ведёт Budget и оператору не подчиняется.
    Все вычисления f — только через B.eval; Метрополис работает с уже
    вычисленными значениями и не тратит бюджет.
    """
    lo, hi = B.lo, B.hi
    vmax = p["vmax_frac"] * (hi - lo)

    # --- инициализация роя ---
    B.stage("инициализация роя")
    X = rng.uniform(lo, hi, size=(n, 2))
    V = np.zeros((n, 2))
    Fx = np.empty(n)                      # значения f текущих позиций роя
    for i in range(n):
        if B.left <= 0:
            Fx[i] = np.inf
            continue
        Fx[i] = B.eval(X[i])
    P, Fp = X.copy(), Fx.copy()           # личные лучшие (только улучшаются)

    # лидер — лучшая частица стартового роя; может ухудшаться дальше
    gi = int(np.argmin(Fx))
    g, fg = X[gi].copy(), float(Fx[gi])

    T0 = _init_temperature(B, Fp[np.isfinite(Fp)], p)
    K = max((max_nfe_est := B.max_nfe - B.nfe) // max(n, 1), 1)
    q = _cooling_factor(K, p)

    B.stage("PSO + Метрополис-лидер (T = T0)")
    B.snap("старт", X)

    T = T0
    k = 0
    half_mark = B.nfe + max((B.max_nfe - B.nfe) // 2, 1)
    snapped_mid = False

    while B.left > 0:
        w = p["w_start"] + (p["w_end"] - p["w_start"]) * (k / K if k < K else 1.0)
        for i in range(n):
            if B.left <= 0:
                break
            r1 = rng.uniform(0, 1, size=2)
            r2 = rng.uniform(0, 1, size=2)
            v = (w * V[i]
                 + p["c1"] * r1 * (P[i] - X[i])
                 + p["c2"] * r2 * (g - X[i]))
            v = np.clip(v, -vmax, vmax)
            x = B.clip(X[i] + v)
            fx = B.eval(x)
            V[i], X[i], Fx[i] = v, x, fx
            if fx < Fp[i]:                    # личное лучшее — только улучшение
                Fp[i], P[i] = fx, x.copy()

        # --- оператор SA: кандидат в лидеры из ТЕКУЩИХ позиций роя ---
        # (текущие позиции могут быть хуже исторического лидера, поэтому
        #  d > 0 возможно и Метрополис реально срабатывает; значения уже
        #  вычислены — оператор не тратит бюджет)
        ci = int(np.argmin(Fx))
        cand_f = float(Fx[ci])
        d = cand_f - fg
        if d <= 0:
            g, fg = X[ci].copy(), cand_f      # улучшение — принять всегда
        elif p["metropolis"] and rng.uniform() < np.exp(-d / T):
            g, fg = X[ci].copy(), cand_f      # ухудшение — по Метрополису

        if not snapped_mid and B.nfe >= half_mark:
            B.snap("середина, T = %g" % T, X)
            snapped_mid = True
        T *= q
        k += 1

    B.snap("конец", X)
    B.stage("финиш: лидер (%.6g, %.6g), лучшее в Budget" % (g[0], g[1]))


def sa_chains_stage(B: Budget, rng, n, p):
    """Режим «только SA» для сравнения: n независимых цепей отжига.

    Базовый алгоритм без механики PSO: у цепи нет скорости, памяти о
    личном лучшем и притяжения к лидеру. Шаг гауссов, его радиус сжимается
    вместе с температурой; принятие — по критерию Метрополиса.
    График охлаждения тот же, что у гибрида: сравнение честное по бюджету.
    """
    lo, hi = B.lo, B.hi
    width = hi - lo

    B.stage("инициализация цепей SA")
    X = rng.uniform(lo, hi, size=(n, 2))
    Fx = np.empty(n)
    for i in range(n):
        if B.left <= 0:
            Fx[i] = np.inf
            continue
        Fx[i] = B.eval(X[i])

    T0 = _init_temperature(B, Fx[np.isfinite(Fx)], p)
    K = max((B.max_nfe - B.nfe) // max(n, 1), 1)
    q = _cooling_factor(K, p)

    B.stage("30 независимых цепей Метрополиса")
    B.snap("старт", X)

    T = T0
    k = 0
    half_mark = B.nfe + max((B.max_nfe - B.nfe) // 2, 1)
    snapped_mid = False

    while B.left > 0:
        sigma = p["sa_sigma_frac"] * width * (T / T0)   # шаг сжимается с T
        for i in range(n):
            if B.left <= 0:
                break
            y = X[i] + rng.normal(0, sigma, size=2)
            fy = B.eval(y)
            d = fy - Fx[i]
            if d <= 0 or rng.uniform() < np.exp(-d / T):
                X[i], Fx[i] = y, fy             # улучшение или Метрополис

        if not snapped_mid and B.nfe >= half_mark:
            B.snap("середина, T = %g" % T, X)
            snapped_mid = True
        T *= q
        k += 1

    B.snap("конец", X)
    B.stage("финиш: лучшее в Budget")


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """Точка входа битвы (обязательный интерфейс, не менять).

    f           -- callable, f(np.ndarray shape (2,)) -> float
    bounds      -- [(a1, b1), (a2, b2)]
    max_nfe     -- бюджет вычислений f (по умолчанию 10 000)
    seed        -- зерно генератора случайных чисел (воспроизводимость)
    constraints -- список функций g(x) <= 0 (для вариантов с ограничениями)
    **params    -- переопределение отдельных параметров из DEFAULTS

    Возвращает dict(x, f, nfe, history, switches, snapshots).
    """
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    n = min(int(p["swarm_size"]), max(max_nfe, 1))

    if p["sa_only"]:
        sa_chains_stage(B, rng, n, p)
    else:
        pso_sa_stage(B, rng, n, p)

    return B.result()
