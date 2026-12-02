import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import optimizer as OPT
from functions import get_function
from run import run_once

os.makedirs("img", exist_ok=True)


def grid(tf, n=300):
    """Сетка n×n по области функции: возвращает X1, X2 и значения Z = f(x1, x2)
    для contour- и surface-графиков."""
    x1 = np.linspace(*tf.bounds[0], n)
    x2 = np.linspace(*tf.bounds[1], n)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.apply_along_axis(tf, 0, np.stack([X1, X2]))
    return X1, X2, Z


def plot_contour(tf, res, X1, X2, Z):
    """Область целиком + зум к найденному решению: на Шаффере N.2 «волны»
    видны только вблизи центра, полный домен выглядит плоским."""
    fig, (ax, axz) = plt.subplots(1, 2, figsize=(12.5, 5.5),
                                  gridspec_kw={"width_ratios": [1, 1]})
    # вторая сетка: зум ±15 к найденному решению
    cx0, cy0 = res["x"]
    r = 15.0
    zx = np.linspace(cx0 - r, cx0 + r, 400)
    zy = np.linspace(cy0 - r, cy0 + r, 400)
    ZX1, ZX2 = np.meshgrid(zx, zy)
    ZZ = np.apply_along_axis(tf, 0, np.stack([ZX1, ZX2]))
    for a, (x1, x2, z) in zip((ax, axz), ((X1, X2, Z), (ZX1, ZX2, ZZ))):
        zl = z - z.min() + 1e-9
        cs = a.contourf(x1, x2, np.log10(zl), levels=40, cmap="viridis", alpha=0.85)
        for (nfe, name, pts), c in zip(res.get("snapshots", []),
                                       plt.cm.autumn(np.linspace(0, 1, max(1, len(res.get("snapshots", [])))))):
            a.scatter(pts[:, 0], pts[:, 1], s=10, color=c, edgecolor="k", lw=0.3,
                      label=f"{name} (NFE={nfe})")
        for p in tf.x_star:
            a.plot(*p, "w*", ms=14, mec="k", label=None)
        a.plot(*res["x"], "rx", ms=12, mew=2.5, label="найденное решение")
        a.set_xlabel("x1"); a.set_ylabel("x2")
    fig.colorbar(cs, ax=ax, label="lg(f − min f + 1e−9)")
    axz.set_xlim(cx0 - r, cx0 + r); axz.set_ylim(cy0 - r, cy0 + r)
    axz.set_title(f"Зум ±{r:g} к решению (видны «волны»)")
    ax.set_title("Вся область D")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig("img/contour.png", dpi=140); plt.close(fig)


def plot_convergence(tf, res):
    """График сходимости: нормированная ошибка (лог. шкала) от числа вычислений,
    вертикальные линии — переключения этапов, пунктир — порог успеха."""
    h = np.array(res["history"], dtype=float)
    e = np.maximum((h - tf.f_star) / max(1, abs(tf.f_star)), 1e-12)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(np.arange(1, len(e) + 1), e, lw=1.6)
    for nfe, name in res.get("switches", []):
        ax.axvline(nfe, color="gray", ls="--", lw=1)
        ax.text(nfe, 0.96, f"{name} ", rotation=90, va="top", ha="right", fontsize=8,
                transform=ax.get_xaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.axhline(tf.eps, color="tab:red", ls=":", label="порог успеха ε")
    ax.set_xlabel("число вычислений f"); ax.set_ylabel("нормированная ошибка лучшего решения")
    ax.set_title("Сходимость"); ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig("img/convergence.png", dpi=140); plt.close(fig)


def plot_box(tf, runs, nfe, variants):
    """Ящиковая диаграмма lg(ошибки): гибрид против компонентов.

    Каждый вариант задан парой (подпись, params); параметры подмешиваются
    в DEFAULTS, варианты отличаются только флагами отключения, бюджет
    у всех одинаковый."""
    data, labels = [], []
    for label, params in variants:
        errs = []
        for s in range(1, runs + 1):
            old = dict(OPT.DEFAULTS); OPT.DEFAULTS.update(params)
            try:
                out, _ = run_once(tf, s, nfe)
            finally:
                OPT.DEFAULTS.clear(); OPT.DEFAULTS.update(old)
            errs.append(np.log10(max(out["e"], 1e-12)))
        data.append(errs); labels.append(label)
        print(f"{label:<28} доля успехов = {np.mean(np.array(errs) <= np.log10(tf.eps)):.2f}")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.axhline(np.log10(tf.eps), color="tab:red", ls=":", label="порог успеха ε")
    ax.set_ylabel("lg нормированной ошибки"); ax.set_title(f"Гибрид и компоненты, {runs} запусков")
    ax.legend(); fig.tight_layout(); fig.savefig("img/boxplot.png", dpi=140); plt.close(fig)
    return labels, data


def plot_sensitivity(tf, runs, nfe, values, param="c2"):
    """Доля успехов от самого чувствительного параметра (указания, самостоятельная работа).

    Параметр найден свипом: c2 (социальная тяга к лидеру) — единственный,
    по которому доля успехов меняется (c2=0 обваливает SR до 0).
    """
    rates = []
    for v in values:
        succ = []
        for s in range(1, runs + 1):
            old = dict(OPT.DEFAULTS); OPT.DEFAULTS.update({param: v})
            try:
                out, _ = run_once(tf, s, nfe)
            finally:
                OPT.DEFAULTS.clear(); OPT.DEFAULTS.update(old)
            succ.append(out["success"])
        rates.append(np.mean(succ))
        print(f"{param}={v:<6} доля успехов = {rates[-1]:.2f}")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(values, rates, "o-", lw=1.8)
    ax.set_xlabel(f"параметр {param}")
    ax.set_ylabel("доля успехов")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"Чувствительность к {param} ({runs} запусков на точку)")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("img/sensitivity.png", dpi=140); plt.close(fig)
    return rates


def plot_surface(X1, X2, Z, tf):
    """3D-поверхность тестовой функции (обязательный рисунок отчёта)."""
    fig = plt.figure(figsize=(6.5, 5))
    ax = fig.add_subplot(projection="3d")
    s = slice(None, None, 3)
    ax.plot_surface(X1[s, s], X2[s, s], Z[s, s], cmap="viridis", lw=0, antialiased=True)
    ax.set_title(tf.title); ax.set_xlabel("x1"); ax.set_ylabel("x2")
    fig.tight_layout(); fig.savefig("img/surface.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="schaffer2")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--nfe", type=int, default=10_000)
    a = ap.parse_args()
    tf = get_function(a.func)
    out, res = run_once(tf, 1, a.nfe)
    print(f"x* = ({out['x1']:.6f}, {out['x2']:.6f})  f = {out['f']:.10g}  время = {out['time_s']:.4f} с")
    X1, X2, Z = grid(tf)
    plot_contour(tf, res, X1, X2, Z)
    plot_convergence(tf, res)
    plot_surface(X1, X2, Z, tf)
    # сравнение компонентов: каждый вариант при одном бюджете, компоненты
    # отключаются по-настоящему (флаги), а не перераспределением бюджета
    plot_box(tf, a.runs, a.nfe, [
        ("гибрид (PSO+Метрополис)", {}),
        ("чистый PSO", {"metropolis": False}),
        ("только SA (30 цепей)", {"sa_only": True}),
    ])
    plot_sensitivity(tf, a.runs, a.nfe, [0.0, 0.1, 0.3, 0.5, 1.0, 1.7, 3.0])
    print("Рисунки сохранены в img/")
