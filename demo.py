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


def collect_variants(tf, runs, nfe, variants):
    """Прогоняет гибрид и компоненты на одинаковых зёрнах и собирает:
    lg ошибки каждого запуска, успехи, истории сходимости (нормированная
    ошибка e по NFE, положительная — рисуется на лог-оси) и переключения
    этапов первого запуска."""
    labels, errs, succs, hists, sw_first = [], [], [], [], []
    f_all, t_all, nfe_all, e_raw_all = [], [], [], []
    for label, params in variants:
        e_lg, succ, hs = [], [], []
        f_v, t_v, n_v, e_r = [], [], [], []
        old = dict(OPT.DEFAULTS); OPT.DEFAULTS.update(params)
        try:
            for s in range(1, runs + 1):
                out, res = run_once(tf, s, nfe)
                e_lg.append(np.log10(max(out["e"], 1e-12)))
                e_r.append(max(out["e"], 1e-13))
                succ.append(bool(out["success"]))
                f_v.append(out["f"]); t_v.append(out["time_s"]); n_v.append(out["nfe"])
                h = np.array(res["history"], dtype=float)
                hs.append(np.maximum((h - tf.f_star) / max(1, abs(tf.f_star)), 1e-12))
                if s == 1:
                    sw_first.append(list(res.get("switches", [])))
        finally:
            OPT.DEFAULTS.clear(); OPT.DEFAULTS.update(old)
        labels.append(label); errs.append(np.array(e_lg))
        succs.append(np.array(succ)); hists.append(np.array(hs))
        f_all.append(np.array(f_v)); t_all.append(np.array(t_v)); nfe_all.append(np.array(n_v))
        e_raw_all.append(np.array(e_r))
        print(f"{label:<28} доля успехов = {np.mean(succs[-1]):.2f}")
    return {"labels": labels, "errs": errs, "succ": succs,
            "hists": hists, "sw": sw_first,
            "f": f_all, "t": t_all, "nfe": nfe_all, "e_raw": e_raw_all}


def plot_box(tf, data, runs):
    """Ящиковая диаграмма ошибки (лог-ось) с точками отдельных запусков
    + столбцы доли успехов. Компоненты отличаются только флагами, бюджет
    у всех одинаковый."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6),
                                  gridspec_kw={"width_ratios": [1.4, 1]})
    ax.boxplot(data["e_raw"])
    ax.set_yscale("log")
    rng = np.random.default_rng(0)
    for i, e_raw in enumerate(data["e_raw"], start=1):
        x = i + rng.uniform(-0.14, 0.14, size=len(e_raw))
        ax.scatter(x, e_raw, s=12, color="k", alpha=0.55, zorder=3)
    ax.axhline(tf.eps, color="tab:red", ls=":", label="порог успеха ε")
    ax.set_xticks(range(1, len(data["labels"]) + 1), data["labels"], fontsize=8)
    ax.set_ylabel("нормированная ошибка (лог. шкала)")
    ax.set_title(f"Ошибка за прогон: {runs} запусков, точки — отдельные запуски")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    bars = ax2.bar(range(1, len(data["labels"]) + 1),
                   [s.mean() for s in data["succ"]], color="#7fb3ff", edgecolor="k")
    for b, s in zip(bars, data["succ"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
                 f"{s.mean():.2f}", ha="center", fontsize=9)
    ax2.set_xticks(range(1, len(data["labels"]) + 1), data["labels"], fontsize=8)
    ax2.set_ylim(0, 1.1); ax2.set_ylabel("доля успехов")
    ax2.set_title(f"Доля успешных запусков ({runs})")
    ax2.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig("img/boxplot.png", dpi=140); plt.close(fig)


def plot_convergence_compare(tf, data, nfe):
    """Сходимость всех алгоритмов при одном бюджете.
    Слева — один запуск (seed = 1, серые линии: переключения гибрида),
    справа — медианная кривая по всем запускам каждого алгоритма."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(1, nfe + 1)
    for i, label in enumerate(data["labels"]):
        c = f"C{i}"
        ax.semilogy(x, data["hists"][i][0], lw=1.2, color=c, label=label)
        med = np.median(data["hists"][i], axis=0)
        ax2.semilogy(x, med, lw=1.3, color=c, label=label)
        cross = int(np.argmax(med <= tf.eps)) + 1 \
            if (med <= tf.eps).any() else None
        print(f"медиана [{label}]: порог ε на NFE = {cross}, финальная медиана e = {med[-1]:.1e}")
    for nfe_sw, name in data["sw"][0]:
        ax.axvline(nfe_sw, color="gray", ls="--", lw=0.9, alpha=0.8)
    for a in (ax, ax2):
        a.axhline(tf.eps, color="tab:red", ls=":", lw=1)
        a.set_xlabel("число вычислений f")
        a.set_ylabel("нормированная ошибка лучшего решения")
        a.grid(alpha=0.3, which="both")
    ax.set_title("Один запуск (seed = 1); серые линии: переключения гибрида")
    ax2.set_title(f"Медиана по {len(data['hists'][0])} запускам")
    ax.legend(fontsize=8); ax2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("img/convergence.png", dpi=140); plt.close(fig)


def fmt_cell(x):
    return f"{x:.3g}" if isinstance(x, float) else str(x)


def print_iter_tables(tf, nfe, seed=1, head=8):
    """Пошаговые таблицы итераций для отчёта: гибрид и «только SA»."""
    for label, params in (("Гибрид (PSO + Метрополис)", {}),
                          ("Только SA (30 цепей)", {"sa_only": True})):
        old = dict(OPT.DEFAULTS); OPT.DEFAULTS.update(params)
        try:
            out, res = run_once(tf, seed, nfe)
        finally:
            OPT.DEFAULTS.clear(); OPT.DEFAULTS.update(old)
        it = res["iters"]
        sa = bool(params.get("sa_only"))
        print()
        print(f"### {label} (seed = {seed}): {len(it)} итераций, финальный капитал/функция: "
              f"f = {out['f']:.6g}; первые {head} итераций и последняя:")
        if sa:
            print("| Итерация | NFE после | T | лучший f роя |")
            print("|---|---|---|---|")
        else:
            print("| Итерация | NFE после | w | T | f лидера | лучший f роя | решение по лидеру |")
            print("|---|---|---|---|---|---|---|")
        ncols = 4 if sa else 7
        for r in it[:head]:
            print("| " + " | ".join(fmt_cell(x) for x in r) + " |")
        if len(it) > head:
            print("|" + " … |" * ncols + f" (пропущено {len(it) - head - 1} итераций)")
            print("| " + " | ".join(fmt_cell(x) for x in it[-1]) + " |")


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
    plot_surface(X1, X2, Z, tf)
    # сравнение компонентов: каждый вариант при одном бюджете, компоненты
    # отличаются только флагами отключения, а не перераспределением бюджета
    variants = [
        ("гибрид (PSO+Метрополис)", {}),
        ("чистый PSO", {"metropolis": False}),
        ("только SA (30 цепей)", {"sa_only": True}),
    ]
    data = collect_variants(tf, a.runs, a.nfe, variants)
    print()
    print("Полная таблица сравнения:")
    print("| Метод | Лучшее f | Медиана f | Худшее f | Доля успехов | Среднее время, с | Среднее NFE |")
    print("|---|---|---|---|---|---|---|")
    for i, label in enumerate(data["labels"]):
        f, s, t, n = data["f"][i], data["succ"][i], data["t"][i], data["nfe"][i]
        print("| {} | {:.3g} | {:.3g} | {:.3g} | {:.2f} | {:.4f} | {:.0f} |".format(
            label, f.min(), np.median(f), f.max(), s.mean(), t.mean(), n.mean()))
    print()
    plot_box(tf, data, a.runs)
    plot_convergence_compare(tf, data, a.nfe)
    print_iter_tables(tf, a.nfe)
    print("Рисунки сохранены в img/")
