"""
04_figures_tables.py -- рисунки и таблицы LaTeX для отчёта из results/*.csv.
Запуск: python 04_figures_tables.py     (после 01-03)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, FIGS, ROOT

TABS = ROOT / "report" / "tables"
FIGS.mkdir(parents=True, exist_ok=True); TABS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "figure.dpi": 150})
short = lambda s: s.replace("Дз ", "").replace("Вегето-сосудистая дистония", "ВСД") \
                   .replace("атеросклероз сосудов", "атеросклероз")


def bh(p):
    p = np.asarray(p); o = np.argsort(p); n = len(p)
    q = np.empty(n); prev = 1.0
    for rank, i in zip(range(n, 0, -1), o[::-1]):
        prev = min(prev, p[i] * n / rank); q[i] = prev
    return q


# ---- E1: таблица и тепловая карта ------------------------------------------
e1 = pd.read_csv(RESULTS / "e1_folds.csv")
order = ["Prior", "Age+Sex", "LR-L2", "LR-L1", "ElasticNet", "F-filter+LR", "RF", "HistGB"]
mean = e1.groupby(["target", "model"]).auc.mean().unstack()[order]
sd = e1.groupby(["target", "model"]).auc.std().unstack()[order]
info = e1.groupby("target")[["n", "pos"]].first()
mean = mean.loc[info.sort_values("pos", ascending=False).index]

fig, ax = plt.subplots(figsize=(6.4, 3.0))
im = ax.imshow(mean.values, cmap="RdYlGn", vmin=0.3, vmax=0.85, aspect="auto")
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30, ha="right")
ax.set_yticks(range(len(mean))); ax.set_yticklabels([f"{short(t)} ({info.pos[t]})" for t in mean.index])
for i in range(mean.shape[0]):
    for j in range(mean.shape[1]):
        ax.text(j, i, f"{mean.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, label="ROC-AUC (среднее по 25 фолдам)", fraction=0.03)
plt.tight_layout(); plt.savefig(FIGS / "fig_e1.pdf"); plt.close()

rows = []
for t in mean.index:
    best = mean.loc[t, order[1:]].idxmax()
    cells = []
    for m in order:
        v = f"{mean.loc[t, m]:.3f}"
        cells.append(f"\\textbf{{{v}}}" if m == best else v)
    rows.append(f"{short(t)} & {info.pos[t]} & " + " & ".join(cells) + r" \\")
hdr = "Диагноз & $n_+$ & " + " & ".join(m.replace("+", "+").replace("_", "\\_") for m in order) + r" \\"
(TABS / "tab_e1.tex").write_text(
    "\\begin{tabular}{l r " + "c" * len(order) + "}\\toprule\n" + hdr + "\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")

# ---- E2: добавочная ценность SNP ---------------------------------------------
e2 = pd.read_csv(RESULTS / "e2_folds.csv")
main = [t for t in mean.index]                                     # 8 основных диагнозов
cfg = [("clin", "Age+Sex", "Age+Sex"), ("clin", "LR-L1", "клин. LR-L1"),
       ("clin+snp", "LR-L1", "клин.+SNP LR-L1"), ("clin+snp", "Block-L1", "клин.+SNP Block-L1"),
       ("snp", "LR-L1", "только SNP LR-L1")]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw={"width_ratios": [8, 3]})
for ax, panel in zip(axes, ["B", "A"]):
    sub = e2[(e2.panel == panel) & e2.target.isin(main)]
    ts = [t for t in main if t in set(sub.target)]
    w = 0.16
    for k, (fs, m, lab) in enumerate(cfg):
        v = [sub[(sub.target == t) & (sub.featset == fs) & (sub.model == m)].auc.mean() for t in ts]
        ax.bar(np.arange(len(ts)) + (k - 2) * w, v, w, label=lab)
    ax.axhline(0.5, color="k", lw=0.6, ls="--")
    n = int(sub.n.iloc[0]) if len(sub) else 0
    ax.set_title(f"Панель {panel} (n={n})", fontsize=8)
    ax.set_xticks(range(len(ts))); ax.set_xticklabels([short(t) for t in ts], rotation=40, ha="right")
    ax.set_ylim(0.3, 0.85)
axes[0].set_ylabel("ROC-AUC")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6, ncol=5, loc="lower center")
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(FIGS / "fig_e2.pdf"); plt.close()

# ---- перестановочные тесты ----------------------------------------------------
pm = pd.read_csv(RESULTS / "permutation.csv")
rows = []
for t in mean.index:
    cells = []
    for s in ("clin", "snpB"):
        d = pm[(pm.set == s) & (pm.target == t)]
        cells.append(d)
    pm.loc[pm.set.isin(["clin", "snpB"]), "q"] = np.nan
for s in ("clin", "snpB"):
    idx = pm.set == s
    pm.loc[idx, "q"] = bh(pm.loc[idx, "p"].values)
fmt = lambda x: "<0.01" if x < 0.0101 and x < 0.01 else f"{x:.2f}"
for t in mean.index:
    a = pm[(pm.set == "clin") & (pm.target == t)].iloc[0]
    b = pm[(pm.set == "snpB") & (pm.target == t)]
    bcell = f"{b.auc_obs.iloc[0]:.3f} & {b.p.iloc[0]:.2f} & {b.q.iloc[0]:.2f}" if len(b) else "-- & -- & --"
    rows.append(f"{short(t)} & {a.auc_obs:.3f} & {a.p:.2f} & {a.q:.2f} & {bcell} \\\\")
(TABS / "tab_perm.tex").write_text(
    "\\begin{tabular}{l ccc ccc}\\toprule\n"
    " & \\multicolumn{3}{c}{клинические признаки} & \\multicolumn{3}{c}{только SNP (панель B)} \\\\\n"
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nДиагноз & AUC & $p$ & $q$ & AUC & $p$ & $q$ \\\\\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
pm.to_csv(RESULTS / "permutation_with_q.csv", index=False)

# ---- устойчивый отбор ---------------------------------------------------------
st = pd.read_csv(RESULTS / "stability.csv")
cases = [("clin+snpB", "Дз АГ"), ("clin+snpA", "Дз атеросклероз сосудов"), ("clin+snpB", "Дз невроз")]
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6))
for ax, (s, t) in zip(axes, cases):
    d = st[(st.set == s) & (st.target == t)].sort_values("freq", ascending=False).head(7)[::-1]
    ax.barh([f.replace("snp:", "") for f in d.feature], d.freq,
            color=["#c0392b" if f.startswith("snp:") else "#2c7fb8" for f in d.feature])
    ax.axvline(d.thr.iloc[0], color="k", ls="--", lw=0.8)
    ax.set_xlim(0, 1.05); ax.set_title(f"{short(t)}, {s}\n(n={d.n.iloc[0]}, пор.={d.thr.iloc[0]:.2f})", fontsize=7)
    ax.tick_params(labelsize=6)
axes[1].set_xlabel("частота отбора"); plt.tight_layout(); plt.savefig(FIGS / "fig_stab.pdf"); plt.close()

# ---- граф ---------------------------------------------------------------------
ge = pd.read_csv(RESULTS / "graph_edges.csv"); ge = ge[ge.stable]
nodes = sorted(set(ge.a) | set(ge.b))
ang = {n: 2 * np.pi * i / len(nodes) for i, n in enumerate(nodes)}
pos = {n: (np.cos(a), np.sin(a)) for n, a in ang.items()}
col = lambda n: "#c0392b" if n.startswith("snp:") else ("#e67e22" if n.startswith("Дз ") else "#2c7fb8")
fig, ax = plt.subplots(figsize=(4.6, 4.2))
for _, r in ge.iterrows():
    (x1, y1), (x2, y2) = pos[r.a], pos[r.b]
    ax.plot([x1, x2], [y1, y2], color="gray", lw=0.6 + 2.0 * (r.freq - 0.7) / 0.3, alpha=0.7)
for n, (x, y) in pos.items():
    ax.scatter(x, y, s=60, color=col(n), zorder=3)
    ax.text(1.12 * x, 1.12 * y, short(n), ha="center", va="center", fontsize=6.5)
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.3, 1.3); ax.axis("off")
ax.scatter([], [], color="#2c7fb8", label="клинические"); ax.scatter([], [], color="#e67e22", label="диагнозы")
ax.legend(fontsize=6, loc="lower left", frameon=False)
plt.tight_layout(); plt.savefig(FIGS / "fig_graph.pdf"); plt.close()

# ---- данные: таблица диагнозов -------------------------------------------------
pv = pd.read_csv(RESULTS / "diagnoses_prevalence.csv"); pv = pv[pv.pos >= 20]
(TABS / "tab_data.tex").write_text(
    "\\begin{tabular}{l r r}\\toprule Диагноз & $n_+$ & доля \\\\\\midrule\n"
    + "\n".join(f"{short(r.target)} & {r.pos} & {r.prev:.2f} \\\\" for r in pv.itertuples())
    + "\n\\bottomrule\\end{tabular}\n")
print("готово:", sorted(p.name for p in list(FIGS.glob('*.pdf')) + list(TABS.glob('*.tex'))))
