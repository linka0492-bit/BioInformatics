"""
03_stability_permutation.py -- отбор биомаркеров и проверка значимости.

--part perm   перестановочный тест AUC вложенной CV (метки перемешиваются, весь
              пайплайн -- включая подбор C -- повторяется): "AUC выше случайного?"
--part stab   рандомизированный L1 (stability selection, Meinshausen-Buhlmann) с
              калибровкой по перемешанным меткам: "какие признаки отбираются устойчиво?"
--part graph  "любая переменная -- цель": поузловая регрессия (neighborhood selection)
              с обобщённой линейной моделью по типу переменной -> граф зависимостей.

Запуск:  python 03_stability_permutation.py --part perm --n-perm 100 --set clin
         python 03_stability_permutation.py --part stab
         python 03_stability_permutation.py --part graph
"""
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (CLIN, RESULTS, eligible_targets, make_lr, panel_subset, read_clean_csv,
                    snp_cols)

CS = np.logspace(-2, 1, 8)


def l1_pipe():
    return GridSearchCV(
        Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                  ("m", make_lr(1.0, 1.0, class_weight="balanced"))]),
        {"m__C": CS}, scoring="roc_auc", cv=StratifiedKFold(3, shuffle=True, random_state=0))


def cv_auc(X, y, seed):
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = l1_pipe().fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


# ----------------------------------------------------------------------------
def feature_sets(df):
    sets = {"clin": (df, CLIN)}
    sets["snpB"] = (panel_subset(df, "B"), snp_cols(df, "B"))
    sets["clin+snpB"] = (panel_subset(df, "B"), CLIN + snp_cols(df, "B"))
    sets["clin+snpA"] = (panel_subset(df, "A"), CLIN + snp_cols(df, "A"))
    return sets


def part_perm(df, set_name, n_perm, only):
    d, cols = feature_sets(df)[set_name]
    out = RESULTS / "permutation.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    rng = np.random.RandomState(0)
    for t in eligible_targets(df, 20):
        if only and not any(o in t for o in only):
            continue
        if len(done) and ((done.set == set_name) & (done.target == t)).any():
            print("пропуск:", set_name, t); continue
        dd = d.dropna(subset=[t]); X = dd[cols].to_numpy(float); y = dd[t].to_numpy(int)
        if min(y.sum(), (1 - y).sum()) < 10:
            continue
        t0 = time.time(); obs = cv_auc(X, y, 42)
        null = np.array([cv_auc(X, rng.permutation(y), 42) for _ in range(n_perm)])
        p = (1 + (null >= obs).sum()) / (1 + n_perm)
        row = dict(set=set_name, target=t, n=len(y), pos=int(y.sum()), auc_obs=obs,
                   null_mean=null.mean(), null_sd=null.std(), n_perm=n_perm, p=p)
        done = pd.concat([done, pd.DataFrame([row])]); done.to_csv(out, index=False)
        print(f"perm {set_name} {t}: AUC={obs:.3f}, null={null.mean():.3f}±{null.std():.3f}, "
              f"p={p:.3f} ({time.time() - t0:.0f} c)", flush=True)


# ----------------------------------------------------------------------------
def stability_selection(X, y, C, n_sub=100, alpha=0.5, seed=0):
    """Рандомизированный L1: на каждой подвыборке (50%, стратифицированной) столбцы
    умножаются на случайные веса из {alpha, 1}. Возвращает частоты отбора и средние коэф."""
    rng = np.random.RandomState(seed)
    p = X.shape[1]
    sel = np.zeros(p); coef = np.zeros(p)
    for b in range(n_sub):
        idx, _ = train_test_split(np.arange(len(y)), train_size=0.5, stratify=y,
                                  random_state=rng.randint(1 << 30))
        imp = SimpleImputer(strategy="median").fit(X[idx])
        Z = StandardScaler().fit_transform(imp.transform(X[idx]))
        Z = Z * rng.choice([alpha, 1.0], size=p)
        m = make_lr(1.0, C, class_weight="balanced").fit(Z, y[idx])
        c = m.coef_[0]; sel += (c != 0); coef += c
    return sel / n_sub, coef / n_sub


def part_stab(df, only, n_null=20):
    rows = []
    for set_name in ("clin", "clin+snpB", "clin+snpA"):
        d, cols = feature_sets(df)[set_name]
        for t in eligible_targets(df, 20):
            if only and not any(o in t for o in only):
                continue
            dd = d.dropna(subset=[t]); X = dd[cols].to_numpy(float); y = dd[t].to_numpy(int)
            if min(y.sum(), (1 - y).sum()) < 10:
                continue
            gs = l1_pipe().fit(X, y); C = float(gs.best_params_["m__C"])
            freq, coef = stability_selection(X, y, C)
            rng = np.random.RandomState(1)
            null_max = [stability_selection(X, rng.permutation(y), C, n_sub=50, seed=k)[0].max()
                        for k in range(n_null)]
            q95 = float(np.quantile(null_max, 0.95))
            thr = max(0.6, q95)          # строгое правило: пол 0.6 (Meinshausen-Buhlmann)
            for j, c in enumerate(cols):
                rows.append(dict(set=set_name, target=t, n=len(y), pos=int(y.sum()), C=C,
                                 feature=c, freq=freq[j], mean_coef=coef[j], thr=thr,
                                 stable=bool(freq[j] >= thr),
                                 thr_cal=q95, stable_cal=bool(freq[j] > q95)))   # только по перестановкам
            top = sorted(zip(freq, cols), reverse=True)[:3]
            print(f"stab {set_name} {t}: C={C:.2f}, thr={thr:.2f}, top="
                  + ", ".join(f"{c}:{f:.2f}" for f, c in top), flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "stability.csv", index=False)


# ----------------------------------------------------------------------------
def fit_graph(X, nodes, isbin):
    """Матрица коэффициентов поузловых регрессий W[i, j]: вклад j в прогноз i."""
    Z = pd.DataFrame(StandardScaler().fit_transform(X), columns=nodes)
    W = pd.DataFrame(0.0, index=nodes, columns=nodes)
    for c in nodes:
        others = [o for o in nodes if o != c]
        if isbin[c]:
            y = X[c].to_numpy(int)
            if y.sum() < 8 or (1 - y).sum() < 8:
                continue
            gs = GridSearchCV(make_lr(1.0, 1.0, class_weight="balanced"), {"C": CS},
                              scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=0))
            gs.fit(Z[others], y); coef = gs.best_estimator_.coef_[0]
        else:
            coef = LassoCV(cv=5, random_state=0, max_iter=20000).fit(Z[others], Z[c]).coef_
        W.loc[c, others] = coef
    return W


def part_graph(df, n_boot=30):
    """Поузловая регрессия (neighborhood selection): каждая переменная предсказывается
    всеми остальными, модель выбирается по типу переменной (логистическая L1 для бинарных,
    LASSO для числовых). Ребро i--j, если j отобран в модели i И i отобран в модели j
    (правило AND). Устойчивость ребра = доля подвыборок (80%), где оно присутствует."""
    d = panel_subset(df, "B")
    diag = eligible_targets(df, 20)
    nodes = CLIN + diag + snp_cols(df, "B")
    X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(d[nodes]), columns=nodes)
    isbin = {c: set(np.unique(X[c])) <= {0.0, 1.0} and not c.startswith("snp:") for c in nodes}
    pairs = [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:]]
    W0 = fit_graph(X, nodes, isbin)
    present = lambda W: {(a, b): (W.loc[a, b] != 0 and W.loc[b, a] != 0) for a, b in pairs}
    freq = {p: 0 for p in pairs}
    rng = np.random.RandomState(0)
    for _ in range(n_boot):
        idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        Wb = fit_graph(X.iloc[idx].reset_index(drop=True), nodes, isbin)
        for p, v in present(Wb).items():
            freq[p] += v / n_boot
    P0 = present(W0)
    E = pd.DataFrame([dict(a=a, b=b, w_ab=W0.loc[a, b], w_ba=W0.loc[b, a],
                           freq=freq[(a, b)]) for a, b in pairs if P0[(a, b)] or freq[(a, b)] >= 0.5])
    E["stable"] = E.freq >= 0.7
    E = E.sort_values("freq", ascending=False)
    E.to_csv(RESULTS / "graph_edges.csv", index=False)
    pd.Series({"n_nodes": len(nodes), "n_edges_full": int(sum(P0.values())),
               "n_edges_stable": int(E.stable.sum()), "n_patients": len(X),
               "n_boot": n_boot}).to_csv(RESULTS / "graph_summary.csv")
    print(f"граф: {len(nodes)} узлов, рёбер на полной выборке: {sum(P0.values())}, "
          f"устойчивых (>=70% подвыборок): {int(E.stable.sum())}, n={len(X)}")
    print(E[E.stable].round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["perm", "stab", "graph"], required=True)
    ap.add_argument("--set", default="clin", choices=["clin", "snpB", "clin+snpB", "clin+snpA"])
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = read_clean_csv()
    if a.part == "perm":
        part_perm(df, a.set, a.n_perm, a.only)
    elif a.part == "stab":
        part_stab(df, a.only)
    else:
        part_graph(df)
