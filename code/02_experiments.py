"""
02_experiments.py -- сравнение методов прогноза диагнозов и вклада генетики.

Эксперимент 1 (E1): все пациенты, клинико-демографические признаки (7 шт.),
    сравнение 8 методов на всех диагнозах с >=20 положительных случаев.
Эксперимент 2 (E2): добавочная ценность SNP. Для панелей A и B берутся пациенты с
    измеренной панелью; наборы признаков: clin, snp, clin+snp; методы LR-L1, RF,
    блочно-взвешенный L1 (Block-L1), базовая линия Age+Sex.

Оценка качества: 5-кратная стратифицированная CV, повторённая R раз;
гиперпараметры подбираются ВНУТРИ каждого обучающего фолда (вложенная CV).
Результаты по фолдам -> results/e1_folds.csv, results/e2_folds.csv (возобновляемо).

Запуск:  python 02_experiments.py --exp 1 --repeats 5
         python 02_experiments.py --exp 2 --repeats 5
"""
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (CLIN, RESULTS, BlockScaler, eligible_targets, make_lr, panel_subset,
                    read_clean_csv, snp_cols)

CS = np.logspace(-2, 1, 8)
INNER = lambda: StratifiedKFold(3, shuffle=True, random_state=0)


def pre():
    return [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]


def tuned(pipe, grid):
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=INNER(), n_jobs=1)


def build_models(cols, which):
    """which -- список названий методов; cols -- список признаков (порядок = столбцы X)."""
    p = len(cols)
    blocks = np.array([1 if c.startswith("snp:") else 0 for c in cols])
    base = [i for i, c in enumerate(cols) if c in ("age", "male")]
    M = {}
    M["Prior"] = Pipeline(pre() + [("m", DummyClassifier(strategy="prior"))])
    if len(base) == 2:
        M["Age+Sex"] = Pipeline([
            ("sel", ColumnTransformer([("c", "passthrough", base)])),
            ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
            ("m", make_lr(0.0, 1.0))])
    M["LR-L2"] = tuned(Pipeline(pre() + [("m", make_lr(0.0, 1.0, class_weight="balanced"))]),
                       {"m__C": CS})
    M["LR-L1"] = tuned(Pipeline(pre() + [("m", make_lr(1.0, 1.0, class_weight="balanced"))]),
                       {"m__C": CS})
    M["ElasticNet"] = tuned(Pipeline(pre() + [("m", make_lr(0.5, 1.0, class_weight="balanced"))]),
                            {"m__C": CS[::2]})
    ks = [k for k in (3, 5, 10) if k <= p] or [p]
    M["F-filter+LR"] = tuned(Pipeline(pre() + [("sel", SelectKBest(f_classif)),
                                               ("m", make_lr(0.0, 1.0, class_weight="balanced"))]),
                             {"sel__k": ks, "m__C": [0.1, 1.0]})
    M["RF"] = Pipeline([("imp", SimpleImputer(strategy="median")),
                        ("m", RandomForestClassifier(300, min_samples_leaf=3, max_features="sqrt",
                                                     class_weight="balanced_subsample",
                                                     random_state=0, n_jobs=1))])
    M["HistGB"] = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=100,
                                                 min_samples_leaf=10, l2_regularization=1.0,
                                                 class_weight="balanced", early_stopping=False,
                                                 random_state=0)
    if blocks.sum() > 0 and blocks.sum() < p:        # есть оба блока -> блочно-взвешенный L1
        M["Block-L1"] = tuned(
            Pipeline(pre() + [("bs", BlockScaler(blocks=blocks)),
                              ("m", make_lr(1.0, 1.0, class_weight="balanced"))]),
            {"bs__w_snp": [0.5, 1.0, 2.0], "m__C": CS})
    return {k: M[k] for k in which if k in M}


def cv_scores(models, X, y, repeats, seed=42):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    rows = []
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        for name, est in models.items():
            m = clone(est).fit(X[tr], y[tr])
            pr = m.predict_proba(X[te])[:, 1]
            rows.append(dict(model=name, repeat=i // 5, fold=i % 5,
                             auc=roc_auc_score(y[te], pr),
                             ap=average_precision_score(y[te], pr)))
    return pd.DataFrame(rows)


E1_MODELS = ["Prior", "Age+Sex", "LR-L2", "LR-L1", "ElasticNet", "F-filter+LR", "RF", "HistGB"]
E2_MODELS = {"clin": ["Age+Sex", "LR-L1", "RF"],
             "snp": ["LR-L1", "RF"],
             "clin+snp": ["LR-L1", "RF", "Block-L1"]}


def get_xy(d, cols, target):
    d = d.dropna(subset=[target])
    return d[cols].to_numpy(float), d[target].to_numpy(int)


def run_e1(df, repeats, only, force):
    out = RESULTS / "e1_folds.csv"
    done = pd.read_csv(out) if out.exists() and not force else pd.DataFrame()
    for t in eligible_targets(df, 20):
        if only and not any(o in t for o in only):
            continue
        if len(done) and t in set(done.target):
            print("пропуск (готово):", t); continue
        X, y = get_xy(df, CLIN, t)
        t0 = time.time()
        res = cv_scores(build_models(CLIN, E1_MODELS), X, y, repeats)
        res.insert(0, "target", t); res["n"] = len(y); res["pos"] = int(y.sum())
        done = pd.concat([done, res]); done.to_csv(out, index=False)
        print(f"E1 {t}: готово за {time.time() - t0:.0f} c; "
              + ", ".join(f"{m}={a:.3f}" for m, a in res.groupby('model').auc.mean().items()), flush=True)


def run_e2(df, repeats, only, force, min_pos=10):
    out = RESULTS / "e2_folds.csv"
    done = pd.read_csv(out) if out.exists() and not force else pd.DataFrame()
    for panel in ("B", "A"):
        sub = panel_subset(df, panel)
        scols = snp_cols(df, panel)
        sets = {"clin": CLIN, "snp": scols, "clin+snp": CLIN + scols}
        targets = [t for t in eligible_targets(df, 1)
                   if sub[t].eq(1).sum() >= min_pos and sub[t].eq(0).sum() >= min_pos]
        for t in targets:
            if only and not any(o in t for o in only):
                continue
            key = done[(done.panel == panel) & (done.target == t)] if len(done) else []
            if len(key):
                print("пропуск (готово):", panel, t); continue
            t0 = time.time(); parts = []
            for fs, cols in sets.items():
                X, y = get_xy(sub, cols, t)
                res = cv_scores(build_models(cols, E2_MODELS[fs]), X, y, repeats)
                res.insert(0, "featset", fs); parts.append(res)
            res = pd.concat(parts); res.insert(0, "target", t); res.insert(0, "panel", panel)
            res["n"] = len(y); res["pos"] = int(y.sum())
            done = pd.concat([done, res]); done.to_csv(out, index=False)
            s = res.groupby(["featset", "model"]).auc.mean()
            print(f"E2 панель {panel} {t} (n={len(y)}, pos={int(y.sum())}): {time.time() - t0:.0f} c; "
                  + ", ".join(f"{a}/{b}={v:.2f}" for (a, b), v in s.items()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, choices=[1, 2], required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--only", nargs="*", help="подстроки названий целевых диагнозов")
    ap.add_argument("--force", action="store_true", help="пересчитать с нуля")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = read_clean_csv()
    (run_e1 if a.exp == 1 else run_e2)(df, a.repeats, a.only, a.force)
