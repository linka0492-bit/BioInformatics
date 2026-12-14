"""
common.py -- загрузка, очистка и кодирование выборки, общие модели.

Выборка конфиденциальна (реальные пациенты): скрипты читают её локально,
в репозиторий/отчёт попадают только агрегаты (AUC, частоты отбора признаков).
"""
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(os.environ.get("BIOMARKERS_HOME", Path(__file__).resolve().parent))
DATA_PATH = ROOT / "data" / "Polymorphismy_test_set.xls"   # положите файл сюда (или .xlsx)
CLEAN_PATH = ROOT / "data" / "clean.csv"                    # создаётся 01_prepare_data.py
RESULTS = ROOT / "results"
FIGS = ROOT / "report" / "figures"

# ----------------------------------------------------------------------------
# 1. Чтение сырого файла
# ----------------------------------------------------------------------------
def load_raw(path=DATA_PATH):
    """Строка 1 -- блок, строка 2 -- признак, далее пациенты."""
    path = Path(path)
    try:
        raw = pd.read_excel(path, header=None)
    except ImportError as e:  # для .xls нужен xlrd
        raise SystemExit(f"{e}\nУстановите xlrd (pip install xlrd) или пересохраните файл в .xlsx")
    block = raw.iloc[0].ffill()
    names = raw.iloc[1].astype(str).str.strip()
    df = raw.iloc[2:].reset_index(drop=True)
    df.columns = names
    return df, dict(zip(names, block))


# ----------------------------------------------------------------------------
# 2. Очистка и кодирование
# ----------------------------------------------------------------------------
HABITS = ["Стаж курения", "Сигарет в день (ШТУК)", "Стаж алкоголя",
          "Алкоголя в день 1- 50 МЛ, 2-100, 3-150, 4 БОЛЕЕ 150 МЛ"]
HABIT_SHORT = {"Стаж курения": "стаж курения", "Сигарет в день (ШТУК)": "сигарет/день",
               "Стаж алкоголя": "стаж алкоголя",
               "Алкоголя в день 1- 50 МЛ, 2-100, 3-150, 4 БОЛЕЕ 150 МЛ": "доза алкоголя"}
DERIVED = ["число диагнозов", "здоровые"]       # функции от диагнозов -> утечка
CIG_CAP = 40                                       # >2 пачек/день считаем выбросом (в данных есть 120)
SNP_PANELS = {                                     # панели генотипирования (по покрытию)
    "A": ["ACE", "AGTR1", "AGT T174M", "AGT M235T", "NOS E298D", "APOC3 -455",
          "APOC3 -482", "LPL Ser447Stop", "LPL N291S", "APOE L28P", "ABCA1 R219K",
          "PON1 -107", "PON1 L54M", "PON1 Q192R"],
    "B": ["F2 20210", "F5 R506Q", "PAI-1 -675", "FGB -455", "GPIIA L33P", "MTHFR 677",
          "F7 R353Q", "GPIA 807", "GP1BA -5", "SELPLG"],
    "C": ["CYP2C9 *2", "CYP2C9 *3"],
}


def clean(raw: pd.DataFrame):
    """Возвращает (чистый DataFrame, список записей журнала очистки)."""
    log = []
    names = list(raw.columns)
    out = pd.DataFrame(index=raw.index)
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")

    out["id"] = num("Номер")

    # --- демография -------------------------------------------------------
    # Два столбца возраста почти не коррелируют (r ~ 0.2); 'возраст' (блок ДЕМОГРАФИЯ)
    # сильно связан с АГ/атеросклерозом/ИБС (AUC 0.71-0.76), 'ВОЗРАСТ (ПОЛН, ЛЕТ)' -- нет (0.53-0.59).
    out["age"] = num("возраст")
    log.append("age: взят столбец 'возраст'; 'ВОЗРАСТ (ПОЛН, ЛЕТ)' отброшен как несогласованный (r~0.2)")
    out["male"] = (raw["ПОЛ"].astype(str).str.strip().str.lower() == "м").astype(float)
    eth = raw["ЭТНОГРУППА"].astype(str).str.strip().str.lower()
    out["non_russian"] = (eth != "русск").astype(float)
    log.append("этногруппа -> бинарный non_russian (307 из 338 'русск', остальные 10 групп слишком редки)")

    # --- привычки ---------------------------------------------------------
    for c in HABITS:
        out[HABIT_SHORT[c]] = num(c)
    n_cap = int((out["сигарет/день"] > CIG_CAP).sum())
    out["сигарет/день"] = out["сигарет/день"].clip(upper=CIG_CAP)
    log.append(f"сигарет/день: {n_cap} значений >{CIG_CAP} обрезано до {CIG_CAP}")

    # --- диагнозы ---------------------------------------------------------
    dz_cols = [c for c in names if c.lower().startswith("дз")]
    for c in dz_cols:
        s = num(c)
        bad = (~s.isin([0, 1])) & s.notna()
        if bad.any():
            log.append(f"{c}: {int(bad.sum())} значение(й) вне {{0,1}} ({s[bad].tolist()}) -> NaN")
            s[bad] = np.nan
        out["Дз " + re.sub(r"^дз\s*", "", c, flags=re.I).strip()] = s
    for c in ["гипотиреоз", "гипертиреоз"]:
        out["Дз " + c] = num(c)

    # --- SNP: тройка dummy (AA/AB/BB) -> аддитивный код 0/1/2 --------------
    snp_cols = [c for c in names if raw_block(raw, c) == "ГЕНЕТИЧЕСКИЕ ПОЛИМОРФИЗМЫ"]
    triples = [snp_cols[i:i + 3] for i in range(0, len(snp_cols), 3)]
    for t in triples:
        name = re.sub(r"\s+[A-Za-z0-9/*]+$", "", t[0]).strip()   # убрать хвост-генотип
        name = name.replace("  ", " ")
        g = raw[t].apply(pd.to_numeric, errors="coerce")
        have = g.notna().all(axis=1)
        ok = have & (g.sum(axis=1) == 1)
        n_bad = int((have & ~ok).sum())
        if n_bad:
            log.append(f"SNP {name}: {n_bad} строк(а) с некорректной суммой dummy (≠1) -> NaN")
        code = g.iloc[:, 1] + 2 * g.iloc[:, 2]          # число копий 2-го аллеля
        out["snp:" + name] = code.where(ok)
    return out, log


def raw_block(raw, col):
    return raw.attrs.get("blocks", {}).get(col)


def load_clean(path=DATA_PATH):
    df, blocks = load_raw(path)
    df.attrs["blocks"] = blocks
    return clean(df)


def read_clean_csv():
    return pd.read_csv(CLEAN_PATH)


# ----------------------------------------------------------------------------
# 3. Описание признаков / целей
# ----------------------------------------------------------------------------
CLIN = ["age", "male", "non_russian", "стаж курения", "сигарет/день",
        "стаж алкоголя", "доза алкоголя"]


def snp_cols(df, panel):
    return [f"snp:{n}" for n in SNP_PANELS[panel] if f"snp:{n}" in df.columns]


def eligible_targets(df, min_pos=20):
    dz = [c for c in df.columns if c.startswith("Дз ")]
    res = []
    for c in dz:
        s = df[c].dropna()
        if (s == 1).sum() >= min_pos:
            res.append(c)
    return sorted(res, key=lambda c: -(df[c] == 1).sum())


def panel_subset(df, panel, min_cov=0.7):
    """Пациенты, у которых панель SNP измерена (почти) полностью."""
    cols = snp_cols(df, panel)
    return df[df[cols].notna().mean(axis=1) >= min_cov].copy()


# ----------------------------------------------------------------------------
# 4. Модели
# ----------------------------------------------------------------------------
def make_lr(l1_ratio=1.0, C=1.0, **kw):
    """Логистическая регрессия: l1_ratio=1 -> L1, 0 -> L2, между -> elastic net.
    Работает и в sklearn >= 1.8 (параметр penalty устарел), и в более старых."""
    ver = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    if ver >= (1, 8):
        solver = "liblinear" if l1_ratio in (0.0, 1.0) else "saga"
        return LogisticRegression(C=C, l1_ratio=l1_ratio, solver=solver, max_iter=5000, **kw)
    if l1_ratio == 1.0:
        return LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000, **kw)
    if l1_ratio == 0.0:
        return LogisticRegression(penalty="l2", C=C, max_iter=5000, **kw)
    return LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=l1_ratio, C=C,
                              max_iter=5000, **kw)


class BlockScaler(BaseEstimator, TransformerMixin):
    """Умножает столбцы блока b на вес w_b.

    После стандартизации это эквивалентно блочному L1-штрафу  sum_b (lambda/w_b) ||beta_b||_1:
    большой вес -> слабее штраф на блок. Веса подбираются внутренней CV --
    так в модель вводится учёт разной информативности разнородных блоков признаков.
    """
    def __init__(self, blocks=None, w_snp=1.0):
        self.blocks = blocks          # массив длины n_features: 0 = клинические, 1 = SNP
        self.w_snp = w_snp

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        w = np.where(np.asarray(self.blocks) == 1, self.w_snp, 1.0)
        return np.asarray(X) * w
