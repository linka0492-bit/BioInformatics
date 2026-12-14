"""
01_prepare_data.py -- очистка выборки и описательная статистика.

Запуск:  python 01_prepare_data.py [путь_к_xls]
Создаёт: data/clean.csv (локально, НЕ распространять!), results/*.csv с агрегатами.
"""
import sys
import numpy as np
import pandas as pd
from common import (load_clean, CLEAN_PATH, RESULTS, DATA_PATH, CLIN, SNP_PANELS,
                    snp_cols, eligible_targets, panel_subset)

path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
df, log = load_clean(path)
RESULTS.mkdir(parents=True, exist_ok=True)
CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(CLEAN_PATH, index=False)

print(f"Пациентов: {len(df)}, столбцов после кодирования: {df.shape[1]}")
print("\nЖурнал очистки:")
for l in log:
    print("  -", l)
pd.Series(log, name="cleaning_step").to_csv(RESULTS / "cleaning_log.csv", index=False)

# --- диагнозы: распространённость --------------------------------------------
dz = [c for c in df.columns if c.startswith("Дз ")]
rows = []
for c in dz:
    s = df[c].dropna()
    rows.append({"target": c, "n": len(s), "pos": int((s == 1).sum()),
                 "prev": float((s == 1).mean())})
prev = pd.DataFrame(rows).sort_values("pos", ascending=False)
const = prev[prev.pos == 0]
prev.to_csv(RESULTS / "diagnoses_prevalence.csv", index=False)
print(f"\nДиагнозов: {len(dz)}, из них без единого положительного случая: {len(const)} (исключаются)")
print("Цели для экспериментов (>=20 положительных):")
print(prev[prev.pos >= 20].to_string(index=False))

# --- панели генотипирования ----------------------------------------------------
cov = []
for p in "ABC":
    cols = snp_cols(df, p)
    sub = panel_subset(df, p)
    cov.append({"panel": p, "n_snp": len(cols), "n_patients": len(sub)})
cov = pd.DataFrame(cov)
cov.to_csv(RESULTS / "panel_coverage.csv", index=False)
print("\nПокрытие панелей SNP (пациенты с измеренной панелью):")
print(cov.to_string(index=False))

# --- описательные статистики клинических признаков ----------------------------
desc = df[CLIN].describe().T
desc["missing"] = df[CLIN].isna().sum()
desc.to_csv(RESULTS / "clinical_describe.csv")
print("\nКлинические признаки:")
print(desc.round(2).to_string())
