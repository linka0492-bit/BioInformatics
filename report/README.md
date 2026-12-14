# Поиск биомаркеров: код и отчёт

Данные (конфиденциальные, реальные пациенты) в репозиторий НЕ входят.

## Запуск
1. `pip install -r requirements.txt`
2. Положите `Polymorphismy_test_set.xls` (или .xlsx) в `data/`.
3. По порядку:
   ```
   python 01_prepare_data.py                      # очистка -> data/clean.csv, results/*
   python 02_experiments.py --exp 1 --repeats 5   # сравнение методов (~3 мин)
   python 02_experiments.py --exp 2 --repeats 5   # вклад SNP (~10 мин, возобновляемо)
   python 03_stability_permutation.py --part perm --set clin --n-perm 100
   python 03_stability_permutation.py --part perm --set snpB --n-perm 50
   python 03_stability_permutation.py --part stab
   python 03_stability_permutation.py --part graph
   python 04_figures_tables.py                    # рисунки и таблицы для отчёта
   python 05_public_datasets.py --data wdbc           # публичные данные (офлайн, ~3 мин)
   python 05_public_datasets.py --data wdbc_control   # позитивный контроль p>>n (~1 мин)
   pip install ucimlrepo                              # нужен интернет:
   python 05_public_datasets.py --data heart          # UCI Heart Disease (id=45)
   python 05_public_datasets.py --data ckd            # UCI Chronic Kidney Disease (id=336)
   cd report && xelatex report.tex && xelatex report.tex
   ```
Скрипты 02 и 03 сохраняют результат по каждому диагнозу и при повторном запуске
пропускают готовое (`--force` пересчитывает). `results/` содержит агрегаты
(без данных пациентов), по которым построен отчёт.

## Файлы
- `common.py` -- загрузка, очистка, кодирование SNP, блочный масштабатор, модели
- `05_public_datasets.py` -- та же процедура на публичных данных (heart/ckd в среде без интернета не запускались)
- `01`..`04` -- этапы эксперимента; `report/report.tex|pdf` -- отчёт (4 стр.)
