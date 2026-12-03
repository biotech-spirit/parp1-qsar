r"""
ПРОВЕРКА A2: порог классификатора (PLAN_DORABOTKI.md).

РЕШЕНИЯ, ЗАФИКСИРОВАННЫЕ ДО ПРОГОНА (чтобы не подгонять под ответ):
  - Целевая метрика для выбора порога: СБАЛАНСИРОВАННАЯ ДОЛЯ ВЕРНЫХ
    (balanced accuracy). Обоснование: она симметрична к обоим классам —
    в отличие от F1, которая игнорирует верно отвергнутые неактивные;
    при доле активных ~0.52 обе метрики осмысленны, но balanced accuracy
    не поощряет сдвиг порога в сторону большего класса. F1 считаем тоже,
    как справочную.
  - Сетка порогов: 0.05–0.95 шагом 0.05 (19 значений).
  - Порог выбирается ТОЛЬКО по out-of-fold предсказаниям ОБУЧЕНИЯ.
    Тест открывается один раз, после выбора, для финальной оценки.
  - CV: StratifiedGroupKFold(5) по каркасам внутри строгого train —
    та же схема, что при подборе параметров в final_eval.py.
    ОГРАНИЧЕНИЕ (узел 4б route_map): CV по публикациям внутри строгого
    train невозможна из-за связности, поэтому порог, как и параметры,
    подбирается слегка оптимистично. Это фиксируем в протоколе.
  - Модель: лес sqrt/leaf=1, 300 деревьев, зерно 42 — параметры НЕ
    переподбираются. Базовая версия — ахиральная (см. A1: сдвиги ≤0.03).

Дополнительно (часть A3): показываем, что внутрисерийные метрики
(Спирмен, R2, сдвиги серий) вычисляются по РЕГРЕССИОННЫМ предсказаниям
и от порога классификации не зависят вовсе; внутри-AUC зависит от
вероятностей, а не от порога. Главные выводы работы к порогу нечувствительны
по построению.

Записывает results/проверки/threshold_cv.txt и threshold_cv_curve.csv

Запуск (из корня проекта):
    .\.venv\Scripts\python.exe src\threshold_cv.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fingerprints as fp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "проверки"

ЗЕРНО = 42
ДЕРЕВЬЕВ = 300
ЛЕС = {"max_features": "sqrt", "min_samples_leaf": 1}
ПОРОГИ = np.round(np.arange(0.05, 0.951, 0.05), 2)


def метрики(y, вер, порог):
    к = (вер >= порог).astype(int)
    return {"F1": f1_score(y, к, zero_division=0),
            "сбал": balanced_accuracy_score(y, к),
            "точн": precision_score(y, к, zero_division=0),
            "полн": recall_score(y, к, zero_division=0)}


def лес():
    return RandomForestClassifier(n_estimators=ДЕРЕВЬЕВ, random_state=ЗЕРНО,
                                  n_jobs=-1, **ЛЕС)


def main() -> int:
    train = pd.read_csv(ROOT / "data/processed/train_strict.csv",
                        encoding="utf-8-sig")
    test = pd.read_csv(ROOT / "data/processed/test_strict.csv",
                       encoding="utf-8-sig")
    мтр = fp.молекулы_из_smiles(train["canonical_smiles"])[0]
    мте = fp.молекулы_из_smiles(test["canonical_smiles"])[0]
    ген = fp.получить_генератор()
    Xtr, Xte = fp.матрица_признаков(мтр, ген), fp.матрица_признаков(мте, ген)
    y = train["активный"].to_numpy()
    группы = train["scaffold"].to_numpy()

    # --- Out-of-fold вероятности на обучении --------------------------------
    print("out-of-fold вероятности (5 частей по каркасам)...", flush=True)
    oof = np.full(len(train), np.nan)
    разб = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=ЗЕРНО)
    for об, пр in разб.split(Xtr, y, группы):
        assert not (set(группы[об]) & set(группы[пр]))
        м = лес().fit(Xtr[об], y[об])
        oof[пр] = м.predict_proba(Xtr[пр])[:, 1]
    assert not np.isnan(oof).any()

    кривая = []
    for п in ПОРОГИ:
        м = метрики(y, oof, п)
        кривая.append({"порог": п, **{f"CV_{k}": round(v, 4)
                                      for k, v in м.items()}})
    кр = pd.DataFrame(кривая)
    OUT.mkdir(parents=True, exist_ok=True)
    кр.to_csv(OUT / "threshold_cv_curve.csv", index=False,
              encoding="utf-8-sig")

    лучший = float(кр.loc[кр["CV_сбал"].idxmax(), "порог"])
    лучший_f1 = float(кр.loc[кр["CV_F1"].idxmax(), "порог"])

    # --- Тест открывается здесь, один раз -----------------------------------
    print("финальная модель, тест...", flush=True)
    м = лес().fit(Xtr, y)
    вер_те = м.predict_proba(Xte)[:, 1]
    y_те = test["активный"].to_numpy()

    L = []
    L.append("ПРОВЕРКА A2: порог классификатора. Решения зафиксированы до")
    L.append("прогона: цель — balanced accuracy; сетка 0.05–0.95 шаг 0.05;")
    L.append("выбор ТОЛЬКО по out-of-fold на обучении; лес sqrt/leaf=1,")
    L.append("300 деревьев, зерно 42; CV по каркасам (по публикациям внутри")
    L.append("строгого train невозможна — связность, узел 4б; порог, как и")
    L.append("параметры, слегка оптимистичен).")
    L.append("")
    L.append("КРИВАЯ НА ОБУЧЕНИИ (out-of-fold):")
    L.append(f"{'порог':>6}{'CV_F1':>8}{'CV_сбал':>9}{'CV_точн':>9}{'CV_полн':>9}")
    for _, r in кр.iterrows():
        L.append(f"{r['порог']:>6.2f}{r['CV_F1']:>8.4f}{r['CV_сбал']:>9.4f}"
                 f"{r['CV_точн']:>9.4f}{r['CV_полн']:>9.4f}")
    L.append("")
    L.append(f"Выбранный порог (максимум balanced accuracy): {лучший:.2f}")
    L.append(f"(справочно: максимум F1 при {лучший_f1:.2f})")
    L.append("")
    L.append("ТЕСТ (открыт один раз после выбора):")
    L.append(f"{'порог':>6}{'F1':>8}{'сбал':>8}{'точн':>8}{'полн':>8}")
    for п in sorted({0.5, лучший}):
        мт = метрики(y_те, вер_те, п)
        L.append(f"{п:>6.2f}{мт['F1']:>8.4f}{мт['сбал']:>8.4f}"
                 f"{мт['точн']:>8.4f}{мт['полн']:>8.4f}")
    L.append("")
    L.append("ЧАСТЬ A3 (нечувствительность выводов к порогу):")
    L.append("Главные выводы работы — регрессионные: Спирмен внутри серий,")
    L.append("R2 внутри серий, смещение серий, сжатие предсказаний. Они")
    L.append("считаются по предсказаниям РЕГРЕССОРА и от порога классификации")
    L.append("не зависят по построению. Внутри-AUC считается по вероятностям")
    L.append("и от порога тоже не зависит. Порог влияет ТОЛЬКО на точность/")
    L.append("полноту/F1/сбалансированную долю верных — то есть ровно на те")
    L.append("метрики, которые в работе вторичны.")

    отчёт = "\n".join(L)
    (OUT / "threshold_cv.txt").write_text(отчёт, encoding="utf-8")
    print("\n" + отчёт)
    print(f"\nСохранено: {OUT / 'threshold_cv.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
