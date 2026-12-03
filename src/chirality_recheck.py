r"""
ПРОВЕРКА A1: что меняет includeChirality=True (PLAN_DORABOTKI.md).

Дизайн. СТРОГОЕ деление, те же параметры леса, что выбраны в final_eval
(sqrt / leaf=1, 300 деревьев, зерно 42). Параметры НЕ переподбираются:
задача — парное сравнение «ахиральный / хиральный» при прочих равных,
а не новый подбор. Ахиральная модель пересчитывается в том же прогоне,
чтобы сравнение было строго на одних данных и одном зерне; её метрики
должны совпасть с results/final_evaluation.txt (0.862 / 0.913 / 0.347) —
это контроль воспроизводимости.

Снимаем: ROC-AUC, точность, полнота, F1, сбалансированная доля верных;
RMSE, MAE, R2; метрики ВНУТРИ серий (та же процедура, что в confidence.py);
парные различия предсказаний по молекулам.

Отдельно: зеркальная пара CHEMBL5083752 / CHEMBL5089136 (ΔpIC50 = 1.99,
doubts.md п.10) — предсказания обеих моделей для обоих энантиомеров.

Записывает results/проверки/chirality_recheck.txt и .csv

Запуск (из корня проекта):
    .\.venv\Scripts\python.exe src\chirality_recheck.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, mean_absolute_error,
                             mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fingerprints as fp_ах  # noqa: E402
import fingerprints_chiral as fp_х  # noqa: E402
from confidence import метрики_внутри, серии  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "results" / "проверки"

ЗЕРНО = 42
ДЕРЕВЬЕВ = 300
ЛЕС = {"max_features": "sqrt", "min_samples_leaf": 1}

ЗЕРКАЛЬНАЯ_ПАРА = ("CHEMBL5083752", "CHEMBL5089136")


def модели():
    return (
        RandomForestClassifier(n_estimators=ДЕРЕВЬЕВ, random_state=ЗЕРНО,
                               n_jobs=-1, **ЛЕС),
        RandomForestRegressor(n_estimators=ДЕРЕВЬЕВ, random_state=ЗЕРНО,
                              n_jobs=-1, **ЛЕС),
    )


def прогнать(train, test, ген):
    мтр, пл = fp_ах.молекулы_из_smiles(train["canonical_smiles"])
    assert not пл, f"нечитаемые SMILES в обучении: {пл}"
    мте, пл = fp_ах.молекулы_из_smiles(test["canonical_smiles"])
    assert not пл, f"нечитаемые SMILES в тесте: {пл}"
    Xtr = fp_ах.матрица_признаков(мтр, ген)
    Xte = fp_ах.матрица_признаков(мте, ген)

    мк, мр = модели()
    мк.fit(Xtr, train["активный"])
    мр.fit(Xtr, train["pIC50"])
    вер = мк.predict_proba(Xte)[:, 1]
    пред = мр.predict(Xte)
    y_кл = test["активный"].to_numpy()
    y_рег = test["pIC50"].to_numpy()
    класс = (вер >= 0.5).astype(int)

    метрики = {
        "ROC_AUC": roc_auc_score(y_кл, вер),
        "точность": precision_score(y_кл, класс, zero_division=0),
        "полнота": recall_score(y_кл, класс, zero_division=0),
        "F1": f1_score(y_кл, класс, zero_division=0),
        "сбаланс_доля_верных": balanced_accuracy_score(y_кл, класс),
        "доля_верных": accuracy_score(y_кл, класс),
        "RMSE": float(np.sqrt(mean_squared_error(y_рег, пред))),
        "MAE": float(mean_absolute_error(y_рег, пред)),
        "R2": float(r2_score(y_рег, пред)),
    }

    вн = test.copy()
    вн["y_кл"], вн["y_рег"] = y_кл, y_рег
    вн["вер"], вн["пред"] = вер, пред
    метрики.update(метрики_внутри(вн))
    return вер, пред, метрики


def main() -> int:
    файлы = sorted(RAW_DIR.glob("chembl3105_activities_*.csv"))
    if not файлы:
        print("ОСТАНОВКА: нет сырой выгрузки")
        return 1
    сыр = pd.read_csv(файлы[-1], encoding="utf-8-sig", low_memory=False)
    док = (сыр[сыр["standard_type"] == "IC50"]
           [["molecule_chembl_id", "document_chembl_id"]]
           .dropna().drop_duplicates())

    train = pd.read_csv(PROC_DIR / "train_strict.csv", encoding="utf-8-sig")
    test = pd.read_csv(PROC_DIR / "test_strict.csv", encoding="utf-8-sig")
    test = test.copy()
    test["серия"] = серии(test, док)
    print(f"обучение {len(train)}, тест {len(test)}, "
          f"серий в тесте {test['серия'].nunique()}", flush=True)

    print("прогон АХИРАЛЬНЫЙ (контроль воспроизводимости)...", flush=True)
    вер_а, пред_а, м_а = прогнать(train, test, fp_ах.получить_генератор())
    print("прогон ХИРАЛЬНЫЙ...", flush=True)
    вер_х, пред_х, м_х = прогнать(train, test, fp_х.получить_генератор())

    # --- Парная таблица предсказаний по молекулам --------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    таб = test[["molecule_chembl_id", "canonical_smiles", "pIC50",
                "активный", "серия"]].copy()
    таб["вер_ахирал"], таб["вер_хирал"] = вер_а, вер_х
    таб["пред_ахирал"], таб["пред_хирал"] = пред_а, пред_х
    таб.to_csv(OUT_DIR / "chirality_recheck_predictions.csv", index=False,
               encoding="utf-8-sig")

    # --- Сводка метрик ------------------------------------------------------
    порядок = ["ROC_AUC", "точность", "полнота", "F1", "сбаланс_доля_верных",
               "доля_верных", "RMSE", "MAE", "R2",
               "внутри_ROC_AUC", "внутри_Спирмен", "внутри_внутри_R2"]
    порядок = [k for k in порядок if k in м_а] + \
              [k for k in м_а if k not in порядок]
    строки = []
    for k in порядок:
        строки.append({"метрика": k,
                       "ахиральная": round(м_а[k], 4),
                       "хиральная": round(м_х[k], 4),
                       "разница": round(м_х[k] - м_а[k], 4)})
    свод = pd.DataFrame(строки)
    свод.to_csv(OUT_DIR / "chirality_recheck.csv", index=False,
                encoding="utf-8-sig")

    L = []
    L.append("ПРОВЕРКА A1: includeChirality=True. Строгое деление, лес")
    L.append("sqrt/leaf=1, 300 деревьев, зерно 42. Параметры НЕ подбирались.")
    L.append(f"Обучение {len(train)}, тест {len(test)} "
             f"({test['серия'].nunique()} серий).")
    L.append("")
    L.append("Контроль воспроизводимости: ахиральный прогон должен дать")
    L.append("ROC-AUC 0.862 / RMSE 0.913 / R2 0.347 (final_evaluation.txt).")
    L.append(f"Получено: ROC-AUC {м_а['ROC_AUC']:.3f} / "
             f"RMSE {м_а['RMSE']:.3f} / R2 {м_а['R2']:.3f}.")
    L.append("")
    L.append(f"{'метрика':<22}{'ахиральная':>12}{'хиральная':>12}"
             f"{'разница':>10}")
    for s in строки:
        L.append(f"{s['метрика']:<22}{s['ахиральная']:>12.4f}"
                 f"{s['хиральная']:>12.4f}{s['разница']:>+10.4f}")
    L.append("")
    d = пред_х - пред_а
    L.append("Парные различия предсказаний (хиральная минус ахиральная):")
    L.append(f"  регрессия: |Δ| медиана {np.median(np.abs(d)):.4f}, "
             f"макс {np.abs(d).max():.4f}; Δ>0.5 у {(np.abs(d)>0.5).sum()} "
             f"молекул из {len(d)}")
    dv = вер_х - вер_а
    L.append(f"  вероятность: |Δ| медиана {np.median(np.abs(dv)):.4f}, "
             f"макс {np.abs(dv).max():.4f}")
    L.append("")

    # --- Зеркальная пара ----------------------------------------------------
    L.append("ЗЕРКАЛЬНАЯ ПАРА (doubts п.10, ΔpIC50 = 1.99):")
    for мид in ЗЕРКАЛЬНАЯ_ПАРА:
        строка = таб[таб["molecule_chembl_id"] == мид]
        if строка.empty:
            где = "обучении" if мид in set(train["molecule_chembl_id"]) \
                else "ОТСУТСТВУЕТ в данных"
            L.append(f"  {мид}: в тесте нет ({где})")
            continue
        r = строка.iloc[0]
        L.append(f"  {мид}: pIC50 {r['pIC50']:.2f} | "
                 f"пред_ахирал {r['пред_ахирал']:.3f} | "
                 f"пред_хирал {r['пред_хирал']:.3f} | "
                 f"вер_ахирал {r['вер_ахирал']:.3f} | "
                 f"вер_хирал {r['вер_хирал']:.3f}")
    пара = таб[таб["molecule_chembl_id"].isin(ЗЕРКАЛЬНАЯ_ПАРА)]
    if len(пара) == 2:
        L.append(f"  Δ предсказаний ахиральной: "
                 f"{abs(пара['пред_ахирал'].diff().iloc[-1]):.3f} "
                 f"(должна быть 0 — отпечатки одинаковые)")
        L.append(f"  Δ предсказаний хиральной: "
                 f"{abs(пара['пред_хирал'].diff().iloc[-1]):.3f} "
                 f"при истинной Δ 1.99")
    L.append("")

    отчёт = "\n".join(L)
    (OUT_DIR / "chirality_recheck.txt").write_text(отчёт, encoding="utf-8")
    print("\n" + отчёт)
    print(f"\nСохранено: {OUT_DIR / 'chirality_recheck.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
