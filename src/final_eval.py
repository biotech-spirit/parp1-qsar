r"""
ИТОГОВАЯ ОЦЕНКА. Тест открывается здесь, один раз.

ЧТО СРАВНИВАЕТСЯ И ЗАЧЕМ.
Прогоняются ДВА независимых конвейера целиком:

  1. "по каркасам"  - прежнее деление (src/split_scaffold.py). Разводит
     каркасы Мюрки, как требуют методички и как делают в статьях. Измерено:
     686 из 691 тестовых молекул (99%) делят публикацию с обучающими, у 52%
     есть структурно близкий аналог в обучении.
  2. "строгое"      - деление по компонентам графа "каркас ИЛИ публикация"
     (src/split_strict.py). Общих каркасов 0, общих публикаций 0, молекул со
     сходством выше 0.80 в обучении - 0.0%.

РАЗНИЦА МЕЖДУ ДВУМЯ ОЦЕНКАМИ И ЕСТЬ ИЗМЕРЕННАЯ ВЕЛИЧИНА ЗАВЫШЕНИЯ, которое
даёт стандартное скаффолдное деление на данных ChEMBL. Это не рассуждение,
а число, и оно и есть главный результат работы.

ЧЕСТНОСТЬ ПРОЦЕДУРЫ. Внутри КАЖДОГО конвейера параметры подбираются заново,
перекрёстной проверкой по каркасам ВНУТРИ его собственной обучающей части.
Иначе возникает утечка: прежние параметры выбирались по прежнему обучению, а
часть тех молекул попадает в новый тест. Канал слабый (выбор одного варианта
из нескольких), но закрыть его дешевле, чем оправдываться.

Тест каждого конвейера читается РОВНО ОДИН РАЗ - в самом конце, после того
как параметры выбраны. После этого никакие правки моделей не допускаются:
любая правка "по результатам теста" лишит его независимости.

ОГРАНИЧЕНИЕ, которое надо назвать в тексте работы: внутри обучающей части
строгого деления нарезать части перекрёстной проверки, разделённые ПО
ПУБЛИКАЦИЯМ, невозможно - она связна по построению. Поэтому подбор
параметров в обоих конвейерах идёт по каркасам и остаётся слегка
оптимистичным. Решает итоговая оценка на тесте.

Записывает results/final_evaluation.txt и .csv

Запуск (из корня проекта), минут 20-30:
    .\.venv\Scripts\python.exe src\final_eval.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fingerprints as fp  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42
ЧАСТЕЙ = 5

# Те же сетки, что при подборе на прежнем обучении. Менять их здесь нельзя:
# если расширить сетку для одного конвейера, сравнение перестанет быть
# сравнением делений и станет сравнением сеток.
СЕТКА_C = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
ВИДЫ_ШТРАФА = [("l2", 0.0), ("l1", 1.0)]
СЕТКА_ALPHA = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
ЛЕС = [
    {"max_features": "sqrt", "min_samples_leaf": 1},
    {"max_features": "sqrt", "min_samples_leaf": 5},
    {"max_features": 0.05, "min_samples_leaf": 1},
]
ДЕРЕВЬЕВ = 300

ДЕЛЕНИЯ = [
    ("по каркасам", "train.csv", "test.csv"),
    ("строгое", "train_strict.csv", "test_strict.csv"),
]


def признаки(df, ген):
    """SMILES -> матрица отпечатков. Отбрасывает нечитаемые молекулы."""
    мол, плохие = fp.молекулы_из_smiles(df["canonical_smiles"])
    if плохие:
        df = df.drop(index=плохие).reset_index(drop=True)
        мол = [m for m in мол if m is not None]
    return df, fp.матрица_признаков(мол, ген)


def подобрать_классификатор(X, y, группы):
    """Перекрёстная проверка по каркасам ВНУТРИ обучения -> лучший вариант.

    Возвращает (функция-создатель, подпись, оценка по проверке).
    Модель создаётся заново для каждой части - иначе она сохранит знания
    с предыдущих прогонов, и проверка станет фикцией.
    """
    разб = StratifiedGroupKFold(n_splits=ЧАСТЕЙ, shuffle=True,
                                random_state=RANDOM_STATE)
    варианты = []
    for штраф, доля in ВИДЫ_ШТРАФА:
        for C in СЕТКА_C:
            варианты.append((
                f"логрег {штраф}, C={C}",
                lambda д=доля, с=C: LogisticRegression(
                    l1_ratio=д, C=с, solver="liblinear", max_iter=5000,
                    random_state=RANDOM_STATE)))
    for в in ЛЕС:
        подпись = "лес " + ", ".join(f"{k}={v}" for k, v in в.items())
        варианты.append((подпись, lambda в=в: RandomForestClassifier(
            n_estimators=ДЕРЕВЬЕВ, random_state=RANDOM_STATE, n_jobs=-1, **в)))

    лучшее = (-np.inf, None, None)
    for подпись, создать in варианты:
        оценки = []
        for об, пр in разб.split(X, y, группы):
            if set(группы[об]) & set(группы[пр]):
                raise RuntimeError("каркас попал в обе половины части")
            м = создать()
            м.fit(X[об], y[об])
            оценки.append(roc_auc_score(y[пр], м.predict_proba(X[пр])[:, 1]))
        ср = float(np.mean(оценки))
        print(f"    {подпись:34} ROC-AUC {ср:.3f}", flush=True)
        if ср > лучшее[0]:
            лучшее = (ср, создать, подпись)
    return лучшее[1], лучшее[2], лучшее[0]


def подобрать_регрессор(X, y, группы):
    разб = GroupKFold(n_splits=ЧАСТЕЙ, shuffle=True, random_state=RANDOM_STATE)
    варианты = [(f"Ridge alpha={a}",
                 lambda a=a: Ridge(alpha=a, random_state=RANDOM_STATE))
                for a in СЕТКА_ALPHA]
    for в in ЛЕС:
        подпись = "лес " + ", ".join(f"{k}={v}" for k, v in в.items())
        варианты.append((подпись, lambda в=в: RandomForestRegressor(
            n_estimators=ДЕРЕВЬЕВ, random_state=RANDOM_STATE, n_jobs=-1, **в)))

    лучшее = (np.inf, None, None)
    for подпись, создать in варианты:
        оценки = []
        for об, пр in разб.split(X, y, группы):
            if set(группы[об]) & set(группы[пр]):
                raise RuntimeError("каркас попал в обе половины части")
            м = создать()
            м.fit(X[об], y[об])
            оценки.append(np.sqrt(mean_squared_error(y[пр], м.predict(X[пр]))))
        ср = float(np.mean(оценки))
        print(f"    {подпись:34} RMSE {ср:.3f}", flush=True)
        if ср < лучшее[0]:
            лучшее = (ср, создать, подпись)
    return лучшее[1], лучшее[2], лучшее[0]


def main() -> int:
    ген = fp.получить_генератор()
    итоги = []

    for имя, файл_tr, файл_te in ДЕЛЕНИЯ:
        п_tr, п_te = PROC_DIR / файл_tr, PROC_DIR / файл_te
        if not п_tr.exists() or not п_te.exists():
            print(f"ОСТАНОВКА: нет файлов для деления '{имя}'")
            return 1
        print(f"\n{'='*70}\nДЕЛЕНИЕ: {имя}\n{'='*70}", flush=True)
        train = pd.read_csv(п_tr, encoding="utf-8-sig")
        train, Xtr = признаки(train, ген)
        группы = train["scaffold"].to_numpy()
        print(f"обучение: {len(train)} молекул, "
              f"{train['scaffold'].nunique()} каркасов, "
              f"активных {train['активный'].mean():.2f}")

        # --- Подбор параметров: ТОЛЬКО по обучению --------------------------
        print("\n  подбор классификатора (перекрёстная проверка по каркасам):")
        yc = train["активный"].to_numpy()
        созд_к, подп_к, cv_к = подобрать_классификатор(Xtr, yc, группы)
        print(f"  выбрано: {подп_к} (ROC-AUC по проверке {cv_к:.3f})")

        print("\n  подбор регрессора:")
        yr = train["pIC50"].to_numpy()
        созд_р, подп_р, cv_р = подобрать_регрессор(Xtr, yr, группы)
        print(f"  выбрано: {подп_р} (RMSE по проверке {cv_р:.3f})")

        # --- ТЕСТ ОТКРЫВАЕТСЯ ЗДЕСЬ, ОДИН РАЗ ------------------------------
        print(f"\n  >>> открываю тест: {файл_te}", flush=True)
        test = pd.read_csv(п_te, encoding="utf-8-sig")
        test, Xte = признаки(test, ген)
        print(f"  тест: {len(test)} молекул, активных "
              f"{test['активный'].mean():.2f}")

        yc_te = test["активный"].to_numpy()
        yr_te = test["pIC50"].to_numpy()

        # Классификация: пустышка и выбранная модель.
        # Пустышка нужна отдельно для КАЖДОГО деления: доля активных в их
        # тестах разная (0.59 против 0.52), значит и точка отсчёта разная.
        пуст = DummyClassifier(strategy="prior", random_state=RANDOM_STATE)
        пуст.fit(Xtr, yc)
        модель = созд_к()
        модель.fit(Xtr, yc)
        пред = модель.predict(Xte)
        вер = модель.predict_proba(Xte)[:, 1]

        пустр = DummyRegressor(strategy="mean")
        пустр.fit(Xtr, yr)
        модельр = созд_р()
        модельр.fit(Xtr, yr)
        предр = модельр.predict(Xte)

        итоги.append({
            "деление": имя,
            "обучение_молекул": len(train),
            "тест_молекул": len(test),
            "тест_доля_активных": round(float(test["активный"].mean()), 3),
            "модель_класс": подп_к,
            "CV_ROC_AUC": round(cv_к, 3),
            "ТЕСТ_ROC_AUC": round(roc_auc_score(yc_te, вер), 3),
            "ТЕСТ_точность": round(precision_score(yc_te, пред,
                                                   zero_division=0), 3),
            "ТЕСТ_полнота": round(recall_score(yc_te, пред,
                                               zero_division=0), 3),
            "ТЕСТ_F1": round(f1_score(yc_te, пред, zero_division=0), 3),
            "ТЕСТ_доля_верных": round(accuracy_score(yc_te, пред), 3),
            "ТЕСТ_сбаланс": round(balanced_accuracy_score(yc_te, пред), 3),
            "пустышка_ROC_AUC": round(
                roc_auc_score(yc_te, пуст.predict_proba(Xte)[:, 1]), 3),
            "модель_регр": подп_р,
            "CV_RMSE": round(cv_р, 3),
            "ТЕСТ_RMSE": round(float(np.sqrt(mean_squared_error(yr_te, предр))), 3),
            "ТЕСТ_MAE": round(float(mean_absolute_error(yr_te, предр)), 3),
            "ТЕСТ_R2": round(float(r2_score(yr_te, предр)), 3),
            "пустышка_RMSE": round(float(np.sqrt(mean_squared_error(
                yr_te, пустр.predict(Xte)))), 3),
        })

    df = pd.DataFrame(итоги)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "final_evaluation.csv", index=False,
              encoding="utf-8-sig")

    a = df[df["деление"] == "по каркасам"].iloc[0]
    b = df[df["деление"] == "строгое"].iloc[0]
    отчёт = [
        "ИТОГОВАЯ ОЦЕНКА НА ТЕСТЕ. Тест каждого деления открыт один раз.",
        "",
        "Параметры подбирались заново внутри обучающей части КАЖДОГО деления,",
        "перекрёстной проверкой по каркасам. Сетки одинаковые.",
        "",
        f"{'':<26}{'по каркасам':>14}{'строгое':>12}{'разница':>11}",
        f"{'обучение, молекул':<26}{a['обучение_молекул']:>14}"
        f"{b['обучение_молекул']:>12}{'':>11}",
        f"{'тест, молекул':<26}{a['тест_молекул']:>14}{b['тест_молекул']:>12}"
        f"{'':>11}",
        f"{'тест, доля активных':<26}{a['тест_доля_активных']:>14}"
        f"{b['тест_доля_активных']:>12}{'':>11}",
        "",
        "КЛАССИФИКАЦИЯ",
        f"{'выбранная модель':<26}{a['модель_класс']:>14}"
        f"{b['модель_класс']:>12}{'':>11}",
        f"{'ROC-AUC по проверке':<26}{a['CV_ROC_AUC']:>14}{b['CV_ROC_AUC']:>12}"
        f"{b['CV_ROC_AUC']-a['CV_ROC_AUC']:>+11.3f}",
        f"{'ROC-AUC НА ТЕСТЕ':<26}{a['ТЕСТ_ROC_AUC']:>14}"
        f"{b['ТЕСТ_ROC_AUC']:>12}{b['ТЕСТ_ROC_AUC']-a['ТЕСТ_ROC_AUC']:>+11.3f}",
        f"{'точность':<26}{a['ТЕСТ_точность']:>14}{b['ТЕСТ_точность']:>12}"
        f"{b['ТЕСТ_точность']-a['ТЕСТ_точность']:>+11.3f}",
        f"{'полнота':<26}{a['ТЕСТ_полнота']:>14}{b['ТЕСТ_полнота']:>12}"
        f"{b['ТЕСТ_полнота']-a['ТЕСТ_полнота']:>+11.3f}",
        f"{'сбаланс. доля верных':<26}{a['ТЕСТ_сбаланс']:>14}"
        f"{b['ТЕСТ_сбаланс']:>12}{b['ТЕСТ_сбаланс']-a['ТЕСТ_сбаланс']:>+11.3f}",
        f"{'пустышка (ROC-AUC)':<26}{a['пустышка_ROC_AUC']:>14}"
        f"{b['пустышка_ROC_AUC']:>12}{'':>11}",
        "",
        "РЕГРЕССИЯ",
        f"{'выбранная модель':<26}{a['модель_регр']:>14}{b['модель_регр']:>12}"
        f"{'':>11}",
        f"{'RMSE по проверке':<26}{a['CV_RMSE']:>14}{b['CV_RMSE']:>12}"
        f"{b['CV_RMSE']-a['CV_RMSE']:>+11.3f}",
        f"{'RMSE НА ТЕСТЕ':<26}{a['ТЕСТ_RMSE']:>14}{b['ТЕСТ_RMSE']:>12}"
        f"{b['ТЕСТ_RMSE']-a['ТЕСТ_RMSE']:>+11.3f}",
        f"{'MAE':<26}{a['ТЕСТ_MAE']:>14}{b['ТЕСТ_MAE']:>12}"
        f"{b['ТЕСТ_MAE']-a['ТЕСТ_MAE']:>+11.3f}",
        f"{'R2':<26}{a['ТЕСТ_R2']:>14}{b['ТЕСТ_R2']:>12}"
        f"{b['ТЕСТ_R2']-a['ТЕСТ_R2']:>+11.3f}",
        f"{'пустышка (RMSE)':<26}{a['пустышка_RMSE']:>14}"
        f"{b['пустышка_RMSE']:>12}{'':>11}",
        "",
        "КАК ЧИТАТЬ СТОЛБЕЦ 'РАЗНИЦА'.",
        "Это измеренная величина завышения, которое даёт стандартное деление",
        "по скаффолдам Мюрки на данных ChEMBL. Оба деления разводят каркасы;",
        "различаются они только тем, разведены ли ПУБЛИКАЦИИ. При делении по",
        "каркасам 99% тестовых молекул делили публикацию с обучающими и у 52%",
        "был структурно близкий аналог в обучении; при строгом делении - 0%",
        "и 1.4% соответственно.",
        "",
        "ЧТО ПРИВОДИТЬ В КУРСОВОЙ. Основной результат - оценка на СТРОГОМ",
        "делении, как более честная. Оценку по каркасам приводить рядом, как",
        "демонстрацию того, насколько обманчив стандартный подход. Обе - с",
        "пустышкой, потому что доли активных в тестах разные.",
    ]
    (RESULTS_DIR / "final_evaluation.txt").write_text("\n".join(отчёт),
                                                      encoding="utf-8")
    print("\n" + "\n".join(отчёт))
    print(f"\nСохранено: {RESULTS_DIR / 'final_evaluation.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
