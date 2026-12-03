r"""
Доверительные интервалы для итоговых метрик + разброс от зерна леса.

ЗАЧЕМ. Все итоговые числа до сих пор приводились точками без погрешностей:
ROC-AUC 0.862, Спирмен внутри серий 0.098. Непонятно главное - значимы ли
различия. Разница между делениями составила -0.014; это может быть как
настоящим эффектом, так и шумом. И корреляция порядков 0.098 - она отличима
от нуля или нет? От ответа зависит формулировка главного вывода.

ПОЧЕМУ ОБЫЧНЫЙ БУТСТРАП ЗДЕСЬ НЕЛЬЗЯ.
Бутстрап оценивает разброс, многократно пересэмплируя данные с возвращением.
Обычный вариант пересэмплирует МОЛЕКУЛЫ, молчаливо предполагая, что они
независимы. В наших данных это неверно: молекулы сидят сериями, внутри серии
они близкие родственники с похожей активностью. Пересэмплирование молекул
создаёт иллюзию, что данных больше, чем есть, и интервалы выходят слишком
узкими - то есть мы бы объявили значимым то, что значимым не является.

Правильный способ - КЛАСТЕРНЫЙ бутстрап: пересэмплировать целиком СЕРИИ.
Тогда единицей наблюдения становится серия, как и должно быть.
Для наглядности считаются оба варианта: разница между ними показывает,
насколько обычный бутстрап обманывает.

РАЗБРОС ОТ ЗЕРНА ЛЕСА. Случайный лес зависит от зерна: какие молекулы попали
в подвыборку каждого дерева, какие признаки рассматривались при ветвлении.
Обучаем с разными зёрнами и смотрим разброс метрик. ВАЖНО: зерно здесь НЕ
подбирается. Мы не выбираем лучшее, а показываем разброс - иначе это было бы
подгонкой под тест.

Серии определяются так же, как при строгом делении: компоненты графа, где
молекулы связаны, если делят каркас ИЛИ публикацию.

Записывает results/confidence.txt и .csv

Запуск (из корня проекта):
    .\.venv\Scripts\python.exe src\confidence.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fingerprints as fp  # noqa: E402

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# Итераций бутстрапа. По умолчанию 2000 — каноническое значение, на нём
# получены числа в route_map.md. Переменная окружения CONFIDENCE_BOOTSTRAP
# позволяет запустить сокращённый прогон (например, для проверки конвейера
# через run_all.py --fast), НЕ переписывая код. Сокращённые результаты
# годятся только для проверки работоспособности, не для текста работы.
ПОВТОРОВ = int(os.environ.get("CONFIDENCE_BOOTSTRAP", 2000))
ЗЁРНА_ЛЕСА = list(range(10))
БАЗОВОЕ_ЗЕРНО = 42       # то же, что в final_eval.py
ДЕРЕВЬЕВ = 300
МИН_СЕРИЯ = 8            # серии мельче не учитываем во внутрисерийных метриках

ДЕЛЕНИЯ = [
    ("по каркасам", "train.csv", "test.csv"),
    ("строгое", "train_strict.csv", "test_strict.csv"),
]


def серии(test: pd.DataFrame, док: pd.DataFrame) -> np.ndarray:
    """Компоненты связности теста: связь по каркасу ИЛИ публикации."""
    род = {}

    def найти(x):
        род.setdefault(x, x)
        while род[x] != x:
            род[x] = род[род[x]]
            x = род[x]
        return x

    def слить(a, b):
        ra, rb = найти(a), найти(b)
        if ra != rb:
            род[ra] = rb

    for м in test["molecule_chembl_id"]:
        найти(м)
    for _, г in test.groupby("scaffold"):
        сп = list(г["molecule_chembl_id"])
        for м in сп[1:]:
            слить(сп[0], м)
    нужны = set(test["molecule_chembl_id"])
    подмн = док[док["molecule_chembl_id"].isin(нужны)]
    for _, г in подмн.groupby("document_chembl_id"):
        сп = list(г["molecule_chembl_id"].unique())
        for м in сп[1:]:
            слить(сп[0], м)
    return np.array([найти(м) for м in test["molecule_chembl_id"]])


def метрики_общие(y_кл, вер, y_рег, пред) -> dict:
    """Метрики по всей выборке. None там, где посчитать нельзя."""
    итог = {}
    итог["ROC_AUC"] = (roc_auc_score(y_кл, вер)
                       if len(np.unique(y_кл)) > 1 else np.nan)
    итог["RMSE"] = float(np.sqrt(mean_squared_error(y_рег, пред)))
    итог["R2"] = float(r2_score(y_рег, пред)) if len(y_рег) > 1 else np.nan
    итог["Спирмен"] = (float(spearmanr(y_рег, пред).statistic)
                       if len(y_рег) > 2 else np.nan)
    return итог


def метрики_внутри(df: pd.DataFrame) -> dict:
    """Метрики ВНУТРИ серий, взвешенные по размеру серии.

    Это та величина, которая отвечает на практический вопрос: умеет ли
    модель ранжировать аналоги внутри одного химического класса.
    """
    ау, сп, р2, вес = [], [], [], []
    for _, г in df.groupby("серия"):
        if len(г) < МИН_СЕРИЯ:
            continue
        вес.append(len(г))
        ау.append(roc_auc_score(г["y_кл"], г["вер"])
                  if г["y_кл"].nunique() > 1 else np.nan)
        сп.append(spearmanr(г["y_рег"], г["пред"]).statistic)
        р2.append(r2_score(г["y_рег"], г["пред"]))
    if not вес:
        return {"внутри_ROC_AUC": np.nan, "внутри_Спирмен": np.nan,
                "внутри_R2": np.nan}
    вес = np.array(вес, float)
    ау = np.array(ау, float)
    м = ~np.isnan(ау)
    return {
        "внутри_ROC_AUC": (float(np.average(ау[м], weights=вес[м]))
                           if м.any() else np.nan),
        "внутри_Спирмен": float(np.average(np.array(сп, float), weights=вес)),
        "внутри_R2": float(np.average(np.array(р2, float), weights=вес)),
    }


def интервал(значения, уровень=95) -> tuple:
    """Процентильный доверительный интервал."""
    з = np.array([v for v in значения if v is not None and not np.isnan(v)])
    if len(з) < 20:
        return (np.nan, np.nan)
    низ = (100 - уровень) / 2
    return (float(np.percentile(з, низ)), float(np.percentile(з, 100 - низ)))


def main() -> int:
    файлы = sorted(RAW_DIR.glob("chembl3105_activities_*.csv"))
    if not файлы:
        print("ОСТАНОВКА: нет сырой выгрузки")
        return 1
    сыр = pd.read_csv(файлы[-1], encoding="utf-8-sig", low_memory=False)
    док = (сыр[сыр["standard_type"] == "IC50"]
           [["molecule_chembl_id", "document_chembl_id"]]
           .dropna().drop_duplicates())

    ген = fp.получить_генератор()
    rng = np.random.default_rng(БАЗОВОЕ_ЗЕРНО)
    строки, отчёт = [], []
    L = отчёт.append

    L("ДОВЕРИТЕЛЬНЫЕ ИНТЕРВАЛЫ ИТОГОВЫХ МЕТРИК")
    L("")
    L("Кластерный бутстрап: пересэмплируются целиком СЕРИИ (компоненты графа")
    L("'каркас ИЛИ публикация'), а не отдельные молекулы. Причина: молекулы")
    L("внутри серии - близкие родственники с похожей активностью, и")
    L("пересэмплирование молекул создало бы иллюзию большего объёма данных.")
    L(f"Повторов: {ПОВТОРОВ}. Интервалы процентильные, 95%.")
    L("")

    for имя, ф_tr, ф_te in ДЕЛЕНИЯ:
        п_tr, п_te = PROC_DIR / ф_tr, PROC_DIR / ф_te
        if not п_tr.exists() or not п_te.exists():
            print(f"ОСТАНОВКА: нет файлов для '{имя}'")
            return 1
        print(f"\n=== {имя} ===", flush=True)
        train = pd.read_csv(п_tr, encoding="utf-8-sig")
        test = pd.read_csv(п_te, encoding="utf-8-sig")
        мтр, пл = fp.молекулы_из_smiles(train["canonical_smiles"])
        if пл:
            train = train.drop(index=пл).reset_index(drop=True)
            мтр = [m for m in мтр if m is not None]
        мте, пл = fp.молекулы_из_smiles(test["canonical_smiles"])
        if пл:
            test = test.drop(index=пл).reset_index(drop=True)
            мте = [m for m in мте if m is not None]
        Xtr, Xte = fp.матрица_признаков(мтр, ген), fp.матрица_признаков(мте, ген)

        test = test.copy()
        test["серия"] = серии(test, док)
        test["y_кл"] = test["активный"].to_numpy()
        test["y_рег"] = test["pIC50"].to_numpy()
        n_сер = test["серия"].nunique()
        print(f"  тест: {len(test)} молекул, {n_сер} серий", flush=True)

        # --- Базовая модель (то же зерно, что в final_eval.py) -------------
        мк = RandomForestClassifier(
            n_estimators=ДЕРЕВЬЕВ, max_features="sqrt", min_samples_leaf=1,
            random_state=БАЗОВОЕ_ЗЕРНО, n_jobs=-1).fit(Xtr, train["активный"])
        мр = RandomForestRegressor(
            n_estimators=ДЕРЕВЬЕВ, max_features="sqrt", min_samples_leaf=1,
            random_state=БАЗОВОЕ_ЗЕРНО, n_jobs=-1).fit(Xtr, train["pIC50"])
        test["вер"] = мк.predict_proba(Xte)[:, 1]
        test["пред"] = мр.predict(Xte)

        точка = метрики_общие(test["y_кл"], test["вер"],
                              test["y_рег"], test["пред"])
        точка.update(метрики_внутри(test))

        # --- Кластерный бутстрап -------------------------------------------
        print("  кластерный бутстрап...", flush=True)
        список_серий = test["серия"].unique()
        по_серии = {с: г for с, г in test.groupby("серия")}
        кл = {k: [] for k in точка}
        отброшено = 0
        for _ in range(ПОВТОРОВ):
            выбор = rng.choice(список_серий, size=len(список_серий), replace=True)
            проба = pd.concat([по_серии[с] for с in выбор], ignore_index=True)
            if проба["y_кл"].nunique() < 2:
                отброшено += 1
                continue
            м = метрики_общие(проба["y_кл"], проба["вер"],
                              проба["y_рег"], проба["пред"])
            м.update(метрики_внутри(проба))
            for k, v in м.items():
                кл[k].append(v)

        # --- Обычный (наивный) бутстрап по молекулам ------------------------
        print("  наивный бутстрап (для сравнения)...", flush=True)
        наив = {k: [] for k in точка}
        инд = np.arange(len(test))
        for _ in range(ПОВТОРОВ):
            в = rng.choice(инд, size=len(инд), replace=True)
            проба = test.iloc[в]
            if проба["y_кл"].nunique() < 2:
                continue
            м = метрики_общие(проба["y_кл"], проба["вер"],
                              проба["y_рег"], проба["пред"])
            for k, v in м.items():
                наив[k].append(v)

        # --- Разброс от зерна леса -----------------------------------------
        # Зерно НЕ подбирается: показываем разброс, а не выбираем лучшее.
        print("  разброс от зерна леса...", flush=True)
        по_зерну = {"ROC_AUC": [], "RMSE": [], "R2": [], "Спирмен": []}
        for з in ЗЁРНА_ЛЕСА:
            к = RandomForestClassifier(
                n_estimators=ДЕРЕВЬЕВ, max_features="sqrt", min_samples_leaf=1,
                random_state=з, n_jobs=-1).fit(Xtr, train["активный"])
            р = RandomForestRegressor(
                n_estimators=ДЕРЕВЬЕВ, max_features="sqrt", min_samples_leaf=1,
                random_state=з, n_jobs=-1).fit(Xtr, train["pIC50"])
            м = метрики_общие(test["y_кл"], к.predict_proba(Xte)[:, 1],
                              test["y_рег"], р.predict(Xte))
            for k in по_зерну:
                по_зерну[k].append(м[k])

        L(f"{'='*72}")
        L(f"ДЕЛЕНИЕ: {имя}   (тест {len(test)} молекул, {n_сер} серий)")
        L(f"{'='*72}")
        L(f"{'метрика':<18}{'оценка':>9}{'кластерный 95%':>24}"
          f"{'наивный 95%':>22}")
        for k in ["ROC_AUC", "RMSE", "R2", "Спирмен"]:
            a, b = интервал(кл[k])
            c, d = интервал(наив[k])
            L(f"{k:<18}{точка[k]:>9.3f}{f'[{a:.3f}; {b:.3f}]':>24}"
              f"{f'[{c:.3f}; {d:.3f}]':>22}")
        L("")
        L("ВНУТРИ СЕРИЙ (главное для практики - умеет ли модель ранжировать")
        L("аналоги внутри одного химического класса):")
        L(f"{'метрика':<18}{'оценка':>9}{'кластерный 95%':>24}")
        for k in ["внутри_ROC_AUC", "внутри_Спирмен", "внутри_R2"]:
            a, b = интервал(кл[k])
            L(f"{k:<18}{точка[k]:>9.3f}{f'[{a:.3f}; {b:.3f}]':>24}")
        L("")
        ш = (интервал(кл["ROC_AUC"])[1] - интервал(кл["ROC_AUC"])[0])
        шн = (интервал(наив["ROC_AUC"])[1] - интервал(наив["ROC_AUC"])[0])
        L(f"Ширина интервала ROC-AUC: кластерный {ш:.3f}, наивный {шн:.3f} "
          f"(в {ш/max(шн,1e-9):.1f} раза уже).")
        L("Наивный бутстрап обманывает ровно в эту меру: он считает молекулы")
        L("независимыми, хотя они сидят сериями.")
        L("")
        L("Разброс от зерна случайного леса (10 зёрен, зерно НЕ подбиралось):")
        for k in ["ROC_AUC", "RMSE", "R2", "Спирмен"]:
            з = np.array(по_зерну[k], float)
            L(f"  {k:<14} от {з.min():.3f} до {з.max():.3f} "
              f"(разброс {з.max()-з.min():.3f}, ст.откл. {з.std():.4f})")
        L("")
        if отброшено:
            L(f"(отброшено проб бутстрапа из-за одного класса: {отброшено})")
            L("")

        зап = {"деление": имя, "тест_молекул": len(test), "серий": n_сер}
        for k in точка:
            a, b = интервал(кл[k])
            зап[f"{k}"] = round(точка[k], 4)
            зап[f"{k}_низ"] = round(a, 4) if not np.isnan(a) else None
            зап[f"{k}_верх"] = round(b, 4) if not np.isnan(b) else None
        строки.append(зап)

    df = pd.DataFrame(строки)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "confidence.csv", index=False, encoding="utf-8-sig")

    # --- Сравнение делений с учётом интервалов -----------------------------
    a = df[df["деление"] == "по каркасам"].iloc[0]
    b = df[df["деление"] == "строгое"].iloc[0]
    L(f"{'='*72}")
    L("СРАВНЕНИЕ ДЕЛЕНИЙ С УЧЁТОМ ПОГРЕШНОСТЕЙ")
    L(f"{'='*72}")
    for k, подпись in [("ROC_AUC", "ROC-AUC по всему тесту"),
                       ("внутри_Спирмен", "Спирмен ВНУТРИ серий")]:
        L(f"{подпись}:")
        L(f"  по каркасам  {a[k]:.3f}  [{a[k+'_низ']}; {a[k+'_верх']}]")
        L(f"  строгое      {b[k]:.3f}  [{b[k+'_низ']}; {b[k+'_верх']}]")
        перекрыв = not (a[k + "_верх"] < b[k + "_низ"]
                        or b[k + "_верх"] < a[k + "_низ"])
        L(f"  интервалы {'ПЕРЕКРЫВАЮТСЯ' if перекрыв else 'НЕ перекрываются'}")
        L("")
    L("Как это читать. Перекрытие интервалов не доказывает равенство, но")
    L("означает, что разницу нельзя объявить установленной. Тесты у двух")
    L("делений РАЗНЫЕ, поэтому парного теста тут построить нельзя - только")
    L("сравнение интервалов.")

    (RESULTS_DIR / "confidence.txt").write_text("\n".join(отчёт),
                                                encoding="utf-8")
    print("\n" + "\n".join(отчёт))
    print(f"\nСохранено: {RESULTS_DIR / 'confidence.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
