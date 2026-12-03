r"""
Модель как инструмент: обучение и предсказание активности против PARP1.

ЗАЧЕМ ЭТОТ СКРИПТ, если уже есть final_eval.py.
final_eval.py отвечает на вопрос «насколько хороша модель» — это оценка,
тест там открывается один раз и по особому протоколу. Этот скрипт отвечает
на другой вопрос: «что модель скажет про КОНКРЕТНУЮ молекулу». Обученная
модель сохраняется в models/ и дальше работает как обычная программа:
дал SMILES — получил предсказание.

МОДЕЛЬ. Та же, что в основном конвейере: случайный лес, 300 деревьев,
max_features="sqrt", min_samples_leaf=1, зерно 42, признаки — ECFP4
(radius 2, 2048 бит, см. src/fingerprints.py). Обучается на СТРОГОМ
делении (data/processed/train_strict.csv): это деление развело и каркасы,
и публикации, так что модель не видела ни одной статьи, чью химию ей могут
предъявить как «новую». Сохраняются две модели:
  - регрессор: предсказывает значение pIC50;
  - классификатор: вероятность того, что соединение активно (pIC50 >= 7.0).
Два взгляда на одну задачу: число содержательнее, вероятность удобнее,
когда вопрос стоит «активно или нет».

ПРЕДУПРЕЖДЕНИЕ О ДОМЕНЕ ПРИМЕНИМОСТИ.
Модель знает только ту химию, на которой обучалась. Для каждой молекулы
считается максимальное сходство Танимото с обучающими (функция
максимальное_сходство из fingerprints.py). Если оно ниже 0.3, молекула
структурно далека от всего, что модель видела, и предсказание —
экстраполяция: доверять ему нельзя. Порог 0.3 — общепринятый ориентир
«нет близких аналогов» для ECFP4; см. также узел 7г в route_map.md:
там показано, что внутри наших данных связь ошибки со сходством не
обнаружена, — поэтому предупреждение здесь именно ПРЕДУПРЕЖДЕНИЕ о выходе
за пределы данных, а не обещание ошибки.

ОГОВОРКА ИЗ ОСНОВНОГО АНАЛИЗА (узлы 7, 7б route_map.md). Модель умеет
отличать перспективный химический класс от неперспективного, но
способность ранжировать аналоги ПО СИЛЕ внутри незнакомой серии не
обнаружена. Использовать предсказания для выбора «какой аналог
синтезировать следующим» нельзя — только как грубую оценку класса.

ЗАПУСК (из корня проекта):
  # обучить и сохранить модель (один раз, ~10 секунд):
  .\.venv\Scripts\python.exe src\predict.py --train

  # предсказать для одной молекулы:
  .\.venv\Scripts\python.exe src\predict.py --smiles "CCO"

  # предсказать для таблицы (колонка smiles / canonical_smiles):
  .\.venv\Scripts\python.exe src\predict.py --file молекулы.csv
  # рядом появится файл молекулы_predictions.csv
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fingerprints as fp  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FILE = MODELS_DIR / "parp1_rf.joblib"

# Параметры модели — в точности как в final_eval.py, чтобы predict.py
# был «той же моделью», а не ещё одной. Менять здесь = менять везде.
ПАРАМЕТРЫ_ЛЕСА = dict(
    n_estimators=300,        # деревьев
    max_features="sqrt",     # признаков на ветвление
    min_samples_leaf=1,      # минимум объектов в листе
    random_state=42,         # правило проекта: зерно фиксируется везде
    n_jobs=-1,               # все ядра; на воспроизводимость не влияет
)

ПОРОГ_АКТИВНОСТИ = 7.0   # pIC50 >= 7.0 = активный, зафиксировано в CLAUDE.md
ПОРОГ_ДОМЕНА = 0.3       # ниже этого сходства Танимото — вне домена


def обучить() -> int:
    """Обучает лес на строгом обучении и сохраняет его в models/.

    Вместе с моделями сохраняются SMILES обучающей выборки — они нужны
    на этапе предсказания для оценки сходства с доменом. Отпечатки
    пересчитываются из SMILES при каждом запуске предсказания (2609
    молекул — секунды), зато не приходится думать о совместимости
    форматов битовых векторов между версиями RDKit.
    """
    from sklearn.ensemble import (RandomForestClassifier,
                                  RandomForestRegressor)

    путь = PROC_DIR / "train_strict.csv"
    if not путь.exists():
        print(f"ОСТАНОВКА: нет файла {путь}")
        print("Сначала прогоните конвейер: "
              ".\\.venv\\Scripts\\python.exe src\\run_all.py")
        return 1

    train = pd.read_csv(путь, encoding="utf-8-sig")
    print(f"Обучающая выборка: {len(train)} молекул (строгое деление)")

    молекулы, плохие = fp.молекулы_из_smiles(train["canonical_smiles"])
    if плохие:
        print(f"  нечитаемых SMILES: {len(плохие)} — исключены из обучения")
    хорошие = [i for i in range(len(молекулы)) if молекулы[i] is not None]
    X = fp.матрица_признаков([молекулы[i] for i in хорошие])
    y_pic50 = train["pIC50"].to_numpy()[хорошие]
    y_класс = (y_pic50 >= ПОРОГ_АКТИВНОСТИ).astype(int)

    print("Обучаю регрессор (случайный лес, 300 деревьев)...")
    регрессор = RandomForestRegressor(**ПАРАМЕТРЫ_ЛЕСА).fit(X, y_pic50)
    print("Обучаю классификатор (те же параметры)...")
    классификатор = RandomForestClassifier(**ПАРАМЕТРЫ_ЛЕСА).fit(X, y_класс)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    пакет = {
        "регрессор": регрессор,
        "классификатор": классификатор,
        "train_smiles": train["canonical_smiles"].iloc[хорошие].tolist(),
        "мета": {
            "параметры": {k: v for k, v in ПАРАМЕТРЫ_ЛЕСА.items()
                          if k != "n_jobs"},
            "порог_активности": ПОРОГ_АКТИВНОСТИ,
            "порог_домена": ПОРОГ_ДОМЕНА,
            "фингерпринт": f"ECFP4 radius={fp.РАДИУС}, {fp.ЧИСЛО_БИТ} бит",
            "обучено_на": "data/processed/train_strict.csv",
            "молекул_в_обучении": len(хорошие),
            "дата_обучения": datetime.now(timezone.utc).isoformat(),
        },
    }
    joblib.dump(пакет, MODEL_FILE)
    размер = MODEL_FILE.stat().st_size / 1e6
    print(f"\nСохранено: {MODEL_FILE} ({размер:.1f} МБ)")
    return 0


def загрузить_модель() -> dict | None:
    """Читает models/parp1_rf.joblib; при отсутствии — понятная ошибка."""
    if not MODEL_FILE.exists():
        print(f"ОСТАНОВКА: нет файла модели {MODEL_FILE}")
        print("Сначала обучите: "
              ".\\.venv\\Scripts\\python.exe src\\predict.py --train")
        return None
    return joblib.load(MODEL_FILE)


def предсказать(smiles_список: list[str]) -> pd.DataFrame | None:
    """SMILES -> таблица предсказаний с оценкой домена."""
    пакет = загрузить_модель()
    if пакет is None:
        return None

    молекулы, плохие = fp.молекулы_из_smiles(smiles_список)
    for i in плохие:
        print(f"ВНИМАНИЕ: SMILES #{i + 1} не читается: "
              f"{smiles_список[i]!r} — пропущен")
    хорошие = [i for i in range(len(молекулы)) if молекулы[i] is not None]
    if not хорошие:
        print("Нет ни одной читаемой молекулы.")
        return None

    X = fp.матрица_признаков([молекулы[i] for i in хорошие])
    pic50 = пакет["регрессор"].predict(X)
    вероятность = пакет["классификатор"].predict_proba(X)[:, 1]

    # Сходство с обучающими — индикатор домена применимости.
    база = fp.битовые_векторы(
        fp.молекулы_из_smiles(пакет["train_smiles"])[0])
    запрос = fp.битовые_векторы([молекулы[i] for i in хорошие])
    сходство = fp.максимальное_сходство(запрос, база)

    return pd.DataFrame({
        "smiles": [smiles_список[i] for i in хорошие],
        "pIC50_предсказанный": np.round(pic50, 3),
        "класс": ["активный" if p >= ПОРОГ_АКТИВНОСТИ else "неактивный"
                  for p in pic50],
        "вероятность_активности": np.round(вероятность, 3),
        "макс_сходство_с_обучением": np.round(сходство, 3),
        "домен": ["OK" if s >= ПОРОГ_ДОМЕНА else "ВНЕ ДОМЕНА"
                  for s in сходство],
    })


def напечатать(таблица: pd.DataFrame):
    """Человекочитаемый вывод; предупреждение о домене — отдельной строкой."""
    for _, ряд in таблица.iterrows():
        print(f"\nSMILES: {ряд['smiles']}")
        print(f"  предсказанный pIC50:        {ряд['pIC50_предсказанный']}")
        print(f"  класс (порог {ПОРОГ_АКТИВНОСТИ}):       {ряд['класс']}")
        print(f"  вероятность активности:     "
              f"{ряд['вероятность_активности']}")
        print(f"  макс. сходство с обучением: "
              f"{ряд['макс_сходство_с_обучением']}")
        if ряд["домен"] != "OK":
            print("  !! ПРЕДУПРЕЖДЕНИЕ: сходство ниже "
                  f"{ПОРОГ_ДОМЕНА} — молекула ВНЕ домена применимости "
                  "модели, предсказанию доверять нельзя.")


def найти_колонку_smiles(df: pd.DataFrame) -> str:
    """Колонка с SMILES во входном CSV: известные имена, иначе первая."""
    for имя in df.columns:
        if имя.lower() in ("smiles", "canonical_smiles"):
            return имя
    print(f"Колонки 'smiles' не нашлось, беру первую: {df.columns[0]!r}")
    return df.columns[0]


def main() -> int:
    разбор = argparse.ArgumentParser(
        description="Предсказание активности против PARP1 (pIC50).")
    разбор.add_argument("--train", action="store_true",
                        help="обучить модель на train_strict.csv и "
                             "сохранить в models/")
    разбор.add_argument("--smiles", type=str,
                        help="одна молекула в записи SMILES")
    разбор.add_argument("--file", type=str,
                        help="CSV-файл с колонкой smiles/canonical_smiles")
    арг = разбор.parse_args()

    if арг.train:
        return обучить()

    if арг.smiles:
        таблица = предсказать([арг.smiles])
        if таблица is None:
            return 1
        напечатать(таблица)
        return 0

    if арг.file:
        путь = Path(арг.file)
        if not путь.exists():
            print(f"ОСТАНОВКА: нет файла {путь}")
            return 1
        df = pd.read_csv(путь, encoding="utf-8-sig")
        колонка = найти_колонку_smiles(df)
        таблица = предсказать(df[колонка].tolist())
        if таблица is None:
            return 1
        напечатать(таблица)
        выход = путь.with_name(путь.stem + "_predictions.csv")
        таблица.to_csv(выход, index=False, encoding="utf-8-sig")
        print(f"\nСохранено: {выход}")
        return 0

    разбор.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
