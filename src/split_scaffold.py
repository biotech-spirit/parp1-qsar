r"""
Шаг 4. Деление на train/test по скаффолдам Мюрки + диагностика утечки.

ЗАЧЕМ ДЕЛИТЬ ПО СКАФФОЛДАМ, а не случайно.
В ChEMBL молекулы идут сериями: одна статья описывает 50 близких аналогов
одного каркаса. При случайном делении половина серии попадёт в train, половина
в test. Модель "узнает" каркас и угадает активность, фактически не научившись
ничему новому — метрики окажутся завышены. Деление по скаффолдам отправляет
ВСЮ серию целиком либо в train, либо в test, поэтому тест проверяет настоящую
способность обобщать на незнакомую химию.

Записывает:
  data/processed/train.csv, data/processed/test.csv
  results/split_report.txt  - состав выборок и диагностика утечки
  results/leakage_similarity.csv - сходство каждой тестовой молекулы с train

Запуск (из корня проекта):
    .\.venv\Scripts\python.exe src\split_scaffold.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fingerprints as fp  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42          # правило проекта: фиксировать везде
ДОЛЯ_TEST = 0.2           # 20% молекул в тест
ПОРОГ_АКТИВНОСТИ = 7.0    # pIC50 >= 7.0, зафиксировано в CLAUDE.md


def скаффолд(smiles: str) -> str | None:
    """SMILES -> строка скаффолда Мюрки (каркас: кольца + связи между ними).

    ВАЖНО: стереохимия из каркаса удаляется. Без этого зеркальные изомеры -
    одна и та же молекула, различающаяся лишь расположением атомов в
    пространстве - получают РАЗНЫЕ строки каркаса и разъезжаются в train и
    test. А фингерпринт, которым мы меряем сходство, стереохимию не различает
    вовсе, поэтому такая пара даёт сходство ровно 1.000, то есть прямую утечку.
    Проверено на данных: из 8 тестовых молекул со сходством 1.000 семь
    оказались именно стереоизомерами обучающих.
    Отбрасывание стереохимии при группировке - общепринятая практика.
    """
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    try:
        каркас = MurckoScaffold.GetScaffoldForMol(m)
        Chem.RemoveStereochemistry(каркас)
        return Chem.MolToSmiles(каркас)
    except Exception:
        return None


def поделить_по_скаффолдам(df: pd.DataFrame, доля_test: float):
    """Делит так, чтобы ни один скаффолд не попал в обе выборки.

    Алгоритм (стандартный для QSAR): группируем молекулы по скаффолду,
    сортируем группы от крупных к мелким и набиваем train, пока не наберём
    нужный размер; остальное — test.

    Почему крупные группы идут в train: в тест тогда попадают редкие и
    одиночные каркасы, то есть самая незнакомая химия. Это делает тест
    строгим — именно то, что нам нужно. Обратный порядок дал бы тест из
    больших однородных серий, который мало что проверяет.

    Сортировка при равных размерах — по строке скаффолда, не случайно:
    так результат деления полностью воспроизводим.
    """
    группы = df.groupby("scaffold").indices  # скаффолд -> номера строк
    порядок = sorted(группы.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    нужно_в_train = int(round(len(df) * (1 - доля_test)))
    train_idx, test_idx = [], []
    for _, индексы in порядок:
        # Группа целиком идёт туда, где ещё есть место. Дробить нельзя -
        # иначе один каркас окажется в обеих выборках, и смысл потерян.
        if len(train_idx) + len(индексы) <= нужно_в_train:
            train_idx.extend(индексы)
        else:
            test_idx.extend(индексы)
    return np.array(train_idx), np.array(test_idx)


def main() -> int:
    путь = PROC_DIR / "parp1_ic50_clean.csv"
    if not путь.exists():
        print(f"ОСТАНОВКА: нет файла {путь}\nСначала запустите src\\clean_data.py")
        return 1

    df = pd.read_csv(путь, encoding="utf-8-sig")
    print(f"Загружено: {len(df)} молекул")

    # Метка класса. Считаем ОДИН раз здесь, чтобы в train и test был
    # гарантированно один и тот же порог.
    df["активный"] = (df["pIC50"] >= ПОРОГ_АКТИВНОСТИ).astype(int)
    print(f"Порог pIC50 >= {ПОРОГ_АКТИВНОСТИ}: "
          f"активных {int(df['активный'].sum())}, "
          f"неактивных {int((1 - df['активный']).sum())}")

    print("Считаю скаффолды Мюрки...", flush=True)
    df["scaffold"] = [скаффолд(s) for s in df["canonical_smiles"]]
    не_разобрано = int(df["scaffold"].isna().sum())
    if не_разобрано:
        print(f"  ВНИМАНИЕ: {не_разобрано} молекул без скаффолда, исключены")
        df = df[df["scaffold"].notna()].reset_index(drop=True)
    print(f"  уникальных скаффолдов: {df['scaffold'].nunique()}")

    train_idx, test_idx = поделить_по_скаффолдам(df, ДОЛЯ_TEST)
    train = df.iloc[train_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)

    print(f"\nДеление по скаффолдам:")
    print(f"  train: {len(train)} молекул ({100*len(train)/len(df):.0f}%), "
          f"{train['scaffold'].nunique()} скаффолдов")
    print(f"  test:  {len(test)} молекул ({100*len(test)/len(df):.0f}%), "
          f"{test['scaffold'].nunique()} скаффолдов")

    # Проверка №1, главная: пересечение скаффолдов должно быть пустым.
    общие = set(train["scaffold"]) & set(test["scaffold"])
    if общие:
        print(f"  ОШИБКА: {len(общие)} скаффолдов попали в обе выборки!")
        return 1
    print("  OK   ни один скаффолд не попал в обе выборки")

    # Проверка №2: не перекосило ли классы. Если в тесте окажется 5%
    # активных, ROC-AUC станет неустойчивым и метрики - непоказательными.
    print(f"\nБаланс классов:")
    for имя, часть in (("train", train), ("test", test)):
        доля = часть["активный"].mean()
        print(f"  {имя}: активных {int(часть['активный'].sum())} из "
              f"{len(часть)} ({100*доля:.0f}%), медиана pIC50 "
              f"{часть['pIC50'].median():.2f}")

    # --- Диагностика утечки ------------------------------------------------
    # Считаем, насколько каждая тестовая молекула похожа на ближайшую
    # обучающую. Это та самая проверка из CLAUDE.md: скаффолдное деление
    # может оказаться мягче, чем выглядит, потому что Мюрки разводит
    # аналоги с кольцевым хвостом и без него в разные скаффолды.
    print("\nДиагностика утечки (сходство Танимото test -> train)...", flush=True)
    ген = fp.получить_генератор()
    мол_train, _ = fp.молекулы_из_smiles(train["canonical_smiles"])
    мол_test, _ = fp.молекулы_из_smiles(test["canonical_smiles"])
    вект_train = fp.битовые_векторы(мол_train, ген)
    вект_test = fp.битовые_векторы(мол_test, ген)
    сходство = fp.максимальное_сходство(вект_test, вект_train)

    # Для сравнения - то же самое при СЛУЧАЙНОМ делении. Без этой опорной
    # точки числа выше невозможно истолковать: непонятно, 0.5 - это много
    # или мало. Разница между двумя делениями и есть ответ.
    rng = np.random.default_rng(RANDOM_STATE)
    перемешано = rng.permutation(len(df))
    сл_test_idx = перемешано[:len(test)]
    сл_train_idx = перемешано[len(test):]
    мол_все, _ = fp.молекулы_из_smiles(df["canonical_smiles"])
    вект_все = fp.битовые_векторы(мол_все, ген)
    сходство_случ = fp.максимальное_сходство(
        [вект_все[i] for i in сл_test_idx],
        [вект_все[i] for i in сл_train_idx],
    )

    строки = []
    строки.append("ДИАГНОСТИКА УТЕЧКИ: сходство Танимото каждой тестовой")
    строки.append("молекулы с НАИБОЛЕЕ ПОХОЖЕЙ на неё обучающей молекулой.")
    строки.append("1.00 = в обучении есть структурный двойник.")
    строки.append("")
    строки.append(f"{'показатель':<34}{'скаффолдное':>14}{'случайное':>12}")
    for название, кв in [("медиана", 0.5), ("75-й процентиль", 0.75),
                         ("90-й процентиль", 0.90), ("максимум", 1.0)]:
        a = np.nanquantile(сходство, кв)
        b = np.nanquantile(сходство_случ, кв)
        строки.append(f"{название:<34}{a:>14.3f}{b:>12.3f}")
    for порог in (0.7, 0.8, 0.9, 0.99):
        a = 100 * np.nanmean(сходство >= порог)
        b = 100 * np.nanmean(сходство_случ >= порог)
        строки.append(f"{'доля теста со сходством >= ' + f'{порог:.2f}':<34}"
                      f"{a:>13.1f}%{b:>11.1f}%")

    # Отдельно - точные двойники (сходство 1.000). После удаления стереохимии
    # из каркаса их должны остаться лишь единицы, и причина у них другая:
    # слепое пятно самого фингерпринта. При радиусе 2 он не различает размер
    # большого насыщенного кольца (внутри него все атомы выглядят как
    # "углерод между двумя углеродами"), поэтому гомологи с 6- и 7-членным
    # кольцом дают одинаковые наборы битов. Делением это не лечится.
    точные = int(np.nansum(сходство >= 0.999))
    строки.append("")
    строки.append(f"точных двойников (сходство >= 0.999): {точные} из {len(test)}")
    if точные:
        строки.append("  причина - слепые пятна фингерпринта (размер насыщенного")
        строки.append("  кольца), а не ошибка деления; устранить делением нельзя")

    print("\n".join(строки))

    # --- Сохранение --------------------------------------------------------
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROC_DIR / "train.csv", index=False, encoding="utf-8-sig")
    test.to_csv(PROC_DIR / "test.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame({
        "molecule_chembl_id": test["molecule_chembl_id"],
        "pIC50": test["pIC50"],
        "активный": test["активный"],
        "макс_сходство_с_train": сходство,
    }).to_csv(RESULTS_DIR / "leakage_similarity.csv", index=False,
              encoding="utf-8-sig")

    отчёт = [
        "Деление на train/test по скаффолдам Мюрки",
        f"random_state = {RANDOM_STATE}, доля теста = {ДОЛЯ_TEST}",
        f"порог активности: pIC50 >= {ПОРОГ_АКТИВНОСТИ}",
        "",
        f"train: {len(train)} молекул, {train['scaffold'].nunique()} скаффолдов, "
        f"активных {100*train['активный'].mean():.0f}%",
        f"test:  {len(test)} молекул, {test['scaffold'].nunique()} скаффолдов, "
        f"активных {100*test['активный'].mean():.0f}%",
        "пересечение скаффолдов: отсутствует (проверено)",
        "",
        *строки,
    ]
    (RESULTS_DIR / "split_report.txt").write_text("\n".join(отчёт), encoding="utf-8")

    print(f"\nГотово.")
    print(f"  {PROC_DIR / 'train.csv'}")
    print(f"  {PROC_DIR / 'test.csv'}")
    print(f"  {RESULTS_DIR / 'split_report.txt'}")
    print(f"  {RESULTS_DIR / 'leakage_similarity.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
