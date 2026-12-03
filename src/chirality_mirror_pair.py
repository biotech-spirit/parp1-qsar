r"""
Дополнение к проверке A1: зеркальная пара CHEMBL5083752 / CHEMBL5089136.

Обе молекулы оказались в ОБУЧЕНИИ строгого деления, поэтому предсказания
на них из основного прогона были бы переобученными. Здесь: исключаем пару
из обучения, обучаем заново обе модели (ахиральную и хиральную), предсказываем
оба энантиомера. Истинная разница pIC50 = 1.99 (doubts.md п.10).

Записывает results/проверки/chirality_mirror_pair.txt

Запуск (из корня проекта):
    .\.venv\Scripts\python.exe src\chirality_mirror_pair.py
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fingerprints as fp_ах  # noqa: E402
import fingerprints_chiral as fp_х  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "проверки" / "chirality_mirror_pair.txt"

ПАРА = ("CHEMBL5083752", "CHEMBL5089136")
ЛЕС = {"max_features": "sqrt", "min_samples_leaf": 1}


def прогнать(train, пара_df, ген):
    Xtr = fp_ах.матрица_признаков(
        fp_ах.молекулы_из_smiles(train["canonical_smiles"])[0], ген)
    Xp = fp_ах.матрица_признаков(
        fp_ах.молекулы_из_smiles(пара_df["canonical_smiles"])[0], ген)
    мр = RandomForestRegressor(n_estimators=300, random_state=42,
                               n_jobs=-1, **ЛЕС).fit(Xtr, train["pIC50"])
    мк = RandomForestClassifier(n_estimators=300, random_state=42,
                                n_jobs=-1, **ЛЕС).fit(Xtr, train["активный"])
    return мр.predict(Xp), мк.predict_proba(Xp)[:, 1]


def main() -> int:
    train = pd.read_csv(ROOT / "data/processed/train_strict.csv",
                        encoding="utf-8-sig")
    маска = train["molecule_chembl_id"].isin(ПАРА)
    пара_df = train[маска].copy()
    assert len(пара_df) == 2, f"в обучении найдено {len(пара_df)} из 2"
    без_пары = train[~маска].reset_index(drop=True)

    print("ахиральная модель без пары...", flush=True)
    пред_а, вер_а = прогнать(без_пары, пара_df, fp_ах.получить_генератор())
    print("хиральная модель без пары...", flush=True)
    пред_х, вер_х = прогнать(без_пары, пара_df, fp_х.получить_генератор())

    L = ["ЗЕРКАЛЬНАЯ ПАРА, обучение БЕЗ неё (обе молекулы были в train_strict).",
         "Лес sqrt/leaf=1, 300 деревьев, зерно 42. Истинная ΔpIC50 = 1.99.", ""]
    L.append(f"{'молекула':<16}{'pIC50':>7}{'пред_ах':>9}{'пред_х':>9}"
             f"{'вер_ах':>8}{'вер_х':>8}")
    for i, (_, r) in enumerate(пара_df.iterrows()):
        L.append(f"{r['molecule_chembl_id']:<16}{r['pIC50']:>7.2f}"
                 f"{пред_а[i]:>9.3f}{пред_х[i]:>9.3f}"
                 f"{вер_а[i]:>8.3f}{вер_х[i]:>8.3f}")
    L.append("")
    L.append(f"Δ предсказаний ахиральной: {abs(пред_а[0]-пред_а[1]):.3f}")
    L.append(f"Δ предсказаний хиральной:  {abs(пред_х[0]-пред_х[1]):.3f}")
    L.append(f"Истинная Δ:                 "
             f"{abs(пара_df['pIC50'].iloc[0]-пара_df['pIC50'].iloc[1]):.2f}")
    отчёт = "\n".join(L)
    OUT.write_text(отчёт, encoding="utf-8")
    print("\n" + отчёт)
    print(f"\nСохранено: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
