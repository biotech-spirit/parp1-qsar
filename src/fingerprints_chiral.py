r"""
Хиральный вариант фингерпринтов — ТОЛЬКО для проверки A1 (PLAN_DORABOTKI.md).

Отличается от src/fingerprints.py одним: includeChirality=True.
Основной модуль не трогаем, чтобы не изменить эталонную модель.

Хиральные ECFP: окружение атома хешируется вместе со стереохимическими
метками, поэтому зеркальные изомеры получают РАЗНЫЕ наборы битов.
Цена: признаков больше и они разреженнее (одно окружение распадается на
два-три хиральных варианта), на ~5% молекул со стереоцентрами.

Запускать не напрямую, а через src/chirality_recheck.py.
"""

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

РАДИУС = 2
ЧИСЛО_БИТ = 2048


def получить_генератор(радиус: int = РАДИУС, число_бит: int = ЧИСЛО_БИТ):
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=радиус, fpSize=число_бит, includeChirality=True
    )
