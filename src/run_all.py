r"""
Конвейер воспроизводимости: весь проект одной командой.

ЗАЧЕМ ЭТОТ СКРИПТ.
Проект состоит из полутора десятков скриптов в src/, и у них строгий порядок:
нельзя обучить модель до деления выборки, нельзя построить графики до
подсчёта метрик. Порядок записан в route_map.md (раздел «Граф»), но карта —
это текст для человека. Этот скрипт — тот же порядок, зашитый в код:
запускает этапы по одному, проверяет входные файлы ДО запуска, засекает
время каждого этапа и пишет журнал.

Зачем проверять входы до запуска: без этого конвейер падает на 20-й минуте
где-нибудь в final_eval.py с ошибкой «нет файла train.csv», и по traceback
ещё надо понять, какой этап был пропущен. Здесь проверка входов вынесена
наверх и сообщает по-русски: чего не хватает и какой командой это получить.

ПОРЯДОК ЭТАПОВ (соответствует графу в route_map.md):
  download_chembl.py   - ТОЛЬКО с флагом --download: сырые данные считаются
                         неприкосновенными, по умолчанию шаг пропускается
  clean_data.py        - очистка выгрузки ChEMBL, расчёт pIC50
  split_scaffold.py    - деление по каркасам Мюрки (train.csv / test.csv)
  split_strict.py      - строгое деление: каркасы И публикации разведены
  noise_floor.py       - предел точности, задаваемый признаками
  train_classify.py    - подбор параметров, классификация (тест не читается)
  train_regress.py     - подбор параметров, регрессия (тест не читается)
  final_eval.py        - итоговая оценка, тест открывается здесь
  confidence.py        - доверительные интервалы (кластерный бутстрап)
  mmp_analysis.py      - сопряжённые молекулярные пары (нужен mmpdb)
  fragment_enrichment.py - обогащение фрагментов
  error_analysis.py    - разбор ошибок модели
  figures.py           - графики для текста работы
  summary_tables.py    - сводные таблицы

Скрипты, сознательно НЕ включённые в конвейер (разовые проверки и
отбракованные ветки, см. route_map.md): threshold_cv.py, chirality_recheck.py,
chirality_mirror_pair.py, fingerprints_chiral.py, lactam_subtypes.py,
fragments.py. Они не входят в цепочку «данные -> выводы», а отвечают на
отдельные вопросы; fragments.py к тому же отбракован методически.

РЕЖИМЫ ЗАПУСКА (из корня проекта):
  .\.venv\Scripts\python.exe src\run_all.py              - полный прогон
  .\.venv\Scripts\python.exe src\run_all.py --fast       - без confidence.py
      (его 2000 итераций кластерного бутстрапа — самый долгий этап)
  .\.venv\Scripts\python.exe src\run_all.py --download   - включая скачивание
      свежей выгрузки из ChEMBL (создаёт НОВЫЙ файл по сегодняшней дате)
  set CONFIDENCE_BOOTSTRAP=200 && ... run_all.py         - бутстрап короче
      (см. комментарий у ПОВТОРОВ в confidence.py)

ЖУРНАЛ: results/run_all_log.txt — время каждого этапа и итоговая сводка.
Код возврата: 0 — всё прошло; 1 — был сбой на критичном этапе.
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
LOG_FILE = RESULTS_DIR / "run_all_log.txt"

# Python проекта. Конвейер запускаем именно им, а не sys.executable:
# run_all.py могут случайно запустить системным питоном без rdkit, и тогда
# все этапы посыплются с ModuleNotFoundError. Так падает сам run_all — сразу
# и с понятным сообщением.
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

RAW_GLOB = "chembl3105_activities_*.csv"  # маска сырой выгрузки ChEMBL


def _p(относительный: str) -> Path:
    """Короткая запись для путей от корня проекта."""
    return PROJECT_ROOT / относительный


# Описание этапов конвейера.
#   имя       - как этап называется в журнале;
#   скрипт    - файл в src/;
#   входы     - файлы, без которых запуск бессмысленен; строка вида
#               "glob:..." означает «хотя бы один файл по маске»;
#   критичный - True: при отсутствии входа или сбое конвейер останавливается
#               (дальше всё равно всё посыплется). False: этап пропускается
#               с сообщением, конвейер продолжается — так обрабатываются
#               аналитические ветки, чей вход мог не собраться.
ЭТАПЫ = [
    {
        "имя": "Выгрузка из ChEMBL",
        "скрипт": "download_chembl.py",
        "входы": [],
        "критичный": False,
        "только_с_флагом": True,  # данные неприкосновенны: по умолчанию пропуск
    },
    {
        "имя": "Очистка данных",
        "скрипт": "clean_data.py",
        "входы": [f"glob:data/raw/{RAW_GLOB}"],
        "критичный": True,
    },
    {
        "имя": "Деление по каркасам",
        "скрипт": "split_scaffold.py",
        "входы": ["data/processed/parp1_ic50_clean.csv"],
        "критичный": True,
    },
    {
        "имя": "Строгое деление",
        "скрипт": "split_strict.py",
        "входы": ["data/processed/parp1_ic50_clean.csv",
                  f"glob:data/raw/{RAW_GLOB}"],
        "критичный": True,
    },
    {
        "имя": "Предел точности признаков",
        "скрипт": "noise_floor.py",
        "входы": ["data/processed/parp1_ic50_clean.csv"],
        "критичный": False,
    },
    {
        "имя": "Подбор параметров: классификация",
        "скрипт": "train_classify.py",
        "входы": ["data/processed/train.csv"],
        "критичный": True,
    },
    {
        "имя": "Подбор параметров: регрессия",
        "скрипт": "train_regress.py",
        "входы": ["data/processed/train.csv"],
        "критичный": True,
    },
    {
        "имя": "Итоговая оценка (тест открывается)",
        "скрипт": "final_eval.py",
        "входы": ["data/processed/train.csv", "data/processed/test.csv",
                  "data/processed/train_strict.csv",
                  "data/processed/test_strict.csv"],
        "критичный": True,
    },
    {
        "имя": "Доверительные интервалы",
        "скрипт": "confidence.py",
        "входы": ["data/processed/train.csv", "data/processed/test.csv",
                  "data/processed/train_strict.csv",
                  "data/processed/test_strict.csv",
                  f"glob:data/raw/{RAW_GLOB}"],
        "критичный": False,
        "пропуск_в_fast": True,  # 2000 итераций бутстрапа — самый долгий этап
    },
    {
        "имя": "Анализ MMP",
        "скрипт": "mmp_analysis.py",
        "входы": ["data/processed/train.csv"],
        "критичный": False,
    },
    {
        "имя": "Обогащение фрагментов",
        "скрипт": "fragment_enrichment.py",
        "входы": ["data/processed/train.csv"],
        "критичный": False,
    },
    {
        "имя": "Разбор ошибок модели",
        "скрипт": "error_analysis.py",
        "входы": ["data/processed/train_strict.csv",
                  "data/processed/test_strict.csv",
                  f"glob:data/raw/{RAW_GLOB}"],
        "критичный": False,
    },
    {
        "имя": "Графики",
        "скрипт": "figures.py",
        "входы": ["data/processed/parp1_ic50_clean.csv",
                  "results/cleaning_log.csv",
                  "results/confidence.csv",
                  "results/mmp_transformations.csv"],
        "критичный": False,
    },
    {
        "имя": "Сводные таблицы",
        "скрипт": "summary_tables.py",
        "входы": ["data/processed/parp1_ic50_clean.csv",
                  "results/final_evaluation.csv",
                  "results/confidence.csv",
                  "results/cv_classification.csv",
                  "results/cv_regression.csv",
                  "results/mmp_transformations.csv"],
        "критичный": False,
    },
]


class Журнал:
    """Дублирует вывод на экран и в results/run_all_log.txt.

    Зачем файл: конвейер идёт десятки минут. Если что-то упало, по журналу
    видно, на каком этапе и сколько времени прошло, не листая консоль.
    """

    def __init__(self, путь: Path):
        путь.parent.mkdir(parents=True, exist_ok=True)
        self._файл = open(путь, "a", encoding="utf-8")

    def писать(self, строка: str = ""):
        print(строка, flush=True)
        self._файл.write(строка + "\n")
        self._файл.flush()

    def закрыть(self):
        self._файл.close()


def недостающие_входы(этап: dict) -> list[str]:
    """Список отсутствующих входов этапа (пустой = всё на месте).

    Строка "glob:маска" проверяется как «существует хотя бы один файл» —
    так описана сырая выгрузка, у которой дата в имени заранее неизвестна.
    """
    нет = []
    for вход in этап["входы"]:
        if вход.startswith("glob:"):
            маска = вход[len("glob:"):]
            if not any(PROJECT_ROOT.glob(маска)):
                нет.append(f"{маска} (ни одного файла)")
        elif not _p(вход).exists():
            нет.append(вход)
    return нет


def запустить_этап(этап: dict, жур: Журнал, env: dict) -> tuple[str, float]:
    """Запускает один этап. Возвращает (статус, секунды).

    Статусы: "ok" | "сбой" | "пропуск". Вывод дочернего процесса идёт
    прямо в консоль (не перехватываем), чтобы был виден живой прогресс
    долгих этапов — а в журнал пишутся рамки этапа и его время.
    """
    скрипт = PROJECT_ROOT / "src" / этап["скрипт"]
    начало = time.perf_counter()
    жур.писать(f"\n=== ЭТАП: {этап['имя']} ({этап['скрипт']}) ===")
    процесс = subprocess.run([str(VENV_PYTHON), str(скрипт)],
                             cwd=PROJECT_ROOT, env=env)
    секунд = time.perf_counter() - начало
    if процесс.returncode != 0:
        жур.писать(f"--- СБОЙ (код {процесс.returncode}), "
                   f"{секунд:.1f} с ---")
        return "сбой", секунд
    жур.писать(f"--- готово за {секунд:.1f} с ---")
    return "ok", секунд


def main() -> int:
    разбор = argparse.ArgumentParser(
        description="Полный конвейер проекта PARP1-QSAR одной командой.")
    разбор.add_argument(
        "--download", action="store_true",
        help="включить скачивание свежей выгрузки ChEMBL "
             "(по умолчанию шаг пропускается: data/raw неприкосновенен)")
    разбор.add_argument(
        "--fast", action="store_true",
        help="быстрый прогон: пропустить confidence.py "
             "(2000 итераций кластерного бутстрапа)")
    арг = разбор.parse_args()

    if not VENV_PYTHON.exists():
        print(f"ОСТАНОВКА: нет интерпретатора проекта {VENV_PYTHON}")
        print("Создайте окружение: python -m venv .venv && "
              ".venv\\Scripts\\pip install -r requirements.txt")
        return 1

    жур = Журнал(LOG_FILE)
    жур.писать("=" * 70)
    жур.писать(f"Запуск run_all.py: {datetime.now():%Y-%m-%d %H:%M:%S}")
    жур.писать(f"Режим: {'быстрый (--fast)' if арг.fast else 'полный'}"
               f"{', со скачиванием' if арг.download else ''}")
    повторов = os.environ.get("CONFIDENCE_BOOTSTRAP")
    if повторов:
        жур.писать(f"CONFIDENCE_BOOTSTRAP={повторов} "
                   f"(переопределено из окружения)")

    итоги = []  # (этап, статус, секунды)
    код = 0
    остановлено = False

    for этап in ЭТАПЫ:
        if остановлено:
            итоги.append((этап, "не запускался", 0.0))
            continue

        # Шаг скачивания — только по явному флагу: сырые данные
        # неприкосновенны, перекачивать их при каждом прогоне нельзя.
        if этап.get("только_с_флагом") and not арг.download:
            жур.писать(f"\n=== ЭТАП: {этап['имя']} — ПРОПУСК "
                       f"(нужен флаг --download) ===")
            итоги.append((этап, "пропуск", 0.0))
            continue

        if арг.fast and этап.get("пропуск_в_fast"):
            жур.писать(f"\n=== ЭТАП: {этап['имя']} — ПРОПУСК (--fast) ===")
            итоги.append((этап, "пропуск (--fast)", 0.0))
            continue

        нет = недостающие_входы(этап)
        if нет:
            жур.писать(f"\n=== ЭТАП: {этап['имя']} ({этап['скрипт']}) ===")
            жур.писать("Нет входных файлов:")
            for в in нет:
                жур.писать(f"  - {в}")
            if этап["критичный"]:
                жур.писать("Этап критичный: без входа конвейер дальше "
                           "не идёт. Получите входы предыдущими этапами "
                           "(сырые данные — флагом --download) и запустите "
                           "снова.")
                итоги.append((этап, "сбой (нет входа)", 0.0))
                код = 1
                остановлено = True
            else:
                жур.писать("Этап пропущен; конвейер продолжается.")
                итоги.append((этап, "пропуск (нет входа)", 0.0))
            continue

        статус, секунд = запустить_этап(этап, жур, env=os.environ.copy())
        итоги.append((этап, статус, секунд))
        if статус == "сбой" and этап["критичный"]:
            жур.писать("КРИТИЧЕСКИЙ этап завершился с ошибкой — "
                       "конвейер остановлен.")
            код = 1
            остановлено = True

    # --- Итоговая сводка -------------------------------------------------
    жур.писать("\n" + "=" * 70)
    жур.писать("СВОДКА ПРОГОНА")
    жур.писать(f"{'этап':<40}{'статус':<22}{'время':>10}")
    жур.писать("-" * 72)
    всего = 0.0
    for этап, статус, секунд in итоги:
        всего += секунд
        жур.писать(f"{этап['имя']:<40}{статус:<22}{секунд:>8.1f} с")
    жур.писать("-" * 72)
    жур.писать(f"{'ИТОГО (без пропущенных)':<62}{всего:>8.1f} с")

    сбои = [э["имя"] for э, с, _ in итоги if с.startswith("сбой")]
    if сбои:
        жур.писать(f"\nСБОИ: {', '.join(сбои)}")
    elif код == 0:
        жур.писать("\nВсе этапы завершились успешно "
                   "(пропуски — ожидаемые, см. выше).")
    жур.закрыть()
    return код


if __name__ == "__main__":
    sys.exit(main())
