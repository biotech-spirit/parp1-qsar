r"""
Шаг 2. Выгрузка активностей по мишени PARP1 (CHEMBL3105) из базы ChEMBL.

Скрипт ТОЛЬКО скачивает и сохраняет. Никакой очистки, фильтрации по IC50,
пересчёта единиц здесь нет — это будет отдельный шаг. Так сделано нарочно:
исходная выгрузка должна остаться нетронутой, чтобы в курсовой можно было
показать, сколько записей было до фильтров и сколько осталось после каждого.

Запуск:
    .\.venv\Scripts\python.exe src\download_chembl.py
"""

import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd
from chembl_webresource_client.new_client import new_client

# --- Настройки -------------------------------------------------------------

TARGET_ID = "CHEMBL3105"  # PARP1, человек

# Путь считаем от корня проекта, а не от текущей папки. Зачем: скрипт тогда
# работает одинаково, запустите вы его из корня или изнутри src/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

TODAY = date.today().isoformat()
OUT_CSV = RAW_DIR / f"chembl3105_activities_{TODAY}.csv"
OUT_META = RAW_DIR / f"chembl3105_meta_{TODAY}.json"

# Поля, которые забираем. Запрашиваем не все подряд, иначе выгрузка идёт
# втрое дольше, но берём с запасом — включая те, что понадобятся только
# на этапе очистки (relation, validity_comment, assay_type).
FIELDS = [
    "molecule_chembl_id",      # идентификатор молекулы - по нему убираем дубликаты
    "canonical_smiles",        # структура: из неё RDKit потом считает дескрипторы
    "standard_type",           # IC50 / Ki / EC50 ... - по этому полю будем отбирать
    "standard_relation",       # "=", ">", "<" - записи не с "=" придётся выбросить
    "standard_value",          # само число активности
    "standard_units",          # nM / uM - единицы надо будет привести к нМ
    "pchembl_value",           # готовый -log10(активность), пригодится для сверки
    "activity_comment",        # текстовые пометки типа "inactive"
    "data_validity_comment",   # флаг ChEMBL о подозрительных данных
    "assay_chembl_id",         # из какого эксперимента запись
    "assay_type",              # B = биохимический, F = функциональный, ...
    "assay_description",       # описание метода, нужно для обсуждения разнородности
    "target_chembl_id",        # страховка: проверим, что все записи по нашей мишени
    "target_organism",         # человек или нет
    "document_chembl_id",      # из какой статьи - для оценки числа независимых работ
]


# Адрес, по которому ChEMBL сообщает версию своей базы. Через библиотеку
# chembl_webresource_client это не достаётся, поэтому спрашиваем REST API напрямую.
STATUS_URL = "https://www.ebi.ac.uk/chembl/api/data/status.json"


def получить_версию_базы() -> dict:
    """Возвращает словарь со статусом ChEMBL (в т.ч. версию базы и дату выпуска).

    Зачем вообще: ChEMBL обновляется несколько раз в год, числа в выгрузке
    меняются. Без записи версии результаты формально невоспроизводимы.
    Если узнать не удалось - это не повод прерывать выгрузку, но повод
    честно записать в метаданные, что версия неизвестна.
    """
    with urllib.request.urlopen(STATUS_URL, timeout=60) as ответ:
        return json.load(ответ)


def main() -> int:
    # Проверка №1: не затираем существующую выгрузку. Правило проекта -
    # data/raw никогда не перезаписывать. Если файл есть, выходим с ошибкой.
    if OUT_CSV.exists():
        print(f"ОСТАНОВКА: файл уже существует:\n  {OUT_CSV}")
        print("Исходные выгрузки не перезаписываются. Если нужна новая -")
        print("переименуйте или удалите старую вручную, осознанно.")
        return 1

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Версия базы. Зачем: ChEMBL обновляется несколько раз в год, и числа
    # меняются. Без записи версии результаты формально невоспроизводимы.
    print("Спрашиваю версию ChEMBL...", flush=True)
    try:
        status = получить_версию_базы()
        db_version = status.get("chembl_db_version", "неизвестно")
        release = status.get("chembl_release_date", "неизвестно")
    except Exception as e:
        status, db_version, release = {}, "не удалось получить", "неизвестно"
        print(f"  предупреждение: версию узнать не вышло ({e})", flush=True)
    print(f"  версия базы: {db_version} (выпуск {release})", flush=True)

    # Сам запрос. Фильтруем ТОЛЬКО по мишени - без отбора по IC50.
    # Так в выгрузке останутся Ki, EC50 и прочее, и мы сможем показать
    # в работе, сколько записей отсеял каждый фильтр.
    print(f"Запрашиваю активности по {TARGET_ID} (это 1-3 минуты)...", flush=True)
    activity = new_client.activity
    query = activity.filter(target_chembl_id=TARGET_ID).only(FIELDS)

    # len() заставляет клиент спросить у сервера общее число записей.
    total = len(query)
    print(f"  сервер сообщает: {total} записей", flush=True)
    if total == 0:
        print("ОСТАНОВКА: пришло 0 записей. Либо опечатка в ID мишени,")
        print("либо нет интернета. Проверьте и запустите снова.")
        return 1

    # Клиент качает порциями по 1000 и отдаёт по одной записи. Собираем в
    # список и печатаем прогресс, чтобы было видно, что скрипт не завис.
    rows = []
    for i, rec in enumerate(query, start=1):
        rows.append(rec)
        if i % 1000 == 0 or i == total:
            print(f"  получено {i} / {total}", flush=True)

    df = pd.DataFrame(rows)

    # Проверка №2: все ли записи действительно по нашей мишени. Если тут
    # окажется что-то лишнее, значит фильтр сработал не так, как я думаю.
    if "target_chembl_id" in df.columns:
        чужие = set(df["target_chembl_id"].dropna().unique()) - {TARGET_ID}
        if чужие:
            print(f"ВНИМАНИЕ: в выгрузке есть посторонние мишени: {чужие}")
            print("Это повод разобраться до того, как считать что-либо дальше.")

    # Проверка №3: сколько строк реально скачалось против обещанного.
    if len(df) != total:
        print(f"ВНИМАНИЕ: сервер обещал {total} строк, скачалось {len(df)}.")
        print("Разница означает обрыв связи - выгрузку лучше повторить.")

    # utf-8-sig, чтобы файл нормально открывался двойным щелчком в Excel.
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    meta = {
        "дата_выгрузки": TODAY,
        "мишень": TARGET_ID,
        "версия_chembl": db_version,
        "дата_выпуска_chembl": release,
        "запрос": f"activity.filter(target_chembl_id='{TARGET_ID}')",
        "запрошенные_поля": FIELDS,
        "строк_обещано_сервером": total,
        "строк_сохранено": int(len(df)),
        "столбцов_сохранено": int(df.shape[1]),
        "файл": OUT_CSV.name,
        "статус_сервера": status,
    }
    OUT_META.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Короткая сводка - то, что потом пойдёт в текст курсовой.
    print("\nГотово.")
    print(f"  данные: {OUT_CSV}")
    print(f"  метаданные: {OUT_META}")
    print(f"  размер таблицы: {df.shape[0]} строк x {df.shape[1]} столбцов")

    if "standard_type" in df.columns:
        print("\nСамые частые типы активности в выгрузке:")
        print(df["standard_type"].value_counts().head(10).to_string())
        ic50 = int((df["standard_type"] == "IC50").sum())
        print(f"\nИз них IC50: {ic50} записей - с ними будем работать дальше.")

    if "molecule_chembl_id" in df.columns:
        print(f"Уникальных молекул всего: {df['molecule_chembl_id'].nunique()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
