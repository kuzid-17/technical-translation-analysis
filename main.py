"""Запуск из корня проекта: python main.py или python main.py --one data/01_webrtc_codecs."""

import argparse
import csv
from zipfile import ZipFile, ZIP_DEFLATED
from collections import Counter
from pathlib import Path

import pandas as pd

from metrics import tokens, normalize, mattr, similarity, term_checks, check_variants
from plots import draw, corpus_plot
from translate import SYSTEMS, prepare


SCORES = ["bleu", "cosine", "term_coverage", "mattr50", "length_ratio"]


# Чтение текста, токенизация и проверка языка
def read(path, language):
    text = path.read_text(encoding="utf-8-sig").strip()
    words = tokens(text)

    alphabet = "abcdefghijklmnopqrstuvwxyz" if language == "en" else "абвгдежзийклмнопрстуфхцчшщъыьэюя"

    if not words or not any(w[0] in alphabet for w in words):
        raise ValueError(f"{path}: нет слов на ожидаемом языке {language}")

    return words


# Загрузка терминологического словаря
def load_glossary(path):
    if not path.exists():
        return {}

    result = {}

    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")

        if reader.fieldnames != ["en", "ru"]:
            raise ValueError(f"{path}: ожидается заголовок en;ru")

        for row in reader:
            en = tuple(tokens(row["en"]))
            options = [tuple(normalize(tokens(s))) for s in (row["ru"] or "").split("|")]

            if not en or not all(options) or en in result or None in row:
                raise ValueError(f"{path}: проверьте строку {reader.line_num}")

            result[en] = options

    return result


# Анализ одной статьи и её переводов
def analyze(folder, glossary):
    source = read(folder / "eng.txt", "en")
    ref = folder / "rus.txt"
    direct = ref.is_file()

    translations = [read(folder / f"{s}.txt", "ru") for s in SYSTEMS]

    # Выбор режима сравнения в зависимости от наличия эталона
    target = read(ref, "ru") if direct else source
    variants = translations if direct else [read(folder / f"{s}_back.txt", "en") for s in SYSTEMS]

    mode = "reference" if direct else "back"
    engine = ""

    if not direct:
        engine = (folder / "engine.txt").read_text(encoding="utf-8-sig").strip()

        if not engine:
            raise ValueError("Укажите общий обратный переводчик в engine.txt")

    common = dict(document=folder.name, mode=mode, back_engine=engine)
    terms = term_checks(source, glossary)

    rows, frequencies, checks = [], [], []

    # Вычисление косинусного сходства и BLEU
    scores = list(similarity(target, variants, direct))

    for system, words in zip((*SYSTEMS, "reference", "source"), [*translations, target if direct else [], source]):
        if not words:
            continue

        forms = words if system == "source" else normalize(words)
        counts = Counter(forms)
        key = dict(**common, system=system)

        # Абсолютные и относительные частоты слов
        for word, count in counts.most_common():
            frequencies.append(dict(**key, word=word, count=count, per_1000=1000 * count / len(forms)))

        if system == "source":
            continue

        # Поиск допустимых переводов технических терминов
        matches = check_variants(forms, terms)
        hits = sum(bool(v) for v in matches.values())

        for term, found in matches.items():
            checks.append(dict(**key, term=term, found=bool(found), variants=found))

        if system == "reference":
            continue

        i = SYSTEMS.index(system)
        cosine, bleu = scores[i]

        # Сохранение метрик машинного перевода
        rows.append(dict(
            **key,
            source_words=len(source),
            translation_words=len(words),
            unique_lemmas=len(counts),
            mattr50=mattr(forms),
            reference_mattr50=mattr(normalize(target)) if direct else None,
            terms=len(matches),
            hits=hits,
            term_coverage=hits / len(matches) if matches else None,
            length_ratio=len(variants[i]) / len(target),
            cosine=cosine,
            bleu=bleu
        ))

    return rows, frequencies, checks


# Обработка всего корпуса или отдельной статьи
def run(root=Path("data"), out=Path("results"), one=False, offline=False, back=None, glossary_path=None):
    root, out = Path(root), Path(out)

    glossary = load_glossary(glossary_path or (Path("data") if one else root) / "glossary.csv")
    folders = [root] if one else sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))

    if not folders:
        raise ValueError(f"В {root} нет документов")

    out.mkdir(parents=True, exist_ok=True)

    rows, freq, checks, errors, inventory, reference = [], [], [], [], [], []
    blocked = set()

    for i, folder in enumerate(folders, 1):
        print(f"[{i}/{len(folders)}] {folder.name}", flush=True)

        try:
            original = read(folder / "eng.txt", "en")
            ref = read(folder / "rus.txt", "ru") if (folder / "rus.txt").exists() else []

            # Проверка покрытия терминологии в эталонном переводе
            terms = term_checks(original, glossary)
            matched = check_variants(normalize(ref), terms) if ref else {}

            for term, value in matched.items():
                reference.append(dict(document=folder.name, term=term, found=bool(value), variants=value))

            # Общие характеристики статьи
            inventory.append(dict(
                document=folder.name,
                en=len(original),
                ru=len(ref),
                characters=len((folder / "eng.txt").read_text(encoding="utf-8-sig")),
                terms=len(terms),
                reference_hits=sum(map(bool, matched.values())) if ref else None
            ))

            # Получение переводов и вычисление метрик
            prepare(folder, offline, blocked, back)
            a, b, c = analyze(folder, glossary)

            rows.extend(a)
            freq.extend(b)
            checks.extend(c)

        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({"document": folder.name, "error": str(exc)})
            print("  Пропуск:", exc)

    if not inventory:
        raise ValueError("Нет читаемых документов. " + errors[0]["error"])

    # Формирование таблиц с результатами
    table = pd.DataFrame(inventory)
    df = pd.DataFrame(rows)
    summary = pd.DataFrame()

    tables = {"inventory": table, "skipped": pd.DataFrame(errors, columns=["document", "error"])}
    tables["reference_terms"] = pd.DataFrame(reference, columns=["document", "term", "found", "variants"])

    corpus_plot(table, out)
    images = ["corpus.png"]

    if not df.empty:
        if df.loc[df["mode"] == "back", "back_engine"].nunique() > 1:
            raise ValueError("Используйте один обратный переводчик для всех статей.")

        for col in SCORES:
            df[col] = pd.to_numeric(df[col])

        # Сводная статистика по каждому переводчику
        summary = df.groupby(["mode", "system"])[SCORES].agg(["count", "mean", "median"])
        summary.columns = ["_".join(c) for c in summary.columns]

        tables.update(
            metrics=df,
            summary=summary.reset_index(),
            frequencies=pd.DataFrame(freq),
            terms=pd.DataFrame(checks, columns=["document", "mode", "back_engine", "system", "term", "found", "variants"])
        )

        images += draw(df, out)

    # Сохранение таблиц в формате CSV
    for name, data in tables.items():
        data.to_csv(out / f"{name}.csv", index=False, sep=";", encoding="utf-8-sig", float_format="%.8f")

    # Создание архива с таблицами, графиками и переводами
    with ZipFile(out / "report.zip", "w", ZIP_DEFLATED) as z:
        for name in [f"{k}.csv" for k in tables] + images:
            z.write(out / name, name)

        for folder in folders:
            for system in SYSTEMS:
                for suffix in [".txt", "_back.txt"]:
                    path = folder / (system + suffix)

                    if path.is_file():
                        z.write(path, f"translations/{folder.name}/{path.name}")

    print(f"Сравнено {len(rows) // 2} из {len(folders)}. Отчёт: {out / 'report.zip'}")

    return df, summary, table, images


if __name__ == "__main__":
    # Обработка аргументов командной строки
    p = argparse.ArgumentParser(description="Сравнение Google и Яндекса")

    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--one", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--glossary", type=Path)
    p.add_argument("--offline", action="store_true", help="Только сохранённые переводы")
    p.add_argument("--back", choices=SYSTEMS)

    args = p.parse_args()
    output = args.out or Path("results_one" if args.one else "results")

    try:
        df, summary, table, images = run(args.one or args.data, output, bool(args.one), args.offline, args.back, args.glossary)

        if not df.empty:
            print(summary.filter(like="_mean").round(3).to_string())

        if len(df) // 2 != len(table) or pd.read_csv(output / "skipped.csv", sep=";").shape[0]:
            print("Неполный запуск. См. skipped.csv. После устранения причины повторите команду.")

            if not args.offline:
                raise SystemExit(1)

    except (OSError, ValueError) as exc:
        p.error(str(exc))
