"""Перевод целых статей по частям с сохранением промежуточного результата."""

from hashlib import sha256
from pathlib import Path
import re
import time


SYSTEMS = ("google", "yandex")


# Разбиение статьи на части с учётом ограничения длины запроса
def split_text(text, limit=2300):
    while len(text) > limit:
        cut = 0

        # Поиск границы абзаца, предложения или слова
        for pattern in (r"\n\n+", r"(?<=[.!?])\s+", r"\s+"):
            ends = [m.end() for m in re.finditer(pattern, text[:limit])]

            if ends and ends[-1] >= limit // 2:
                cut = ends[-1]
                break

        cut = cut or limit

        yield text[:cut]
        text = text[cut:]

    if text:
        yield text


# Запись через временный файл на случай прерывания программы
def save(path, text):
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


# Перевод одной части текста
def translate_part(text, service, source, target):
    import translators as ts

    for attempt in range(3):
        try:
            time.sleep(1.5)

            result = ts.translate_text(text, translator=service, from_language=source, to_language=target, timeout=40)

            # Проверка корректности ответа сервиса
            if not isinstance(result, str) or not result.strip():
                raise ValueError("пустой ответ")

            if result.strip() == text and len(text) > 180:
                raise ValueError("сервис вернул исходный текст")

            if re.match(r"\s*<!doctype html", result, re.I):
                raise ValueError("вместо перевода пришла веб-страница")

            if len(text) > 250 and len(result) < len(text) * 0.25:
                raise ValueError("подозрительно короткий ответ")

            return result.strip()

        except Exception as exc:
            # При блокировке сервиса повторные запросы прекращаются
            if attempt == 2 or re.search("captcha|429|403|too many|blocked", str(exc), re.I):
                raise

            time.sleep(4 * (attempt + 1))


# Получение и сохранение полного перевода статьи
def obtain(folder, source_file, output_file, service, offline, blocked, reverse=False):
    path = folder / output_file
    original = (folder / source_file).read_text(encoding="utf-8-sig").strip()

    if not original:
        raise ValueError(f"Пустой файл {source_file}")

    source, target = ("ru", "en") if reverse else ("en", "ru")

    # Хеш для проверки соответствия перевода исходному тексту
    fingerprint = sha256(f"{service}:{source}:{original}".encode()).hexdigest()
    marker = folder / ".cache" / (output_file + ".sha256")

    # Использование ранее сохранённого перевода
    if path.exists():
        if marker.exists() and marker.read_text().strip() != fingerprint:
            raise ValueError(f"Изменён оригинал для {output_file}. Перенесите старый перевод из папки.")

        return

    if offline:
        raise FileNotFoundError(f"Нет {output_file}")

    if service in blocked:
        raise RuntimeError(f"{service} недоступен до перезапуска")

    cache = marker.parent / fingerprint
    cache.mkdir(parents=True, exist_ok=True)

    pieces = [s.strip() for s in split_text(original) if s.strip()]
    translations = []

    # Сохранение отдельных частей для продолжения работы после сбоя
    for i, piece in enumerate(pieces, 1):
        part = cache / (sha256(piece.encode()).hexdigest() + ".txt")

        if not part.exists():
            print(f"  {output_file}: {i}/{len(pieces)}", flush=True)

            try:
                translated = translate_part(piece, service, source, target)

            except Exception as exc:
                blocked.add(service)
                raise RuntimeError(f"{service}: {type(exc).__name__} {str(exc)[:240]}") from exc

            save(part, translated)

        translations.append(part.read_text(encoding="utf-8"))

    # Объединение переведённых частей в один документ
    result = "\n\n".join(translations)

    if not re.search("[а-яё]" if target == "ru" else "[a-z]", result, re.I):
        raise ValueError(f"{output_file}: не распознан язык результата")

    save(marker, fingerprint)
    save(path, result + "\n")


# Подготовка переводов Google и Яндекса для анализа
def prepare(folder, offline, blocked, back):
    errors = []
    direct = (folder / "rus.txt").exists()

    # При отсутствии эталона используется общий обратный переводчик
    if not direct:
        engine = folder / "engine.txt"

        if engine.exists():
            previous = engine.read_text(encoding="utf-8-sig").strip()

            if back and previous != back:
                raise ValueError("Обратный переводчик не совпадает с engine.txt")

            back = previous

        if not back:
            raise ValueError("Без rus.txt укажите --back google или --back yandex")

        if not engine.exists() and not offline:
            save(engine, back)

    for service in SYSTEMS:
        try:
            # Прямой перевод с английского на русский
            obtain(folder, "eng.txt", service + ".txt", service, offline, blocked)

            # Обратный перевод с русского на английский
            if not direct:
                if back not in SYSTEMS and not (folder / f"{service}_back.txt").exists():
                    raise ValueError("Неизвестный обратный переводчик")

                obtain(folder, service + ".txt", service + "_back.txt", back, offline, blocked, True)

        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(str(exc))

    if errors:
        raise RuntimeError(" | ".join(errors))
