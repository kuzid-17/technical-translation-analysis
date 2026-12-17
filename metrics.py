"""Метрики для целых документов. Языковые ресурсы NLTK скачивать не требуется."""

import re
from collections import Counter
from functools import lru_cache

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from pymorphy3 import MorphAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer


morph = MorphAnalyzer()

WORD = re.compile(r"[a-zа-яё]+(?:[-'][a-zа-яё]+)*")
WINDOW = 50  # Размер скользящего окна для MATTR


# Приведение к нижнему регистру и выделение слов
def tokens(text):
    return WORD.findall(text.lower().replace("’", "'").replace("ё", "е"))


# Лемматизация с сохранением результатов для повторяющихся слов
@lru_cache(maxsize=150000)
def lemma(word):
    if re.search("[а-я]", word):
        return morph.parse(word)[0].normal_form.replace("ё", "е")

    return word


def normalize(words):
    return [lemma(w) for w in words]


# Средняя доля уникальных лемм в скользящем окне
def mattr(words):
    if len(words) < WINDOW:
        return None

    counts = Counter(words[:WINDOW])
    total = len(counts)

    # Сдвиг окна на одно слово
    for i in range(WINDOW, len(words)):
        old = words[i - WINDOW]
        counts[old] -= 1

        if not counts[old]:
            del counts[old]

        counts[words[i]] += 1
        total += len(counts)

    return total / (WINDOW * (len(words) - WINDOW + 1))


# Вычисление лексической близости переводов к эталону
def similarity(target, candidates, russian):
    texts = [target, *candidates]
    forms = [normalize(t) for t in texts] if russian else texts

    # Общее пространство признаков TF-IDF для одной статьи
    matrix = TfidfVectorizer(analyzer=list, norm="l2").fit_transform(forms)

    # Косинусное сходство нормированных векторов
    cosine = (matrix[1:] @ matrix[0].T).toarray().ravel()

    # BLEU рассчитывается по исходным словоформам
    for words, score in zip(candidates, cosine):
        bleu = sentence_bleu([target], words, smoothing_function=SmoothingFunction().method1, auto_reweigh=True)

        yield float(score), 100 * bleu


# Формирование множества n-грамм заданной длины
def phrases(words, sizes):
    return {tuple(words[i:i + n]) for n in sizes for i in range(len(words) - n + 1)}


# Поиск словарных терминов в английском оригинале
def term_checks(source, glossary):
    present = phrases(source, {len(en) for en in glossary})

    return {en: ru for en, ru in glossary.items() if en in present}


# Поиск допустимых вариантов перевода каждого термина
def check_variants(words, terms):
    present = phrases(words, {len(v) for variants in terms.values() for v in variants})

    return {" ".join(en): " | ".join(" ".join(v) for v in variants if v in present) for en, variants in terms.items()}
