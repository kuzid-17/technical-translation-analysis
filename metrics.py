"""Метрики для целых документов. Языковые ресурсы NLTK скачивать не требуется."""
import re
from collections import Counter
from functools import lru_cache

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from pymorphy3 import MorphAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer

morph = MorphAnalyzer()
WORD = re.compile(r"[a-zа-яё]+(?:[-'][a-zа-яё]+)*")
WINDOW = 50


def tokens(text):
    return WORD.findall(text.lower().replace("’", "'").replace("ё", "е"))


@lru_cache(maxsize=150000)
def lemma(word):
    if re.search("[а-я]", word):
        return morph.parse(word)[0].normal_form.replace("ё", "е")
    return word


def normalize(words):
    return [lemma(w) for w in words]


def mattr(words):
    """Средняя доля разных лемм в окнах фиксированной длины."""
    if len(words) < WINDOW:
        return None
    counts = Counter(words[:WINDOW])
    total = len(counts)
    for i in range(WINDOW, len(words)):
        old = words[i - WINDOW]
        counts[old] -= 1
        if not counts[old]:
            del counts[old]
        counts[words[i]] += 1
        total += len(counts)
    return total / (WINDOW * (len(words) - WINDOW + 1))


def similarity(target, candidates, russian):
    # Один словарь и одни веса для всех вариантов одного документа.
    texts = [target, *candidates]
    forms = [normalize(t) for t in texts] if russian else texts
    matrix = TfidfVectorizer(analyzer=list, norm="l2").fit_transform(forms)
    cosine = (matrix[1:] @ matrix[0].T).toarray().ravel()
    for words, score in zip(candidates, cosine):
        bleu = sentence_bleu([target], words,
                             smoothing_function=SmoothingFunction().method1,
                             auto_reweigh=True)
        yield float(score), 100 * bleu


def phrases(words, sizes):
    return {tuple(words[i:i+n]) for n in sizes for i in range(len(words)-n+1)}


def term_checks(source, glossary):
    present = phrases(source, {len(en) for en in glossary})
    return {en: ru for en, ru in glossary.items() if en in present}


def check_variants(words, terms):
    present = phrases(words, {len(v) for variants in terms.values() for v in variants})
    return {" ".join(en): " | ".join(" ".join(v) for v in variants if v in present)
            for en, variants in terms.items()}
