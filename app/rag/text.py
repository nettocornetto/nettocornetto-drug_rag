from __future__ import annotations

import re

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "approved",
    "be",
    "by",
    "catalog",
    "for",
    "from",
    "guide",
    "guidance",
    "highlight",
    "highlights",
    "how",
    "i",
    "if",
    "in",
    "internal",
    "is",
    "it",
    "me",
    "msd",
    "of",
    "on",
    "or",
    "our",
    "question",
    "questions",
    "recommended",
    "should",
    "summary",
    "that",
    "the",
    "to",
    "vietnam",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
    "your",
}

SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def normalize_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def tokenize(value: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", value.lower())
        if token and token not in STOPWORDS
    ]


def significant_terms(value: str) -> list[str]:
    seen: set[str] = set()
    terms: list[str] = []
    for token in tokenize(value):
        if len(token) < 3 or token in seen:
            continue
        seen.add(token)
        terms.append(token)
    return terms


def split_sentences(value: str) -> list[str]:
    sentences = [normalize_whitespace(part) for part in SENTENCE_SPLIT_PATTERN.split(value)]
    return [sentence for sentence in sentences if len(sentence) >= 8]


def matches_term(term: str, haystack: str) -> bool:
    variants = {term}
    if term.endswith("ies") and len(term) > 3:
        variants.add(f"{term[:-3]}y")
    if term.endswith("s") and len(term) > 3:
        variants.add(term[:-1])
    return any(variant and variant in haystack for variant in variants)
