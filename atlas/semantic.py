from __future__ import annotations

import os
import re
import string
from functools import lru_cache
from typing import List, Optional, Sequence, Set

import nltk
from nltk.corpus import stopwords

WORD_START_PREFIXES = ("Ġ", "▁")
ORDINAL_SUFFIXES = {"st", "nd", "rd", "th"}
PROMPT_STRUCTURAL_TOKENS = {"label", ":", "answer", "question", "input", "output"}

def _register_project_nltk_data() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (os.path.join(here, "nltk_data"),
                      os.path.join(os.path.dirname(here), "nltk_data")):
        if os.path.isdir(candidate) and candidate not in nltk.data.path:
            nltk.data.path.insert(0, candidate)


_register_project_nltk_data()


def _require(resource_path: str, friendly: str) -> None:
    try:
        nltk.data.find(resource_path)
    except LookupError as exc:
        raise RuntimeError(
            f"Missing NLTK resource '{friendly}'. Install once with:\n"
            f"    python -m nltk.downloader {friendly}"
        ) from exc


_require("corpora/stopwords", "stopwords")
try:
    _require("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng")
except RuntimeError:
    _require("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger")

STOP_WORDS: Set[str] = set(stopwords.words("english"))


def normalize_token(token: str) -> str:
    return token.replace("Ġ", "").replace("Ċ", "").replace("▁", "").strip().lower()


def _is_special(tok: str) -> bool:
    if not tok:
        return True
    return bool(re.match(r"^<[^<>]+>$", tok) or re.match(r"^<\|[^|]+\|>$", tok))


def _is_punct(tok: str) -> bool:
    return bool(tok) and all(c in string.punctuation for c in tok)


def _is_number(tok: str) -> bool:
    return bool(re.fullmatch(r"\d+", tok))


def _is_sink(tok: str, structural: Optional[Set[str]] = None) -> bool:
    vocab = PROMPT_STRUCTURAL_TOKENS if structural is None else structural
    return (
        _is_special(tok)
        or _is_punct(tok)
        or tok in ORDINAL_SUFFIXES
        or tok in vocab
        or tok == "..."
    )


def _token_starts_word(token: str, idx: int) -> bool:
    clean = normalize_token(token)
    if idx == 0 or not clean:
        return True
    if token.startswith(WORD_START_PREFIXES) or token.startswith("<"):
        return True
    return _is_punct(clean)


def _merge_subwords(tokens: Sequence[str]) -> List[List[int]]:
    groups: List[List[int]] = []
    current: List[int] = []
    for idx, token in enumerate(tokens):
        if current and _token_starts_word(token, idx):
            groups.append(current)
            current = [idx]
            continue
        current.append(idx)
    if current:
        groups.append(current)
    return groups


def _word_text(tokens: Sequence[str], group: Sequence[int]) -> str:
    pieces = [normalize_token(tokens[i]) for i in group]
    if not pieces:
        return ""
    if any(_is_special(p) for p in pieces):
        return pieces[0]
    return "".join(pieces)


@lru_cache(maxsize=20000)
def _pos_tag(word: str) -> str:
    if not word:
        return ""
    return nltk.pos_tag([word])[0][1]


def _score_word(word: str) -> float:
    clean = normalize_token(word) if word != normalize_token(word) else word
    if _is_sink(clean):
        return 0.0
    if _is_number(clean):
        return 0.4
    if clean in STOP_WORDS:
        return 0.0
    tag = _pos_tag(clean)
    if tag.startswith(("NN", "VB", "JJ")):
        return 1.0
    if tag.startswith("RB"):
        return 0.8
    if tag == "CD":
        return 0.4
    return 0.0

def score_tokens(tokens: Sequence[str]) -> List[float]:
    groups = _merge_subwords(tokens)
    out = [0.0] * len(tokens)
    for group in groups:
        s = _score_word(_word_text(tokens, group))
        for idx in group:
            out[idx] = float(s)
    return out
