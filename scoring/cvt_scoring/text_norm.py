"""Spanish text normalization for WER (design item 35), applied identically to the reference text and
to both transcripts (clip and real twin).

Step 1: lower case, numbers as words, no punctuation, no accent marks (n with tilde becomes n).
Step 2 (accent-tolerant), per word, so Caribbean pronunciation that Whisper writes out is not an error:
  - drop a syllable-final "s" (before a consonant or at the end of the word)
  - syllable-final "r" becomes "l"
  - drop a "d" between vowels
  - collapse doubled consonants ("mimmo" -> "mimo", the assimilated form of "mismo")
"""

from __future__ import annotations

import re
import unicodedata

from num2words import num2words

VERSION = "text-1"
VOWELS = "aeiou"


def _numbers_to_words(text: str) -> str:
    text = re.sub(r"\b(\d{1,2}):00\b", r"\1", text)  # "8:00" -> "8" (Whisper writes times this way)
    return re.sub(r"\d+", lambda m: f" {num2words(int(m.group()), lang='es')} ", text)


def basic(text: str) -> str:
    text = _numbers_to_words(text.lower())
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return " ".join(text.split())


def _is_consonant(c: str) -> bool:
    return c.isalpha() and c not in VOWELS


def tolerant_word(word: str) -> str:
    out = []
    n = len(word)
    for i, c in enumerate(word):
        nxt = word[i + 1] if i + 1 < n else ""
        prev = word[i - 1] if i > 0 else ""
        final = nxt == "" or (_is_consonant(nxt) and nxt != c)
        if c == "s" and final:
            continue
        if c == "r" and final and prev != "r":
            out.append("l")
            continue
        if c == "d" and prev in VOWELS and prev and nxt in VOWELS and nxt:
            continue
        out.append(c)
    word = "".join(out)
    return re.sub(r"([b-df-hj-np-tv-z])\1+", r"\1", word)


def tolerant(text: str) -> str:
    return " ".join(w for w in (tolerant_word(w) for w in basic(text).split()) if w)
