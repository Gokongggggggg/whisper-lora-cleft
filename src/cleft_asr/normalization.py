"""Protocol v1.1 text normalization — identical for refs and hyps in all conditions (B0/E1/E2).

Why not Whisper's EnglishTextNormalizer: it collapses counted number words into concatenated
digits ("one two three" -> "123"), which corrupts the A prompts (digit counting lists) in an
asymmetric way vs digit-string hypotheses. Our normalizer is deterministic and symmetric:
per-digit expansion makes "1 2 ... 10" and "12345678910" normalize identically.
"""

import re

DIGITS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}
FILLERS = re.compile(r"\b(hmm|mm|mhm|mmm|uh|um|er|ah)\b")
PUNCT = re.compile(r"[^\w\s']", re.UNICODE)


def norm_text(text: str) -> str:
    t = text.lower()
    t = PUNCT.sub(" ", t)
    t = t.replace("'", "")
    t = "".join(
        f" {DIGITS[c]} " if c in DIGITS else c for c in t
    )  # per-digit expansion, space-padded
    t = FILLERS.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t
