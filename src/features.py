"""
Passage feature extraction for CSAT English reading items.

Rules follow the course SKILL `csat-reading-feature-extractor` (SKILL.md), with the
three gaps found in the SKILL experiment report (section 4.5) closed:

  1. Rounding  : every ratio is computed from raw counts and stored unrounded.
                 Rounding happens once, only when a table is displayed.
  2. Numbers   : a token must be purely alphabetic (internal apostrophes allowed).
                 '1800s', '14', '3D' are excluded. 'carbon-14' -> 'carbon'.
                 'mid-1800s' -> 'mid'. Letters joined by dots ('U.S.') -> 'US'.
  3. Syllables : CMU Pronouncing Dictionary first (via a frozen exception table
                 over a deterministic heuristic), then a project correction list
                 for words the dictionary lacks (e.g. 'radiocarbon' = 5), then the
                 heuristic. The same tables are used by the browser demo, so the
                 demo and this script give identical numbers.

The rule-based part (everything except `syntactic_features`) is ported 1:1 to
JavaScript in demo/index.html; tests/test_parity.py checks that both agree.
"""
from __future__ import annotations

import json
import re
import statistics
import unicodedata
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEX = ROOT / "data" / "lexicon"

# ---------------------------------------------------------------- lexicons
SYL_EXC = json.loads((LEX / "syllable_exceptions_cmu.json").read_text())
SYL_PROJECT = json.loads((LEX / "syllable_corrections_project.json").read_text())
ZIPF: dict[str, float] = {}
for line in (LEX / "zipf_en_top60k.tsv").read_text().splitlines()[1:]:
    w, z = line.split("\t")
    ZIPF[w] = float(z)

RARE_ZIPF = 4.0          # < 10 occurrences per million words
LONG_WORD = 7            # letters
ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "st", "vs", "etc", "eg", "ie", "us", "uk",
    "no", "fig", "jr", "sr", "inc", "ltd", "co", "mt", "approx", "e.g", "i.e",
}
SUBORDINATORS = {
    "that", "which", "who", "whom", "whose", "when", "where", "while", "whereas",
    "although", "though", "because", "if", "unless", "whether", "until", "since",
}

# ---------------------------------------------------------------- normalise
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
URLISH = re.compile(r"(www\.|https?:|@|\.(com|org|edu|net|kr|co)\b)", re.I)


def normalize(text: str) -> str:
    """Unify quotes/dashes/whitespace, expand PDF ligatures, drop accents (cafe)."""
    t = text
    for k, v in LIGATURES.items():
        t = t.replace(k, v)
    t = unicodedata.normalize("NFD", t)
    t = re.sub("[̀-ͯ]", "", t)
    t = t.replace("’", "'").replace("‘", "'")
    t = t.replace("“", '"').replace("”", '"')
    t = t.replace("—", " — ").replace("–", " – ")
    t = re.sub("[ \t ]+", " ", t)
    t = re.sub(r"\s*\n\s*", " ", t)
    return t.strip()


# ---------------------------------------------------------------- sentences
_SENT_END = re.compile(r"([.!?])([\"')\]]*)\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Split at . ! ? (plus closing quotes/brackets) followed by space and a capital.
    Does not split after abbreviations (Mr., e.g., U.S.) or single-letter initials."""
    t = normalize(text)
    out, start = [], 0
    for m in _SENT_END.finditer(t):
        end = m.end(2)
        if m.group(1) == ".":
            before = t[start:m.start(1)]
            last = re.split(r"[\s(\"']+", before)[-1].lower() if before else ""
            if last.rstrip(".") in ABBREV or re.fullmatch(r"[a-z]", last) or re.fullmatch(r"(?:[a-z]\.)+[a-z]", last):
                continue
        seg = t[start:end].strip()
        if seg:
            out.append(seg)
        start = m.end()
    tail = t[start:].strip()
    if tail:
        out.append(tail)
    return out


# ---------------------------------------------------------------- tokens
_CHUNK_SPLIT = re.compile("[\\s\\-\u2010\u2011\u2012\u2013\u2014\uff0d/]+")
_EDGE = re.compile(r"^[^A-Za-z0-9']+|[^A-Za-z0-9']+$")
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")


def tokenize(text: str) -> list[str]:
    """English alphabetic tokens; hyphenated expressions split; numbers excluded."""
    toks = []
    for chunk in _CHUNK_SPLIT.split(normalize(text)):
        if URLISH.search(chunk):
            continue                                            # web/e-mail addresses
        c = re.sub(r"(?<=[A-Za-z])\.(?=[A-Za-z])", "", chunk)   # U.S. -> US.
        c = _EDGE.sub("", c).strip("'")
        if c and _WORD.fullmatch(c):
            toks.append(c)
    return toks


# ---------------------------------------------------------------- syllables
def heuristic_syllables(word: str) -> int:
    w = word.lower().replace("'", "")
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


@lru_cache(maxsize=None)
def syllables(word: str) -> tuple[int, str]:
    """Return (count, source) where source is cmu | project | heuristic."""
    w = word.lower()
    if w.endswith("'s") and len(w) > 2:          # possessive: company's -> company
        w = w[:-2]
    if w in SYL_PROJECT:
        return SYL_PROJECT[w], "project"
    if w in SYL_EXC:
        return SYL_EXC[w], "cmu"
    # not an exception: the heuristic equals CMU for dictionary words
    return heuristic_syllables(w), ("cmu" if w in CMU_WORDS else "heuristic")


CMU_WORDS = set(json.loads((LEX / "cmu_wordlist.json").read_text()))


def zipf(word: str) -> float:
    w = word.lower()
    if w in ZIPF:
        return ZIPF[w]
    if w.endswith("'s") and w[:-2] in ZIPF:
        return ZIPF[w[:-2]]
    return 0.0


# ---------------------------------------------------------------- MATTR
def mattr(tokens: list[str], window: int = 50) -> float | None:
    toks = [t.lower() for t in tokens]
    n = len(toks)
    if n == 0:
        return None
    if n <= window:
        return len(set(toks)) / n
    vals = [len(set(toks[i:i + window])) / window for i in range(n - window + 1)]
    return sum(vals) / len(vals)


# ---------------------------------------------------------------- main
def rule_features(text: str) -> dict:
    """Features computable without a parser (identical in the browser demo)."""
    sents = split_sentences(text)
    per_sent = [tokenize(s) for s in sents]
    per_sent = [t for t in per_sent if t]
    toks = [t for s in per_sent for t in s]
    W, S = len(toks), len(per_sent)
    f: dict = {"word_count": W, "sentence_count": S}
    if W == 0 or S == 0:
        return f
    lower = [t.lower() for t in toks]
    letters = [len(t.replace("'", "")) for t in toks]
    syl = [syllables(t) for t in toks]
    syl_n = [s[0] for s in syl]
    z = [zipf(t) for t in toks]
    f.update({
        "mean_sentence_length_words": W / S,
        "max_sentence_length_words": max(len(s) for s in per_sent),
        "unique_word_count": len(set(lower)),
        "type_token_ratio": len(set(lower)) / W,
        "mattr_50": mattr(toks, 50),
        "mean_word_length_chars": sum(letters) / W,
        "long_word_ratio_7plus": sum(1 for n in letters if n >= LONG_WORD) / W,
        "syllable_count": sum(syl_n),
        "syllables_per_word": sum(syl_n) / W,
        "polysyllable_ratio_3plus": sum(1 for n in syl_n if n >= 3) / W,
        "flesch_reading_ease": 206.835 - 1.015 * (W / S) - 84.6 * (sum(syl_n) / W),
        "fk_grade_level": 0.39 * (W / S) + 11.8 * (sum(syl_n) / W) - 15.59,
        "mean_zipf": sum(z) / W,
        "rare_word_ratio_zipf_lt4": sum(1 for v in z if v < RARE_ZIPF) / W,
        "subordinators_per_sentence": sum(1 for t in lower if t in SUBORDINATORS) / S,
        "syllable_source_heuristic": sum(1 for s in syl if s[1] == "heuristic"),
    })
    return f


_NLP = None


def syntactic_features(text: str) -> dict:
    """spaCy dependency-based complexity (Python only, not in the demo)."""
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_sm")
    sents = [s for s in split_sentences(text) if tokenize(s)]
    if not sents:
        return {}
    clause_deps = {"advcl", "ccomp", "xcomp", "acl", "relcl", "csubj", "csubjpass"}
    clauses, depths, dists, passive, content, words = [], [], [], 0, 0, 0
    for doc in _NLP.pipe(sents):
        toks = [t for t in doc if not t.is_punct and not t.is_space]
        clauses.append(sum(1 for t in toks if t.dep_ in clause_deps))
        dists.extend(abs(t.i - t.head.i) for t in toks if t.head.i != t.i)
        def depth(tok):
            d = 0
            while tok.head.i != tok.i:
                tok, d = tok.head, d + 1
            return d
        depths.append(max((depth(t) for t in toks), default=0))
        if any(t.dep_ in ("nsubjpass", "auxpass") for t in toks):
            passive += 1
        content += sum(1 for t in toks if t.is_alpha and t.pos_ in ("NOUN", "VERB", "ADJ", "ADV", "PROPN"))
        words += sum(1 for t in toks if t.is_alpha)
    return {
        "dep_clauses_per_sentence": sum(clauses) / len(sents),
        "mean_dependency_distance": statistics.mean(dists) if dists else None,
        "mean_parse_depth": statistics.mean(depths),
        "passive_sentence_ratio": passive / len(sents),
        "lexical_density": content / words if words else None,
    }


def extract(text: str, with_syntax: bool = True) -> dict:
    f = rule_features(text)
    if with_syntax:
        f.update(syntactic_features(text))
    return f


if __name__ == "__main__":
    import sys
    print(json.dumps(extract(sys.stdin.read()), indent=2))
