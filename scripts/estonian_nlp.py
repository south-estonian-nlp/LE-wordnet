"""Estonian gloss normalisation for retrieval (query expansion only, never evidence).

Uses EstNLTK (Vabamorf) for lemmatisation when it is installed; otherwise falls back to the
surface form. EstNLTK is optional so the pipeline and tests run without it. Lemmas from here
only help *find* candidate synsets; they never validate a link.
"""

from __future__ import annotations

import re
from functools import lru_cache

try:  # pragma: no cover - depends on the environment
    from estnltk import Text  # type: ignore
    HAVE_ESTNLTK = True
except Exception:  # noqa: BLE001
    Text = None
    HAVE_ESTNLTK = False

QUALIFIERS = {"hrl", "ka", "nt", "vm", "vms", "van", "kõnek", "lastek", "murdes", "piltl", "halvustavalt"}


@lru_cache(maxsize=50_000)
def lemmatize_word(word: str) -> str:
    word = word.lower()
    if not HAVE_ESTNLTK or not word:
        return word
    try:
        text = Text(word).tag_layer(["morph_analysis"])
        lemmas = text.morph_analysis.lemma[0]
        return lemmas[0] if lemmas else word
    except Exception:  # noqa: BLE001
        return word


def gloss_variants(gloss: str) -> list[tuple[str, str]]:
    """Return [(lemma_phrase, kind)] where kind is 'exact' or 'head'.

    'exact' is the cleaned gloss itself (lemmatised word by word); 'head' is the last word of a
    multi-word gloss ("põletav välk" -> "välk"), which is a weaker hypernym-style signal.
    """
    cleaned = re.sub(r"\([^)]*\)", " ", gloss or "")
    words = [w for w in re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", cleaned.lower()) if w not in QUALIFIERS]
    if not words or len(words) > 4:
        return []
    out: list[tuple[str, str]] = []
    lemmas = [lemmatize_word(w) for w in words]
    for phrase in dict.fromkeys([" ".join(words), " ".join(lemmas)]):
        out.append((phrase, "exact"))
    if len(words) > 1:
        for head in dict.fromkeys([words[-1], lemmas[-1]]):
            out.append((head, "head"))
    return out
