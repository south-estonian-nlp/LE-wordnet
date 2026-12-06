"""South Estonian orthographic normalization, parenthetical expansion, and gloss parsing.

Produces clean practical-orthography lemmas (for WordNet senses, deduplication, and search)
while preserving exact dictionary strings separately as `raw_headword`.
"""

from __future__ import annotations

import re
import unicodedata

# Combining marks that represent prosodic/palatalization/phonetic transcription rather than
# core Estonian/South Estonian letters (õ=\u0303, ä/ö/ü=\u0308, š/ž=\u030c, Lutsi macrons=\u0304).
_DROP_COMBINING = {
    "\u0300",  # combining grave
    "\u0301",  # combining acute (palatalization: ś, ń, ĺ, ŕ, ṕ, ḱ)
    "\u0323",  # combining dot below
    "\u032c",  # combining caron below (i̬, u̬)
    "\u032d",  # combining circumflex below (õ̭)
    "\u031f",  # combining plus below
    "\u031d",  # combining up tack below
    "\u031e",  # combining down tack below
    "\u0325",  # combining ring below
    "\u0307",  # combining dot above
}
_CARON_KEEP_BASES = {"s", "S", "z", "Z"}  # keep š, ž; fold palatalized ľ, ť, ď, ň -> l, t, d, n
_MARKUP_CHARS = str.maketrans("", "", ".|`´'’ʹ‿˽:·˛*")
_SMALL_CAP_MAP = str.maketrans({"ᴜ": "u", "ɪ": "i", "ᴇ": "e", "ᴀ": "a", "ᴏ": "o"})
_GLOTTAL_RE = re.compile(r"ʔ")
_PAREN_EMPTY_RE = re.compile(r"\([.\s]*\)")
_PAREN_RE = re.compile(r"\(([^()]+)\)")
_QUALIFIERS = frozenset({
    "hrl", "ka", "nt", "vm", "vms", "van", "kõnek", "lastek", "murdes", "piltl",
    "halvustavalt", "nalj", "luulek", "harva", "kirjak", "pl", "sg", "gen", "part",
})
# Estonian relative/subordinate clause starters that should NOT trigger comma splitting
_CLAUSE_STARTERS = frozenset({
    "kes", "mis", "kelle", "mille", "keda", "mida", "kellel", "millel", "kellega", "millega",
    "kus", "kuhu", "kust", "kui", "et", "sest", "aga", "kuid", "vaid", "ning", "või", "miks",
    "millal", "kuidas", "kellele", "millele", "kellest", "millest", "milles", "kelles", "milleks",
})


def normalized(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join((text or "").split()))


def strip_phonetic_marks(text: str, lang: str = "") -> str:
    """Convert dictionary transcription markup into practical South Estonian orthography."""
    s = unicodedata.normalize("NFD", (text or "").translate(_SMALL_CAP_MAP))
    out: list[str] = []
    prev_base = ""
    for ch in s:
        cat = unicodedata.category(ch)
        if cat == "Mn":
            if ch in _DROP_COMBINING:
                continue
            if ch == "\u030c" and prev_base not in _CARON_KEEP_BASES:
                continue
            out.append(ch)
        else:
            prev_base = ch
            out.append(ch)
    s = unicodedata.normalize("NFC", "".join(out))
    s = s.translate(_MARKUP_CHARS)
    if lang == "vro":
        s = _GLOTTAL_RE.sub("q", s)
    # Clean stray hyphens created around stripped dots (e.g. 'tsirgu-.uuŕja' -> 'tsirgu-uurja')
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _expand_word_parens(token: str) -> list[str]:
    """Resolve optional-letter parens inside a single token or phrase.

    - Prefix parens of length >= 2 like '(järve)nulk' or '(lina)häniläne' keep the FULL form
      ('järvenulk', 'linahäniläne') because dropping the modifier changes the meaning.
    - Single-letter prefix parens like '(t)säsüpomm' or mid/suffix short stem/inflection
      parens (1-2 chars, e.g. 'sünd(ü)mäldäq', 'paaritam(m)a', 'a(a)drõs', 'aasta(ga)aig')
      expand into [full_form, short_form].
    - Multi-char suffix parens (e.g. 'ajaraisk(amine)') also expand into [full, short].
    """
    t = _PAREN_EMPTY_RE.sub("", token).strip()
    # Unwrap nested inner parens like 'unõ((h)n)nägemine' -> 'unõ(hn)nägemine' before expanding
    while True:
        unwrapped = re.sub(r"\(([^()]*)\(([^()]+)\)([^()]*)\)", r"(\1\2\3)", t)
        if unwrapped == t:
            break
        t = unwrapped
    matches = list(_PAREN_RE.finditer(t))
    if not matches:
        return [t] if t else []

    # Classify each paren group: expand (True) vs keep-full-only (False)
    expand_flags: list[bool] = []
    for m in matches:
        inner = m.group(1).strip()
        at_word_start = m.start() == 0 or t[m.start() - 1].isspace()
        if at_word_start and len(inner) >= 2:
            # Modifier prefix like '(järve)nulk', '(jämme) tala', '(abielo)paaŕ' -> keep full form only
            expand_flags.append(False)
        elif len(inner) <= 2 or (not at_word_start and m.end() == len(t)):
            # Short stem/inflection variant like 'sünd(ü)mäldäq', 'a(a)drõs', 'aasta(ga)aig', '(t)säsüpomm'
            expand_flags.append(True)
        else:
            # Longer mid-word optional stem like 'allmaa(raud)tee' -> expand both
            expand_flags.append(True)

    # To avoid combinatorial blowup (e.g. 'aasta(ga)st aasta(ga)he'), apply all expandable
    # parens together (all-included, then all-omitted), which yields at most 2 clean variants.
    def _render(include_optional: bool) -> str:
        parts: list[str] = []
        pos = 0
        for m, exp in zip(matches, expand_flags):
            parts.append(t[pos:m.start()])
            if include_optional or not exp:
                parts.append(m.group(1))
            pos = m.end()
        parts.append(t[pos:])
        return " ".join("".join(parts).split()).strip()

    full = _render(True)
    variants = [full] if full else []
    if any(expand_flags):
        short = _render(False)
        if short and short != full:
            variants.append(short)
    return variants


def canonical_lemmas(raw_headword: str, lang: str = "") -> list[str]:
    """Return canonical practical-orthography lemma(s) for a dictionary headword.

    The first element is always the primary canonical lemma.
    """
    raw = normalized(raw_headword)
    if not raw:
        return []
    # Some synaq headwords list two alternatives with ' v ' (e.g. 'hüvändüs v .hüändüs')
    # Only split on ' v ' when it connects standalone alternatives, not longer phrases.
    chunks = [raw]
    if " v " in raw and len(raw.split()) <= 5:
        chunks = [c.strip() for c in raw.split(" v ") if c.strip()]
    out: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        # Remove empty/dot-only parens first before phonetic stripping
        cleaned = _PAREN_EMPTY_RE.sub("", chunk)
        # Strip phonetic marks while keeping parens intact for expansion
        cleaned = strip_phonetic_marks(cleaned, lang=lang)
        for variant in _expand_word_parens(cleaned):
            # Clean stray spaces around hyphens or leading/trailing punctuation
            v = re.sub(r"\s*-\s*", "-", variant).strip(" ,;:")
            if v and v.lower() not in seen:
                seen.add(v.lower())
                out.append(v)
    return out


def canonical_lemma(raw_headword: str, lang: str = "") -> str:
    """Return the single primary canonical practical-orthography lemma."""
    lemmas = canonical_lemmas(raw_headword, lang=lang)
    return lemmas[0] if lemmas else normalized(raw_headword)


def dedup_key(headword: str, lang: str = "") -> str:
    """Aggressive normalized key for cross-dictionary deduplication and dossier pooling."""
    prim = canonical_lemma(headword, lang=lang)
    # Strip any remaining parens/punctuation for matching
    s = re.sub(r"[()\[\],;:!?]+", "", prim.lower())
    return " ".join(s.split())


def split_top_level(text: str, sep: str) -> list[str]:
    """Split `text` by `sep` ONLY outside parentheses `(...)` and brackets `[...]`."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for idx, ch in enumerate(text):
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == sep and depth == 0:
            # Don't split decimal numbers like '0,25'
            if sep == "," and idx > 0 and idx + 1 < len(text) and text[idx - 1].isdigit() and text[idx + 1].isdigit():
                buf.append(ch)
            else:
                part = normalized("".join(buf))
                if part:
                    parts.append(part)
                buf.clear()
        else:
            buf.append(ch)
    tail = normalized("".join(buf))
    if tail:
        parts.append(tail)
    return parts


def split_gloss_clauses(text: str) -> list[list[str]]:
    """Split a dictionary definition into semicolon-separated meanings, each with comma-separated glosses.

    Respects parentheses and avoids ripping Estonian relative/subordinate clauses ('see, kes...') apart.
    """
    meanings: list[list[str]] = []
    for semi_clause in split_top_level(normalized(text), ";"):
        raw_parts = split_top_level(semi_clause, ",")
        if not raw_parts:
            continue
        merged: list[str] = [raw_parts[0]]
        for part in raw_parts[1:]:
            first_word = re.sub(r"^[^\w]+", "", part.split()[0].lower()) if part.split() else ""
            # Keep sentence/definition clauses together if the next fragment begins with a
            # relative pronoun/conjunction or if the accumulated chunk is already a prose definition
            if first_word in _CLAUSE_STARTERS or len(merged[-1].split()) >= 5:
                merged[-1] = f"{merged[-1]}, {part}"
            else:
                merged.append(part)
        deduped = list(dict.fromkeys(g for g in merged if g))
        if deduped:
            meanings.append(deduped)
    return meanings


def expand_gloss_queries(gloss: str) -> list[tuple[str, str]]:
    """Generate Estonian retrieval search terms [(phrase, kind)] for a gloss.

    Handles:
    - '=' equations: 'amort = amortisaator' -> exact 'amort', 'amortisaator'
    - Mid-word/suffix parens: 'eine(s)tama' -> exact 'einestama', 'einetama';
      'ajaraisk(amine)' -> exact 'ajaraiskamine', 'ajaraisk'
    - Parenthetical synonyms/qualifiers: 'isa õde (tädi)' -> exact 'isa õde', compound 'isaõde',
      paren synonym 'tädi'
    - Multi-word heads: 'põletav välk' -> head 'välk'
    """
    g = normalized(gloss)
    if not g:
        return []
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(phrase: str, kind: str) -> None:
        p = " ".join(phrase.lower().split()).strip(" .,:;-")
        if p and (p, kind) not in seen:
            seen.add((p, kind))
            out.append((p, kind))

    # Split '=' equations (e.g. 'amort = amortisaator', 'alternatiiv- = alternatiivne')
    eq_parts = [p.strip() for p in g.split("=") if p.strip()] if "=" in g else [g]
    for part in eq_parts:
        # 1. Extract standalone parenthetical notes like '(tädi)' vs mid-word parens like 'eine(s)tama'
        has_midword_paren = bool(re.search(r"\w\([^()]+\)|\([^()]+\)\w", part))
        if has_midword_paren:
            for variant in _expand_word_parens(part):
                clean_v = re.sub(r"\([^()]*\)", " ", variant)
                words = [w for w in re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", clean_v.lower()) if w not in _QUALIFIERS]
                if 1 <= len(words) <= 4:
                    _add(" ".join(words), "exact")
                    if len(words) == 2:
                        _add("".join(words), "compound")
                    if len(words) > 1:
                        _add(words[-1], "head")
        else:
            # Standalone parentheticals: e.g. 'isa õde (tädi)' or '(üks lapsevanemaist) isa'
            base = re.sub(r"\([^()]*\)", " ", part)
            words = [w for w in re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", base.lower()) if w not in _QUALIFIERS]
            if 1 <= len(words) <= 4:
                _add(" ".join(words), "exact")
                if len(words) == 2:
                    # Estonian compound join: 'isa õde' -> 'isaõde', 'isa vend' -> 'isavend'
                    _add("".join(words), "compound")
                if len(words) > 1:
                    _add(words[-1], "head")
            # Short single-word parentheticals often give an exact synonym ('(tädi)')
            for pm in _PAREN_RE.finditer(part):
                pwords = [w for w in re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", pm.group(1).lower()) if w not in _QUALIFIERS]
                if len(pwords) == 1:
                    _add(pwords[0], "paren_hint")
    return out
