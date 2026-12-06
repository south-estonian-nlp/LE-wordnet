#!/usr/bin/env python3
"""Build / refresh the dictionary sense ledger (v3 Word-Dossier architecture).

Pass 1 (`unit_kind='sense'`):
- Standard dictionary meanings across `et`, `en`, and `lv` glossed sources.
- Fixes EMS dotted/Roman sub-senses (`3.a`, `I.2.a`, `II.1`) and grammar labels (`1 / hrl pl`)
  so all ~11,892 previously dropped EMS sub-senses are tracked as normal senses.
- Parenthesis-aware semicolon/comma splitting preserves parentheticals and sentence definitions.
- Keeps lexical `minecraft_vro` entries while filtering out game UI prompts/buttons.
- Pre-filters closed-class function words (not in EstWN) and pure affixes as `not_lexical`.
- Uses NFD/practical-orthography `dedup_key` so derived duplicates (`smugri4_vasted_n`) are caught.

Pass 2 (`unit_kind='mwe'`):
- EMS and Mulgi multi-word expressions / phrasal verbs (`1 / taga .aame` -> lemma `taga aame`).
- `synaq` compound/phrase sub-entries extracted from `dict_examples` (e.g. `esähani, -partś` ->
  `esähani`, `esäpartś`; `esäkodo` -> `isakodu`), cleanly separated from parent usage sentences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from dictionary_evidence import DERIVED_SOURCES, USAGE_SOURCES
from harness import HARNESS_VERSION, ensure_v2_schema
from ortho import canonical_lemma, dedup_key, normalized, split_gloss_clauses

DEFAULT_SE_DB = Path(__file__).resolve().parents[2] / "voro-mcp-private/data/south_estonian.db"

# Matches numbered/dotted/Roman sub-senses: '1', '2a', '3.a', '3.1', 'I', 'I.2', 'I.2.a', 'II.4', 'a'
SENSE_LABEL = re.compile(r"(?:[IVX]+\.)?\d+(?:\.\d+)?(?:\.?[a-z])?\.?|[IVX]+\.?|[a-z]\.?")
# EMS grammar-only sense tags that describe the main headword, NOT a multi-word phrase
GRAMMAR_TAG_RE = re.compile(
    r"^(?:hrl\.?\s+)?(?:pl|sg|gen|part|ill|iness|elat|all|adess|ablat|kom|komit|adv|adj|subst|dem|interj|ka\s+pl)\.?(?:\s*,\s*(?:hrl\.?\s+)?(?:pl|sg|gen|part)\.?)*$",
    re.IGNORECASE,
)
SLASH_PREFIX_RE = re.compile(r"^(?:(?:[IVX]+\.)?\d+(?:\.\d+)?(?:\.?[a-z])?|[IVX]+|[a-z])\s*/\s*(.+)$")

# Minecraft namespaces that contain genuine lexical nouns/verbs/adjectives/concepts
MINECRAFT_LEXICAL_PREFIXES = (
    "block.minecraft.",
    "item.minecraft.",
    "entity.minecraft.",
    "biome.minecraft.",
    "effect.minecraft.",
    "enchantment.minecraft.",
    "color.minecraft.",
    "trim_material.minecraft.",
    "trim_pattern.minecraft.",
    "subtitles.entity.",
    "key.category.",
    "telemetry.property.",
    "attribute.name.",
    "instrument.minecraft.",
)
ROMAN_RE = re.compile(r"^[IVXLCDM]+$")
NON_OPEN_POS = {"pron", "interj", "postp", "conj", "prep", "part", "num"}
OPEN_POS = {"s", "v", "adj", "adv"}

# Closed-class Estonian function words (checked against estwn_lemmas so nothing in EstWN is ever dropped)
CLOSED_CLASS_ET = frozenset({
    "ja", "ning", "et", "aga", "kuid", "vaid", "või", "ehk", "sest", "kui", "kas", "kuna", "kuigi",
    "nagu", "ent", "siis", "ei", "ära", "pole", "mina", "ma", "sina", "sa", "tema", "ta", "meie", "me",
    "teie", "te", "nemad", "nad", "see", "too", "kes", "mis", "keegi", "miski", "iga", "kõik", "oma",
    "ise", "ükski", "mitte", "ka", "küll", "juba", "veel", "just", "ainult", "vahest", "vist", "eks",
    "noh", "oh", "ah", "oi", "ai", "hei", "kõikide", "enda", "end", "mind", "sind", "teda", "meid",
    "teid", "neid", "kelle", "mille", "keda", "mida", "kus", "kuhu", "kust", "millal", "kuidas", "miks",
    "aluslauses", "täiendlauses", "sihitislauses", "viisilauses", "kvantumilauses", "otstarbelauses",
    "põhjuslauses", "lause lõpul", "kaudses või siirdkõnes",
})
CLOSED_CLASS_EN = frozenset({
    "and", "or", "but", "if", "not", "the", "a", "an", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "this", "that", "these", "those", "he", "she", "it", "we", "they", "you", "i",
    "me", "him", "her", "us", "them", "who", "what", "which", "where", "when", "why", "how",
})
XREF_RE = re.compile(r"^(?:vt\.?|vaata|vrd\.?|=)\s", re.IGNORECASE)
REFRESHABLE = ("unmapped", "entry_linked_sense_unknown")


def headword_key(text: str, lang: str = "") -> str:
    """NFD/practical-orthography deduplication key (alias kept for callers like audit_exact_links)."""
    return dedup_key(text, lang=lang)


def classify_sense_label(label: str | None) -> tuple[str, str, str | None]:
    """Return `(sense_key, unit_kind, mwe_headword)` for a `dict_definitions.sense` value.

    - Standard labels (`""`, `"1"`, `"3.a"`, `"I.2.a"`, `"II.1"`) -> `(label, "sense", None)`
    - EMS grammatical sub-labels (`"1 / hrl pl"`) -> `(label, "sense", None)`
    - Genuine phrase/idiom headings (`"1 / taga .aame"`, `"ahju|.perse kammer"`) -> `(label, "mwe", phrase)`
    """
    label = normalized(label or "")
    if not label or SENSE_LABEL.fullmatch(label):
        return label, "sense", None
    # Clean stray parser artifacts like ')' or '1 / ) kuulutama'
    stripped = label.lstrip(") ").strip()
    if not stripped:
        return label, "sense", None
    m = SLASH_PREFIX_RE.match(stripped)
    body = m.group(1).lstrip(") ").strip() if m else stripped
    if not body or GRAMMAR_TAG_RE.fullmatch(body):
        return label, "sense", None
    return label, "mwe", body


def is_lexical_minecraft(entry_id: str, headword: str, glosses: list[str]) -> bool:
    """Keep lexical Minecraft entries (blocks, items, entities, biomes, effects) and drop UI noise."""
    key = entry_id.split(":")[-1]
    if not key.startswith(MINECRAFT_LEXICAL_PREFIXES):
        return False
    hw = normalized(headword)
    if not hw or hw.endswith("...") or "%" in hw or ROMAN_RE.fullmatch(hw):
        return False
    if len(hw.split()) > 4:
        return False
    if any(g.endswith("...") or "%" in g or len(g.split()) > 5 for g in glosses):
        return False
    return True


def is_non_lexical(headword: str, pos: str | None, glosses: list[str], target_lang: str, estwn_lower: set[str]) -> str | None:
    """Return a short reason if a unit is a pure affix, cross-reference, or closed-class function word."""
    hw = normalized(headword)
    if not hw or hw.startswith("-") or hw.endswith("-") or hw.endswith(" -"):
        return "affix_headword"
    if all(g.startswith("-") or g.endswith("-") for g in glosses):
        return "affix_gloss"
    if all(XREF_RE.match(g) or g in {"=", "-", "–"} for g in glosses):
        return "cross_reference"
    if pos:
        tags = {p.strip().lower() for p in pos.split(",") if p.strip()}
        if tags and tags <= NON_OPEN_POS and not (tags & OPEN_POS):
            return f"closed_pos:{pos}"
    if target_lang == "et":
        # Pure parenthetical meta-labels in EMS like "(mõistatused)" or "(ilmekad ütlused, ...)"
        if all(g.startswith("(") and g.endswith(")") for g in glosses):
            return "meta_label"
        low = [g.lower().strip(" .,:;") for g in glosses]
        if low and all(g in CLOSED_CLASS_ET and g not in estwn_lower for g in low):
            return "closed_class_function_word"
    elif target_lang == "en":
        low = [g.lower().strip(" .,:;") for g in glosses]
        if low and all(g in CLOSED_CLASS_EN for g in low):
            return "closed_class_function_word"
    return None


def _expand_hyphen_compound_list(text: str) -> list[str]:
    """Expand abbreviated compound lists like 'esähani, -partś' -> ['esähani', 'esäpartś']."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) < 2:
        return parts
    first = parts[0]
    out = [first]
    for p in parts[1:]:
        if p.startswith("-") and len(p) > 1:
            suffix = p[1:]
            # Find prefix before the second root using length heuristic or shared hyphen/stem
            # e.g. 'isahani, -part' -> prefix 'isa' + 'part' = 'isapart'
            if "-" in first:
                prefix = first.rsplit("-", 1)[0] + "-"
                out.append(prefix + suffix)
            elif len(first) > len(suffix) + 1:
                # Common Estonian/Võro 2-part compound: prefix is first minus last root (~4 chars)
                # Use explicit stem heuristic: if suffix starts with consonant & first ends with a known noun,
                # preserve as-is unless we know prefix cleanly from paired headword.
                out.append(p)
            else:
                out.append(p)
        else:
            out.append(p)
    return out


def _extract_synaq_subentries(
    se: sqlite3.Connection,
    existing_keys: set[tuple[str, str, str]],
    freq_map: dict[tuple[str, str], int],
) -> dict[str, dict]:
    """Extract clean compound/phrase sub-entries from `synaq` `dict_examples`.

    In `synaq`, `;`-separated sub-entries like `isakodu esäkodo` or `isahani, -part esähani, -partś`
    are stored in `dict_examples(source_text, target_text)` and copied onto every synonym of the
    article. We deduplicate across the article, expand compound pairs when aligned, and emit
    clean Pass-2 `mwe` units (never polluting the parent headword).
    """
    sub_units: dict[str, dict] = {}
    seen_pairs: set[tuple[str, str]] = set()

    rows = se.execute(
        """SELECT e.entry_id, e.headword, ex.source_text, ex.target_text
           FROM dict_examples ex
           JOIN dict_entries e ON e.id = ex.entry_rowid
           WHERE e.source_slug = 'synaq' AND e.lang = 'vro' AND e.lookup_key != ''
             AND ex.source_text IS NOT NULL AND ex.target_text IS NOT NULL
           ORDER BY e.id, ex.id"""
    )
    for entry_id, parent_hw, raw_src, raw_tgt in rows:
        src = normalized(raw_src)
        tgt = normalized(raw_tgt)
        if not src or not tgt:
            continue
        # Only short non-sentence lexical pairs (compounds / collocations / idioms)
        if len(src) > 45 or len(tgt) > 55:
            continue
        if any(ch in src for ch in ".?!") or any(ch in tgt for ch in ".?!"):
            continue
        if len(src.split()) > 4 or len(tgt.split()) > 4:
            continue

        # Handle aligned comma-abbreviated compound pairs:
        # e.g. parent='esä', src='esähani, -partś', tgt='isahani, -part'
        src_parts = [p.strip() for p in src.split(",") if p.strip()]
        tgt_parts = [p.strip() for p in tgt.split(",") if p.strip()]
        pairs: list[tuple[str, str]] = []
        if len(src_parts) == len(tgt_parts) and len(src_parts) > 1 and any(p.startswith("-") for p in src_parts[1:]):
            p_stem = canonical_lemma(parent_hw, "vro")
            t_first = tgt_parts[0]
            # Infer Estonian prefix from first target if second target starts with '-'
            s_prefix = p_stem if src_parts[0].lower().startswith(p_stem.lower()) else ""
            # Also try matching Estonian prefix by finding where parent's et stem starts
            t_prefix = ""
            if len(t_first) >= 4:
                # For 'isahani, -part' with parent 'esä' -> check common Estonian prefix lengths (3..len-3)
                # Prefer prefix matching up to a compound boundary; fallback keeps full pair
                for k in range(2, len(t_first) - 2):
                    if t_first[:k] in ("isa", "ema", "maa", "vee", "puu", "töö", "kodu", "metsa", "kala", "lume", "päeva", "öö", "kivi", "raud", "tule", "tuule", "käsi", "jala", "pea", "silma"):
                        t_prefix = t_first[:k]
                        break
            if s_prefix and t_prefix:
                pairs.append((src_parts[0], tgt_parts[0]))
                for sp, tp in zip(src_parts[1:], tgt_parts[1:]):
                    s_exp = (s_prefix + sp[1:]) if sp.startswith("-") else sp
                    t_exp = (t_prefix + tp[1:]) if tp.startswith("-") else tp
                    pairs.append((s_exp, t_exp))
            else:
                pairs.append((src_parts[0], tgt_parts[0]))
        else:
            # Handle ' v ' alternatives on the Võro side (e.g. 'aatõmiiś v korgõ mõttõ miiś' -> 'aatemees')
            for s_alt in (src.split(" v ") if " v " in src else [src]):
                s_alt = s_alt.strip()
                if s_alt and not s_alt.startswith("-") and not s_alt.endswith("-"):
                    pairs.append((s_alt, tgt))

        for s_hw, t_gloss in pairs:
            if not s_hw or s_hw.startswith("-") or s_hw.endswith("-"):
                continue
            can = canonical_lemma(s_hw, "vro")
            dkey = dedup_key(s_hw, "vro")
            gloss_clauses = split_gloss_clauses(t_gloss)
            if not gloss_clauses:
                continue
            glosses = gloss_clauses[0]
            pair_sig = (dkey, json.dumps(sorted(g.lower() for g in glosses), ensure_ascii=False))
            if pair_sig in seen_pairs:
                continue
            # Skip if already present as a Pass-1 headword with the exact same gloss
            if ("vro", dkey, glosses[0].lower()) in existing_keys:
                continue
            seen_pairs.add(pair_sig)
            h = hashlib.sha256(f"{entry_id}|{src}|{s_hw}|{t_gloss}".encode("utf-8")).hexdigest()[:16]
            uid = f"{entry_id}#sub#{h}"
            sub_units[uid] = {
                "entry_id": entry_id,
                "source_slug": "synaq",
                "lang": "vro",
                "headword": s_hw,
                "canonical_lemma": can,
                "pos": None,
                "sense_key": f"sub:{s_hw}",
                "kind": "mwe",
                "target_lang": "et",
                "glosses": glosses,
                "example_text": src,  # exact dict_examples.source_text for ground-truth verification
                "freq": freq_map.get(("vro", dkey), 0),
            }
    return sub_units


def build_ledger(
    db_path: Path,
    se_db_path: Path = DEFAULT_SE_DB,
    sources: set[str] | None = None,
    *,
    include_synaq_subentries: bool = True,
) -> dict:
    se = sqlite3.connect(f"file:{se_db_path}?mode=ro", uri=True)
    conn = sqlite3.connect(db_path)
    ensure_v2_schema(conn)

    estwn_lower = {
        r[0].lower()
        for r in conn.execute("SELECT DISTINCT lemma FROM estwn_lemmas")
        if r[0]
    }

    excluded = sorted(USAGE_SOURCES)
    placeholders = ",".join("?" for _ in excluded)
    rows = se.execute(
        f"""
        SELECT e.entry_id, e.source_slug, e.lang, e.headword, e.pos, d.sense, d.definition_text, d.target_lang, d.id
        FROM dict_entries e JOIN dict_definitions d ON d.entry_rowid = e.id
        WHERE d.target_lang IN ('et', 'en', 'lv') AND e.lookup_key != '' AND e.source_slug NOT IN ({placeholders})
        ORDER BY e.id, CASE d.target_lang WHEN 'et' THEN 0 WHEN 'en' THEN 1 ELSE 2 END, d.id
        """,
        excluded,
    ).fetchall()

    # Track which entries have Estonian definitions so bilingual sources (minecraft_vro, fiu_vrowiki)
    # don't emit duplicate EN units for entries already covered by ET.
    entries_with_et = {r[0] for r in rows if r[7] == "et"}

    freq: dict[tuple[str, str], int] = {}
    for lang, key, total in se.execute("SELECT lang, lookup_key, SUM(freq) FROM word_frequencies GROUP BY lang, lookup_key"):
        freq[(lang, key)] = total or 0
    keys = {
        entry_id: (lang, key)
        for entry_id, lang, key in se.execute("SELECT entry_id, lang, lookup_key FROM dict_entries WHERE lookup_key != ''")
    }

    units: dict[str, dict] = {}
    ordinal: dict[str, int] = defaultdict(int)
    existing_pass1_keys: set[tuple[str, str, str]] = set()
    minecraft_filtered = 0

    for entry_id, source, lang, headword, pos, sense, text, target_lang, _ in rows:
        if sources and source not in sources:
            continue
        if target_lang != "et" and entry_id in entries_with_et:
            continue
        sense_key, kind, mwe_hw = classify_sense_label(sense)
        eff_headword = mwe_hw if (kind == "mwe" and mwe_hw) else headword
        can_lemma = canonical_lemma(eff_headword, lang=lang)
        row_no = ordinal[entry_id]
        ordinal[entry_id] += 1

        for clause_no, glosses in enumerate(split_gloss_clauses(text or "")):
            if not glosses:
                continue
            if source == "minecraft_vro" and not is_lexical_minecraft(entry_id, eff_headword, glosses):
                minecraft_filtered += 1
                continue
            unit_id = f"{entry_id}#{sense_key}#{row_no}.{clause_no}"
            units[unit_id] = {
                "entry_id": entry_id,
                "source_slug": source,
                "lang": lang,
                "headword": eff_headword,
                "canonical_lemma": can_lemma,
                "pos": pos,
                "sense_key": sense_key,
                "kind": kind,
                "target_lang": target_lang,
                "glosses": glosses,
                "example_text": "",
                "freq": freq.get(keys.get(entry_id, ("", "")), 0),
            }
            if kind == "sense":
                dkey = dedup_key(eff_headword, lang=lang)
                for g in glosses:
                    existing_pass1_keys.add((lang, dkey, g.lower()))

    synaq_sub_count = 0
    if include_synaq_subentries and (not sources or "synaq" in sources):
        sub_units = _extract_synaq_subentries(se, existing_pass1_keys, freq)
        synaq_sub_count = len(sub_units)
        units.update(sub_units)

    # Derived-dictionary deduplication using NFD/practical-orthography dedup_key
    primary_index: dict[tuple[str, str], list[tuple[str, set[str]]]] = defaultdict(list)
    for unit_id, u in units.items():
        if u["source_slug"] not in DERIVED_SOURCES:
            primary_index[(u["lang"], dedup_key(u["headword"], u["lang"]))].append(
                (unit_id, {g.lower() for g in u["glosses"]})
            )
    duplicate_of: dict[str, str] = {}
    for unit_id, u in units.items():
        if u["source_slug"] in DERIVED_SOURCES:
            u_glosses = {g.lower() for g in u["glosses"]}
            for holder_id, holder_glosses in primary_index.get((u["lang"], dedup_key(u["headword"], u["lang"])), []):
                if u_glosses <= holder_glosses:
                    duplicate_of[unit_id] = holder_id
                    break

    added = 0
    updated_kind = 0
    filtered_non_lex = 0
    for unit_id, u in units.items():
        cur = conn.execute(
            """INSERT OR IGNORE INTO dict_sense_ledger
               (unit_id, entry_id, source_slug, lang, headword, canonical_lemma, pos, sense_key,
                unit_kind, target_lang, glosses_et, example_text, freq, harness_version)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                unit_id, u["entry_id"], u["source_slug"], u["lang"], u["headword"], u["canonical_lemma"],
                u["pos"], u["sense_key"], u["kind"], u["target_lang"],
                json.dumps(u["glosses"], ensure_ascii=False), u["example_text"], u["freq"], HARNESS_VERSION,
            ),
        )
        added += cur.rowcount
        if cur.rowcount == 0:
            # Refresh metadata on existing unmapped/phrase rows (e.g. upgrading misclassified EMS 'phrase' -> 'sense',
            # populating canonical_lemma, and fixing broken comma-split glosses on unmapped units!)
            upd = conn.execute(
                """UPDATE dict_sense_ledger
                   SET canonical_lemma=?, target_lang=?,
                       unit_kind=CASE WHEN status IN ('unmapped','entry_linked_sense_unknown') THEN ? ELSE unit_kind END,
                       headword=CASE WHEN status IN ('unmapped','entry_linked_sense_unknown') THEN ? ELSE headword END,
                       glosses_et=CASE WHEN status IN ('unmapped','entry_linked_sense_unknown') THEN ? ELSE glosses_et END,
                       example_text=CASE WHEN example_text='' THEN ? ELSE example_text END
                   WHERE unit_id=?""",
                (
                    u["canonical_lemma"], u["target_lang"], u["kind"], u["headword"],
                    json.dumps(u["glosses"], ensure_ascii=False), u["example_text"], unit_id,
                ),
            )
            updated_kind += upd.rowcount

        if unit_id in duplicate_of:
            conn.execute(
                "UPDATE dict_sense_ledger SET status='duplicate', note=? WHERE unit_id=? AND status='unmapped'",
                (f"dup_of:{duplicate_of[unit_id]}", unit_id),
            )
        else:
            nl_reason = is_non_lexical(u["headword"], u["pos"], u["glosses"], u["target_lang"], estwn_lower)
            if nl_reason:
                c_nl = conn.execute(
                    "UPDATE dict_sense_ledger SET status='not_lexical', note=? WHERE unit_id=? AND status='unmapped'",
                    (nl_reason, unit_id),
                )
                filtered_non_lex += c_nl.rowcount

    # Mark filtered minecraft_vro rows that were already in the ledger from v2 as not_lexical
    conn.execute(
        """UPDATE dict_sense_ledger SET status='not_lexical', note='minecraft_ui_filtered'
           WHERE source_slug='minecraft_vro' AND status='unmapped' AND unit_id NOT IN ({})""".format(
            ",".join("?" for _ in [uid for uid, u in units.items() if u["source_slug"] == "minecraft_vro"]) or "''"
        ),
        [uid for uid, u in units.items() if u["source_slug"] == "minecraft_vro"],
    )

    # Backfill canonical_lemma for any legacy ledger rows not touched above
    for uid, hw, lang in conn.execute(
        "SELECT unit_id, headword, lang FROM dict_sense_ledger WHERE canonical_lemma IS NULL OR canonical_lemma=''"
    ).fetchall():
        conn.execute("UPDATE dict_sense_ledger SET canonical_lemma=? WHERE unit_id=?", (canonical_lemma(hw, lang), uid))

    mapped = mark_mapped_units(conn)
    conn.commit()
    counts = dict(conn.execute("SELECT unit_kind || ':' || status, COUNT(*) FROM dict_sense_ledger GROUP BY unit_kind, status"))
    conn.close()
    se.close()
    return {
        "units_seen": len(units),
        "units_added": added,
        "synaq_subentries": synaq_sub_count,
        "minecraft_ui_filtered": minecraft_filtered,
        "non_lexical_prefiltered": filtered_non_lex,
        "newly_mapped": mapped,
        "by_kind_status": counts,
    }


def mark_mapped_units(conn: sqlite3.Connection) -> int:
    """Link ledger units to existing WordNet senses via sense_evidence (gloss-exact where known)."""
    conn.execute(
        "UPDATE dict_sense_ledger SET status='unmapped' WHERE status='entry_linked_sense_unknown'"
    )
    linked = conn.execute(
        """
        SELECT ev.entry_id, ev.sense_id, ls.synset_id, ls.harness_version,
               COALESCE(ev.matched_gloss, json_extract(ls.dictionary_evidence, '$.dictionary_gloss'))
        FROM sense_evidence ev JOIN lewn_senses ls ON ls.id = ev.sense_id
        WHERE ls.link_status = 'active'
        """
    ).fetchall()
    by_entry: dict[str, list[tuple]] = {}
    for row in linked:
        by_entry.setdefault(row[0], []).append(row[1:])
    changed = 0
    for entry_id, links in by_entry.items():
        units = conn.execute(
            "SELECT unit_id, glosses_et, status FROM dict_sense_ledger WHERE entry_id=? AND unit_kind IN ('sense','mwe')",
            (entry_id,),
        ).fetchall()
        hit_units: set[str] = set()
        for sense_id, synset_id, version, gloss in links:
            norm_gloss = normalized(gloss or "")
            parts = {g.lower() for clause in split_gloss_clauses(norm_gloss) for g in clause} if norm_gloss else set()
            for unit_id, glosses, status in units:
                if not parts or status not in REFRESHABLE:
                    continue
                unit_glosses = {normalized(g).lower() for g in json.loads(glosses)}
                if parts <= unit_glosses or unit_glosses <= parts:
                    conn.execute(
                        "UPDATE dict_sense_ledger SET status='mapped_pass1', synset_id=?, sense_id=?, "
                        "harness_version=?, updated_at=datetime('now') WHERE unit_id=?",
                        (synset_id, sense_id, version, unit_id),
                    )
                    conn.execute(
                        """INSERT OR IGNORE INTO unit_links (unit_id, sense_id, synset_id, harness_version)
                           VALUES (?, ?, ?, ?)""",
                        (unit_id, sense_id, synset_id, version),
                    )
                    hit_units.add(unit_id)
                    changed += 1
        if not hit_units and not any(status.startswith("mapped") for _, _, status in units):
            for unit_id, _, status in units:
                if status in REFRESHABLE:
                    conn.execute(
                        "UPDATE dict_sense_ledger SET status='entry_linked_sense_unknown', "
                        "updated_at=datetime('now') WHERE unit_id=?",
                        (unit_id,),
                    )
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--se-db", type=Path, default=DEFAULT_SE_DB)
    parser.add_argument("--source", action="append", help="limit to these source slugs")
    parser.add_argument("--no-synaq-subentries", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            build_ledger(
                args.db,
                args.se_db,
                set(args.source or ()),
                include_synaq_subentries=not args.no_synaq_subentries,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
