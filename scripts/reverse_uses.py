"""Extract attested uses for reverse lookup while keeping the original citation intact."""
import hashlib
import json

from agy_call import agy_json
from dictionary_evidence import evidence_options, normalized

SPAN_SCHEMA = {
    "type": "object",
    "properties": {"uses": {"type": "array", "items": {
        "type": "object", "properties": {"quote": {"type": "string"}, "query_et": {"type": "string"}},
        "required": ["quote", "query_et"]}}},
    "required": ["uses"],
}


def agy_split(source, model):
    prompt = (
        "Partition the text field into consecutive verbatim passages, one attested use per passage "
        "where distinguishable. Copy all text in order, including punctuation. Keep inseparable or "
        "ambiguous passages together. Never infer extra uses from the possible senses of a translation. "
        "For each passage give a concise Estonian retrieval paraphrase, or an empty query if unclear. "
        "The paraphrase is only a search hint. Return JSON.\n" + json.dumps(source, ensure_ascii=False)
    )
    return agy_json(prompt, SPAN_SCHEMA, model=model).get("uses", [])


def passages(source, splitter):
    text = source["text"]
    raw = splitter(source) if splitter else []
    uses = []
    offset = 0
    for item in raw:
        quote = item.get("quote", "").strip()
        while offset < len(text) and text[offset].isspace():
            offset += 1
        if not quote or not text.startswith(quote, offset):
            break
        uses.append((quote, item.get("query_et", "").strip(), offset))
        offset += len(quote)
    else:
        if uses and not text[offset:].strip():
            return uses
    # Preserve the whole unresolved passage when segmentation was malformed.
    return [(text, "", 0)] if not splitter else []


def unit_options(se, unit):
    row = se.execute(
        "SELECT id,lang,source_slug,raw_entry,localities FROM dict_entries "
        "WHERE entry_id=? AND lang=? AND source_slug=? AND lookup_key!=''",
        (unit["entry_id"], unit["lang"], unit["source_slug"]),
    ).fetchone()
    if row is None:
        return []
    wanted = set(unit["glosses"])
    options = []
    for ev in evidence_options(se, *row):
        parts = {normalized(p) for p in ev["dictionary_gloss"].replace(";", ",").split(",")}
        if wanted <= parts and ev.get("dictionary_gloss_lang", "et") == "et" and ev not in options:
            options.append(ev)
    # Entry-level examples can safely be attached when there is only one definition unit.
    if options and not any("dictionary_example" in e for e in options) and unit["source_slug"] not in {
        "eki_vms_dictionary", "eki_ems_dictionary"
    }:
        definitions = se.execute("SELECT definition_text FROM dict_definitions WHERE entry_rowid=? AND target_lang='et'",
                                 (row[0],)).fetchall()
        if len(definitions) == 1 and ";" not in definitions[0][0]:
            examples = [normalized(r[0]) for r in se.execute(
                "SELECT source_text FROM dict_examples WHERE entry_rowid=? AND lang=? ORDER BY id", (row[0], row[1])
            ) if r[0] and r[0].strip()]
            if examples:
                return [dict(options[0], dictionary_example=t) for t in dict.fromkeys(examples)]
    return options


def source_uses(unit, options, splitter):
    uses = {}
    for evidence in options:
        text = evidence.get("dictionary_example") or ", ".join(unit["glosses"])
        source = {"lang": unit["lang"], "headword": unit["headword"], "glosses": unit["glosses"], "text": text}
        spans = passages(source, splitter)
        if not spans:
            return []
        for quote, query, offset in spans:
            key = json.dumps([unit["unit_id"], evidence, offset, quote], ensure_ascii=False, sort_keys=True)
            uid = unit["unit_id"] + "#use-" + hashlib.sha256(key.encode()).hexdigest()[:24]
            uses[uid] = {**unit, "unit_id": uid, "parent_id": unit["unit_id"], "quote": quote,
                         "query_et": query, "evidence": evidence}
    return list(uses.values())
