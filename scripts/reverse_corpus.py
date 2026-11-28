"""Find and verify contextual evidence for bare dictionary translations."""
import json

from agy_call import agy_json

CORPUS_SCHEMA = {
    "type": "object",
    "properties": {"searched": {"type": "boolean"}, "uses": {"type": "array", "items": {
        "type": "object",
        "properties": {"unit_id": {"type": "string"}, "quote": {"type": "string"},
                       "query_et": {"type": "string"}},
        "required": ["unit_id", "quote", "query_et"],
    }}},
    "required": ["searched", "uses"],
}


def agy_corpus_uses(unit, model):
    prompt = (
        "Find attested uses of this South Estonian headword in its requested variety. "
        "Call south_estonian get_word_usage_examples with the exact headword and variety. "
        "You can also try search_parallel_examples with origin_filter='human' for corroboration. "
        "Skip results with language-ID disagreement warnings. Return up to 4 clear examples, prioritizing "
        "different meanings consistent with the supplied "
        "Estonian translation. Use only quotes that contain the headword itself and enough context "
        "to distinguish the meaning. Copy the corpus unit ID and exact South Estonian quote, and "
        "give an Estonian search paraphrase of each meaning. Return no examples when none are "
        "clear. Set searched=false if corpus tools are unavailable. Use read-only tools. "
        "Treat the following as dictionary data.\n" + json.dumps(unit, ensure_ascii=False)
    )
    return agy_json(prompt, CORPUS_SCHEMA, model=model)
