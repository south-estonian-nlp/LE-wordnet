#!/usr/bin/env python3
"""End-to-end tests for the LE-WordNet pipeline:
- init_db + FTS5
- 3-layer EstWN search (L1 lemma + L2 FTS5 + L3 Matryoshka vector slicing)
- Resumable/idempotent apply_batch + candidate parking
- Adversarial LLM Critic (merge duplicate vs survive genuine new concept)
- Phase 3 corpus_ext isolation in export_wnlmf
"""

import array
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from adversarial_critic import run_adversarial_critic
from apply_batch import apply_batch
from dictionary_evidence import WIKI_SOURCE, evidence_options, verified_evidence, wiki_gloss
from export_wnlmf import export_wnlmf
from fetch_vrowiki import load_into_db as load_vrowiki_into_db
from init_db import init_db
from prefilter_estwn import prefilter_by_vocab, reset_prefilter, unfilter_wiki_matches
from run_batches import find_potential_matches, find_wiki_matches, judge_expansion, lookup_output, run_agy_expand_batch
from search_estwn import search_estwn

MINI_ESTWN_XML = """<?xml version="1.0" encoding="UTF-8"?>
<LexicalResource xmlns:dc="http://purl.org/dc/elements/1.1/">
  <Lexicon id="estwn" label="Estonian Wordnet" language="et" version="2.7.0">
    <LexicalEntry id="w1">
      <Lemma partOfSpeech="n" writtenForm="metskurvits" />
      <Sense id="s1" synset="estwn-et-14276-n" />
    </LexicalEntry>
    <LexicalEntry id="w2">
      <Lemma partOfSpeech="n" writtenForm="saun" />
      <Sense id="s2" synset="estwn-et-9014-n" />
    </LexicalEntry>
    <Synset id="estwn-et-14276-n" ili="i43203">
      <Definition language="et">väga pika sirge noka ja valdavalt pruuni sulestikuga lind</Definition>
    </Synset>
    <Synset id="estwn-et-9014-n" ili="i58475">
      <Definition language="et">köetav hoone v. ruum higistamiseks, vihtlemiseks, pesemiseks</Definition>
    </Synset>
  </Lexicon>
</LexicalResource>
"""


class TestLEWordNetPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.xml_path = self.root / "mini_estwn.xml"
        self.xml_path.write_text(MINI_ESTWN_XML, encoding="utf-8")
        self.db_path = self.root / "lewn.db"
        init_db(self.xml_path, self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_expansion_retries_only_unresolved_ids(self) -> None:
        def item(eid):
            return {"estwn_id": eid, "pos": "n", "estwn_lemmas": eid}

        def decision(eid, **fields):
            return {**item(eid), "synset_id": eid, "kind": "estwn_gap", **fields}

        def receipt(*words):
            return {"lookup_words": list(words)}

        first = [
            decision("accepted"), decision("duplicate"), decision("duplicate"),
            decision("bad-payload", synset_id="wrong"), decision("no-lookup"),
            decision("unexpected"),
        ]
        second = [decision(eid) for eid in ("duplicate", "bad-payload", "no-lookup", "missing")]
        items = [item(eid) for eid in ("accepted", "duplicate", "bad-payload", "no-lookup", "missing")]
        with patch("run_batches.run_agy_expand_batch", side_effect=[
            ({"items": first}, receipt("accepted", "duplicate", "bad-payload", "missing")),
            ({"items": second}, receipt("duplicate", "bad-payload", "no-lookup", "missing")),
        ]) as run:
            decisions, _ = judge_expansion(items, replay=True)
        self.assertEqual([d["estwn_id"] for d in decisions], [i["estwn_id"] for i in items])
        self.assertEqual(run.call_args_list[1].args[0], items[1:])

    def test_expansion_records_completed_mcp_lookup_results(self) -> None:
        events = [
            {"event": "step_update", "step_update": {
                "state": "DONE", "tool_name": "call_mcp_tool", "tool_info": {
                    "parameters": {"ServerName": "south_estonian", "ToolName": "lookup_words",
                                   "Arguments": {"words": ["kivi", "missing", "omitted"]}},
                    "output": 'Tool output\n{"kivi":[{"entry_id":"some-source"}],"missing":[]}',
                },
            }},
            {"event": "result", "result": {"status": "SUCCESS", "structured_output": {"items": []}}},
        ]
        stdout = "\n".join(json.dumps(event) for event in events)
        with patch("run_batches.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout, "")):
            _, receipt = run_agy_expand_batch([{"estwn_lemmas": "kivi"}], replay=True)
        self.assertEqual(receipt["lookup_words"], ["kivi", "missing"])

    def test_expansion_reads_a_large_lookup_only_from_its_own_trajectory(self) -> None:
        cid = "277bf081-a93b-4c52-8a0c-f881cd2c5310"
        output = self.root / ".gemini/antigravity-cli/brain" / cid / ".system_generated/steps/6/output.txt"
        output.parent.mkdir(parents=True)
        output.write_text('{"kivi": []}', encoding="utf-8")
        message = f"The output was large and was saved to: {output.resolve().as_uri()}"
        with patch("run_batches.Path.home", return_value=self.root):
            self.assertEqual(lookup_output(message, cid, 6), {"kivi": []})
            self.assertEqual(lookup_output(message, cid, 7), {})

    def test_three_layer_search_with_matryoshka_vectors(self) -> None:
        # Build synthetic 2048-d embeddings and query with a 512-d Matryoshka prefix
        embed_dir = self.root / "embeddings"
        embed_dir.mkdir()
        (embed_dir / "meta.json").write_text(json.dumps({"model": "voyage-4-large", "dim": 2048}))
        with (embed_dir / "estwn_ids.jsonl").open("w") as f:
            f.write(json.dumps({"synset_id": "estwn-et-14276-n", "pos": "n"}) + "\n")
            f.write(json.dumps({"synset_id": "estwn-et-9014-n", "pos": "n"}) + "\n")

        vec1 = [1.0 if i < 10 else 0.0 for i in range(2048)]
        vec2 = [1.0 if 10 <= i < 20 else 0.0 for i in range(2048)]
        buf = array.array("f", vec1 + vec2)
        (embed_dir / "estwn_voyage4large.f32").write_bytes(buf.tobytes())

        # 512-d query vector aligned with vec2 (saun)
        query_512 = [1.0 if 10 <= i < 20 else 0.0 for i in range(512)]
        conn = sqlite3.connect(self.db_path)

        # L1 + L2 check
        hits_l1 = search_estwn(conn, "lind, hrl metskurvits", pos="n", top_k=5)
        self.assertEqual(hits_l1[0].synset_id, "estwn-et-14276-n")
        self.assertIn("L1_lemma", hits_l1[0].matched_by)

        # L3 Matryoshka vector check (paraphrase with zero keyword overlap)
        hits_l3 = search_estwn(
            conn, "täiesti teine sõnastus", pos="n", embed_dir=embed_dir, query_vec=query_512, match_dim=512, top_k=5
        )
        conn.close()
        self.assertEqual(hits_l3[0].synset_id, "estwn-et-9014-n")
        self.assertIn("L3_vec", hits_l3[0].matched_by)
        self.assertAlmostEqual(hits_l3[0].score, 1.0, places=4)

    def test_expand_merge_adversarial_and_layer_isolation(self) -> None:
        # 1. Expand batch (dict_core) + parked candidate
        b1 = self.root / "b1.json"
        b1.write_text(
            json.dumps({
                "batch_id": "b1_expand",
                "layer": "dict_core",
                "items": [
                    {
                        "kind": "estwn_mapped",
                        "synset_id": "estwn-et-9014-n",
                        "estwn_id": "estwn-et-9014-n",
                        "pos": "n",
                        "senses": [{"lang": "vro", "lemma": "sann", "source_slug": "synaq"}],
                        "parked_candidates": [
                            {"lang": "vro", "lemma": "nepi", "pos": "n", "gloss_et": "lind, hrl metskurvits"}
                        ],
                    }
                ],
            }),
            encoding="utf-8",
        )
        apply_batch(b1, self.db_path)
        # Re-running must be idempotent
        apply_batch(b1, self.db_path)

        # 2. Merge batch: one false-positive new synset (nepi -> should be caught by critic!)
        #    and one genuine new synset (ani -> should survive!)
        b2 = self.root / "b2.json"
        b2.write_text(
            json.dumps({
                "batch_id": "b2_merge",
                "layer": "dict_core",
                "items": [
                    {
                        "kind": "new_le_concept",
                        "synset_id": "lewn-000001-n",
                        "pos": "n",
                        "definition_et": "lind, hrl metskurvits",
                        "senses": [{"lang": "vro", "lemma": "nepi", "source_slug": "eki_vms_dictionary"}],
                    },
                    {
                        "kind": "new_le_concept",
                        "synset_id": "lewn-000002-v",
                        "pos": "v",
                        "definition_et": "jõulude aegu saunas lastele laksu andma",
                        "senses": [{"lang": "vro", "lemma": "ani", "source_slug": "eki_ems_dictionary"}],
                    },
                ],
            }),
            encoding="utf-8",
        )
        apply_batch(b2, self.db_path)

        # 3. Adversarial Critic
        def mock_critic(synset: dict, candidates: list) -> dict:
            if candidates and candidates[0].score >= 0.99:
                return {"decision": "merge_all", "target_estwn_id": candidates[0].synset_id, "reason": "Exact EstWN match"}
            return {"decision": "keep_new", "target_estwn_id": None, "reason": "No EstWN match"}

        stats = run_adversarial_critic(self.db_path, judge_fn=mock_critic)
        self.assertEqual(stats, {"checked": 2, "merged": 1, "survived": 1, "moved": 0, "hypernym_proposed": 0})

        # 4. Phase 3 corpus_ext batch (must NOT contaminate dict_core export!)
        b3 = self.root / "b3.json"
        b3.write_text(
            json.dumps({
                "batch_id": "b3_corpus",
                "layer": "corpus_ext",
                "items": [
                    {
                        "kind": "estwn_mapped",
                        "synset_id": "estwn-et-9014-n",
                        "estwn_id": "estwn-et-9014-n",
                        "pos": "n",
                        "senses": [
                            {"lang": "vro", "lemma": "korpusõsann", "source_slug": "umaleht", "match_type": "corpus_attested"}
                        ],
                    }
                ],
            }),
            encoding="utf-8",
        )
        apply_batch(b3, self.db_path)

        # Export dict_core only
        dict_xml = self.root / "dict_core.xml"
        export_wnlmf(self.db_path, dict_xml, layer="dict_core")
        dict_text = dict_xml.read_text(encoding="utf-8")
        ET.fromstring(dict_text)
        self.assertIn("nepi", dict_text)
        self.assertIn("estwn-et-14276-n", dict_text)  # nepi was merged here
        self.assertNotIn("lewn-000001-n", dict_text)  # merged synset excluded
        self.assertIn("lewn-000002-v", dict_text)     # ani survived
        self.assertNotIn("korpusõsann", dict_text)    # corpus_ext isolated!

        # Export all
        all_xml = self.root / "all.xml"
        export_wnlmf(self.db_path, all_xml, layer="all")
        self.assertIn("korpusõsann", all_xml.read_text(encoding="utf-8"))

    def test_prefilter_by_vocab(self) -> None:
        conn = sqlite3.connect(self.db_path)
        skipped = prefilter_by_vocab(conn, {"saun"})
        self.assertEqual(skipped, 1)  # metskurvits skipped, saun kept
        statuses = dict(conn.execute("SELECT synset_id, status FROM estwn_synsets").fetchall())
        self.assertEqual(statuses["estwn-et-14276-n"], "gap_prefiltered")
        self.assertEqual(statuses["estwn-et-9014-n"], "pending")
        self.assertEqual(reset_prefilter(conn), 1)
        conn.close()

    def test_shared_article_requires_example_for_the_cited_sense_and_variety(self) -> None:
        se_db = self.root / "se.db"
        article = "kell 1. kellaaeg kell om kats Lei 2. mull, vahutort olu käib kelladega Khk"
        with sqlite3.connect(se_db) as se_conn:
            se_conn.executescript("""
                CREATE TABLE dict_entries (
                    id INTEGER PRIMARY KEY, entry_id TEXT, lang TEXT, headword TEXT,
                    source_slug TEXT, raw_entry TEXT, localities TEXT, lookup_key TEXT
                );
                CREATE TABLE dict_definitions (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, target_lang TEXT, definition_text TEXT
                );
                CREATE TABLE dict_examples (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, source_text TEXT, locality TEXT
                );
                INSERT INTO dict_definitions VALUES
                    (1, 1, 'et', 'kellaaeg'), (2, 1, 'et', 'mull, vahutort');
                INSERT INTO dict_examples VALUES
                    (1, 1, 'leivu', 'kell om kats', 'Lei'),
                    (2, 1, 'leivu', 'olu käib kelladega', 'Khk');
            """)
            source = "eki_ems_dictionary"
            se_conn.execute(
                "INSERT INTO dict_entries VALUES (1, 'ems:kell:lei', 'leivu', 'kell', ?, ?, '[\"Lei\"]', 'kell')",
                (source, article),
            )
            se_conn.execute("INSERT INTO dict_entries VALUES (2, 'synaq:2', 'vro', 'kell', 'synaq', NULL, NULL, 'kell')")
            se_conn.execute("INSERT INTO dict_definitions VALUES (3, 2, 'et', 'kellaaeg')")
            se_conn.execute("INSERT INTO dict_examples VALUES (3, 2, 'vro', 'kell om katś', NULL)")
            citation = {
                "entry_id": "synaq:2", "lang": "vro", "source_slug": "synaq",
                "dictionary_gloss": "kellaaeg", "dictionary_example": "kell om katś",
            }
            self.assertEqual(verified_evidence(se_conn, citation), ("kell", {
                "dictionary_gloss": "kellaaeg", "dictionary_example": "kell om katś",
            }))
            self.assertIsNone(verified_evidence(se_conn, dict(citation, dictionary_example="other")))
            options = evidence_options(se_conn, 1, "leivu", source, article, '["Lei"]')
        self.assertEqual(options, [{
            "dictionary_gloss": "kellaaeg", "dictionary_example": "kell om kats", "dictionary_locality": "Lei",
        }])

        def item(synset_id: str, gloss: str, examples: list[str]) -> dict:
            return {
                "kind": "estwn_mapped", "estwn_id": synset_id, "synset_id": synset_id, "pos": "n",
                "senses": [
                    {
                        "lang": "leivu", "lemma": "kell", "entry_id": "ems:kell:lei",
                        "source_slug": source, "dictionary_gloss": gloss, "dictionary_example": example,
                    }
                    for example in examples
                ],
            }

        batch_path = self.root / "evidence.json"
        batch_path.write_text(json.dumps({
            "batch_id": "evidence", "schema_version": 2,
            "items": [
                item("estwn-et-9014-n", "mull, vahutort", ["olu käib kelladega", "kell om kats"]),
                item("estwn-et-14276-n", "kellaaeg", ["kell om kats"]),
            ],
        }), encoding="utf-8")
        payload = json.loads(batch_path.read_text(encoding="utf-8"))
        exact = payload["items"][1]["senses"][0]
        payload["items"][1]["senses"].append(dict(exact, match_type="eq_near_synonym"))
        batch_path.write_text(json.dumps(payload), encoding="utf-8")
        apply_batch(batch_path, self.db_path, se_db_path=se_db)
        with sqlite3.connect(self.db_path) as conn:
            self.assertEqual(dict(conn.execute("SELECT synset_id, status FROM estwn_synsets")), {
                "estwn-et-9014-n": "needs_review", "estwn-et-14276-n": "mapped",
            })
            rows = conn.execute("SELECT synset_id, dictionary_evidence, match_type FROM lewn_senses").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "estwn-et-14276-n")
        self.assertEqual(json.loads(rows[0][1]), options[0])
        self.assertEqual(rows[0][2], "eq_synonym")

    def test_se_db_entry_id_verification_and_exact_headword(self) -> None:
        se_db = self.root / "se.db"
        se_conn = sqlite3.connect(se_db)
        se_conn.execute("CREATE TABLE dict_entries (entry_id TEXT, lang TEXT, headword TEXT)")
        se_conn.execute("INSERT INTO dict_entries VALUES ('synaq:vro:1', 'vro', 'pinnäŕ')")
        se_conn.execute("INSERT INTO dict_entries VALUES ('eki_seto:1', 'seto', 'sääd́mä')")
        se_conn.commit()
        se_conn.close()

        conn = sqlite3.connect(self.db_path)
        conn.execute("CREATE TABLE ili_en (ili TEXT PRIMARY KEY, en_lemmas TEXT, en_definition TEXT)")
        conn.execute("INSERT INTO ili_en VALUES ('i58475', 'sauna', 'a Finnish steam bath')")
        conn.commit()
        conn.close()

        b = self.root / "b_verify.json"
        b.write_text(
            json.dumps({
                "batch_id": "b_verify",
                "layer": "dict_core",
                "items": [
                    {
                        "kind": "estwn_mapped",
                        "synset_id": "estwn-et-9014-n",
                        "estwn_id": "estwn-et-9014-n",
                        "pos": "n",
                        "senses": [
                            {"lang": "vro", "lemma": "pinnär'", "entry_id": "synaq:vro:1", "source_slug": "synaq", "match_type": "exact"},
                            {"lang": "seto", "lemma": "säädmä", "entry_id": "eki_seto:1", "source_slug": "eki_seto_dictionary", "match_type": "close_synonym"},
                            {"lang": "vro", "lemma": "fakeword", "entry_id": "fake:999", "source_slug": "fake", "match_type": "eq_synonym"},
                            {"lang": "vro", "lemma": "no_id_word", "entry_id": "", "source_slug": "synaq", "match_type": "eq_synonym"},
                        ],
                    },
                    {
                        "kind": "estwn_mapped",
                        "synset_id": "estwn-et-14276-n",
                        "estwn_id": "estwn-et-14276-n",
                        "pos": "n",
                        "senses": [
                            {"lang": "vro", "lemma": "ghost", "entry_id": "fake:000", "source_slug": "fake", "match_type": "eq_synonym"},
                        ],
                    },
                ],
            }),
            encoding="utf-8",
        )
        apply_batch(b, self.db_path, se_db_path=se_db)
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute("SELECT lang, lemma, match_type FROM lewn_senses ORDER BY lang").fetchall()
        def_en = conn.execute("SELECT definition_en FROM lewn_synsets WHERE synset_id='estwn-et-9014-n'").fetchone()[0]
        empty_status = conn.execute("SELECT status FROM estwn_synsets WHERE synset_id='estwn-et-14276-n'").fetchone()[0]
        # Add a dangling relation to verify export strips it
        conn.execute("INSERT INTO lewn_relations VALUES ('estwn-et-9014-n', 'hypernym', 'estwn-et-99999-n', 'estwn_inherited')")
        conn.commit()
        conn.close()

        self.assertEqual(rows, [("seto", "sääd́mä", "eq_near_synonym"), ("vro", "pinnäŕ", "eq_synonym")])
        self.assertEqual(def_en, "a Finnish steam bath")
        self.assertEqual(empty_status, "gap")

        out_xml = self.root / "multi.xml"
        export_wnlmf(self.db_path, out_xml, layer="dict_core")
        root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
        lexicons = root.findall("Lexicon")
        self.assertEqual(len(lexicons), 2)
        for lex in lexicons:
            syns = lex.findall("Synset")
            self.assertEqual(len(syns), 1)
            self.assertEqual(syns[0].attrib.get("partOfSpeech"), "n")
            en_defs = [d.text for d in syns[0].findall("Definition") if d.attrib.get("language") == "en"]
            self.assertEqual(en_defs, ["a Finnish steam bath"])
            # Dangling relation must NOT be exported
            self.assertEqual(len(syns[0].findall("SynsetRelation")), 0)

    def test_vrowiki_source_matching_verification_and_unfilter(self) -> None:
        load_vrowiki_into_db(
            [
                {
                    "page_id": 42,
                    "vro_title": "Sann (ehitüs)",
                    "et_title": "Saun",
                    "en_title": "Sauna",
                    "qid": "Q57036",
                    "lead_extract": "Sann om ehitüs, kon kävväs mõskman.",
                    "is_disambig": False,
                },
                {
                    "page_id": 99,
                    "vro_title": "Mõtsakurdits",
                    "et_title": "Metskurvits",
                    "en_title": "Eurasian woodcock",
                    "qid": "Q26114",
                    "lead_extract": "Mõtsakurdits om tsirk.",
                    "is_disambig": False,
                },
                {
                    "page_id": 100,
                    "vro_title": "Saun (täpsüstüs)",
                    "et_title": "Saun",
                    "en_title": "",
                    "qid": "Q999999",
                    "lead_extract": "",
                    "is_disambig": True,
                },
            ],
            self.db_path,
        )

        # 1. Pre-filter then unfilter via wiki matches
        conn = sqlite3.connect(self.db_path)
        self.assertEqual(prefilter_by_vocab(conn, {"saun"}), 1)
        counts = unfilter_wiki_matches(conn)
        self.assertEqual(counts["gap_prefiltered"], 1)
        status = conn.execute(
            "SELECT status FROM estwn_synsets WHERE synset_id='estwn-et-14276-n'"
        ).fetchone()[0]
        self.assertEqual(status, "pending")

        # 2. Candidate retrieval skips disambiguation pages and formats gloss/example
        hits = find_wiki_matches(conn, "saun", "sauna")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["entry_id"], "vrowiki:42")
        self.assertEqual(hits[0]["source_slug"], WIKI_SOURCE)
        self.assertEqual(hits[0]["headword"], "Sann")
        self.assertEqual(hits[0]["dictionary_senses"][0]["dictionary_gloss"], wiki_gloss("Saun", "Sauna"))
        conn.close()

        # 3. apply_batch accepts verified fiu_vrowiki sense into dict_core and rejects forged/disambig ones
        b = self.root / "b_wiki.json"
        b.write_text(
            json.dumps({
                "schema_version": 2,
                "batch_id": "b_wiki",
                "layer": "dict_core",
                "items": [
                    {
                        "kind": "estwn_mapped",
                        "synset_id": "estwn-et-9014-n",
                        "estwn_id": "estwn-et-9014-n",
                        "pos": "n",
                        "senses": [
                            {
                                "lang": "vro",
                                "lemma": "sann",
                                "entry_id": "vrowiki:42",
                                "source_slug": WIKI_SOURCE,
                                "dictionary_gloss": "et: Saun | en: Sauna",
                                "dictionary_example": "Sann om ehitüs, kon kävväs mõskman.",
                                "match_type": "eq_synonym",
                                "confidence": 0.98,
                            },
                            {
                                "lang": "vro",
                                "lemma": "saun",
                                "entry_id": "vrowiki:100",
                                "source_slug": WIKI_SOURCE,
                                "dictionary_gloss": "et: Saun",
                                "match_type": "eq_synonym",
                                "confidence": 0.9,
                            },
                            {
                                "lang": "vro",
                                "lemma": "fake",
                                "entry_id": "vrowiki:99999",
                                "source_slug": WIKI_SOURCE,
                                "dictionary_gloss": "et: Saun",
                                "match_type": "eq_synonym",
                                "confidence": 0.9,
                            },
                        ],
                    }
                ],
            }),
            encoding="utf-8",
        )
        apply_batch(b, self.db_path)
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT lang, lemma, source_slug, layer, dictionary_evidence FROM lewn_senses"
        ).fetchall()
        conn.close()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][:4], ("vro", "sann", WIKI_SOURCE, "dict_core"))
        self.assertEqual(json.loads(rows[0][4])["qid"], "Q57036")

    def test_find_potential_matches_excludes_usage_sources_and_balances_langs(self) -> None:
        se_db = self.root / "se_retrieval.db"
        with sqlite3.connect(se_db) as se_conn:
            se_conn.executescript("""
                CREATE TABLE dict_entries (
                    id INTEGER PRIMARY KEY, entry_id TEXT, lang TEXT, headword TEXT,
                    source_slug TEXT, raw_entry TEXT, localities TEXT, lookup_key TEXT
                );
                CREATE TABLE dict_definitions (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, target_lang TEXT,
                    definition_text TEXT, norm_def TEXT
                );
                CREATE TABLE dict_cognates (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, concept_key TEXT, definition_text TEXT
                );
                CREATE TABLE dict_examples (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, source_text TEXT, target_text TEXT
                );
            """)
            rowid = 1
            # 1) 45 smugri4_seto_dictionary sentence entries that would have eaten LIMIT 40 in LIKE query
            for i in range(45):
                se_conn.execute(
                    "INSERT INTO dict_entries VALUES (?, ?, 'seto', ?, 'smugri4_seto_dictionary', NULL, NULL, 'k')",
                    (rowid, f"smugri4_seto:{i}", f"Lause {i}."),
                )
                se_conn.execute(
                    "INSERT INTO dict_definitions VALUES (?, ?, 'et', 'maja, elamu', 'maja, elamu')",
                    (rowid, rowid),
                )
                rowid += 1
            # 2) 10 vro exact entries before a single seto exact entry (would have starved seto on per_lemma_cap)
            for i in range(10):
                se_conn.execute(
                    "INSERT INTO dict_entries VALUES (?, ?, 'vro', ?, 'synaq', NULL, NULL, 'k')",
                    (rowid, f"synaq:vro:{i}", f"kodo{i}"),
                )
                se_conn.execute(
                    "INSERT INTO dict_definitions VALUES (?, ?, 'et', 'kodu', 'kodu')",
                    (rowid, rowid),
                )
                rowid += 1
            se_conn.execute(
                "INSERT INTO dict_entries VALUES (?, 'eki_seto:1', 'seto', 'kodo', 'eki_seto_dictionary', NULL, NULL, 'k')",
                (rowid,),
            )
            se_conn.execute(
                "INSERT INTO dict_definitions VALUES (?, ?, 'et', 'kodu', 'kodu')",
                (rowid, rowid),
            )
            rowid += 1
            # 3) Clause-match seto entry after the 45 smugri4 usage rows
            se_conn.execute(
                "INSERT INTO dict_entries VALUES (?, 'eki_seto:2', 'seto', 'tarõ', 'eki_seto_dictionary', NULL, NULL, 'k')",
                (rowid,),
            )
            se_conn.execute(
                "INSERT INTO dict_definitions VALUES (?, ?, 'et', 'maja, elamu', 'maja, elamu')",
                (rowid, rowid),
            )
            se_conn.commit()

            exact_hits = find_potential_matches(se_conn, "kodu, eluase, ulualune, peavari, kolle", limit=10)
            self.assertIn("eki_seto:1", [m["entry_id"] for m in exact_hits])

            clause_hits = find_potential_matches(se_conn, "elamu", limit=10)
            self.assertIn("eki_seto:2", [m["entry_id"] for m in clause_hits])
            self.assertTrue(all(m["source_slug"] != "smugri4_seto_dictionary" for m in clause_hits))

    def test_exact_gloss_hits_survive_crowding_and_duplicates_share_a_slot(self) -> None:
        """Regression for Mulgi 'välk' (eki_mulgi_dictionary:mulgi:19396): it has the exact gloss
        'välk' but was dropped because seven other exact 'välk' hits filled the per-lemma cap."""
        se_db = self.root / "se_exact.db"
        with sqlite3.connect(se_db) as se_conn:
            se_conn.executescript("""
                CREATE TABLE dict_entries (
                    id INTEGER PRIMARY KEY, entry_id TEXT, lang TEXT, headword TEXT,
                    source_slug TEXT, raw_entry TEXT, localities TEXT, lookup_key TEXT
                );
                CREATE TABLE dict_definitions (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, target_lang TEXT,
                    definition_text TEXT, norm_def TEXT
                );
                CREATE TABLE dict_cognates (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, concept_key TEXT, definition_text TEXT
                );
                CREATE TABLE dict_examples (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, source_text TEXT, target_text TEXT
                );
            """)
            rowid = 1

            def add(entry_id: str, lang: str, headword: str, source: str, *glosses: str) -> None:
                nonlocal rowid
                se_conn.execute(
                    "INSERT INTO dict_entries VALUES (?, ?, ?, ?, ?, NULL, NULL, 'k')",
                    (rowid, entry_id, lang, headword, source),
                )
                for gloss in glosses:
                    se_conn.execute(
                        "INSERT INTO dict_definitions (entry_rowid, target_lang, definition_text, norm_def) "
                        "VALUES (?, 'et', ?, ?)",
                        (rowid, gloss, gloss),
                    )
                rowid += 1

            # Earlier lemma fills Mulgi slots under the old per-language cap.
            for i in range(10):
                add(f"mulgi:kou{i}", "mulgi", f"kõuk{i}", "eki_mulgi_dictionary", "kõu")
            # Earlier Võro/Seto 'välk' hits that used to exhaust the per-lemma cap.
            for i in range(60):
                add(f"synaq:valk{i}", "vro", f"välgi{i}", "synaq", "välk")
            add("mulgi:palk", "mulgi", "pälk", "eki_mulgi_dictionary", "välk", "pälk")
            add("mulgi:valk", "mulgi", "valk", "eki_mulgi_dictionary", "välk")
            add("mulgi:pikken", "mulgi", "pikken", "eki_mulgi_dictionary", "pikne", "välk")
            add("mulgi:19396", "mulgi", "välk", "eki_mulgi_dictionary", "välk", "äkiline hoop")
            # The same Võro record in the original and the derived dictionary.
            add("synaq:pikne", "vro", "pikne", "synaq", "pikne")
            add("smugri4:pikne", "vro", "pikne", "smugri4_vasted_n", "pikne")
            se_conn.commit()

            overflow: list[dict] = []
            hits = find_potential_matches(se_conn, "kõu, pikne, välk", limit=25, overflow=overflow)
            ids = [m["entry_id"] for m in hits]
            self.assertIn("mulgi:19396", ids)
            # Headword identical to the Estonian lemma ranks first within its (lemma, variety) bucket.
            self.assertLess(ids.index("mulgi:19396"), ids.index("mulgi:palk"))
            self.assertLess(ids.index("mulgi:19396"), ids.index("mulgi:valk"))
            # Duplicate record shares the original's slot and keeps its evidence.
            self.assertNotIn("smugri4:pikne", ids)
            pikne = next(m for m in hits if m["entry_id"] == "synaq:pikne")
            self.assertEqual(
                pikne["also_attested_in"],
                [{"entry_id": "smugri4:pikne", "source_slug": "smugri4_vasted_n", "matched_gloss": "pikne"}],
            )
            # Exact hits beyond the exact-match budget are reported, not silently dropped.
            self.assertTrue(overflow)
            self.assertTrue(all(o["reason"] == "exact_quota" for o in overflow))
            self.assertFalse(set(o["entry_id"] for o in overflow) & set(ids))
            self.assertEqual(len(ids), len(set(ids)))

    def test_english_gloss_matching_wiki_dedup_and_unfilter_se_db(self):
        from prefilter_estwn import unfilter_se_db_matches
        from run_batches import fetch_pending_batch

        se_db_path = self.root / "se.db"
        conn = sqlite3.connect(self.db_path)
        conn.execute("CREATE TABLE ili_en (ili TEXT PRIMARY KEY, en_lemmas TEXT, en_definition TEXT)")
        conn.execute("INSERT INTO ili_en VALUES ('i58475', 'sauna, sweat room', 'steam bath')")
        conn.execute(
            """CREATE TABLE vrowiki_articles (
                entry_id TEXT PRIMARY KEY, vro_title TEXT, vro_lemma TEXT,
                et_title TEXT, et_norm TEXT, en_title TEXT, en_norm TEXT,
                qid TEXT, lead_extract TEXT, is_disambig INTEGER
            )"""
        )
        conn.execute(
            """INSERT INTO vrowiki_articles VALUES (
                'vrowiki:Q1', 'Sann', 'Sann', 'Saun', 'saun', 'Sauna', 'sauna',
                'Q1', 'Sann om mõskmiskotus.', 0
            )"""
        )
        conn.execute("UPDATE estwn_synsets SET status='gap_prefiltered' WHERE synset_id='estwn-et-9014-n'")
        conn.commit()

        se_conn = sqlite3.connect(se_db_path)
        se_conn.execute(
            """CREATE TABLE dict_entries (
                id INTEGER PRIMARY KEY, entry_id TEXT, lang TEXT, headword TEXT,
                source_slug TEXT, raw_entry TEXT, localities TEXT, lookup_key TEXT
            )"""
        )
        se_conn.execute(
            """CREATE TABLE dict_definitions (
                id INTEGER PRIMARY KEY, entry_rowid INTEGER, target_lang TEXT,
                definition_text TEXT, norm_def TEXT
            )"""
        )
        se_conn.execute(
            "CREATE TABLE dict_examples (id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, source_text TEXT, target_text TEXT, locality TEXT)"
        )
        se_conn.execute(
            "CREATE TABLE dict_cognates (id INTEGER PRIMARY KEY, entry_rowid INTEGER, concept_key TEXT, definition_text TEXT)"
        )
        # 1) English-only Lutsi entry matching via ili_en ('sauna')
        se_conn.execute(
            "INSERT INTO dict_entries VALUES (1, 'lutsimaa_legacy_wordlist:lutsi:001', 'lutsi', 'sann', 'lutsimaa_legacy_wordlist', NULL, NULL, 'sann')"
        )
        se_conn.execute(
            "INSERT INTO dict_definitions VALUES (1, 1, 'en', 'sauna', 'sauna')"
        )
        # 2) Duplicate fiu_vrowiki_dictionary entry that should be excluded when vrowiki_articles exists
        se_conn.execute(
            "INSERT INTO dict_entries VALUES (2, 'fiu_vrowiki_dictionary:vro:Q1', 'vro', 'Sann', 'fiu_vrowiki_dictionary', NULL, NULL, 'sann')"
        )
        se_conn.commit()

        # Unfilter gap_prefiltered using updated se_db (matches via EN gloss 'sauna' even without ET gloss)
        conn.execute("DELETE FROM vrowiki_articles")
        conn.commit()
        counts = unfilter_se_db_matches(conn, se_db_path)
        self.assertEqual(counts["en_gloss"], 1)
        self.assertEqual(
            conn.execute("SELECT status FROM estwn_synsets WHERE synset_id='estwn-et-9014-n'").fetchone()[0],
            "pending",
        )

        # Re-add vrowiki_articles + fiu_vrowiki_dictionary ET gloss to verify deduplication in fetch_pending_batch
        conn.execute(
            """INSERT INTO vrowiki_articles VALUES (
                'vrowiki:Q1', 'Sann', 'Sann', 'Saun', 'saun', 'Sauna', 'sauna',
                'Q1', 'Sann om mõskmiskotus.', 0
            )"""
        )
        conn.commit()
        conn.close()
        se_conn.execute("INSERT INTO dict_definitions VALUES (2, 2, 'et', 'saun', 'saun')")
        se_conn.commit()

        # Direct EN match + verification
        matches = find_potential_matches(se_conn, "saun", en_lemmas_str="sauna", exclude_sources={"fiu_vrowiki_dictionary"})
        self.assertEqual([m["source_slug"] for m in matches], ["lutsimaa_legacy_wordlist"])
        self.assertEqual(matches[0]["dictionary_senses"][0]["dictionary_gloss_lang"], "en")

        verified = verified_evidence(
            se_conn,
            {
                "lang": "lutsi",
                "source_slug": "lutsimaa_legacy_wordlist",
                "entry_id": "lutsimaa_legacy_wordlist:lutsi:001",
                "dictionary_gloss": "sauna",
            },
        )
        self.assertIsNotNone(verified)
        self.assertEqual(verified[0], "sann")
        self.assertEqual(verified[1]["dictionary_gloss_lang"], "en")

        # fetch_pending_batch excludes fiu_vrowiki_dictionary when vrowiki_articles is populated
        batch = fetch_pending_batch(self.db_path, batch_size=5, se_db_path=se_db_path)
        item = next(x for x in batch if x["estwn_id"] == "estwn-et-9014-n")
        srcs = [m["source_slug"] for m in item["potential_matches"]]
        self.assertIn("lutsimaa_legacy_wordlist", srcs)
        self.assertIn("fiu_vrowiki", srcs)
        self.assertNotIn("fiu_vrowiki_dictionary", srcs)
        se_conn.close()


if __name__ == "__main__":
    unittest.main()
