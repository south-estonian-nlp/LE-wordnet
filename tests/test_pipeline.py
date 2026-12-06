#!/usr/bin/env python3
"""Core pipeline tests: init_db, 3-layer EstWN search, apply_batch, batched critic, vrowiki, and export isolation."""

import array
import json
import sqlite3
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from adversarial_critic import run_adversarial_critic
from apply_batch import apply_batch
from dictionary_evidence import WIKI_SOURCE, evidence_options, verified_evidence, wiki_gloss
from export_wnlmf import export_wnlmf
from fetch_vrowiki import load_into_db as load_vrowiki_into_db
from init_db import init_db
from search_estwn import search_estwn
from wiki_links import apply_wiki_exact_links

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

    def test_three_layer_search_with_matryoshka_vectors(self) -> None:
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

        query_512 = [1.0 if 10 <= i < 20 else 0.0 for i in range(512)]
        conn = sqlite3.connect(self.db_path)

        hits_l1 = search_estwn(conn, "lind, hrl metskurvits", pos="n", top_k=5)
        self.assertEqual(hits_l1[0].synset_id, "estwn-et-14276-n")
        self.assertIn("L1_lemma", hits_l1[0].matched_by)

        hits_l3 = search_estwn(
            conn, "täiesti teine sõnastus", pos="n", embed_dir=embed_dir, query_vec=query_512, match_dim=512, top_k=5
        )
        conn.close()
        self.assertEqual(hits_l3[0].synset_id, "estwn-et-9014-n")
        self.assertIn("L3_vec", hits_l3[0].matched_by)
        self.assertAlmostEqual(hits_l3[0].score, 1.0, places=4)

    def test_batched_adversarial_critic_and_layer_export_isolation(self) -> None:
        b1 = self.root / "b1.json"
        b1.write_text(
            json.dumps({
                "batch_id": "b1",
                "layer": "dict_core",
                "items": [
                    {
                        "kind": "estwn_mapped",
                        "synset_id": "estwn-et-9014-n",
                        "estwn_id": "estwn-et-9014-n",
                        "pos": "n",
                        "senses": [{"lang": "vro", "lemma": "sann", "source_slug": "synaq"}],
                    },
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
        apply_batch(b1, self.db_path)

        # Before critic runs, pending new_le_concept synsets must NOT leak into WN-LMF export!
        pre_xml = self.root / "pre.xml"
        export_wnlmf(self.db_path, pre_xml, layer="dict_core")
        self.assertNotIn("lewn-000002-v", pre_xml.read_text(encoding="utf-8"))

        def mock_critic_batch(items: list[dict]) -> list[dict]:
            verdicts = []
            for item in items:
                if item["synset_id"] == "lewn-000001-n":
                    verdicts.append({
                        "synset_id": "lewn-000001-n", "decision": "merge_all",
                        "target_synset_id": "estwn-et-14276-n", "reason": "Exact EstWN match",
                    })
                else:
                    verdicts.append({
                        "synset_id": item["synset_id"], "decision": "keep_new",
                        "target_synset_id": None, "hypernym_estwn_id": "estwn-et-9014-n",
                        "reason": "Genuine new South Estonian concept",
                    })
            return verdicts

        stats = run_adversarial_critic(
            self.db_path, judge_fn=mock_critic_batch, embed_dir=None, accept_hypernyms=True, model="mock"
        )
        self.assertEqual(stats["checked"], 2)
        self.assertEqual(stats["merged"], 1)
        self.assertEqual(stats["survived"], 1)
        self.assertEqual(stats["hypernym_accepted"], 1)

        dict_xml = self.root / "dict_core.xml"
        export_wnlmf(self.db_path, dict_xml, layer="dict_core")
        dict_text = dict_xml.read_text(encoding="utf-8")
        ET.fromstring(dict_text)
        self.assertIn("nepi", dict_text)
        self.assertIn("estwn-et-14276-n", dict_text)
        self.assertNotIn("lewn-000001-n", dict_text)
        self.assertIn("lewn-000002-v", dict_text)

    def test_structured_ems_evidence_and_canonical_lemma_with_raw_headword(self) -> None:
        se_db = self.root / "se.db"
        with sqlite3.connect(se_db) as se_conn:
            se_conn.executescript("""
                CREATE TABLE dict_entries (
                    id INTEGER PRIMARY KEY, entry_id TEXT, lang TEXT, headword TEXT,
                    source_slug TEXT, raw_entry TEXT, localities TEXT, lookup_key TEXT
                );
                CREATE TABLE dict_definitions (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, target_lang TEXT,
                    definition_text TEXT, source_evidence TEXT
                );
                CREATE TABLE dict_examples (
                    id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, source_text TEXT, locality TEXT
                );
                INSERT INTO dict_entries VALUES (1, 'ems:kell:lei', 'leivu', 'kelľ', 'eki_ems_dictionary', '', '["Lei"]', 'kell');
                INSERT INTO dict_definitions VALUES (
                    1, 1, 'et', 'kellaaeg',
                    '[{"locality":"Lei","example":"kell om kats"},{"locality":"Khk","example":"other"}]'
                );
            """)
            opts = evidence_options(se_conn, 1, "leivu", "eki_ems_dictionary")
            self.assertEqual(opts, [{"dictionary_gloss": "kellaaeg", "dictionary_locality": "Lei", "dictionary_example": "kell om kats"}])
            v = verified_evidence(se_conn, {
                "entry_id": "ems:kell:lei", "lang": "leivu", "source_slug": "eki_ems_dictionary",
                "dictionary_gloss": "kellaaeg", "dictionary_example": "kell om kats",
            })
            self.assertEqual(v, ("kelľ", opts[0]))

    def test_wikidata_p8814_exact_linker(self) -> None:
        load_vrowiki_into_db(
            [
                {
                    "page_id": 42,
                    "vro_title": "Sann (ehitüs)",
                    "et_title": "Saun",
                    "en_title": "Sauna",
                    "qid": "Q57036",
                    "wordnet_ids": ["04141076-n"],
                    "lead_extract": "Sann om ehitüs.",
                    "is_disambig": False,
                },
            ],
            self.db_path,
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript("""
                CREATE TABLE pwn_synsets (ili TEXT PRIMARY KEY, pwn_synset_id TEXT, pos TEXT, lemmas TEXT, definition TEXT);
                CREATE TABLE ili_en (ili TEXT PRIMARY KEY, pos TEXT, en_lemmas TEXT, en_definition TEXT);
                CREATE TABLE ili_en_lemmas (ili TEXT, lemma_lower TEXT, pos TEXT);
                INSERT INTO pwn_synsets VALUES ('i58475', 'oewn-04141076-n', 'n', 'sauna', 'steam bath');
                INSERT INTO ili_en VALUES ('i58475', 'n', 'sauna', 'steam bath');
                INSERT INTO ili_en_lemmas VALUES ('i58475', 'sauna', 'n');
            """)
        res = apply_wiki_exact_links(self.db_path)
        self.assertEqual(res["added"], 1)
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT lemma, raw_headword, verified_by, source_slug FROM lewn_senses").fetchone()
        self.assertEqual(row, ("sann", "Sann (ehitüs)", "wikidata_exact", WIKI_SOURCE))


if __name__ == "__main__":
    unittest.main()
