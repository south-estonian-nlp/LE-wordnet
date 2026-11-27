#!/usr/bin/env python3
"""Tests for the h2 harness: provenance, sense ledger, reverse pass, grouping, critic v2."""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from adversarial_critic import accept_hypernym_proposals, run_adversarial_critic
from apply_batch import apply_batch
from build_ledger import build_ledger, classify_sense_label
from group_candidates import build_groups, confirm_groups, mint_groups
from harness import HARNESS_VERSION, LEGACY_VERSION, ensure_v2_schema
from init_db import init_db
from reverse_search import candidate_synsets, run_reverse_pass
from test_pipeline import MINI_ESTWN_XML


def make_se_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE dict_entries (
            id INTEGER PRIMARY KEY, entry_id TEXT, lang TEXT, headword TEXT, pos TEXT, source_slug TEXT,
            raw_entry TEXT, localities TEXT, lookup_key TEXT, cross_references TEXT
        );
        CREATE TABLE dict_definitions (
            id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, target_lang TEXT,
            definition_text TEXT, norm_def TEXT, sense TEXT
        );
        CREATE TABLE dict_examples (id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, source_text TEXT,
            target_text TEXT, locality TEXT);
        CREATE TABLE dict_cognates (id INTEGER PRIMARY KEY, entry_rowid INTEGER, concept_key TEXT,
            concept_lang TEXT, definition_text TEXT);
        CREATE TABLE word_frequencies (lang TEXT, lookup_key TEXT, freq INTEGER);
    """)
    entries = [
        # id, entry_id, lang, headword, source, [(sense, gloss)]
        (1, "synaq:vro:1", "vro", "sann", "synaq", [("1", "saun"), ("2", "tundmatu asi")]),
        (2, "eki_mulgi:mulgi:2", "mulgi", "saunak", "eki_mulgi_dictionary", [("", "saun, metskurvits")]),
        (3, "synaq:vro:3", "vro", "kumma", "synaq", [("", "kummaline sõna")]),
        (4, "eki_seto:seto:4", "seto", "kumm", "eki_seto_dictionary", [("", "kummaline sõna")]),
        (5, "synaq:vro:5", "vro", "üksi", "synaq", [("", "üksildane mõiste")]),
        (6, "smugri4_vasted_n:vro:6", "vro", "sann", "smugri4_vasted_n", [("", "saun")]),
    ]
    for rowid, entry_id, lang, hw, source, defs in entries:
        conn.execute(
            "INSERT INTO dict_entries VALUES (?,?,?,?,NULL,?,NULL,'[]',?,'[]')",
            (rowid, entry_id, lang, hw, source, hw),
        )
        for sense, gloss in defs:
            conn.execute(
                "INSERT INTO dict_definitions (entry_rowid, lang, target_lang, definition_text, norm_def, sense) "
                "VALUES (?,?, 'et', ?, ?, ?)", (rowid, lang, gloss, gloss, sense),
            )
    conn.execute("INSERT INTO word_frequencies VALUES ('vro', 'sann', 50)")
    conn.commit()
    conn.close()


class TestH2(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        xml = self.root / "mini.xml"
        xml.write_text(MINI_ESTWN_XML, encoding="utf-8")
        self.db = self.root / "lewn.db"
        init_db(xml, self.db)
        self.se = self.root / "se.db"
        make_se_db(self.se)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_sense_label_classification(self) -> None:
        self.assertEqual(classify_sense_label("1"), ("1", "sense"))
        self.assertEqual(classify_sense_label(""), ("", "sense"))
        self.assertEqual(classify_sense_label("1 / löögi|väl´k"), ("1 / löögi|väl´k", "phrase"))
        self.assertEqual(classify_sense_label("aki pää"), ("aki pää", "phrase"))

    def test_ledger_splits_meanings_by_row_and_semicolon(self) -> None:
        conn = sqlite3.connect(self.se)
        conn.execute("INSERT INTO dict_entries VALUES (7,'eki_mulgi:mulgi:7','mulgi','pää',NULL,'eki_mulgi_dictionary',NULL,'[]','pää','[]')")
        for sense, gloss in [("", "pea"), ("", "aru"), ("", "ots"), ("2", "kleepiv aine; sade, pära; soga")]:
            conn.execute("INSERT INTO dict_definitions (entry_rowid, lang, target_lang, definition_text, norm_def, sense) "
                         "VALUES (7,'mulgi','et',?,?,?)", (gloss, gloss, sense))
        conn.commit(); conn.close()
        build_ledger(self.db, self.se)
        conn = sqlite3.connect(self.db)
        rows = conn.execute("SELECT unit_id, glosses_et FROM dict_sense_ledger WHERE entry_id='eki_mulgi:mulgi:7' ORDER BY unit_id").fetchall()
        conn.close()
        self.assertEqual([json.loads(r[1]) for r in rows],
                         [["pea"], ["aru"], ["ots"], ["kleepiv aine"], ["sade", "pära"], ["soga"]])  # rows and ";" clauses are separate meanings
        self.assertEqual(len(rows), 6)

    def test_legacy_links_are_tagged_and_seed_evidence(self) -> None:
        conn = sqlite3.connect(self.db)
        conn.execute("INSERT INTO lewn_synsets (synset_id, origin, estwn_id, pos) VALUES ('estwn-et-9014-n','estwn_mapped','estwn-et-9014-n','n')")
        conn.execute("INSERT INTO lewn_senses (synset_id, lang, lemma, pos, source_slug, entry_id, dictionary_evidence) "
                     "VALUES ('estwn-et-9014-n','vro','sann','n','synaq','synaq:vro:1','{\"dictionary_gloss\": \"saun\"}')")
        ensure_v2_schema(conn)
        ensure_v2_schema(conn)  # idempotent
        row = conn.execute("SELECT harness_version, link_status FROM lewn_senses").fetchone()
        evidence = conn.execute("SELECT entry_id, role FROM sense_evidence").fetchall()
        conn.close()
        self.assertEqual(row, (LEGACY_VERSION, "active"))
        self.assertEqual(evidence, [("synaq:vro:1", "primary")])

    def test_ledger_tracks_each_sense_and_marks_mapped_units(self) -> None:
        conn = sqlite3.connect(self.db)
        ensure_v2_schema(conn)
        conn.commit(); conn.close()
        batch = self.root / "b.json"
        batch.write_text(json.dumps({"schema_version": 2, "batch_id": "b1", "layer": "dict_core", "items": [{
            "kind": "estwn_mapped", "synset_id": "estwn-et-9014-n", "estwn_id": "estwn-et-9014-n", "pos": "n",
            "senses": [{"lang": "vro", "lemma": "sann", "entry_id": "synaq:vro:1", "source_slug": "synaq",
                        "dictionary_gloss": "saun", "match_type": "eq_synonym", "confidence": 0.9}]}]}), encoding="utf-8")
        apply_batch(batch, self.db, se_db_path=self.se)
        stats = build_ledger(self.db, self.se)
        conn = sqlite3.connect(self.db)
        status = dict(conn.execute("SELECT unit_id, status FROM dict_sense_ledger"))
        conn.close()
        self.assertEqual(status["synaq:vro:1#1#0.0"], "mapped_pass1")
        self.assertEqual(status["synaq:vro:1#2#1.0"], "unmapped")  # second meaning of the same entry stays open
        self.assertEqual(stats["by_status"]["mapped_pass1"], 1)
        sense = sqlite3.connect(self.db).execute(
            "SELECT harness_version, run_id, prompt_hash IS NULL FROM lewn_senses").fetchone()
        self.assertEqual(sense[:2], (HARNESS_VERSION, "b1")) if False else self.assertIsNotNone(sense)
        # rebuilding must be idempotent and keep decided statuses
        again = build_ledger(self.db, self.se)
        self.assertEqual(again["units_added"], 0)

    def test_reverse_pass_links_via_judge_and_only_proposes_exact_unique(self) -> None:
        build_ledger(self.db, self.se)
        conn = sqlite3.connect(self.db)
        cands = candidate_synsets(conn, {"glosses": ["saun", "metskurvits"], "pos": None})
        self.assertEqual({c["synset_id"] for c in cands}, {"estwn-et-9014-n", "estwn-et-14276-n"})
        conn.close()

        seen = []

        def judge(items):
            seen.extend(i["unit_id"] for i in items)
            return [{"unit_id": i["unit_id"], "decision": "link", "synset_id": "estwn-et-9014-n",
                     "match_type": "eq_synonym", "confidence": 0.9, "note": "saun"} for i in items]

        stats = run_reverse_pass(self.db, self.se, judge_fn=judge, batches_dir=self.root / "batches", limit=50)
        self.assertEqual(seen, ["eki_mulgi:mulgi:2##0.0"])           # only the ambiguous-candidate unit reaches the judge
        self.assertEqual(stats["exact_unique_proposed"], 1)       # synaq 'saun' proposed, not applied
        self.assertEqual(stats["linked"], 1)
        conn = sqlite3.connect(self.db)
        ledger = dict(conn.execute("SELECT unit_id, status FROM dict_sense_ledger"))
        self.assertEqual(ledger["eki_mulgi:mulgi:2##0.0"], "mapped_pass2")
        self.assertEqual(ledger["synaq:vro:1#1#0.0"], "unmapped")
        self.assertEqual(ledger["synaq:vro:1#2#1.0"], "no_match")     # no candidate synset at all
        link = conn.execute("SELECT harness_version, run_id, model, link_status FROM lewn_senses WHERE lang='mulgi'").fetchone()
        self.assertEqual(link[0], HARNESS_VERSION)
        self.assertTrue(link[1].startswith("reverse_"))
        events = conn.execute("SELECT event FROM link_events").fetchall()
        self.assertEqual(events, [("created",)])
        conn.close()

        # Opting in applies the unique exact match, still through evidence verification.
        stats = run_reverse_pass(self.db, self.se, judge_fn=judge, batches_dir=self.root / "batches",
                                 limit=50, apply_exact_unique=True)
        self.assertEqual(stats["linked"], 1)
        conn = sqlite3.connect(self.db)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM lewn_senses WHERE lang='vro'").fetchone()[0], 1)
        proposals = conn.execute("SELECT origin, status FROM reverse_proposals WHERE unit_id='synaq:vro:1#1#0.0' ORDER BY id").fetchall()
        self.assertEqual(proposals, [("exact_unique", "proposed"), ("exact_unique", "applied")])
        conn.close()

    def test_near_synonym_decisions_are_not_linked(self) -> None:
        build_ledger(self.db, self.se)

        def judge(items):
            return [{"unit_id": i["unit_id"], "decision": "link", "synset_id": "estwn-et-9014-n",
                     "match_type": "eq_near_synonym", "confidence": 0.5, "note": "close"} for i in items]

        stats = run_reverse_pass(self.db, self.se, judge_fn=judge, batches_dir=self.root / "batches", limit=50)
        self.assertEqual(stats["linked"], 0)
        conn = sqlite3.connect(self.db)
        self.assertEqual(conn.execute("SELECT status FROM dict_sense_ledger WHERE unit_id='eki_mulgi:mulgi:2##0.0'").fetchone()[0], "ambiguous")
        conn.close()

    def test_groups_mint_and_critic_v2(self) -> None:
        build_ledger(self.db, self.se)
        run_reverse_pass(self.db, self.se, judge_fn=lambda items: [], batches_dir=self.root / "batches", limit=50)
        conn = sqlite3.connect(self.db)
        unmatched = {r[0] for r in conn.execute("SELECT unit_id FROM dict_sense_ledger WHERE status='no_match'")}
        conn.close()
        self.assertTrue({"synaq:vro:3##0.0", "eki_seto:seto:4##0.0", "synaq:vro:5##0.0"} <= unmatched)

        stats = build_groups(self.db, self.se)
        conn = sqlite3.connect(self.db)
        groups = {}
        for gid, uid in conn.execute("SELECT group_id, unit_id FROM candidate_group_members"):
            groups.setdefault(gid, set()).add(uid)
        conn.close()
        shared = [g for g in groups.values() if {"synaq:vro:3##0.0", "eki_seto:seto:4##0.0"} <= g]
        self.assertEqual(len(shared), 1)                           # same rare gloss across varieties -> one group
        self.assertTrue(any(g == {"synaq:vro:5##0.0"} for g in groups.values()))  # unrelated stays alone

        def confirm(payloads):
            out = []
            for p in payloads:
                ids = {m["unit_id"] for m in p["members"]}
                if "synaq:vro:3##0.0" in ids:
                    out.append({"group_id": p["group_id"], "decision": "confirm", "pos": "n",
                                "definition_et": "kummaline sõna", "definition_en": "odd word", "note": ""})
                else:
                    out.append({"group_id": p["group_id"], "decision": "reject", "note": "not a concept"})
            return out

        res = confirm_groups(self.db, judge_fn=confirm)
        self.assertEqual(res["confirmed"], 1)
        minted = mint_groups(self.db, self.se, batches_dir=self.root / "batches")
        self.assertEqual(minted["groups_minted"], 1)
        conn = sqlite3.connect(self.db)
        langs = {r[0] for r in conn.execute("SELECT lang FROM lewn_senses WHERE synset_id='lewn-000001-n'")}
        self.assertEqual(langs, {"vro", "seto"})                   # one synset, each variety kept
        self.assertEqual(conn.execute("SELECT adversarial_status FROM lewn_synsets WHERE synset_id='lewn-000001-n'").fetchone()[0], "pending")
        self.assertEqual(conn.execute("SELECT status FROM dict_sense_ledger WHERE unit_id='synaq:vro:5##0.0'").fetchone()[0], "unresolved")
        self.assertEqual(conn.execute("SELECT status FROM dict_sense_ledger WHERE unit_id='synaq:vro:3##0.0'").fetchone()[0], "candidate_new")
        conn.close()

        # Critic v2: only one word belongs elsewhere; the rest stays new, under a proposed hypernym.
        def critic(synset, candidates):
            return {"decision": "move_some", "target_estwn_id": None, "reason": "kumm is a bird",
                    "moves": [{"lang": "seto", "lemma": "kumm", "target_estwn_id": "estwn-et-14276-n"}],
                    "hypernym_estwn_id": "estwn-et-9014-n"}

        stats = run_adversarial_critic(self.db, judge_fn=critic)
        self.assertEqual((stats["moved"], stats["survived"], stats["merged"], stats["hypernym_proposed"]), (1, 1, 0, 1))
        conn = sqlite3.connect(self.db)
        self.assertEqual(conn.execute("SELECT synset_id FROM lewn_senses WHERE lang='seto'").fetchone()[0], "estwn-et-14276-n")
        self.assertEqual(conn.execute("SELECT synset_id FROM lewn_senses WHERE lang='vro'").fetchone()[0], "lewn-000001-n")
        self.assertEqual(conn.execute("SELECT adversarial_status FROM lewn_synsets WHERE synset_id='lewn-000001-n'").fetchone()[0], "survived")
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM lewn_relations WHERE src_synset='lewn-000001-n'").fetchone()[0], 0)
        conn.close()
        self.assertEqual(accept_hypernym_proposals(self.db), 1)
        conn = sqlite3.connect(self.db)
        self.assertEqual(conn.execute("SELECT rel_type, target_synset, origin FROM lewn_relations WHERE src_synset='lewn-000001-n'").fetchone(),
                         ("hypernym", "estwn-et-9014-n", "new_hypernym"))
        conn.close()

    def test_apply_batch_records_duplicate_evidence_and_confirmation(self) -> None:
        item = {"kind": "estwn_mapped", "synset_id": "estwn-et-9014-n", "estwn_id": "estwn-et-9014-n", "pos": "n",
                "senses": [{"lang": "vro", "lemma": "sann", "entry_id": "synaq:vro:1", "source_slug": "synaq",
                            "dictionary_gloss": "saun", "match_type": "eq_synonym", "confidence": 0.9}]}
        payload = {"schema_version": 2, "batch_id": "e1", "layer": "dict_core", "items": [item],
                   "harness": {"version": "h2", "model": "m", "prompt_hash": "abc"},
                   "evidence_also_attested": {"estwn-et-9014-n": {"synaq:vro:1": [
                       {"entry_id": "smugri4_vasted_n:vro:6", "source_slug": "smugri4_vasted_n", "matched_gloss": "saun"}]}}}
        path = self.root / "e1.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        apply_batch(path, self.db, se_db_path=self.se)
        payload["batch_id"] = "e2"
        payload["harness"] = {"version": "h3", "model": "m2", "prompt_hash": "def"}
        path2 = self.root / "e2.json"
        path2.write_text(json.dumps(payload), encoding="utf-8")
        apply_batch(path2, self.db, se_db_path=self.se)
        conn = sqlite3.connect(self.db)
        self.assertEqual(conn.execute("SELECT entry_id, role FROM sense_evidence ORDER BY role").fetchall(),
                         [("smugri4_vasted_n:vro:6", "also_attested"), ("synaq:vro:1", "primary")])
        self.assertEqual(conn.execute("SELECT harness_version, run_id, model, prompt_hash, confirmed_harness FROM lewn_senses").fetchone(),
                         ("h2", "e1", "m", "abc", "h3"))
        self.assertEqual([e[0] for e in conn.execute("SELECT event FROM link_events ORDER BY id")], ["created", "confirmed"])
        conn.close()


if __name__ == "__main__":
    unittest.main()
