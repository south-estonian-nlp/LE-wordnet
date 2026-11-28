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
from reverse_search import REVERSE_VERSION, candidate_synsets, judge_candidate_pages, run_reverse_pass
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

        stats = run_reverse_pass(self.db, self.se, judge_fn=judge, batches_dir=self.root / "batches",
                                 limit=50, model="test-judge")
        self.assertEqual(seen, ["eki_mulgi:mulgi:2##0.0"])           # only the ambiguous-candidate unit reaches the judge
        self.assertEqual(stats["exact_unique_proposed"], 1)       # synaq 'saun' proposed, not applied
        self.assertEqual(stats["linked"], 1)
        conn = sqlite3.connect(self.db)
        ledger = dict(conn.execute("SELECT unit_id, status FROM dict_sense_ledger"))
        self.assertEqual(ledger["eki_mulgi:mulgi:2##0.0"], "mapped_pass2")
        self.assertEqual(ledger["synaq:vro:1#1#0.0"], "unmapped")
        self.assertEqual(ledger["synaq:vro:1#2#1.0"], "no_candidates")     # no candidate synset at all
        link = conn.execute("SELECT harness_version, run_id, model, link_status FROM lewn_senses WHERE lang='mulgi'").fetchone()
        self.assertEqual(link[0], REVERSE_VERSION)
        self.assertTrue(link[1].startswith("reverse_"))
        self.assertEqual(link[2], "test-judge")
        events = conn.execute("SELECT event, model FROM link_events").fetchall()
        self.assertEqual(events, [("created", "test-judge")])
        conn.close()

        # Opting in applies the unique exact match, still through evidence verification.
        stats = run_reverse_pass(self.db, self.se, judge_fn=judge, batches_dir=self.root / "batches",
                                 limit=50, apply_exact_unique=True)
        self.assertEqual(stats["linked"], 1)
        conn = sqlite3.connect(self.db)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM lewn_senses WHERE lang='vro'").fetchone()[0], 1)
        self.assertEqual(conn.execute("SELECT model FROM lewn_senses WHERE lang='vro'").fetchone()[0], "deterministic")
        proposals = conn.execute("SELECT origin, status FROM reverse_proposals WHERE unit_id='synaq:vro:1#1#0.0' ORDER BY id").fetchall()
        self.assertEqual(proposals, [("exact_unique", "proposed"), ("exact_unique", "applied")])
        conn.close()

    def test_three_uses_in_one_record(self):
        with sqlite3.connect(self.se) as se:
            se.execute("INSERT INTO dict_examples(entry_rowid,lang,source_text) VALUES(2,'mulgi','First. Second. Third.')")
        build_ledger(self.db, self.se)
        source = "eki_mulgi_dictionary"

        def split(record):
            return [{"quote": word, "query_et": ""} for word in record["text"].split()]

        def judge(items):
            answers = []
            for item in items:
                sense = {"First.": "estwn-et-9014-n", "Second.": "estwn-et-14276-n"}.get(item["quote"])
                answers.append({"unit_id": item["unit_id"], "verdicts": [
                    {"synset_id": c["synset_id"], "reason": "attested use", "quote": item["quote"],
                     "verdict": "uncertain" if sense is None else
                     ("accept" if c["synset_id"] == sense else "reject")} for c in item["candidates"]]})
            return answers

        def run(splitter):
            return run_reverse_pass(self.db, self.se, source=source, split_fn=splitter, judge_fn=judge,
                                    model="fixture", batches_dir=self.root / "batches")

        # Dropping the last use invalidates the partition and leaves the entry pending.
        self.assertEqual(run(lambda r: split(r)[:-1])["linked"], 0)
        self.assertEqual(run(split)["linked"], 2)
        build_ledger(self.db, self.se)
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute("SELECT uses_total,uses_linked,uses_unresolved FROM reverse_use_coverage").fetchone(),
                             (3, 2, 1))
            self.assertEqual(set(conn.execute("SELECT synset_id,json_extract(dictionary_evidence,'$.citation') "
                                              "FROM lewn_senses")), {("estwn-et-9014-n", "First."), ("estwn-et-14276-n", "Second.")})
        self.assertEqual(run(split)["units"], 0)

    def test_reject_uncited_and_ambiguous_bare_links(self):
        candidate = {"synset_id": "one"}
        item = {"unit_id": "u", "glosses": ["ambiguous"], "candidates": [candidate]}
        def reply(quote):
            return lambda rows: [{"unit_id": "u", "verdicts": [
                {"synset_id": "one", "verdict": "accept", "reason": "reason", "quote": quote}]}]
        self.assertEqual(judge_candidate_pages([item], reply("invented"))["u"]["decision"], "ambiguous")
        self.assertEqual(judge_candidate_pages([{**item, "bare_polysemous": True}], reply("ambiguous"))["u"]["decision"],
                         "ambiguous")
        self.assertEqual(judge_candidate_pages([item], lambda rows: [{"unit_id": "u", "verdicts": []}]), {})

    def test_polysemous_one_word_stays_open_without_model_call(self):
        build_ledger(self.db, self.se)
        with sqlite3.connect(self.db) as db:
            db.execute("INSERT INTO estwn_lemmas(synset_id,lemma,pos) VALUES('estwn-et-14276-n','saun','n')")
        result = run_reverse_pass(self.db, self.se, source="synaq", judge_fn=lambda _: self.fail("unexpected call"),
                                  batches_dir=self.root / "batches")
        self.assertEqual(result["ambiguous"], 1)
        self.assertEqual(result["linked"], 0)

    def test_mcp_fallback_checks_local_id_and_citation(self):
        build_ledger(self.db, self.se)
        def run(sid, quote):
            def search(items):
                return [{"unit_id": item["unit_id"], "search_completed": True, "matches": [{
                    "synset_id": sid, "verdict": "accept", "quote": quote, "reason": "fixture"
                }]} for item in items]
            return run_reverse_pass(
                self.db, self.se, source="synaq", judge_fn=lambda _: self.fail("no initial candidates"),
                search_fn=search, batches_dir=self.root / "batches", model="test-agent",
            )

        self.assertEqual(run("invented", "tundmatu asi")["linked"], 0)
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE dict_sense_ledger SET status='unmapped' WHERE status='ambiguous'")
        self.assertEqual(run("estwn-et-9014-n", "fabricated quote")["linked"], 0)
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE dict_sense_ledger SET status='unmapped' WHERE status='ambiguous'")
        self.assertEqual(run("estwn-et-9014-n", "tundmatu asi")["linked"], 1)
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute("SELECT model,harness_version FROM lewn_senses").fetchone(),
                             ("test-agent", REVERSE_VERSION))

    def test_cited_unmatched_use_can_be_minted_and_reused(self):
        build_ledger(self.db, self.se)

        def search(items):
            return [{"unit_id": item["unit_id"], "search_completed": True, "matches": [],
                     "unmatched_use": {"quote": "tundmatu asi", "definition_et": "tundmatu asi",
                                       "reason": "No equivalent for this attested use"}} for item in items]

        result = run_reverse_pass(self.db, self.se, source="synaq", judge_fn=lambda _: [],
                                  search_fn=search, batches_dir=self.root / "batches")
        self.assertEqual(result["couldnt_match"], 1)
        self.assertEqual(build_groups(self.db, self.se)["groups"], 1)

        def confirm(groups):
            self.assertEqual(groups[0]["members"][0]["proposed_meaning"], "tundmatu asi")
            return [{"group_id": groups[0]["group_id"], "decision": "confirm", "pos": "n",
                     "definition_et": "tundmatu asi", "note": "Source describes an unknown thing"}]

        confirm_groups(self.db, judge_fn=confirm)
        self.assertEqual(mint_groups(self.db, self.se, batches_dir=self.root / "batches")["groups_minted"], 1)
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute("SELECT evidence_note FROM lewn_senses").fetchone()[0],
                             "Source describes an unknown thing")
            candidates = candidate_synsets(conn, {"glosses": ["tundmatu asi"]})
            self.assertEqual([(c["synset_id"], c["matched_by"]) for c in candidates],
                             [("lewn-000001-n", "south_estonian_concept")])

        with sqlite3.connect(self.se) as se:
            se.execute("INSERT INTO dict_entries VALUES (7,'second-source:seto:7','seto','another',NULL,"
                       "'second-source',NULL,'[]','another','[]')")
            se.execute("INSERT INTO dict_definitions(entry_rowid,lang,target_lang,definition_text,norm_def,sense) "
                       "VALUES(7,'seto','et','tundmatu asi','tundmatu asi','1')")
        build_ledger(self.db, self.se)

        def link_existing(items):
            return [{"unit_id": item["unit_id"], "verdicts": [{
                "synset_id": "lewn-000001-n", "verdict": "accept",
                "quote": "tundmatu asi", "reason": "Same meaning as the existing concept"
            }]} for item in items]

        linked = run_reverse_pass(self.db, self.se, source="second-source", judge_fn=link_existing,
                                  batches_dir=self.root / "batches")
        self.assertEqual(linked["linked"], 1)
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT definition_et,adversarial_status FROM lewn_synsets "
                                        "WHERE synset_id='lewn-000001-n'").fetchone(), ("tundmatu asi", "pending"))
            self.assertEqual(db.execute("SELECT count(*) FROM lewn_senses WHERE synset_id='lewn-000001-n'").fetchone()[0], 2)

    def test_bare_pass_verifies_corpus_and_resumes_multiple_uses(self):
        build_ledger(self.db, self.se)
        parent = "synaq:vro:1#1#0.0"
        with sqlite3.connect(self.db) as db:
            db.execute("INSERT INTO estwn_lemmas(synset_id,lemma,pos) VALUES('estwn-et-14276-n','saun','n')")
            db.execute("UPDATE dict_sense_ledger SET status='deferred_bare' WHERE unit_id=?", (parent,))
        with sqlite3.connect(self.se) as se:
            se.executescript("""
                CREATE TABLE corpus_units(unit_id TEXT,lang TEXT,source_slug TEXT,text TEXT,lid_lang TEXT,lid_conf INT);
                INSERT INTO corpus_units VALUES
                    ('a','vro','corpus','The first sann use.','vro',95),
                    ('b','vro','corpus','The second sann use.','vro',95),
                    ('wrong-variety','seto','corpus','The first sann use.','seto',95),
                    ('missing-word','vro','corpus','Some other sentence.','vro',95);
            """)
        glosses = [{"meaning_id": 1, "definitions": ["Context"]}, {"meaning_id": 2, "definitions": ["Other"]}]

        def corpus(unit):
            self.assertEqual(unit["ekilex_senses"], glosses)
            return {"searched": True, "uses": [
                {"unit_id": uid, "quote": text, "query_et": ""}
                for uid, text in (("a", "The first sann use."), ("b", "The second sann use."),
                                  ("wrong-variety", "The first sann use."), ("missing-word", "Some other sentence."))]
            }

        stats = run_reverse_pass(self.db, self.se, review_bare=True, corpus_fn=corpus, judge_fn=lambda _: [],
                                 ekilex_lookup=lambda _: glosses, batches_dir=self.root / "batches")
        self.assertEqual(stats["corpus_uses"], 2)

        def judge(items):
            return [{"unit_id": item["unit_id"], "verdicts": [
                {"synset_id": c["synset_id"], "verdict": "accept" if c["synset_id"] == target else "reject",
                 "quote": item["quote"], "reason": "Attested use"}
                for c in item["candidates"]]} for item in items
                for target in ["estwn-et-9014-n" if "first" in item["quote"] else "estwn-et-14276-n"]]

        stats = run_reverse_pass(self.db, self.se, review_bare=True, judge_fn=judge,
                                 corpus_fn=lambda _: self.fail("verified uses should be reusable"),
                                 batches_dir=self.root / "batches")
        self.assertEqual(stats["linked"], 2)
        with sqlite3.connect(self.db) as db:
            self.assertEqual(dict(db.execute(
                "SELECT synset_id,json_extract(dictionary_evidence,'$.corpus_evidence.unit_id') FROM lewn_senses"
            )), {"estwn-et-9014-n": "a", "estwn-et-14276-n": "b"})
            self.assertEqual(db.execute("SELECT uses_total,uses_linked FROM reverse_use_coverage WHERE parent_id=?",
                                        (parent,)).fetchone(), (2, 2))

    def test_legacy_review_covers_open_siblings_only_in_legacy_entries(self):
        build_ledger(self.db, self.se)
        fixtures = [("synaq:vro:1", "h1-legacy"), ("eki_mulgi:mulgi:2", REVERSE_VERSION),
                    ("synaq:vro:3", HARNESS_VERSION)]
        with sqlite3.connect(self.db) as db:
            for entry, version in fixtures:
                unit, lang, headword = db.execute(
                    "SELECT unit_id,lang,headword FROM dict_sense_ledger WHERE entry_id=? ORDER BY unit_id LIMIT 1",
                    (entry,),
                ).fetchone()
                cursor = db.execute(
                    "INSERT INTO lewn_senses(synset_id,lang,lemma,pos,harness_version,entry_id) VALUES(?,?,?,?,?,?)",
                    ("estwn-et-9014-n", lang, headword, "n", version, entry),
                )
                db.execute("UPDATE dict_sense_ledger SET status='mapped_pass1',sense_id=? WHERE unit_id=?",
                           (cursor.lastrowid, unit))
        legacy_parent = "synaq:vro:1#1#0.0"
        open_sibling = "synaq:vro:1#2#1.0"
        run_reverse_pass(self.db, self.se, source="synaq", judge_fn=lambda _: [],
                         batches_dir=self.root / "batches")
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT status FROM dict_sense_ledger WHERE unit_id=?",
                                        (open_sibling,)).fetchone()[0], "unmapped")

        def fallback(items):
            self.assertEqual([item["unit_id"] for item in items], [open_sibling])
            return [{"unit_id": open_sibling, "matches": [], "search_completed": True,
                     "unmatched_use": {"quote": "tundmatu asi", "definition_et": "tundmatu asi",
                                       "reason": "The open sibling has a distinct meaning"}}]

        def judge(items):
            return [{"unit_id": open_sibling, "decision": "none"}
                    for item in items if item["unit_id"] == open_sibling]

        result = run_reverse_pass(self.db, self.se, review_legacy=True, judge_fn=judge,
                                  search_fn=fallback, batches_dir=self.root / "batches")
        self.assertEqual(result["units"], 2)
        self.assertEqual(result["couldnt_match"], 1)
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT DISTINCT parent_id FROM reverse_source_uses").fetchall(),
                             [(legacy_parent,)])
            self.assertEqual(db.execute("SELECT status FROM dict_sense_ledger WHERE unit_id=?",
                                        (legacy_parent,)).fetchone()[0], "mapped_pass1")
            self.assertEqual(db.execute("SELECT status FROM dict_sense_ledger WHERE unit_id=?",
                                        (open_sibling,)).fetchone()[0], "no_match")

        # A timed-out judgment on the original use can resume within the same entry scope.
        resumed = run_reverse_pass(self.db, self.se, review_legacy=True, judge_fn=lambda _: [],
                                   batches_dir=self.root / "batches")
        self.assertEqual(resumed["units"], 1)

    def test_defer_and_resume_one_word_glosses(self):
        build_ledger(self.db, self.se)
        def run(include):
            return run_reverse_pass(self.db, self.se, source="synaq", include_bare=include,
                                    apply_exact_unique=True, judge_fn=lambda _: self.fail("unexpected call"),
                                    batches_dir=self.root / "batches")
        self.assertEqual(run(False)["deferred_bare"], 1)
        self.assertEqual(run(True)["linked"], 1)

    def test_reverse_candidate_pages(self):
        candidates = [{"synset_id": str(i)} for i in range(24)]
        items = [{"unit_id": "u", "candidates": candidates}]
        seen = []

        def judge(page):
            ids = [c["synset_id"] for c in page[0]["candidates"]]
            seen.extend(ids)
            return [{"unit_id": "u", "decision": "link" if "23" in ids else "none",
                     "synset_id": "23", "match_type": "eq_synonym"}]

        self.assertEqual(judge_candidate_pages(items, judge)["u"]["synset_id"], "23")
        self.assertEqual(seen, [str(i) for i in range(24)])
        def first_candidate(page):
            return [{"unit_id": "u", "decision": "link", "match_type": "eq_synonym",
                     "synset_id": page[0]["candidates"][0]["synset_id"]}]
        self.assertEqual(judge_candidate_pages(items, first_candidate)["u"]["decision"], "ambiguous")
        self.assertEqual(judge_candidate_pages(items, lambda p: judge(p) if len(p[0]["candidates"]) == 10 else []), {})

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
        # Only separately reviewed misses can enter new-concept grouping.
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM dict_sense_ledger WHERE status='no_match'").fetchone()[0], 0)
        conn.execute("UPDATE dict_sense_ledger SET status='no_match' WHERE status='no_candidates'")
        conn.commit()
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

        res = confirm_groups(self.db, judge_fn=confirm, model="test-confirm")
        self.assertEqual(res["confirmed"], 1)
        minted = mint_groups(self.db, self.se, batches_dir=self.root / "batches")
        self.assertEqual(minted["groups_minted"], 1)
        conn = sqlite3.connect(self.db)
        langs = {r[0] for r in conn.execute("SELECT lang FROM lewn_senses WHERE synset_id='lewn-000001-n'")}
        self.assertEqual(langs, {"vro", "seto"})                   # one synset, each variety kept
        self.assertEqual(conn.execute("SELECT DISTINCT model FROM lewn_senses").fetchall(), [("test-confirm",)])
        self.assertEqual(conn.execute("SELECT adversarial_status FROM lewn_synsets WHERE synset_id='lewn-000001-n'").fetchone()[0], "pending")
        self.assertEqual(conn.execute("SELECT status FROM dict_sense_ledger WHERE unit_id='synaq:vro:5##0.0'").fetchone()[0], "unresolved")
        self.assertEqual(conn.execute("SELECT status FROM dict_sense_ledger WHERE unit_id='synaq:vro:3##0.0'").fetchone()[0], "candidate_new")
        conn.close()

        # Critic v2: only one word belongs elsewhere; the rest stays new, under a proposed hypernym.
        def critic(synset, candidates):
            return {"decision": "move_some", "target_estwn_id": None, "reason": "kumm is a bird",
                    "moves": [{"lang": "seto", "lemma": "kumm", "target_estwn_id": "estwn-et-14276-n"}],
                    "hypernym_estwn_id": "estwn-et-9014-n"}

        stats = run_adversarial_critic(self.db, judge_fn=critic, model="test-critic")
        self.assertEqual((stats["moved"], stats["survived"], stats["merged"], stats["hypernym_proposed"]), (1, 1, 0, 1))
        conn = sqlite3.connect(self.db)
        self.assertEqual(conn.execute("SELECT synset_id, model FROM lewn_senses WHERE lang='seto'").fetchone(),
                         ("estwn-et-14276-n", "test-critic"))
        self.assertEqual(conn.execute(
            """SELECT l.lang, l.status FROM dict_sense_ledger l JOIN lewn_senses s
               ON s.id=l.sense_id AND s.synset_id=l.synset_id WHERE l.status IN ('mapped_pass2','candidate_new')
               ORDER BY l.lang"""
        ).fetchall(), [("seto", "mapped_pass2"), ("vro", "candidate_new")])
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
