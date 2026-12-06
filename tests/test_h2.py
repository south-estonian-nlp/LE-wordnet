#!/usr/bin/env python3
"""Tests for the v3 Word-Dossier architecture:
- Practical orthography normalization & paren expansion (`ortho.py`)
- In-place v3 migration & orthographic duplicate collapse (`harness.migrate_v3`)
- EMS dotted/Roman sub-senses, MWEs, synaq sub-entries, EN/LV, Minecraft filter, NFD dedup (`build_ledger.py`)
- Local hybrid retrieval & inflected corpus verification (`retrieval.py`, `dictionary_evidence.py`)
- Batched Word-Dossier pass: many-to-many `unit_links`, lossless `h1-legacy` auto-supersede (`dossier_pass.py`)
- Deferred global clustering, `link_to_estwn` rescue, `corpus_evidence`-safe minting & batched critic
"""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from adversarial_critic import run_adversarial_critic
from build_ledger import build_ledger, classify_sense_label
from dictionary_evidence import verified_corpus_usage
from dossier_pass import run_dossier_pass
from group_candidates import build_groups, confirm_groups, mint_groups
from harness import HARNESS_VERSION, LEGACY_VERSION, ensure_v2_schema, migrate_v3
from init_db import init_db
from ortho import canonical_lemma, canonical_lemmas, dedup_key, expand_gloss_queries, split_gloss_clauses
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
            definition_text TEXT, norm_def TEXT, sense TEXT, def_vec BLOB, source_evidence TEXT
        );
        CREATE TABLE dict_examples (
            id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, source_text TEXT,
            target_text TEXT, locality TEXT
        );
        CREATE TABLE dict_cognates (
            id INTEGER PRIMARY KEY, entry_rowid INTEGER, concept_key TEXT,
            concept_lang TEXT, definition_text TEXT
        );
        CREATE TABLE dict_inflections (
            id INTEGER PRIMARY KEY, entry_rowid INTEGER, lang TEXT, form TEXT, lookup_key TEXT
        );
        CREATE TABLE corpus_units (
            id INTEGER PRIMARY KEY, unit_id TEXT, lang TEXT, source_slug TEXT,
            text TEXT, lid_lang TEXT, lid_conf INT
        );
        CREATE VIRTUAL TABLE corpus_fts USING fts5(text, content='corpus_units', content_rowid='id');
        CREATE TABLE word_frequencies (lang TEXT, lookup_key TEXT, freq INTEGER);
    """)
    entries = [
        (1, "synaq:vro:1", "vro", "sann", None, "synaq", [("1", "et", "saun"), ("2", "et", "tundmatu asi")]),
        (2, "eki_mulgi:mulgi:2", "mulgi", "saunak", None, "eki_mulgi_dictionary", [("", "et", "saun, metskurvits")]),
        (3, "synaq:vro:3", "vro", "kumma", None, "synaq", [("", "et", "kummaline sõna")]),
        (4, "eki_seto:seto:4", "seto", "kumm", None, "eki_seto_dictionary", [("", "et", "kummaline sõna")]),
        (5, "synaq:vro:5", "vro", "esä", None, "synaq", [("", "et", "isa")]),
        # NFD duplicate of synaq riigipiiŕ
        (6, "synaq:vro:6", "vro", "riigipiiŕ", None, "synaq", [("", "et", "riigipiir")]),
        (7, "smugri4_vasted_n:vro:7", "vro", "riigipiir'", None, "smugri4_vasted_n", [("", "et", "riigipiir")]),
        # EMS dotted & Roman sub-senses + phrasal MWE + Mulgi phrasal verb
        (8, "eki_ems_dictionary:vro:e7065:vro", "vro", "esä", None, "eki_ems_dictionary", [
            ("1", "et", "(üks lapsevanemaist) isa"),
            ("3.b", "et", "vanaisa"),
            ("II.1", "et", "jumal"),
            ("1 / hrl pl", "et", "esivanemad"),
        ]),
        (9, "eki_mulgi_dictionary:mulgi:15", "mulgi", "aame", "v", "eki_mulgi_dictionary", [
            ("1 / taga .aame", "et", "taga ajama"),
        ]),
        # EN-only Lutsi entry & Minecraft lexical + UI entries
        (10, "lutsimaa_legacy_wordlist:lutsi:10", "lutsi", "sann", None, "lutsimaa_legacy_wordlist", [("", "en", "sauna")]),
        (11, "minecraft_vro:vro:entity.minecraft.armadillo", "vro", "Vüüelläi", None, "minecraft_vro", [("", "et", "Vöölane")]),
        (12, "minecraft_vro:vro:gui.friends.wait", "vro", "Oodaq...", None, "minecraft_vro", [("", "et", "Oota...")]),
        # Closed-class function word
        (13, "synaq:vro:13", "vro", "ja", None, "synaq", [("", "et", "ja")]),
    ]
    for rowid, entry_id, lang, hw, pos, source, defs in entries:
        conn.execute(
            "INSERT INTO dict_entries VALUES (?,?,?,?,?,?,NULL,'[\"V\"]',?,'[]')",
            (rowid, entry_id, lang, hw, pos, source, hw),
        )
        for sense, tlang, gloss in defs:
            se_json = json.dumps([{"locality": "V", "example": "esä läts kodo"}]) if source == "eki_ems_dictionary" else None
            conn.execute(
                """INSERT INTO dict_definitions (entry_rowid, lang, target_lang, definition_text, norm_def, sense, source_evidence)
                   VALUES (?,?,?,?,?,?,?)""",
                (rowid, lang, tlang, gloss, gloss.lower(), sense, se_json),
            )
    # Synaq compound sub-entries on esä (entry 5)
    conn.execute("INSERT INTO dict_examples (entry_rowid, lang, source_text, target_text) VALUES (5,'vro','esäkodo','isakodu')")
    conn.execute("INSERT INTO dict_examples (entry_rowid, lang, source_text, target_text) VALUES (5,'vro','esähani, -partś','isahani, -part')")
    # Inflected form + corpus unit for Mulgi saunak
    conn.execute("INSERT INTO dict_inflections (entry_rowid, lang, form, lookup_key) VALUES (2,'mulgi','saunaku','saunaku')")
    conn.execute("INSERT INTO corpus_units VALUES (1,'c1','mulgi','corpus','Tä läts saunaku mano mõskma.','mulgi',950)")
    conn.execute("INSERT INTO corpus_fts (rowid, text) VALUES (1,'Tä läts saunaku mano mõskma.')")
    conn.execute("INSERT INTO word_frequencies VALUES ('vro', 'sann', 50)")
    conn.commit()
    conn.close()


class TestV3DossierArchitecture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        xml = self.root / "mini.xml"
        xml.write_text(MINI_ESTWN_XML, encoding="utf-8")
        self.db = self.root / "lewn.db"
        init_db(xml, self.db)
        with sqlite3.connect(self.db) as conn:
            conn.executescript("""
                CREATE TABLE ili_en (ili TEXT PRIMARY KEY, pos TEXT, en_lemmas TEXT, en_definition TEXT);
                CREATE TABLE ili_en_lemmas (ili TEXT, lemma_lower TEXT, pos TEXT);
                INSERT INTO ili_en VALUES ('i58475', 'n', 'sauna', 'a Finnish steam bath');
                INSERT INTO ili_en_lemmas VALUES ('i58475', 'sauna', 'n');
            """)
        self.se = self.root / "se.db"
        make_se_db(self.se)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_orthography_and_gloss_splitting(self) -> None:
        self.assertEqual(canonical_lemmas("riigipiiŕ", "vro"), ["riigipiir"])
        self.assertEqual(dedup_key("riigipiiŕ", "vro"), dedup_key("riigipiir'", "vro"))
        self.assertEqual(canonical_lemmas("sünd(ü)mäldäq", "vro"), ["sündümäldäq", "sündmäldäq"])
        self.assertEqual(canonical_lemmas("(järve)nulk", "vro"), ["järvenulk"])
        self.assertEqual(canonical_lemma("esäldäʔ", "vro"), "esäldäq")
        self.assertEqual(canonical_lemma("esäldäʔ", "seto"), "esäldäʔ")
        self.assertEqual(split_gloss_clauses("ammutama (vedelikku, heinu )"), [["ammutama (vedelikku, heinu )"]])
        self.assertEqual(split_gloss_clauses("asunik (0,25-liitrine viinapudel)"), [["asunik (0,25-liitrine viinapudel)"]])
        self.assertIn(("isaõde", "compound"), expand_gloss_queries("isa õde (tädi)"))
        self.assertIn(("einestama", "exact"), expand_gloss_queries("eine(s)tama"))

    def test_v3_ledger_sub_senses_mwes_synaq_subentries_en_minecraft_and_dedup(self) -> None:
        self.assertEqual(classify_sense_label("3.b"), ("3.b", "sense", None))
        self.assertEqual(classify_sense_label("II.1"), ("II.1", "sense", None))
        self.assertEqual(classify_sense_label("1 / hrl pl"), ("1 / hrl pl", "sense", None))
        self.assertEqual(classify_sense_label("1 / taga .aame"), ("1 / taga .aame", "mwe", "taga .aame"))

        stats = build_ledger(self.db, self.se)
        self.assertGreaterEqual(stats["synaq_subentries"], 2)
        with sqlite3.connect(self.db) as conn:
            # EMS dotted/Roman sub-senses recovered as 'sense'
            ems_kinds = dict(conn.execute(
                "SELECT sense_key, unit_kind FROM dict_sense_ledger WHERE entry_id='eki_ems_dictionary:vro:e7065:vro'"
            ))
            self.assertEqual(ems_kinds, {"1": "sense", "3.b": "sense", "II.1": "sense", "1 / hrl pl": "sense"})
            # Mulgi phrasal verb stored with phrase headword as 'mwe'
            mwe = conn.execute(
                "SELECT unit_kind, headword, canonical_lemma FROM dict_sense_ledger WHERE entry_id='eki_mulgi_dictionary:mulgi:15'"
            ).fetchone()
            self.assertEqual(mwe, ("mwe", "taga .aame", "taga aame"))
            # Synaq compound sub-entries expanded cleanly (including esäpartś -> isapart!)
            subs = {
                r[0]: json.loads(r[1])
                for r in conn.execute("SELECT canonical_lemma, glosses_et FROM dict_sense_ledger WHERE entry_id='synaq:vro:5' AND unit_kind='mwe'")
            }
            self.assertIn("esäkodo", subs)
            self.assertEqual(subs.get("esäparts"), ["isapart"])
            # NFD duplicate caught
            self.assertEqual(
                conn.execute("SELECT status FROM dict_sense_ledger WHERE entry_id='smugri4_vasted_n:vro:7'").fetchone()[0],
                "duplicate",
            )
            # EN-only Lutsi entry included
            self.assertEqual(
                conn.execute("SELECT target_lang, status FROM dict_sense_ledger WHERE entry_id='lutsimaa_legacy_wordlist:lutsi:10'").fetchone(),
                ("en", "unmapped"),
            )
            # Lexical Minecraft kept, UI prompt filtered
            self.assertEqual(
                conn.execute("SELECT status FROM dict_sense_ledger WHERE entry_id='minecraft_vro:vro:entity.minecraft.armadillo'").fetchone()[0],
                "unmapped",
            )
            self.assertIsNone(
                conn.execute("SELECT status FROM dict_sense_ledger WHERE entry_id='minecraft_vro:vro:gui.friends.wait'").fetchone()
            )
            # Closed-class 'ja' pre-filtered as not_lexical
            self.assertEqual(
                conn.execute("SELECT status FROM dict_sense_ledger WHERE entry_id='synaq:vro:13'").fetchone()[0],
                "not_lexical",
            )

    def test_migrate_v3_deduplicates_orthographic_senses_losslessly(self) -> None:
        with sqlite3.connect(self.db) as conn:
            conn.execute("INSERT INTO lewn_synsets (synset_id, origin, estwn_id, pos) VALUES ('estwn-et-9014-n','estwn_mapped','estwn-et-9014-n','n')")
            conn.execute("INSERT INTO lewn_senses (synset_id, lang, lemma, pos, source_slug, entry_id) VALUES ('estwn-et-9014-n','vro','riigipiiŕ','n','synaq','synaq:vro:6')")
            conn.execute("INSERT INTO lewn_senses (synset_id, lang, lemma, pos, source_slug, entry_id) VALUES ('estwn-et-9014-n','vro','riigipiir''','n','smugri4_vasted_n','smugri4_vasted_n:vro:7')")
        res = migrate_v3(self.db)
        self.assertEqual(res["merged_orthographic_duplicates"], 1)
        with sqlite3.connect(self.db) as conn:
            senses = conn.execute("SELECT lemma, raw_headword, source_slug FROM lewn_senses").fetchall()
            ev = sorted(conn.execute("SELECT entry_id, role FROM sense_evidence").fetchall())
        self.assertEqual(senses, [("riigipiir", "riigipiiŕ", "synaq")])
        self.assertEqual(ev, [("smugri4_vasted_n:vro:7", "also_attested"), ("synaq:vro:6", "primary")])

    def test_inflected_corpus_verification(self) -> None:
        with sqlite3.connect(self.se) as se:
            # Inflected form 'saunaku' matches via allowed_forms!
            v = verified_corpus_usage(se, "mulgi", "saunak", "c1", "Tä läts saunaku mano mõskma.", allowed_forms={"saunak", "saunaku"})
            self.assertIsNotNone(v)
            self.assertEqual(v["unit_id"], "c1")

    def test_dossier_many_to_many_and_legacy_auto_supersede(self) -> None:
        build_ledger(self.db, self.se)
        # Seed a wrong h1-legacy link on vro 'sann' -> estwn-et-14276-n (woodcock!)
        with sqlite3.connect(self.db) as conn:
            ensure_v2_schema(conn)
            conn.execute("INSERT INTO lewn_synsets (synset_id, origin, estwn_id, pos) VALUES ('estwn-et-14276-n','estwn_mapped','estwn-et-14276-n','n')")
            cur = conn.execute(
                """INSERT INTO lewn_senses (synset_id, lang, lemma, raw_headword, pos, source_slug, entry_id, harness_version, link_status)
                   VALUES ('estwn-et-14276-n','vro','sann','sann','n','synaq','synaq:vro:1',?,'active')""",
                (LEGACY_VERSION,),
            )
            bad_sense_id = cur.lastrowid

        # 1. Many-to-many linking on mulgi 'saunak' (one unit -> TWO EstWN synsets!)
        def judge_m2m(dossiers, model):
            out = []
            for d in dossiers:
                uid = d["units"][0]["unit_id"]
                out.append({
                    "dossier_key": d["dossier_key"],
                    "links": [
                        {"unit_id": uid, "synset_id": "estwn-et-9014-n", "citation": "saun", "reason": "sauna sense"},
                        {"unit_id": uid, "synset_id": "estwn-et-14276-n", "citation": "metskurvits", "reason": "woodcock sense"},
                    ],
                    "unmatched": [], "skips": [], "legacy_verdicts": [],
                })
            return {"dossiers": out}, {"model": model, "elapsed_s": 0.1, "usage": {"total_tokens": 100}}

        res = run_dossier_pass(
            self.db, self.se, embed_dir=None, dossier_keys=["mulgi:saunak"], judge_fn=judge_m2m, model="test"
        )
        self.assertEqual(res["links_applied"], 2)
        with sqlite3.connect(self.db) as conn:
            ul = conn.execute("SELECT synset_id FROM unit_links WHERE unit_id='eki_mulgi:mulgi:2##0.0' ORDER BY synset_id").fetchall()
        self.assertEqual([r[0] for r in ul], ["estwn-et-14276-n", "estwn-et-9014-n"])

        # 2. Legacy audit on vro:sann -> supersedes wrong estwn-et-14276-n & links estwn-et-9014-n
        def judge_legacy(dossiers, model):
            d = dossiers[0]
            saun_uid = next(u["unit_id"] for u in d["units"] if "saun" in u["glosses"])
            unm_uid = next(u["unit_id"] for u in d["units"] if "tundmatu asi" in u["glosses"])
            return {"dossiers": [{
                "dossier_key": d["dossier_key"],
                "links": [{"unit_id": saun_uid, "synset_id": "estwn-et-9014-n", "citation": "saun", "reason": "sauna"}],
                "unmatched": [{"unit_id": unm_uid, "pos": "n", "definition_et": "tundmatu asi", "citation": "tundmatu asi", "reason": "missing"}],
                "skips": [],
                "legacy_verdicts": [{"sense_id": bad_sense_id, "action": "supersede", "replacement_synset_id": "estwn-et-9014-n", "reason": "wrong bird sense"}],
            }]}, {"model": model, "elapsed_s": 0.1, "usage": {"total_tokens": 120}}

        leg_res = run_dossier_pass(
            self.db, self.se, embed_dir=None, review_legacy=True, dossier_keys=["vro:sann"], judge_fn=judge_legacy, model="test"
        )
        self.assertEqual(leg_res["legacy_superseded"], 1)
        self.assertEqual(leg_res["links_applied"], 1)
        self.assertEqual(leg_res["unmatched_queued"], 1)
        with sqlite3.connect(self.db) as conn:
            # Bad h1-legacy sense is GONE from lewn_senses and preserved in archived_senses!
            active_vro = conn.execute("SELECT synset_id, lemma FROM lewn_senses WHERE lang='vro' AND lemma='sann'").fetchall()
            archived = conn.execute("SELECT original_sense_id, synset_id, replaced_by_sense_id FROM archived_senses").fetchall()
        self.assertEqual(active_vro, [("estwn-et-9014-n", "sann")])
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0][:2], (bad_sense_id, "estwn-et-14276-n"))
        self.assertIsNotNone(archived[0][2])

    def test_deferred_global_clustering_link_to_estwn_and_mint(self) -> None:
        build_ledger(self.db, self.se)
        # Queue two cross-variety unmatched concepts sharing 'kummaline sõna'
        def queue_unmatched(dossiers, model):
            out = []
            for d in dossiers:
                uid = d["units"][0]["unit_id"]
                out.append({
                    "dossier_key": d["dossier_key"], "links": [], "skips": [], "legacy_verdicts": [],
                    "unmatched": [{"unit_id": uid, "pos": "n", "definition_et": "kummaline sõna", "citation": "kummaline sõna", "reason": "distinct"}],
                })
            return {"dossiers": out}, {"model": model, "elapsed_s": 0.1, "usage": {"total_tokens": 80}}

        run_dossier_pass(
            self.db, self.se, embed_dir=None, dossier_keys=["vro:kumma", "seto:kumm"], judge_fn=queue_unmatched, model="test"
        )
        g_stats = build_groups(self.db, self.se)
        self.assertEqual(g_stats["groups"], 1)  # vro + seto clustered globally into 1 group!

        def confirm(payloads):
            return [{"group_id": payloads[0]["group_id"], "decision": "confirm", "pos": "n",
                     "definition_et": "kummaline sõna", "definition_en": "odd word", "note": "confirmed"}]

        c_stats = confirm_groups(self.db, self.se, judge_fn=confirm, model="test-confirm", embed_dir=None)
        self.assertEqual(c_stats["confirmed"], 1)
        m_stats = mint_groups(self.db, self.se)
        self.assertEqual(m_stats["groups_minted"], 1)

        def critic(items):
            return [{"synset_id": items[0]["synset_id"], "decision": "keep_new", "target_synset_id": None,
                     "hypernym_estwn_id": "estwn-et-9014-n", "reason": "genuinely new"}]

        cr = run_adversarial_critic(self.db, judge_fn=critic, embed_dir=None, accept_hypernyms=True, model="test-critic")
        self.assertEqual((cr["survived"], cr["hypernym_accepted"]), (1, 1))
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(
                conn.execute("SELECT status FROM dict_sense_ledger WHERE entry_id='synaq:vro:3'").fetchone()[0],
                "survived",
            )

    def test_stats_strict_schema_and_continuous_quota_stop(self) -> None:
        from agy_call import QuotaExhaustedError, strict_openai_schema
        from dossier_pass import DOSSIER_SCHEMA
        from run_continuous import run_continuous
        from stats import collect_stats, format_report

        # 1. OpenAI strict schema normalization sets additionalProperties=False and full required lists
        strict = strict_openai_schema(DOSSIER_SCHEMA)
        self.assertFalse(strict["additionalProperties"])
        dossier_item = strict["properties"]["dossiers"]["items"]
        self.assertEqual(set(dossier_item["required"]), set(dossier_item["properties"].keys()))

        # 2. Continuous runner commits batch 1, then stops cleanly on QuotaExhaustedError on batch 2
        build_ledger(self.db, self.se)
        calls = {"n": 0}

        def quota_on_second(dossiers, model):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise QuotaExhaustedError("429 usage limit reached")
            d = dossiers[0]
            uid = d["units"][0]["unit_id"]
            g = d["units"][0]["glosses"][0]
            sid = d["candidates"][0]["synset_id"] if d["candidates"] else None
            if sid:
                return {"dossiers": [{
                    "dossier_key": d["dossier_key"],
                    "links": [{"unit_id": uid, "synset_id": sid, "citation": g, "reason": "match", "corpus_unit_id": None}],
                    "unmatched": [], "skips": [], "legacy_verdicts": [],
                }]}, {"model": model, "elapsed_s": 0.1, "usage": {"total_tokens": 50}}
            return {"dossiers": [{
                "dossier_key": d["dossier_key"],
                "links": [], "unmatched": [],
                "skips": [{"unit_id": uid, "decision": "no_match", "reason": "none"}],
                "legacy_verdicts": [],
            }]}, {"model": model, "elapsed_s": 0.1, "usage": {"total_tokens": 50}}

        res = run_continuous(
            self.db, self.se, embed_dir=None, backend="codex", phase="sense",
            batch_size=1, judge_fn=quota_on_second, quiet=True,
        )
        self.assertEqual(res["stop_reason"], "quota_exhausted")
        self.assertEqual(res["batches"], 1)
        self.assertEqual(res["dossiers"], 1)

        # 3. Stats dashboard runs cleanly and reports coverage metrics
        st = collect_stats(self.db)
        self.assertIn("wordnet_coverage", st)
        self.assertIn("dictionaries", st)
        report = format_report(st)
        self.assertIn("EstWN synsets", report)
        self.assertIn("By Dictionary", report)


if __name__ == "__main__":
    unittest.main()
