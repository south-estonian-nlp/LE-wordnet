"""Local zero-token hybrid WordNet retrieval (L1 + L2 FTS5 + L3 Voyage Matryoshka vectors)
and fast indexed dictionary/corpus lookup over `south_estonian.db`.
"""

from __future__ import annotations

import array
import json
import math
import re
import sqlite3
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

from dictionary_evidence import SHARED_SOURCES, USAGE_SOURCES, evidence_options, verified_corpus_usage
from ortho import canonical_lemmas, expand_gloss_queries, normalized, strip_phonetic_marks

try:
    import numpy as np  # type: ignore
    HAVE_NUMPY = True
except Exception:
    np = None
    HAVE_NUMPY = False

POS_MAP = {"s": "n", "v": "v", "adj": "a", "adv": "b"}
_WORD_RE = re.compile(r"[a-zA-ZõäöüÕÄÖÜšžŠŽ]+")
_ET_STOP = frozenset({"või", "vms", "hrl", "mingi", "miski", "keegi", "kellegi", "millegi", "keda", "mida", "ning"})
_EN_STOP = frozenset({"the", "and", "for", "with", "that", "this", "from", "into", "one", "someone", "something"})


def estwn_pos_set(pos: str | None) -> set[str]:
    return {POS_MAP[p.strip().lower()] for p in (pos or "").split(",") if p.strip().lower() in POS_MAP}


def decode_def_vec(blob: bytes | None) -> list[float] | None:
    """Decode a libSQL `F8_BLOB(512)` (523 bytes) or raw float32 vector into an L2-normalized list."""
    if not blob:
        return None
    n = len(blob)
    # libSQL VECTOR_TYPE_FLOAT8 (type tag 4 at byte -1): 512 uint8 + <ff (alpha, shift) + 3-byte trailer
    if n >= 12 and blob[-1] == 4:
        dim = n - 11
        alpha, shift = struct.unpack("<ff", blob[dim:dim + 8])
        raw = [alpha * b + shift for b in blob[:dim]]
    elif n % 4 == 0 and n >= 64:
        arr = array.array("f")
        arr.frombytes(blob)
        raw = list(arr)
    else:
        return None
    norm = math.sqrt(sum(x * x for x in raw))
    if norm <= 1e-12:
        return None
    inv = 1.0 / norm
    return [x * inv for x in raw]


def _clean_fts_tokens(text: str, stop: frozenset[str]) -> list[str]:
    tokens = _WORD_RE.findall((text or "").lower())
    return [t for t in tokens if len(t) >= 3 and t not in stop][:8]


class SouthEstonianIndex:
    """Fast in-memory `entry_id -> rowid` index + evidence & inflected corpus fetcher."""

    def __init__(self, se_db_path: Path) -> None:
        self.se_db_path = Path(se_db_path)
        self.conn = sqlite3.connect(f"file:{self.se_db_path}?mode=ro", uri=True)
        self._entry_map: dict[tuple[str, str, str], tuple[int, str, str, str]] = {}
        self._by_entry_id: dict[str, tuple[int, str, str, str, str]] = {}
        self._has_corpus_fts = bool(
            self.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_fts'").fetchone()
        )
        self._has_inflections = bool(
            self.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='dict_inflections'").fetchone()
        )
        self._has_translations = bool(
            self.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_translations'").fetchone()
        )
        self._has_dict_fts = bool(
            self.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='dict_fts'").fetchone()
        )
        self._load_entry_index()

    def _load_entry_index(self) -> None:
        for rowid, entry_id, lang, source, headword, localities in self.conn.execute(
            "SELECT id, entry_id, lang, source_slug, headword, localities FROM dict_entries WHERE lookup_key != ''"
        ):
            self._entry_map[(entry_id, lang, source)] = (rowid, headword, localities or "[]", source)
            self._by_entry_id.setdefault(entry_id, (rowid, lang, source, headword, localities or "[]"))

    def close(self) -> None:
        self.conn.close()

    def rowid_for(self, entry_id: str, lang: str, source_slug: str) -> int | None:
        rec = self._entry_map.get((entry_id, lang, source_slug))
        return rec[0] if rec else None

    def entry_info(self, entry_id: str, lang: str, source_slug: str) -> tuple[int, str, str] | None:
        rec = self._entry_map.get((entry_id, lang, source_slug))
        return (rec[0], rec[1], rec[2]) if rec else None

    def inflected_forms(self, entry_rowid: int, headword: str, lang: str) -> set[str]:
        forms: set[str] = {f.lower() for f in canonical_lemmas(headword, lang=lang) if f}
        if self._has_inflections:
            for (form,) in self.conn.execute(
                "SELECT form FROM dict_inflections WHERE entry_rowid=? LIMIT 40", (entry_rowid,)
            ):
                if form and form.strip():
                    cf = strip_phonetic_marks(form, lang=lang).lower()
                    if cf and len(cf) >= 2:
                        forms.add(cf)
        return forms

    def unit_evidence_and_examples(self, unit: dict) -> tuple[dict | None, list[dict]]:
        """Return `(primary_evidence, usage_examples)` for a ledger unit.

        - For EMS/VMS: uses structured `source_evidence` matching this unit's glosses.
        - For `synaq` Pass-1 senses: attaches ONLY genuine usage sentences (with both `source_text`
          and `target_text`), NEVER short compound sub-entries (`tsõdsõ`, `esäkodo`)!
        - For `synaq` Pass-2 `mwe` sub-entries: returns verified `subentry_source_text` evidence.
        - For other dictionaries (Mulgi, Seto, Võro 2011): attaches entry-level examples cleanly
          (with `target_text` translation when present).
        """
        info = self.entry_info(unit["entry_id"], unit["lang"], unit["source_slug"])
        if info is None:
            return None, []
        rowid, raw_hw, localities = info
        source = unit["source_slug"]
        lang = unit["lang"]
        target_lang = unit.get("target_lang", "et")

        # Synaq Pass-2 sub-entry extracted from dict_examples
        if source == "synaq" and unit.get("unit_kind") == "mwe" and unit.get("example_text"):
            sub_src = normalized(unit["example_text"])
            sub_row = self.conn.execute(
                "SELECT source_text, target_text FROM dict_examples WHERE entry_rowid=? AND lang=? AND source_text=?",
                (rowid, lang, sub_src),
            ).fetchone()
            if sub_row and sub_row[1]:
                ev = {
                    "dictionary_gloss": normalized(sub_row[1]),
                    "subentry_source_text": sub_src,
                    "parent_headword": raw_hw,
                }
                return ev, []
            return None, []

        opts = evidence_options(self.conn, rowid, lang, source, "", localities)
        wanted = {g.lower() for g in unit["glosses"]}
        matched_opts = []
        for opt in opts:
            if opt.get("dictionary_gloss_lang", "et") != target_lang:
                continue
            dg_low = opt["dictionary_gloss"].lower()
            if any(w in dg_low for w in wanted):
                matched_opts.append(opt)
        if not matched_opts:
            matched_opts = [o for o in opts if o.get("dictionary_gloss_lang", "et") == target_lang][:1]
        if not matched_opts:
            return None, []

        examples: list[dict] = []
        if source in SHARED_SOURCES:
            seen_ex: set[str] = set()
            for opt in matched_opts:
                ex = opt.get("dictionary_example")
                if ex and ex not in seen_ex:
                    seen_ex.add(ex)
                    examples.append({"text": ex, "locality": opt.get("dictionary_locality", "")})
                    if len(examples) >= 4:
                        break
            primary = next((o for o in matched_opts if o.get("dictionary_example")), matched_opts[0])
            return primary, examples

        # Non-shared sources: inspect dict_examples
        primary = matched_opts[0]
        raw_examples = self.conn.execute(
            "SELECT source_text, target_text, locality FROM dict_examples WHERE entry_rowid=? AND lang=? ORDER BY id LIMIT 12",
            (rowid, lang),
        ).fetchall()
        hw_forms = self.inflected_forms(rowid, raw_hw, lang) if source == "synaq" else set()
        for s_txt, t_txt, loc in raw_examples:
            s_clean = normalized(s_txt or "")
            t_clean = normalized(t_txt or "")
            if not s_clean:
                continue
            if source == "synaq":
                # Skip short compound sub-entries (handled in Pass 2!) and examples belonging to another synonym
                if len(s_clean.split()) <= 2 and not any(c in s_clean for c in ".?!"):
                    continue
                s_norm = strip_phonetic_marks(s_clean, lang).lower()
                if hw_forms and not any(re.search(r"(?<!\w)" + re.escape(f) + r"(?!\w)", s_norm) for f in hw_forms):
                    continue
            ex_obj: dict[str, str] = {"text": s_clean[:240]}
            if t_clean:
                ex_obj["et"] = t_clean[:240]
            if loc:
                ex_obj["locality"] = loc
            examples.append(ex_obj)
            if len(examples) >= 4:
                break
        if examples and "dictionary_example" not in primary:
            primary = {**primary, "dictionary_example": examples[0]["text"]}
        return primary, examples

    def entry_def_vectors(self, entry_rowid: int, target_lang: str, glosses: list[str]) -> list[float] | None:
        """Fetch and decode the precomputed Voyage `def_vec` for this entry's matching definition."""
        rows = self.conn.execute(
            "SELECT definition_text, def_vec FROM dict_definitions WHERE entry_rowid=? AND target_lang=? AND def_vec IS NOT NULL",
            (entry_rowid, target_lang),
        ).fetchall()
        if not rows:
            return None
        wanted = {g.lower() for g in glosses}
        for def_txt, blob in rows:
            if def_txt and any(w in def_txt.lower() for w in wanted):
                vec = decode_def_vec(blob)
                if vec is not None:
                    return vec
        return decode_def_vec(rows[0][1])

    def cognates_for(self, entry_rowid: int) -> list[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT concept_key FROM dict_cognates WHERE entry_rowid=? LIMIT 5", (entry_rowid,)
        ).fetchall()
        return [r[0] for r in rows if r[0]]

    def local_corpus_examples(
        self, lang: str, headword: str, forms: set[str], limit: int = 4
    ) -> list[dict]:
        """Fetch verified same-variety corpus & parallel examples directly from SQLite (0 LLM tokens!)."""
        results: list[dict] = []
        seen_ids: set[str] = set()
        search_forms = sorted(
            {f for f in forms if f and len(f) >= 2 and " " not in f and '"' not in f},
            key=lambda x: (x != headword.lower(), len(x)),
        )[:8]
        if not search_forms:
            return []

        # 1. Check USAGE_SOURCES parallel sentences first (smugri4_seto_dictionary / smugri4_mulgi_dictionary)
        usage_slug = {"seto": "smugri4_seto_dictionary", "mulgi": "smugri4_mulgi_dictionary"}.get(lang)
        if usage_slug and self._has_dict_fts:
            fts_q = " OR ".join(f'"{f}"' for f in search_forms[:5])
            try:
                u_rows = self.conn.execute(
                    """SELECT e.entry_id, e.headword, d.definition_text
                       FROM dict_fts f
                       JOIN dict_entries e ON e.id = f.entry_rowid
                       JOIN dict_definitions d ON d.entry_rowid = e.id AND d.target_lang = 'et'
                       WHERE dict_fts MATCH ? AND e.lang = ? AND e.source_slug = ?
                       LIMIT 12""",
                    (fts_q, lang, usage_slug),
                ).fetchall()
            except sqlite3.OperationalError:
                u_rows = []
            for eid, sent, et_tr in u_rows:
                uid = f"usage:{eid}"
                if uid in seen_ids:
                    continue
                v = verified_corpus_usage(self.conn, lang, headword, uid, sent, allowed_forms=forms)
                if v:
                    seen_ids.add(uid)
                    results.append(v)
                    if len(results) >= limit:
                        return results

        # 2. Query corpus_fts + corpus_units (preferring sentences with human ET translations)
        if self._has_corpus_fts:
            fts_q = " OR ".join(f'"{f}"' for f in search_forms[:6])
            try:
                c_rows = self.conn.execute(
                    """SELECT u.unit_id, u.text
                       FROM corpus_fts f
                       JOIN corpus_units u ON u.id = f.rowid
                       WHERE corpus_fts MATCH ? AND u.lang = ?
                         AND (u.lid_lang IS NULL OR u.lid_lang = u.lang OR COALESCE(u.lid_conf, 0) < 700)
                         AND length(u.text) BETWEEN 15 AND 280
                       LIMIT 24""",
                    (fts_q, lang),
                ).fetchall()
            except sqlite3.OperationalError:
                c_rows = []
            verified_candidates: list[dict] = []
            for uid, text in c_rows:
                if uid in seen_ids:
                    continue
                v = verified_corpus_usage(self.conn, lang, headword, uid, text, allowed_forms=forms)
                if v:
                    seen_ids.add(uid)
                    verified_candidates.append(v)
            # Prioritize human-translated corpus examples first
            verified_candidates.sort(key=lambda x: (0 if x.get("human_translations_et") else 1, len(x["quote"])))
            for v in verified_candidates:
                results.append(v)
                if len(results) >= limit:
                    break

        return results


class HybridWordNetRetriever:
    """3-Layer local EstWN + ILI-linked PWN retriever (L1 Exact/Compound + L2 FTS5 + L3 Matryoshka Vectors)."""

    def __init__(self, conn: sqlite3.Connection, embed_dir: Path | None = None, match_dim: int = 512) -> None:
        self.conn = conn
        self.embed_dir = embed_dir
        self.match_dim = match_dim
        self._has_ili_en = bool(
            conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en'").fetchone()
        )
        self._has_ili_en_lemmas = bool(
            conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en_lemmas'").fetchone()
        )
        self._has_ili_en_fts = bool(
            conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ili_en_fts'").fetchone()
        )
        self._et_mat: Any = None
        self._et_ids: list[str] = []
        self._et_pos: list[str] = []
        self._pwn_mat: Any = None
        self._pwn_ilis: list[str] = []
        self._ili_to_estwn: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self._synset_meta_cache: dict[str, dict] = {}

        if self._has_ili_en:
            for sid, pos, ili in conn.execute("SELECT synset_id, pos, ili FROM estwn_synsets WHERE ili != ''"):
                self._ili_to_estwn[ili].append((sid, pos))

        if embed_dir and embed_dir.exists():
            self._load_embeddings(embed_dir)

    def _load_embeddings(self, embed_dir: Path) -> None:
        if not HAVE_NUMPY:
            return
        et_vec = embed_dir / "estwn_voyage4large.f32"
        et_ids = embed_dir / "estwn_ids.jsonl"
        et_meta = embed_dir / "meta.json"
        if et_vec.is_file() and et_ids.is_file() and et_meta.is_file():
            stored_dim = int(json.loads(et_meta.read_text(encoding="utf-8"))["dim"])
            use_dim = min(stored_dim, self.match_dim)
            ids, poses = [], []
            with et_ids.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        ids.append(obj["synset_id"])
                        poses.append(obj["pos"])
            mm = np.memmap(et_vec, dtype=np.float32, mode="r", shape=(len(ids), stored_dim))
            mat = np.array(mm[:, :use_dim], dtype=np.float32, copy=True)
            del mm
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            mat /= norms
            self._et_mat = mat
            self._et_ids = ids
            self._et_pos = poses

        pwn_vec = embed_dir / "pwn_voyage4large.f32"
        pwn_ids = embed_dir / "pwn_ids.jsonl"
        pwn_meta = embed_dir / "pwn_meta.json"
        if pwn_vec.is_file() and pwn_ids.is_file() and pwn_meta.is_file():
            stored_dim = int(json.loads(pwn_meta.read_text(encoding="utf-8"))["dim"])
            use_dim = min(stored_dim, self.match_dim)
            ilis = []
            with pwn_ids.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        ilis.append(json.loads(line)["ili"])
            mm = np.memmap(pwn_vec, dtype=np.float32, mode="r", shape=(len(ilis), stored_dim))
            mat = np.array(mm[:, :use_dim], dtype=np.float32, copy=True)
            del mm
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            mat /= norms
            self._pwn_mat = mat
            self._pwn_ilis = ilis

    def hydrate_synset(self, synset_id: str) -> dict:
        """Return compact, rich synset metadata including hypernyms & English ILI gloss."""
        cached = self._synset_meta_cache.get(synset_id)
        if cached is not None:
            return cached
        row = self.conn.execute(
            "SELECT pos, ili, definition FROM estwn_synsets WHERE synset_id=?", (synset_id,)
        ).fetchone()
        if not row:
            return {"synset_id": synset_id, "pos": "", "lemmas": "", "def_et": ""}
        pos, ili, def_et = row
        lemmas = ", ".join(
            r[0] for r in self.conn.execute("SELECT lemma FROM estwn_lemmas WHERE synset_id=? LIMIT 10", (synset_id,))
        )
        hyps = [
            r[0]
            for r in self.conn.execute(
                """SELECT GROUP_CONCAT(hl.lemma, ', ')
                   FROM estwn_relations r
                   JOIN estwn_lemmas hl ON hl.synset_id = r.target_synset
                   WHERE r.src_synset = ? AND r.rel_type = 'hypernym'
                   GROUP BY r.target_synset LIMIT 2""",
                (synset_id,),
            )
            if r[0]
        ]
        meta: dict[str, Any] = {
            "synset_id": synset_id,
            "pos": pos,
            "lemmas": lemmas,
            "def_et": def_et or "",
        }
        if hyps:
            meta["hypernyms"] = hyps
        if ili and self._has_ili_en:
            en_row = self.conn.execute("SELECT en_lemmas, en_definition FROM ili_en WHERE ili=?", (ili,)).fetchone()
            if en_row and (en_row[0] or en_row[1]):
                en_short = f"{en_row[0]}: {en_row[1]}" if en_row[1] else en_row[0]
                meta["en"] = en_short[:180]
        self._synset_meta_cache[synset_id] = meta
        return meta

    def _vector_search_et(self, query_vec: list[float], wanted_pos: set[str], top_k: int) -> list[tuple[str, str, float]]:
        if self._et_mat is None or not query_vec:
            return []
        dim = self._et_mat.shape[1]
        q = np.array(query_vec[:dim], dtype=np.float32)
        qn = float(np.linalg.norm(q))
        if qn <= 1e-12:
            return []
        q /= qn
        sims = self._et_mat @ q
        # Partial top-k via argpartition for speed
        k = min(len(sims), max(top_k * 4, 40))
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        out: list[tuple[str, str, float]] = []
        for idx in top_idx:
            pos = self._et_pos[idx]
            if wanted_pos and pos not in wanted_pos:
                continue
            out.append((self._et_ids[idx], pos, float(sims[idx])))
            if len(out) >= top_k:
                break
        return out

    def _vector_search_pwn(self, query_vec: list[float], wanted_pos: set[str], top_k: int) -> list[tuple[str, str, float]]:
        if self._pwn_mat is None or not query_vec:
            return []
        dim = self._pwn_mat.shape[1]
        q = np.array(query_vec[:dim], dtype=np.float32)
        qn = float(np.linalg.norm(q))
        if qn <= 1e-12:
            return []
        q /= qn
        sims = self._pwn_mat @ q
        k = min(len(sims), max(top_k * 4, 40))
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        out: list[tuple[str, str, float]] = []
        seen: set[str] = set()
        for idx in top_idx:
            ili = self._pwn_ilis[idx]
            for sid, pos in self._ili_to_estwn.get(ili, ()):
                if sid in seen or (wanted_pos and pos not in wanted_pos):
                    continue
                seen.add(sid)
                out.append((sid, pos, float(sims[idx])))
                if len(out) >= top_k:
                    return out
        return out

    def candidates_for_unit(
        self,
        unit: dict,
        *,
        query_vec: list[float] | None = None,
        existing_synsets: list[str] | None = None,
        top_k: int = 10,
    ) -> list[dict]:
        """Retrieve and rank top EstWN synset candidates for a single ledger unit (0 LLM tokens)."""
        wanted_pos = estwn_pos_set(unit.get("pos"))
        target_lang = unit.get("target_lang", "et")
        glosses = unit.get("glosses") or []
        found: dict[str, dict] = {}

        def _note(sid: str, pos: str, how: str, score: float) -> None:
            if wanted_pos and pos and pos not in wanted_pos:
                return
            cur = found.get(sid)
            if cur is None:
                found[sid] = {"synset_id": sid, "pos": pos, "matched_by": [how], "score": score}
            else:
                if how not in cur["matched_by"]:
                    cur["matched_by"].append(how)
                if score > cur["score"]:
                    cur["score"] = score

        # Always include any existing active links (especially h1-legacy links for audit!)
        for sid in existing_synsets or ():
            row = self.conn.execute("SELECT pos FROM estwn_synsets WHERE synset_id=?", (sid,)).fetchone()
            if row:
                _note(sid, row[0], "existing_link", 0.92)

        # Layer 1: Exact / compound / paren-expanded lemma lookup
        if target_lang == "et":
            score_by_kind = {"exact": 1.0, "compound": 0.95, "paren_hint": 0.76, "head": 0.72}
            for gloss in glosses:
                for phrase, kind in expand_gloss_queries(gloss):
                    rows = self.conn.execute(
                        """SELECT DISTINCT l.synset_id, s.pos
                           FROM estwn_lemmas l JOIN estwn_synsets s ON s.synset_id = l.synset_id
                           WHERE LOWER(l.lemma) = ?""",
                        (phrase,),
                    ).fetchall()
                    for sid, pos in rows:
                        _note(sid, pos, f"L1_{kind}", score_by_kind[kind])
        elif target_lang == "en" and self._has_ili_en_lemmas:
            for gloss in glosses:
                clean_en = re.sub(r"\([^)]*\)", " ", gloss).strip().lower()
                for q in dict.fromkeys(p.strip() for p in re.split(r"[,;/]", clean_en) if p.strip()):
                    for (ili,) in self.conn.execute(
                        "SELECT DISTINCT ili FROM ili_en_lemmas WHERE lemma_lower = ?", (q,)
                    ):
                        for sid, pos in self._ili_to_estwn.get(ili, ()):
                            _note(sid, pos, "L1_en_lemma", 0.98)

        # Layer 2: FTS5 keyword/prefix search (run whenever L1 has < top_k or multi-word gloss)
        if len(found) < top_k or any(" " in g for g in glosses):
            if target_lang == "et":
                tokens = _clean_fts_tokens(" ".join(glosses), _ET_STOP)
                if tokens:
                    fts_q = " OR ".join(f"{t[:5]}*" if len(t) > 5 else f"{t}*" for t in tokens)
                    sql = "SELECT synset_id, pos, bm25(estwn_fts) FROM estwn_fts WHERE estwn_fts MATCH ?"
                    params: list[Any] = [fts_q]
                    if len(wanted_pos) == 1:
                        sql += " AND pos = ?"
                        params.append(next(iter(wanted_pos)))
                    sql += " ORDER BY bm25(estwn_fts) LIMIT ?"
                    params.append(top_k)
                    try:
                        for sid, pos, rank in self.conn.execute(sql, params):
                            score = min(0.68, max(0.35, 0.52 + (-rank) * 0.015))
                            _note(sid, pos, "L2_fts", score)
                    except sqlite3.OperationalError:
                        pass
            elif target_lang == "en" and self._has_ili_en_fts:
                tokens = _clean_fts_tokens(" ".join(glosses), _EN_STOP)
                if tokens:
                    fts_q = " OR ".join(f'"{t}"' for t in tokens[:6])
                    try:
                        for ili, _ in self.conn.execute(
                            "SELECT ili, rank FROM ili_en_fts WHERE ili_en_fts MATCH ? ORDER BY rank LIMIT ?",
                            (fts_q, top_k),
                        ):
                            for sid, pos in self._ili_to_estwn.get(ili, ()):
                                _note(sid, pos, "L2_en_fts", 0.62)
                    except sqlite3.OperationalError:
                        pass

        # Layer 3: 512-d Matryoshka Voyage cosine search (works across ET, EN, AND LV!)
        if query_vec:
            vec_hits = self._vector_search_et(query_vec, wanted_pos, top_k=top_k)
            for sid, pos, sim in vec_hits:
                if sim >= 0.45:
                    # Rescale cosine similarity cleanly so strong vector hits (>0.72) rank right behind exact
                    _note(sid, pos, f"L3_vec:{sim:.2f}", min(0.90, sim * 1.05))
            if target_lang in {"en", "lv"}:
                for sid, pos, sim in self._vector_search_pwn(query_vec, wanted_pos, top_k=top_k):
                    if sim >= 0.45:
                        _note(sid, pos, f"L3_pwn:{sim:.2f}", min(0.88, sim * 1.02))

        ranked = sorted(found.values(), key=lambda c: (-c["score"], c["synset_id"]))[:top_k]
        hydrated = []
        for c in ranked:
            meta = self.hydrate_synset(c["synset_id"])
            hydrated.append({
                **meta,
                "matched_by": "+".join(c["matched_by"]),
                "score": round(c["score"], 3),
            })
        return hydrated
