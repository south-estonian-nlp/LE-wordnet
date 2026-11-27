#!/usr/bin/env python3
"""3-Layer EstWN Search Funnel:
  Layer 1: Direct lemma match (`estwn_lemmas`)
  Layer 2: FTS5 BM25 keyword/prefix match (`estwn_fts`)
  Layer 3: Matryoshka cosine similarity (`embeddings/estwn_voyage4large.f32`)
"""

import argparse
import array
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EstWNCandidate:
    synset_id: str
    pos: str
    lemmas: str
    definition: str
    score: float
    matched_by: str


def clean_gloss_tokens(gloss: str) -> list[str]:
    # Split on punctuation/spaces, keep tokens >= 3 chars for FTS5
    tokens = re.findall(r"[a-zA-ZõäöüÕÄÖÜšžŠŽ]+", gloss.lower())
    stop = {"või", "vms", "hrl", "mingi", "miski", "keegi", "kellegi", "millegi", "keda", "mida", "ning"}
    return [t for t in tokens if len(t) >= 3 and t not in stop]


def split_gloss_lemmas(gloss: str) -> list[str]:
    # Extract potential headword equivalents from definitions like "väike elamu; onn, osmik"
    cleaned = re.sub(r"\([^)]*\)", "", gloss)
    parts = re.split(r"[;,/]", cleaned)
    qualifiers = {"hrl", "ka", "nt", "vm", "vms", "van", "kõnek", "lastek", "murdes"}
    out = []
    for p in parts:
        words = [w for w in p.strip().lower().split() if w.rstrip(".") not in qualifiers]
        phrase = " ".join(words)
        if phrase and len(words) <= 3:
            out.append(phrase)
    return out


def cosine_sim_prefix(a: list[float], b: array.array, offset: int, dim: int) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for j in range(dim):
        va = a[j]
        vb = b[offset + j]
        dot += va * vb
        na += va * va
        nb += vb * vb
    denom = math.sqrt(na) * math.sqrt(nb)
    return dot / denom if denom > 0 else 0.0


def search_vectors(
    query_vec: list[float],
    embed_dir: Path,
    pos_filter: str | None = None,
    match_dim: int | None = None,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    vec_path = embed_dir / "estwn_voyage4large.f32"
    ids_path = embed_dir / "estwn_ids.jsonl"
    meta_path = embed_dir / "meta.json"
    if not (vec_path.exists() and ids_path.exists() and meta_path.exists()):
        return []

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stored_dim = int(meta["dim"])
    use_dim = min(stored_dim, len(query_vec), match_dim or stored_dim)

    ids = []
    with ids_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.append(json.loads(line))

    vecs = array.array("f")
    vecs.frombytes(vec_path.read_bytes())

    scored = []
    for idx, item in enumerate(ids):
        if pos_filter and item["pos"] != pos_filter:
            continue
        sim = cosine_sim_prefix(query_vec, vecs, idx * stored_dim, use_dim)
        scored.append((item["synset_id"], sim))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def search_estwn(
    conn: sqlite3.Connection,
    gloss: str,
    pos: str | None = None,
    embed_dir: Path | None = None,
    query_vec: list[float] | None = None,
    match_dim: int | None = None,
    top_k: int = 15,
) -> list[EstWNCandidate]:
    merged: dict[str, EstWNCandidate] = {}

    def add_candidate(synset_id: str, s_pos: str, lemmas: str, defn: str, score: float, layer: str) -> None:
        if synset_id in merged:
            existing = merged[synset_id]
            existing.score = max(existing.score, score)
            if layer not in existing.matched_by:
                existing.matched_by = f"{existing.matched_by}+{layer}"
        else:
            merged[synset_id] = EstWNCandidate(synset_id, s_pos, lemmas, defn, score, layer)

    # Layer 1: Direct lemma lookup
    for cand_lemma in split_gloss_lemmas(gloss):
        sql = """
            SELECT f.synset_id, f.pos, f.lemmas, f.definition
            FROM estwn_lemmas l
            JOIN estwn_fts f ON f.synset_id = l.synset_id
            WHERE LOWER(l.lemma) = ?
        """
        params: list = [cand_lemma]
        if pos:
            sql += " AND l.pos = ?"
            params.append(pos)
        for sid, s_pos, lemmas, defn in conn.execute(sql, params).fetchall():
            add_candidate(sid, s_pos, lemmas, defn, 1.0, "L1_lemma")

    # Layer 2: FTS5 BM25 keyword/prefix search
    tokens = clean_gloss_tokens(gloss)
    if tokens:
        # Prefix OR query so inflected Estonian words still match
        fts_query = " OR ".join(f"{t[:5]}*" if len(t) > 5 else f"{t}*" for t in tokens[:8])
        sql = """
            SELECT synset_id, pos, lemmas, definition, bm25(estwn_fts) AS rank
            FROM estwn_fts
            WHERE estwn_fts MATCH ?
        """
        params = [fts_query]
        if pos:
            sql += " AND pos = ?"
            params.append(pos)
        sql += " ORDER BY rank LIMIT ?"
        params.append(top_k)
        for sid, s_pos, lemmas, defn, rank in conn.execute(sql, params).fetchall():
            # bm25() is negative in SQLite (more negative = better)
            norm_score = min(0.95, max(0.3, 0.7 + (-rank) * 0.02))
            add_candidate(sid, s_pos, lemmas, defn, norm_score, "L2_fts5")

    # Layer 3: Matryoshka Vector Cosine Search
    if embed_dir and query_vec:
        for sid, sim in search_vectors(query_vec, embed_dir, pos_filter=pos, match_dim=match_dim, top_k=top_k):
            row = conn.execute(
                "SELECT pos, lemmas, definition FROM estwn_fts WHERE synset_id = ?", (sid,)
            ).fetchone()
            if row:
                add_candidate(sid, row[0], row[1], row[2], float(sim), "L3_vec")

    results = sorted(merged.values(), key=lambda c: c.score, reverse=True)
    return results[:top_k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("gloss", help="Estonian gloss or phrase to search in EstWN")
    parser.add_argument("--pos", default=None)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    hits = search_estwn(conn, args.gloss, pos=args.pos, top_k=args.top_k)
    conn.close()
    for h in hits:
        print(f"[{h.score:.2f} | {h.matched_by}] {h.synset_id} ({h.lemmas}): {h.definition}")
