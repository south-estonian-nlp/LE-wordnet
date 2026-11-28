"""List Võro Wikipedia articles with a unique local Wikidata–OEWN–EstWN alignment."""
import argparse
import json
import sqlite3
from pathlib import Path


def candidates(conn):
    conn.row_factory = sqlite3.Row
    return [dict(row) for row in conn.execute("""
        WITH aligned AS (
            SELECT v.entry_id, v.vro_title, v.vro_lemma, v.et_title, v.qid, p.pwn_synset_id, p.ili,
                   e.synset_id, e.definition, v.lead_extract, count(*) OVER (PARTITION BY v.entry_id) AS targets
            FROM vrowiki_articles v
            JOIN pwn_synsets p ON p.pwn_synset_id='oewn-' || json_extract(v.wordnet_ids,'$[0]')
            JOIN estwn_synsets e ON e.ili=p.ili
            WHERE v.is_disambig=0 AND json_array_length(v.wordnet_ids)=1 AND v.qid!=''
        )
        SELECT a.*, EXISTS (SELECT 1 FROM lewn_senses s WHERE s.synset_id=a.synset_id
            AND s.lang='vro' AND s.lemma=a.vro_lemma AND s.link_status='active') AS already_linked,
            EXISTS (SELECT 1 FROM estwn_lemmas l WHERE l.synset_id=a.synset_id
            AND l.lemma=a.et_title COLLATE NOCASE) AS estonian_title_matches
        FROM aligned a WHERE targets=1 ORDER BY a.entry_id
    """)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    args = parser.parse_args()
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        for record in candidates(conn):
            print(json.dumps(record, ensure_ascii=False))
