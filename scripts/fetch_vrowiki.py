#!/usr/bin/env python3
"""Fetch Võro Wikipedia (fiu-vro.wikipedia.org) articles, Estonian/English interlanguage
sitelinks, lead extracts, and Wikidata Q-IDs / P31 / P8814 properties, then load them
into `lewn.db` (`vrowiki_articles` table) and save a JSON snapshot in `data/`.

Usage:
    python3 scripts/fetch_vrowiki.py --db lewn.db --out data/vrowiki_sitelinks.json
    python3 scripts/fetch_vrowiki.py --db lewn.db --from-json data/vrowiki_sitelinks.json
"""

import argparse
import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path

VROWIKI_API = "https://fiu-vro.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "LE-WordNet/0.1 (South Estonian WordNet builder; https://github.com/le-wordnet)"

DISAMBIG_RE = re.compile(r"\s*\([^()]+\)\s*$")
# Wikidata P31 classes that are almost never WordNet lexical concepts (still kept in DB,
# flagged as non_lexical so we can filter noise while allowing exact EstWN matches).
NON_LEXICAL_P31 = {
    "Q4167410",   # Wikimedia disambiguation page
    "Q4167836",   # Wikimedia category
    "Q11266439",  # Wikimedia template
    "Q13406463",  # Wikimedia list article
}

VROWIKI_SCHEMA = """
CREATE TABLE IF NOT EXISTS vrowiki_articles (
    entry_id TEXT PRIMARY KEY,
    page_id INTEGER NOT NULL UNIQUE,
    vro_title TEXT NOT NULL,
    vro_lemma TEXT NOT NULL,
    et_title TEXT DEFAULT '',
    et_norm TEXT DEFAULT '',
    en_title TEXT DEFAULT '',
    en_norm TEXT DEFAULT '',
    qid TEXT DEFAULT '',
    p31_ids TEXT DEFAULT '[]',
    wordnet_ids TEXT DEFAULT '[]',
    lead_extract TEXT DEFAULT '',
    is_disambig INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_vrowiki_et_norm ON vrowiki_articles(et_norm);
CREATE INDEX IF NOT EXISTS idx_vrowiki_en_norm ON vrowiki_articles(en_norm);
CREATE INDEX IF NOT EXISTS idx_vrowiki_qid ON vrowiki_articles(qid);
CREATE INDEX IF NOT EXISTS idx_vrowiki_vro_lemma ON vrowiki_articles(vro_lemma);
"""


def _api_get(base_url: str, params: dict, retries: int = 3, delay: float = 0.05) -> dict:
    url = f"{base_url}?{urllib.parse.urlencode(params)}"
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if delay > 0:
                time.sleep(delay)
            return data
        except Exception as exc:
            if attempt == retries:
                raise
            wait = 1.5 * attempt
            print(f"  [retry {attempt}/{retries}] {exc}; sleeping {wait:.1f}s...")
            time.sleep(wait)
    return {}


def strip_disambig(title: str) -> str:
    return DISAMBIG_RE.sub("", (title or "").strip()).strip()


def normalize_title_for_match(title: str) -> str:
    return " ".join(strip_disambig(title).lower().split())


def derive_vro_lemma(vro_title: str, et_title: str = "", en_title: str = "") -> str:
    """Strip disambiguator from a Võro Wikipedia title.

    Wikipedia always capitalizes the first character of a title. Keep the capital
    letter if it looks like a proper noun (e.g., all-caps acronym or multi-word
    title where internal words are capitalized); otherwise leave the cleaned title
    as-is and let exact matching / judge handle casing. Actually, to match EstWN
    lemmas cleanly while preserving proper nouns: lowercase the first character
    only if the second character is lowercase AND it's a single word whose
    Estonian/English counterparts aren't obviously proper nouns? Even safer:
    keep `vro_lemma = strip_disambig(vro_title)` and normalize case only when
    comparing, or lowercase single-character-capitalized common nouns when
    matching EstWN. Here we preserve the clean title so proper nouns like 'Eesti'
    and 'Võro' stay capitalized, and common nouns can be lowercased if needed.
    """
    return " ".join(strip_disambig(vro_title).split())


def fetch_all_vrowiki_pages() -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    apcontinue = None
    while True:
        params = {
            "action": "query",
            "list": "allpages",
            "apnamespace": "0",
            "apfilterredir": "nonredirects",
            "aplimit": "500",
            "format": "json",
        }
        if apcontinue:
            params["apcontinue"] = apcontinue
        data = _api_get(VROWIKI_API, params)
        for p in data.get("query", {}).get("allpages", []):
            pages.append((int(p["pageid"]), p["title"]))
        cont = data.get("continue", {}).get("apcontinue")
        if not cont:
            break
        apcontinue = cont
    return pages


def fetch_page_props_and_langlinks(page_ids: list[int]) -> dict[int, dict]:
    """Fetch wikibase_item (Q-ID), disambiguation flag, and et/en langlinks in batches of 50."""
    out: dict[int, dict] = {}
    for i in range(0, len(page_ids), 50):
        chunk = page_ids[i : i + 50]
        for lang_target in ("et", "en"):
            params = {
                "action": "query",
                "pageids": "|".join(str(pid) for pid in chunk),
                "prop": "pageprops|langlinks",
                "ppprop": "wikibase_item|disambiguation",
                "lllang": lang_target,
                "lllimit": "500",
                "format": "json",
            }
            data = _api_get(VROWIKI_API, params)
            for pid_str, page in data.get("query", {}).get("pages", {}).items():
                pid = int(pid_str)
                rec = out.setdefault(
                    pid,
                    {
                        "page_id": pid,
                        "vro_title": page.get("title", ""),
                        "et_title": "",
                        "en_title": "",
                        "qid": "",
                        "is_disambig": False,
                        "lead_extract": "",
                        "p31_ids": [],
                        "wordnet_ids": [],
                    },
                )
                props = page.get("pageprops", {})
                if props.get("wikibase_item"):
                    rec["qid"] = props["wikibase_item"]
                if "disambiguation" in props:
                    rec["is_disambig"] = True
                for ll in page.get("langlinks", []):
                    if ll.get("lang") == "et" and ll.get("*"):
                        rec["et_title"] = ll["*"]
                    elif ll.get("lang") == "en" and ll.get("*"):
                        rec["en_title"] = ll["*"]
        if (i // 50 + 1) % 25 == 0 or i + 50 >= len(page_ids):
            print(f"  langlinks/props: {min(i + 50, len(page_ids))}/{len(page_ids)}")
    return out


def fetch_lead_extracts(records: dict[int, dict], only_linked: bool = True) -> None:
    """Fetch first 2 sentences of plain-text intro for linked Võro articles (batches of 20)."""
    target_ids = [
        pid
        for pid, rec in records.items()
        if not rec["is_disambig"] and (not only_linked or rec["et_title"] or rec["en_title"])
    ]
    print(f"Fetching lead extracts for {len(target_ids)} articles...")
    for i in range(0, len(target_ids), 20):
        chunk = target_ids[i : i + 20]
        params = {
            "action": "query",
            "pageids": "|".join(str(pid) for pid in chunk),
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "exsentences": "2",
            "exlimit": "20",
            "format": "json",
        }
        data = _api_get(VROWIKI_API, params)
        for pid_str, page in data.get("query", {}).get("pages", {}).items():
            pid = int(pid_str)
            extract = " ".join((page.get("extract") or "").split())
            if pid in records and extract:
                records[pid]["lead_extract"] = extract[:500]
        if (i // 20 + 1) % 40 == 0 or i + 20 >= len(target_ids):
            print(f"  extracts: {min(i + 20, len(target_ids))}/{len(target_ids)}")


def fetch_wikidata_claims(records: dict[int, dict]) -> None:
    """Fetch P31 (instance of) and P8814 (English WordNet ID) from Wikidata in batches of 50."""
    qid_to_pids: dict[str, list[int]] = {}
    for pid, rec in records.items():
        if rec["qid"] and (rec["et_title"] or rec["en_title"]):
            qid_to_pids.setdefault(rec["qid"], []).append(pid)
    qids = sorted(qid_to_pids.keys())
    print(f"Fetching Wikidata claims (P31, P8814) for {len(qids)} Q-IDs...")
    for i in range(0, len(qids), 50):
        chunk = qids[i : i + 50]
        params = {
            "action": "wbgetentities",
            "ids": "|".join(chunk),
            "props": "claims",
            "format": "json",
        }
        data = _api_get(WIKIDATA_API, params)
        for qid, ent in data.get("entities", {}).items():
            claims = ent.get("claims", {})
            p31 = []
            for st in claims.get("P31", []):
                val = st.get("mainsnak", {}).get("datavalue", {}).get("value", {})
                if isinstance(val, dict) and val.get("id"):
                    p31.append(val["id"])
            wn_ids = []
            for st in claims.get("P8814", []):
                val = st.get("mainsnak", {}).get("datavalue", {}).get("value")
                if isinstance(val, str) and val:
                    wn_ids.append(val)
            is_non_lex_disambig = bool(NON_LEXICAL_P31.intersection(p31))
            for pid in qid_to_pids.get(qid, []):
                records[pid]["p31_ids"] = p31
                records[pid]["wordnet_ids"] = wn_ids
                if is_non_lex_disambig:
                    records[pid]["is_disambig"] = True
        if (i // 50 + 1) % 25 == 0 or i + 50 >= len(qids):
            print(f"  wikidata: {min(i + 50, len(qids))}/{len(qids)}")


def load_into_db(records: list[dict], db_path: Path) -> int:
    conn = sqlite3.connect(db_path)
    conn.executescript(VROWIKI_SCHEMA)
    rows = []
    for rec in records:
        pid = int(rec["page_id"])
        vro_title = rec["vro_title"]
        et_title = rec.get("et_title") or ""
        en_title = rec.get("en_title") or ""
        rows.append((
            f"vrowiki:{pid}",
            pid,
            vro_title,
            derive_vro_lemma(vro_title, et_title, en_title),
            et_title,
            normalize_title_for_match(et_title),
            en_title,
            normalize_title_for_match(en_title),
            rec.get("qid") or "",
            json.dumps(rec.get("p31_ids") or [], ensure_ascii=False),
            json.dumps(rec.get("wordnet_ids") or [], ensure_ascii=False),
            rec.get("lead_extract") or "",
            1 if rec.get("is_disambig") else 0,
        ))
    conn.executemany(
        """
        INSERT INTO vrowiki_articles (
            entry_id, page_id, vro_title, vro_lemma,
            et_title, et_norm, en_title, en_norm,
            qid, p31_ids, wordnet_ids, lead_extract, is_disambig, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT(entry_id) DO UPDATE SET
            vro_title=excluded.vro_title,
            vro_lemma=excluded.vro_lemma,
            et_title=excluded.et_title,
            et_norm=excluded.et_norm,
            en_title=excluded.en_title,
            en_norm=excluded.en_norm,
            qid=excluded.qid,
            p31_ids=excluded.p31_ids,
            wordnet_ids=excluded.wordnet_ids,
            lead_extract=excluded.lead_extract,
            is_disambig=excluded.is_disambig,
            updated_at=datetime('now')
        """,
        rows,
    )
    conn.commit()
    conn.close()
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Võro Wikipedia sitelinks into lewn.db")
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--out", type=Path, default=Path("data/vrowiki_sitelinks.json"))
    parser.add_argument("--from-json", type=Path, default=None, help="Load existing JSON snapshot instead of fetching")
    parser.add_argument("--skip-wikidata", action="store_true", help="Skip Wikidata P31/P8814 enrichment")
    args = parser.parse_args()

    if args.from_json:
        records = json.loads(args.from_json.read_text(encoding="utf-8"))
        print(f"Loaded {len(records):,} records from {args.from_json}")
    else:
        print("1/4 Listing all main-namespace Võro Wikipedia articles...")
        pages = fetch_all_vrowiki_pages()
        print(f"Found {len(pages):,} articles.")

        print("2/4 Fetching Q-IDs and Estonian/English langlinks...")
        rec_map = fetch_page_props_and_langlinks([pid for pid, _ in pages])
        linked_et = sum(1 for r in rec_map.values() if r["et_title"])
        linked_en = sum(1 for r in rec_map.values() if r["en_title"])
        print(f"Linked articles: {linked_et:,} with etwiki, {linked_en:,} with enwiki.")

        print("3/4 Fetching Võro lead extracts...")
        fetch_lead_extracts(rec_map, only_linked=True)

        if not args.skip_wikidata:
            print("4/4 Fetching Wikidata P31 & P8814 claims...")
            fetch_wikidata_claims(rec_map)

        records = sorted(rec_map.values(), key=lambda r: r["page_id"])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved snapshot to {args.out}")

    if args.db.exists():
        n = load_into_db(records, args.db)
        print(f"Loaded {n:,} Võro Wikipedia articles into {args.db} (table: vrowiki_articles).")
    else:
        print(f"DB {args.db} does not exist yet; skipping SQLite load.")


if __name__ == "__main__":
    main()
