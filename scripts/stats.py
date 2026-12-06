#!/usr/bin/env python3
"""Print WordNet creation progress statistics to the terminal."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from harness import HARNESS_VERSION, LEGACY_VERSION


def _pct(num: int, den: int) -> float:
    return (100.0 * num / den) if den else 0.0


def _bar(pct: float, width: int = 16) -> str:
    filled = max(0, min(width, int(round(pct / 100.0 * width))))
    return "█" * filled + "░" * (width - filled)


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def collect_stats(db_path: Path) -> dict:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)

    # 1. Active senses & verification breakdown
    active_senses = conn.execute("SELECT COUNT(*) FROM lewn_senses WHERE link_status='active'").fetchone()[0]
    distinct_lemmas = conn.execute(
        "SELECT COUNT(DISTINCT lang || ':' || lemma) FROM lewn_senses WHERE link_status='active'"
    ).fetchone()[0]
    mapped_estwn_synsets = conn.execute(
        "SELECT COUNT(DISTINCT synset_id) FROM lewn_senses WHERE link_status='active' AND synset_id LIKE 'estwn-%'"
    ).fetchone()[0]
    mapped_lewn_synsets = conn.execute(
        "SELECT COUNT(DISTINCT synset_id) FROM lewn_senses WHERE link_status='active' AND synset_id LIKE 'lewn-%'"
    ).fetchone()[0]
    verified_by = {
        (k or "unknown"): v
        for k, v in conn.execute(
            "SELECT verified_by, COUNT(*) FROM lewn_senses WHERE link_status='active' GROUP BY verified_by ORDER BY COUNT(*) DESC"
        ).fetchall()
    }

    # 2. EstWN & ILI / PWN coverage
    estwn_total = conn.execute("SELECT COUNT(*) FROM estwn_synsets").fetchone()[0]
    estwn_by_pos = []
    for pos, tot in conn.execute(
        "SELECT pos, COUNT(*) FROM estwn_synsets GROUP BY pos ORDER BY COUNT(*) DESC"
    ).fetchall():
        mapped_p = conn.execute(
            """SELECT COUNT(DISTINCT s.synset_id)
               FROM lewn_senses s JOIN estwn_synsets e ON e.synset_id = s.synset_id
               WHERE s.link_status='active' AND e.pos=?""",
            (pos,),
        ).fetchone()[0]
        estwn_by_pos.append({"pos": pos, "mapped": mapped_p, "total": tot, "pct": round(_pct(mapped_p, tot), 2)})

    estwn_ili_total = conn.execute(
        "SELECT COUNT(DISTINCT ili) FROM estwn_synsets WHERE ili IS NOT NULL AND ili != ''"
    ).fetchone()[0]
    estwn_ili_mapped = conn.execute(
        """SELECT COUNT(DISTINCT e.ili)
           FROM lewn_senses s JOIN estwn_synsets e ON e.synset_id = s.synset_id
           WHERE s.link_status='active' AND e.ili IS NOT NULL AND e.ili != ''"""
    ).fetchone()[0]

    pwn_ili_total = 0
    pwn_ili_mapped = 0
    if _table_exists(conn, "pwn_synsets"):
        pwn_ili_total = conn.execute(
            "SELECT COUNT(DISTINCT ili) FROM pwn_synsets WHERE ili IS NOT NULL AND ili != ''"
        ).fetchone()[0]
        pwn_ili_mapped = conn.execute(
            """SELECT COUNT(DISTINCT p.ili)
               FROM pwn_synsets p
               WHERE p.ili IN (
                   SELECT DISTINCT ls.ili
                   FROM lewn_senses s
                   JOIN lewn_synsets ls ON ls.synset_id = s.synset_id
                   WHERE s.link_status='active' AND ls.ili IS NOT NULL AND ls.ili != ''
               )"""
        ).fetchone()[0]

    # 3. Per-variety coverage
    varieties = []
    v_senses = {
        r[0]: (r[1], r[2], r[3])
        for r in conn.execute(
            """SELECT lang, COUNT(*), COUNT(DISTINCT lemma), COUNT(DISTINCT synset_id)
               FROM lewn_senses WHERE link_status='active'
               GROUP BY lang"""
        ).fetchall()
    }
    v_ledger = {
        r[0]: (r[1], r[2], r[3])
        for r in conn.execute(
            """SELECT lang,
                      SUM(CASE WHEN status IN ('mapped_pass1','mapped_pass2','survived') THEN 1 ELSE 0 END),
                      SUM(CASE WHEN status NOT IN ('duplicate','not_lexical') THEN 1 ELSE 0 END),
                      SUM(CASE WHEN status = 'unmapped' THEN 1 ELSE 0 END)
               FROM dict_sense_ledger
               GROUP BY lang"""
        ).fetchall()
    }
    all_langs = sorted(set(v_senses) | set(v_ledger), key=lambda l: -v_senses.get(l, (0, 0, 0))[0])
    for lang in all_langs:
        s_cnt, l_cnt, syn_cnt = v_senses.get(lang, (0, 0, 0))
        u_map, u_act, u_unm = v_ledger.get(lang, (0, 0, 0))
        varieties.append({
            "lang": lang,
            "senses": s_cnt,
            "lemmas": l_cnt,
            "synsets": syn_cnt,
            "units_mapped": u_map,
            "units_actionable": u_act,
            "units_unmapped": u_unm,
            "mapped_pct": round(_pct(u_map, u_act), 2),
        })

    # 4. Per-dictionary coverage (from dict_sense_ledger + vrowiki)
    dictionaries = []
    dict_rows = conn.execute(
        """SELECT source_slug,
                  COUNT(*) AS total,
                  SUM(CASE WHEN status IN ('mapped_pass1','mapped_pass2','survived') THEN 1 ELSE 0 END) AS mapped,
                  SUM(CASE WHEN status IN ('unmapped','entry_linked_sense_unknown') THEN 1 ELSE 0 END) AS remaining,
                  SUM(CASE WHEN status IN ('ambiguous','no_match','candidates_exhausted','rejected','parked') THEN 1 ELSE 0 END) AS reviewed_unlinked,
                  SUM(CASE WHEN status = 'duplicate' THEN 1 ELSE 0 END) AS dup,
                  SUM(CASE WHEN status = 'not_lexical' THEN 1 ELSE 0 END) AS not_lex
           FROM dict_sense_ledger
           GROUP BY source_slug
           ORDER BY (COUNT(*) - SUM(CASE WHEN status IN ('duplicate','not_lexical') THEN 1 ELSE 0 END)) DESC"""
    ).fetchall()
    tot_mapped = tot_rem = tot_rev_unlinked = tot_dup = tot_nonlex = 0
    for src, total, mapped, rem, rev_unlinked, dup, nonlex in dict_rows:
        actionable = total - dup - nonlex
        reviewed = mapped + rev_unlinked
        tot_mapped += mapped
        tot_rem += rem
        tot_rev_unlinked += rev_unlinked
        tot_dup += dup
        tot_nonlex += nonlex
        dictionaries.append({
            "source_slug": src,
            "total": total,
            "actionable": actionable,
            "mapped": mapped,
            "remaining": rem,
            "reviewed_unlinked": rev_unlinked,
            "duplicate": dup,
            "not_lexical": nonlex,
            "mapped_pct": round(_pct(mapped, actionable), 2),
            "reviewed_pct": round(_pct(reviewed, actionable), 2),
        })

    # 5. Pipeline queues (dossiers remaining, legacy audit, unmatched minting)
    sense_dossiers_total, sense_dossiers_freq = conn.execute(
        """SELECT COUNT(*), SUM(CASE WHEN f > 0 THEN 1 ELSE 0 END)
           FROM (
               SELECT lang, canonical_lemma, MAX(freq) AS f
               FROM dict_sense_ledger
               WHERE status='unmapped' AND unit_kind='sense' AND canonical_lemma != ''
               GROUP BY lang, canonical_lemma
           )"""
    ).fetchone()
    mwe_dossiers_total = conn.execute(
        """SELECT COUNT(*) FROM (
               SELECT 1 FROM dict_sense_ledger
               WHERE status='unmapped' AND unit_kind='mwe' AND canonical_lemma != ''
               GROUP BY lang, canonical_lemma
           )"""
    ).fetchone()[0]

    legacy_remaining_senses = conn.execute(
        """SELECT COUNT(*) FROM lewn_senses
           WHERE link_status='active' AND harness_version=?
             AND (confirmed_harness IS NULL OR confirmed_harness != ?)""",
        (LEGACY_VERSION, HARNESS_VERSION),
    ).fetchone()[0]
    legacy_remaining_dossiers = conn.execute(
        """SELECT COUNT(DISTINCT lang || ':' || lemma) FROM lewn_senses
           WHERE link_status='active' AND harness_version=?
             AND (confirmed_harness IS NULL OR confirmed_harness != ?)""",
        (LEGACY_VERSION, HARNESS_VERSION),
    ).fetchone()[0]
    legacy_confirmed = conn.execute(
        "SELECT COUNT(*) FROM lewn_senses WHERE link_status='active' AND harness_version=? AND confirmed_harness=?",
        (LEGACY_VERSION, HARNESS_VERSION),
    ).fetchone()[0]
    archived_cnt = conn.execute("SELECT COUNT(*) FROM archived_senses").fetchone()[0] if _table_exists(conn, "archived_senses") else 0

    unmatched_by_status = {}
    if _table_exists(conn, "unmatched_concepts"):
        unmatched_by_status = dict(
            conn.execute("SELECT status, COUNT(*) FROM unmatched_concepts GROUP BY status").fetchall()
        )
    lewn_by_adv = dict(
        conn.execute(
            "SELECT adversarial_status, COUNT(*) FROM lewn_synsets WHERE origin='new_le_concept' GROUP BY adversarial_status"
        ).fetchall()
    )

    # 6. Recorded v3 LLM token usage from review_decisions
    token_totals = {"calls": 0, "input": 0, "output": 0, "thinking": 0, "total": 0}
    if _table_exists(conn, "review_decisions"):
        for (uj,) in conn.execute("SELECT usage_json FROM review_decisions WHERE usage_json IS NOT NULL").fetchall():
            try:
                u = json.loads(uj)
            except json.JSONDecodeError:
                continue
            token_totals["calls"] += 1
            token_totals["input"] += int(u.get("input_tokens") or 0)
            token_totals["output"] += int(u.get("output_tokens") or 0)
            token_totals["thinking"] += int(u.get("thinking_tokens") or 0)
            token_totals["total"] += int(u.get("total_tokens") or 0)

    conn.close()

    tot_actionable = tot_mapped + tot_rem + tot_rev_unlinked
    return {
        "db_path": str(db_path),
        "overview": {
            "active_senses": active_senses,
            "distinct_lemmas": distinct_lemmas,
            "mapped_estwn_synsets": mapped_estwn_synsets,
            "mapped_lewn_synsets": mapped_lewn_synsets,
            "verified_by": verified_by,
        },
        "wordnet_coverage": {
            "estwn_mapped": mapped_estwn_synsets,
            "estwn_total": estwn_total,
            "estwn_pct": round(_pct(mapped_estwn_synsets, estwn_total), 2),
            "estwn_by_pos": estwn_by_pos,
            "estwn_ili_mapped": estwn_ili_mapped,
            "estwn_ili_total": estwn_ili_total,
            "estwn_ili_pct": round(_pct(estwn_ili_mapped, estwn_ili_total), 2),
            "pwn_ili_mapped": pwn_ili_mapped,
            "pwn_ili_total": pwn_ili_total,
            "pwn_ili_pct": round(_pct(pwn_ili_mapped, pwn_ili_total), 2),
        },
        "varieties": varieties,
        "dictionaries": dictionaries,
        "ledger_totals": {
            "actionable": tot_actionable,
            "mapped": tot_mapped,
            "remaining": tot_rem,
            "reviewed_unlinked": tot_rev_unlinked,
            "duplicate": tot_dup,
            "not_lexical": tot_nonlex,
            "mapped_pct": round(_pct(tot_mapped, tot_actionable), 2),
            "reviewed_pct": round(_pct(tot_mapped + tot_rev_unlinked, tot_actionable), 2),
        },
        "queues": {
            "pass1_sense_dossiers": sense_dossiers_total or 0,
            "pass1_sense_dossiers_freq_gt_0": sense_dossiers_freq or 0,
            "pass2_mwe_dossiers": mwe_dossiers_total or 0,
            "legacy_remaining_senses": legacy_remaining_senses,
            "legacy_remaining_dossiers": legacy_remaining_dossiers,
            "legacy_confirmed_senses": legacy_confirmed,
            "archived_senses": archived_cnt,
            "unmatched_concepts": unmatched_by_status,
            "new_le_concepts": lewn_by_adv,
        },
        "v3_tokens": token_totals,
    }


def format_report(stats: dict) -> str:
    ov = stats["overview"]
    wc = stats["wordnet_coverage"]
    lt = stats["ledger_totals"]
    q = stats["queues"]
    tok = stats["v3_tokens"]

    lines: list[str] = []
    lines.append(f"═══ LE-WordNet Progress ({stats['db_path']}) ═══")
    vby_str = ", ".join(f"{k}: {v:,}" for k, v in ov["verified_by"].items())
    lines.append(
        f"Active senses: {ov['active_senses']:,}  |  Distinct (lang,lemma): {ov['distinct_lemmas']:,}  |  "
        f"Synsets: {ov['mapped_estwn_synsets']:,} EstWN + {ov['mapped_lewn_synsets']:,} LE-new"
    )
    lines.append(f"Provenance:    {vby_str}")

    lines.append("\n── WordNet & ILI Coverage ──")
    lines.append(
        f"  EstWN synsets    {_bar(wc['estwn_pct'])}  {wc['estwn_pct']:6.2f}%  "
        f"({wc['estwn_mapped']:,} / {wc['estwn_total']:,})"
    )
    pos_parts = [f"{p['pos']}: {p['pct']:.1f}% ({p['mapped']:,}/{p['total']:,})" for p in wc["estwn_by_pos"]]
    lines.append(f"    by POS:        {'  |  '.join(pos_parts)}")
    lines.append(
        f"  EstWN ILIs       {_bar(wc['estwn_ili_pct'])}  {wc['estwn_ili_pct']:6.2f}%  "
        f"({wc['estwn_ili_mapped']:,} / {wc['estwn_ili_total']:,})"
    )
    if wc["pwn_ili_total"]:
        lines.append(
            f"  OEWN/PWN ILIs    {_bar(wc['pwn_ili_pct'])}  {wc['pwn_ili_pct']:6.2f}%  "
            f"({wc['pwn_ili_mapped']:,} / {wc['pwn_ili_total']:,})"
        )

    lines.append("\n── By Variety ──")
    lines.append(f"  {'Lang':<8} {'Senses':>8} {'Lemmas':>8} {'Synsets':>8}  {'Dict Mapped':>14}  {'Mapped%':>7}")
    for v in stats["varieties"]:
        lines.append(
            f"  {v['lang']:<8} {v['senses']:>8,} {v['lemmas']:>8,} {v['synsets']:>8,}  "
            f"{v['units_mapped']:>6,}/{v['units_actionable']:<7,} {v['mapped_pct']:>6.1f}%"
        )

    lines.append("\n── By Dictionary (Actionable = Total - Duplicates - Non-Lexical) ──")
    lines.append(
        f"  {'Dictionary':<34} {'Mapped':>7} {'Rem':>7} {'Skip':>6} {'Action':>7}  {'Map%':>6}  {'Done%':>6}  {'Bar'}"
    )
    for d in stats["dictionaries"]:
        name = d["source_slug"]
        if len(name) > 34:
            name = name[:31] + "..."
        lines.append(
            f"  {name:<34} {d['mapped']:>7,} {d['remaining']:>7,} {d['reviewed_unlinked']:>6,} "
            f"{d['actionable']:>7,}  {d['mapped_pct']:>5.1f}%  {d['reviewed_pct']:>5.1f}%  {_bar(d['mapped_pct'], 10)}"
        )
    lines.append(
        f"  {'TOTAL':<34} {lt['mapped']:>7,} {lt['remaining']:>7,} {lt['reviewed_unlinked']:>6,} "
        f"{lt['actionable']:>7,}  {lt['mapped_pct']:>5.1f}%  {lt['reviewed_pct']:>5.1f}%  {_bar(lt['mapped_pct'], 10)}"
    )
    lines.append(f"  (Excluded from actionable: {lt['duplicate']:,} duplicates, {lt['not_lexical']:,} non-lexical/UI)")

    lines.append("\n── Remaining Pipeline Queues ──")
    lines.append(
        f"  Pass 1 (sense):  {q['pass1_sense_dossiers']:,} dossiers remaining "
        f"({q['pass1_sense_dossiers_freq_gt_0']:,} with corpus freq > 0)"
    )
    lines.append(f"  Pass 2 (mwe):    {q['pass2_mwe_dossiers']:,} dossiers remaining")
    lines.append(
        f"  Legacy audit:    {q['legacy_remaining_dossiers']:,} dossiers ({q['legacy_remaining_senses']:,} senses) remaining  |  "
        f"{q['legacy_confirmed_senses']:,} confirmed, {q['archived_senses']:,} archived"
    )
    unm_str = ", ".join(f"{k}: {v}" for k, v in sorted(q["unmatched_concepts"].items())) or "0"
    new_str = ", ".join(f"{k}: {v}" for k, v in sorted(q["new_le_concepts"].items())) or "0"
    lines.append(f"  Minting queue:   unmatched_concepts ({unm_str})  |  lewn-* ({new_str})")
    if tok["calls"]:
        lines.append(
            f"  v3 LLM usage:    {tok['calls']:,} batches  |  {tok['total']:,} tokens "
            f"(in {tok['input']:,}, out {tok['output']:,}, think {tok['thinking']:,})"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("lewn.db"))
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of terminal tables")
    args = parser.parse_args()
    data = collect_stats(args.db)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(format_report(data))
