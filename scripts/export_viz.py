#!/usr/bin/env python3
"""Export lewn.db into compact static JSON files for the South Estonian WordNet Visualizer.

Outputs to `web/public/data/` (or `--out-dir`):
  - meta.json       : global stats, language list, root IDs, build timestamp
  - tree.json       : compact columnar/dict representation of the faithful EstWN hypernym tree
                      with pre-aggregated subtree counts per language & pipeline status
  - synsets.json    : lookup map of mapped + notable synset details (EstWN, EN ILI, SE senses)
  - search.json     : compact search index (lemma -> synset_ids) for fast client-side search
  - atlas.json      : (if 2D embedding coordinates exist) compact arrays for the 92k-point Semantic Atlas
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

sys.setrecursionlimit(20000)

SE_LANGS = ["vro", "mulgi", "seto", "tartu", "lutsi", "leivu", "kraasna"]
SE_LANG_INDEX = {lang: i for i, lang in enumerate(SE_LANGS)}

# Bitmask for compact per-synset language presence:
# bits 0..6 = SE_LANGS, bit 7 = English ILI, bit 8 = mapped status, bit 9 = gap/gap_prefiltered
BIT_EN = 1 << 7
BIT_MAPPED = 1 << 8
BIT_GAP = 1 << 9


def build_tree(cur: sqlite3.Cursor) -> tuple[dict, dict, dict, dict, dict, dict]:
    """Load EstWN synsets, lemmas, relations, ILI English, and LEWN senses."""
    print("Loading EstWN synsets...")
    synsets: dict[str, dict] = {}
    for sid, pos, ili, defn, status in cur.execute(
        "SELECT synset_id, pos, ili, definition, status FROM estwn_synsets"
    ):
        synsets[sid] = {
            "id": sid,
            "pos": pos,
            "ili": ili or "",
            "def_et": defn or "",
            "status": status or "pending",
        }

    print(f"Loaded {len(synsets):,} EstWN synsets. Loading lemmas...")
    estwn_lemmas: dict[str, list[str]] = defaultdict(list)
    for sid, lemma in cur.execute(
        "SELECT synset_id, lemma FROM estwn_lemmas ORDER BY id"
    ):
        if lemma not in estwn_lemmas[sid]:
            estwn_lemmas[sid].append(lemma)

    print("Loading English ILI mappings...")
    ili_en: dict[str, tuple[str, str]] = {}
    for ili, en_lemmas, en_def in cur.execute(
        "SELECT ili, en_lemmas, en_definition FROM ili_en"
    ):
        ili_en[ili] = (en_lemmas or "", en_def or "")

    print("Loading South Estonian senses...")
    # Map estwn_id -> list of senses
    lewn_by_estwn: dict[str, dict] = {}
    lewn_id_to_estwn: dict[str, str] = {}
    new_le_concepts: list[dict] = []
    for lsid, origin, estwn_id, ili, pos, def_et, def_en, status in cur.execute(
        """SELECT synset_id, origin, estwn_id, ili, pos, definition_et, definition_en, status
           FROM lewn_synsets WHERE adversarial_status IN ('n/a', 'survived')"""
    ):
        if estwn_id and estwn_id in synsets:
            lewn_id_to_estwn[lsid] = estwn_id
            lewn_by_estwn[estwn_id] = {
                "lewn_id": lsid,
                "ili": ili or "",
                "def_et": def_et or "",
                "def_en": def_en or "",
                "status": status or "draft",
                "senses": [],
            }
        elif origin == "new_le_concept":
            new_le_concepts.append({
                "lewn_id": lsid,
                "pos": pos,
                "def_et": def_et or "",
                "def_en": def_en or "",
                "senses": [],
            })

    new_le_map = {c["lewn_id"]: c for c in new_le_concepts}
    sense_columns = {column[1] for column in cur.execute("PRAGMA table_info(lewn_senses)")}
    model_column = "model" if "model" in sense_columns else "NULL"
    version_column = "harness_version" if "harness_version" in sense_columns else "NULL"
    active_filter = "WHERE link_status = 'active'" if "link_status" in sense_columns else ""
    for lsid, lang, lemma, match_type, conf, source, model, version in cur.execute(
        f"SELECT synset_id, lang, lemma, match_type, confidence, source_slug, {model_column}, {version_column} "
        f"FROM lewn_senses {active_filter} ORDER BY confidence DESC, id"
    ):
        sense = {
            "lang": lang,
            "lemma": lemma,
            "match": match_type or "",
            "conf": round(float(conf or 0.0), 2),
        }
        if source:
            sense["src"] = source
        if version:
            sense["harness_version"] = version
        if model:
            sense["model"] = model
        if lsid in lewn_id_to_estwn:
            lewn_by_estwn[lewn_id_to_estwn[lsid]]["senses"].append(sense)
        elif lsid in new_le_map:
            new_le_map[lsid]["senses"].append(sense)

    print("Loading hypernym/hyponym relations...")
    hyper: dict[str, list[str]] = defaultdict(list)
    hypo: dict[str, list[str]] = defaultdict(list)
    for src, rel, tgt in cur.execute(
        "SELECT src_synset, rel_type, target_synset FROM estwn_relations WHERE rel_type IN ('hypernym', 'hyponym')"
    ):
        if src in synsets and tgt in synsets and src != tgt:
            if rel == "hypernym":
                hyper[src].append(tgt)
            else:
                hypo[src].append(tgt)

    return synsets, estwn_lemmas, ili_en, lewn_by_estwn, new_le_concepts, hyper, hypo


def main() -> None:
    parser = argparse.ArgumentParser(description="Export lewn.db for the interactive visualizer")
    parser.add_argument("--db", default="lewn.db", help="Path to lewn.db")
    parser.add_argument("--out-dir", default="web/public/data", help="Output directory")
    parser.add_argument(
        "--coords",
        default="embeddings/estwn_umap_2d.json",
        help="Optional precomputed 2D UMAP coordinates JSON",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(args.db)
    cur = con.cursor()

    synsets, estwn_lemmas, ili_en, lewn_by_estwn, new_le_concepts, hyper, hypo = build_tree(cur)

    # Build a faithful spanning tree over the EstWN hypernym DAG:
    # 1. Roots = synsets with no hypernym that have at least one hyponym.
    # 2. BFS from roots assigns each reachable synset a single primary parent
    #    (preserving shortest depth from root, faithful to WordNet taxonomy).
    # 3. Remaining isolated nodes (mostly adjectives & adverbs) are grouped under
    #    clean POS buckets so every single EstWN synset is represented on the map.
    roots = sorted(
        [sid for sid in synsets if sid not in hyper and sid in hypo]
    )
    visited = set(roots)
    children: dict[str, list[str]] = defaultdict(list)
    parent: dict[str, str] = {}

    q = deque(roots)
    while q:
        u = q.popleft()
        for v in hypo.get(u, []):
            if v not in visited:
                visited.add(v)
                children[u].append(v)
                parent[v] = u
                q.append(v)

    # Any cycle-only or unreached nodes (rare) + isolated nodes
    unreached = [sid for sid in synsets if sid not in visited]
    isolated_by_pos: dict[str, list[str]] = defaultdict(list)
    for sid in unreached:
        isolated_by_pos[synsets[sid]["pos"]].append(sid)

    # Create a clean top-level virtual root "__WORLD__"
    # Group the small roots (< 200 nodes) by POS so the top-level Voronoi map
    # has crisp, readable "continents" instead of 100 tiny slivers!
    # First compute raw subtree sizes for real roots.
    raw_size: dict[str, int] = {}

    def calc_raw_size(u: str) -> int:
        s = 1
        for c in children.get(u, []):
            s += calc_raw_size(c)
        raw_size[u] = s
        return s

    for r in roots:
        calc_raw_size(r)

    WORLD_ID = "__WORLD__"
    POS_GROUP_LABELS = {
        "n": ("__OTHER_N__", "Muud nimisõnad (Other Nouns)", "n"),
        "v": ("__OTHER_V__", "Muud tegusõnad (Other Verbs)", "v"),
        "a": ("__ADJ__", "Omadussõnad (Adjectives)", "a"),
        "b": ("__ADV__", "Määrsõnad (Adverbs)", "b"),
    }

    virtual_nodes: dict[str, dict] = {
        WORLD_ID: {
            "id": WORLD_ID,
            "label": "Eesti & Lõuna-Eesti WordNet",
            "label_en": "Estonian & South Estonian WordNet",
            "pos": "root",
            "virtual": True,
        }
    }
    for pos, (vid, vlabel, vpos) in POS_GROUP_LABELS.items():
        virtual_nodes[vid] = {
            "id": vid,
            "label": vlabel,
            "label_en": vlabel.split("(")[1].rstrip(")") if "(" in vlabel else vlabel,
            "pos": vpos,
            "virtual": True,
        }

    # Attach major roots directly to WORLD_ID, smaller roots & isolated nodes to their POS bucket
    MAJOR_ROOT_MIN_SIZE = 200
    children[WORLD_ID] = []
    for r in sorted(roots, key=lambda x: -raw_size[x]):
        pos = synsets[r]["pos"]
        if raw_size[r] >= MAJOR_ROOT_MIN_SIZE:
            children[WORLD_ID].append(r)
            parent[r] = WORLD_ID
        else:
            vid = POS_GROUP_LABELS.get(pos, POS_GROUP_LABELS["n"])[0]
            children[vid].append(r)
            parent[r] = vid

    for pos, sids in isolated_by_pos.items():
        vid = POS_GROUP_LABELS.get(pos, POS_GROUP_LABELS["n"])[0]
        for sid in sids:
            children[vid].append(sid)
            parent[sid] = vid

    for pos, (vid, _, _) in POS_GROUP_LABELS.items():
        if children.get(vid):
            children[WORLD_ID].append(vid)
            parent[vid] = WORLD_ID

    # Compute per-synset language bitmask & subtree aggregated counts
    print("Aggregating per-language coverage across the tree...")
    node_mask: dict[str, int] = {}
    for sid, sdata in synsets.items():
        m = 0
        lewn = lewn_by_estwn.get(sid)
        ili = (lewn["ili"] if lewn and lewn["ili"] else sdata["ili"]) or ""
        if ili and ili in ili_en:
            m |= BIT_EN
        if lewn and lewn["senses"]:
            m |= BIT_MAPPED
            for sense in lewn["senses"]:
                idx = SE_LANG_INDEX.get(sense["lang"])
                if idx is not None:
                    m |= 1 << idx
        if sdata["status"] in ("gap", "gap_prefiltered"):
            m |= BIT_GAP
        node_mask[sid] = m

    # Subtree aggregation:
    # stats[u] = [total_synsets, en_count, any_se_count, vro, mulgi, seto, tartu, lutsi, leivu, kraasna, gap_count]
    STAT_LEN = 3 + len(SE_LANGS) + 1
    tree_stats: dict[str, list[int]] = {}

    def aggregate(u: str) -> list[int]:
        acc = [0] * STAT_LEN
        if u in synsets:
            m = node_mask[u]
            acc[0] = 1
            if m & BIT_EN:
                acc[1] = 1
            if m & BIT_MAPPED:
                acc[2] = 1
            for i in range(len(SE_LANGS)):
                if m & (1 << i):
                    acc[3 + i] = 1
            if m & BIT_GAP:
                acc[3 + len(SE_LANGS)] = 1
        for c in children.get(u, []):
            cs = aggregate(c)
            for k in range(STAT_LEN):
                acc[k] += cs[k]
        tree_stats[u] = acc
        return acc

    world_stats = aggregate(WORLD_ID)
    print(f"World total: {world_stats[0]:,} synsets, {world_stats[1]:,} EN ILI, {world_stats[2]:,} any SE mapped")

    # Sort children of every node by subtree size descending for deterministic, clean layouts
    for u in list(children.keys()):
        children[u].sort(key=lambda c: (-tree_stats[c][0], c))

    # Build compact node table for tree.json:
    # To keep tree.json super fast to parse (< 15MB), store:
    # - nodes: { id: [label_et, label_en, pos, parent_id, children_ids, stats_array, mask] }
    # Wait: storing 92k nodes with empty children arrays and 11-element stats arrays would be ~20MB.
    # For leaves (which have no children and size=1), we don't need to repeat the 11-int stats array
    # because `mask` ALREADY encodes all 11 flags in a single integer!
    # That cuts tree.json size by ~65% (~6-7 MB, parses in < 80ms in browser!).
    print("Serializing compact tree.json...")
    nodes_out: dict[str, list] = {}

    def get_short_label(sid: str) -> tuple[str, str]:
        if sid in virtual_nodes:
            v = virtual_nodes[sid]
            return v["label"], v["label_en"]
        lems = estwn_lemmas.get(sid, [])
        et_label = ", ".join(lems[:2]) if lems else sid
        lewn = lewn_by_estwn.get(sid)
        ili = (lewn["ili"] if lewn and lewn["ili"] else synsets[sid]["ili"]) or ""
        en_label = ""
        if ili and ili in ili_en:
            en_lems = ili_en[ili][0]
            en_label = ", ".join([x.strip() for x in en_lems.split(",")[:2]]) if en_lems else ""
        return et_label, en_label

    # Format:
    # Internal node (has children): [et_label, en_label, pos, parent_id, mask, children_list, stats_list]
    # Leaf node (no children):      [et_label, en_label, pos, parent_id, mask]
    all_node_ids = [WORLD_ID] + [v for v in virtual_nodes if v != WORLD_ID and children.get(v)] + list(synsets.keys())
    for nid in all_node_ids:
        et_lbl, en_lbl = get_short_label(nid)
        pos = virtual_nodes[nid]["pos"] if nid in virtual_nodes else synsets[nid]["pos"]
        par = parent.get(nid, "")
        m = node_mask.get(nid, 0)
        ch = children.get(nid)
        if ch:
            nodes_out[nid] = [et_lbl, en_lbl, pos, par, m, ch, tree_stats[nid]]
        else:
            nodes_out[nid] = [et_lbl, en_lbl, pos, par, m]

    with open(out_dir / "tree.json", "w", encoding="utf-8") as f:
        json.dump(nodes_out, f, ensure_ascii=False, separators=(",", ":"))

    # Build synset details for mapped synsets + all internal nodes (or all synsets that have definitions)
    # Actually let's export `details.json` with all mapped synsets + definitions,
    # and keep it compact: { sid: { l: [...et lemmas], d: def_et, ili, en_l, en_d, st, se: [...] } }
    print("Serializing mapped_details.json...")
    mapped_details: dict[str, dict] = {}
    for sid, lewn in lewn_by_estwn.items():
        sdata = synsets[sid]
        ili = lewn["ili"] or sdata["ili"]
        en_l, en_d = ili_en.get(ili, ("", "")) if ili else ("", "")
        mapped_details[sid] = {
            "et": estwn_lemmas.get(sid, []),
            "def_et": lewn["def_et"] or sdata["def_et"],
            "ili": ili,
            "en": en_l,
            "def_en": lewn["def_en"] or en_d,
            "status": sdata["status"],
            "se": lewn["senses"],
        }

    for concept in new_le_concepts:
        if concept["senses"]:
            mapped_details[concept["lewn_id"]] = {
                "et": [],
                "def_et": concept["def_et"],
                "ili": "",
                "en": "",
                "def_en": concept["def_en"],
                "status": "new_le_concept",
                "se": concept["senses"],
            }

    with open(out_dir / "mapped_details.json", "w", encoding="utf-8") as f:
        json.dump(mapped_details, f, ensure_ascii=False, separators=(",", ":"))

    # Also build a lightweight search index for SE lemmas + EstWN primary lemmas + EN primary lemmas
    # Wait: the browser already has `tree.json` with et_label and en_label for all 92k synsets!
    # So we only need `se_search.json` mapping SE lemmas -> [synset_id, lang, lemma]
    # so searching any South Estonian word (Võru, Mulgi, Seto, etc.) is instant!
    print("Serializing se_search.json...")
    se_search: list[list[str]] = []
    for sid, lewn in lewn_by_estwn.items():
        for sense in lewn["senses"]:
            se_search.append([sense["lemma"], sense["lang"], sid])
    for concept in new_le_concepts:
        for sense in concept["senses"]:
            se_search.append([sense["lemma"], sense["lang"], concept["lewn_id"]])
    with open(out_dir / "se_search.json", "w", encoding="utf-8") as f:
        json.dump(se_search, f, ensure_ascii=False, separators=(",", ":"))

    # Export semantic relations for the interactive Concept Graph view
    # (excluding primary hypernym/hyponym already in tree.json, keeping secondary hypernyms + rich lexical relations)
    print("Serializing relations.json for Concept Graph...")
    KEEP_RELS = {
        "similar": "sim",
        "also": "also",
        "antonym": "ant",
        "domain_topic": "dom",
        "has_domain_topic": "hdom",
        "mero_part": "mero",
        "meronym": "mero",
        "mero_substance": "mero",
        "holo_part": "holo",
        "holonym": "holo",
        "holo_substance": "holo",
        "causes": "caus",
        "is_caused_by": "causby",
        "involved_agent": "agnt",
        "agent": "agnt",
        "role": "role",
        "involved": "inv",
        "state_of": "state",
        "be_in_state": "state",
    }
    extra_rels: dict[str, list[list[str]]] = defaultdict(list)
    seen_rel: set[tuple[str, str, str]] = set()
    for src, rel, tgt in cur.execute(
        "SELECT src_synset, rel_type, target_synset FROM estwn_relations"
    ):
        if src not in synsets or tgt not in synsets or src == tgt:
            continue
        code = KEEP_RELS.get(rel)
        if code is None:
            # Also capture secondary hypernyms (multi-inheritance)
            if rel == "hypernym" and parent.get(src) != tgt:
                code = "hyp2"
            else:
                continue
        key = (src, code, tgt)
        if key not in seen_rel:
            seen_rel.add(key)
            if len(extra_rels[src]) < 40:
                extra_rels[src].append([code, tgt])

    with open(out_dir / "relations.json", "w", encoding="utf-8") as f:
        json.dump(extra_rels, f, ensure_ascii=False, separators=(",", ":"))

    # Check if 2D UMAP coordinates exist and export atlas.json
    coords_path = Path(args.coords)
    has_atlas = False
    if coords_path.exists():
        print(f"Found 2D embedding coordinates at {coords_path}, building atlas.json...")
        with open(coords_path, "r", encoding="utf-8") as f:
            coords_data = json.load(f)
        # coords_data: { "ids": [...], "x": [...], "y": [...], "clusters": [...] }
        ids = coords_data["ids"]
        xs = coords_data["x"]
        ys = coords_data["y"]
        # Attach compact mask & top-level continent index for each point
        # Find top-level continent (child of WORLD_ID) for every node
        continent_of: dict[str, int] = {}
        world_children = children[WORLD_ID]
        for ci, root_child in enumerate(world_children):
            stack = [root_child]
            while stack:
                curr = stack.pop()
                continent_of[curr] = ci
                stack.extend(children.get(curr, []))

        masks = [node_mask.get(sid, 0) for sid in ids]
        conts = [continent_of.get(sid, 0) for sid in ids]
        atlas_out = {
            "ids": ids,
            "x": xs,
            "y": ys,
            "m": masks,
            "c": conts,
            "continents": [
                {
                    "id": rc,
                    "label": get_short_label(rc)[0],
                    "en": get_short_label(rc)[1],
                    "pos": virtual_nodes[rc]["pos"] if rc in virtual_nodes else synsets[rc]["pos"],
                }
                for rc in world_children
            ],
            "regions": coords_data.get("regions", []),
        }
        with open(out_dir / "atlas.json", "w", encoding="utf-8") as f:
            json.dump(atlas_out, f, ensure_ascii=False, separators=(",", ":"))
        has_atlas = True
    else:
        print(f"No 2D coordinates found at {coords_path} yet (skipping atlas.json).")

    # Export meta.json
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "world_id": WORLD_ID,
        "langs": SE_LANGS,
        "stats": {
            "total": world_stats[0],
            "en": world_stats[1],
            "any_se": world_stats[2],
            "by_lang": {lang: world_stats[3 + i] for i, lang in enumerate(SE_LANGS)},
            "gap": world_stats[3 + len(SE_LANGS)],
        },
        "has_atlas": has_atlas,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("Done! Exported files:")
    for p in sorted(out_dir.glob("*.json")):
        print(f"  {p.name}: {p.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
