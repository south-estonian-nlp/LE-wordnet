#!/usr/bin/env python3
"""Project precomputed Estonian WordNet Voyage-4-Large embeddings to 2D UMAP coordinates.

Run with uv:
    uv run --with numpy --with scikit-learn --with umap-learn scripts/embed_project.py

Outputs `embeddings/estwn_umap_2d.json` which `scripts/export_viz.py` automatically picks up.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
import umap


def main() -> None:
    parser = argparse.ArgumentParser(description="Project EstWN embeddings to 2D UMAP")
    parser.add_argument("--embed-dir", default="embeddings", help="Directory with estwn_voyage4large.f32")
    parser.add_argument("--db", default="lewn.db", help="Path to lewn.db for labeling semantic regions")
    parser.add_argument("--out", default="embeddings/estwn_umap_2d.json", help="Output JSON path")
    parser.add_argument("--n-regions", type=int, default=26, help="Number of labeled semantic regions")
    args = parser.parse_args()

    embed_dir = Path(args.embed_dir)
    with open(embed_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    dim = int(meta["dim"])

    ids: list[str] = []
    with open(embed_dir / "estwn_ids.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            ids.append(json.loads(line)["synset_id"])
    n = len(ids)
    print(f"Loaded {n:,} synset IDs (dim={dim}). Memory-mapping embeddings...")

    X = np.memmap(embed_dir / "estwn_voyage4large.f32", dtype=np.float32, mode="r", shape=(n, dim))

    print("Running randomized PCA 2048 -> 50...")
    pca = PCA(n_components=50, svd_solver="randomized", random_state=42)
    X50 = pca.fit_transform(X)
    # L2 normalize for cosine UMAP
    norms = np.linalg.norm(X50, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X50 = (X50 / norms).astype(np.float32)

    print("Running UMAP 50 -> 2 (this takes ~30-60s on 92k points)...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=25,
        min_dist=0.12,
        metric="cosine",
        random_state=42,
        low_memory=True,
        verbose=True,
    )
    coords = reducer.fit_transform(X50)

    # Normalize to [0, 1]
    xmin, xmax = float(coords[:, 0].min()), float(coords[:, 0].max())
    ymin, ymax = float(coords[:, 1].min()), float(coords[:, 1].max())
    x_norm = (coords[:, 0] - xmin) / (xmax - xmin + 1e-9)
    y_norm = (coords[:, 1] - ymin) / (ymax - ymin + 1e-9)

    print(f"Clustering into {args.n_regions} semantic regions for map labels...")
    km = MiniBatchKMeans(n_clusters=args.n_regions, random_state=42, batch_size=4096, n_init=5)
    labels = km.fit_predict(np.column_stack([x_norm, y_norm]))

    # Label each cluster using most frequent domain_topic or hypernym lemma from lewn.db
    con = sqlite3.connect(args.db)
    cur = con.cursor()
    lemma_of: dict[str, str] = {}
    for sid, lem in cur.execute("SELECT synset_id, lemma FROM estwn_lemmas ORDER BY id"):
        if sid not in lemma_of:
            lemma_of[sid] = lem

    domain_of: dict[str, list[str]] = defaultdict(list)
    for src, tgt in cur.execute(
        "SELECT src_synset, target_synset FROM estwn_relations WHERE rel_type = 'domain_topic'"
    ):
        if tgt in lemma_of:
            domain_of[src].append(lemma_of[tgt])

    hyper_of: dict[str, list[str]] = defaultdict(list)
    for src, tgt in cur.execute(
        "SELECT src_synset, target_synset FROM estwn_relations WHERE rel_type = 'hypernym'"
    ):
        if tgt in lemma_of:
            hyper_of[src].append(lemma_of[tgt])

    GENERIC_STOP = {
        "olev", "miski", "asi", "objekt", "olend", "olevus", "sündmus", "fenomen",
        "tegevus", "protsess", "isik", "inimene", "sooritama", "tegema", "olema",
        "muutuma", "olemasolu", "nähtus", "abstraktsioon", "grupp", "hulk",
    }

    regions = []
    for k in range(args.n_regions):
        idxs = np.where(labels == k)[0]
        if len(idxs) == 0:
            continue
        cx = float(np.median(x_norm[idxs]))
        cy = float(np.median(y_norm[idxs]))
        dom_counts: Counter[str] = Counter()
        hyp_counts: Counter[str] = Counter()
        for idx in idxs:
            sid = ids[idx]
            for d in domain_of.get(sid, []):
                if d.lower() not in GENERIC_STOP:
                    dom_counts[d] += 1
            for h in hyper_of.get(sid, []):
                if h.lower() not in GENERIC_STOP:
                    hyp_counts[h] += 1

        top_terms = [w for w, _ in dom_counts.most_common(2)]
        if len(top_terms) < 2:
            for w, _ in hyp_counts.most_common(3):
                if w not in top_terms:
                    top_terms.append(w)
                if len(top_terms) >= 2:
                    break
        label = " / ".join(top_terms) if top_terms else f"Region {k + 1}"
        regions.append({
            "id": k,
            "label": label,
            "x": round(cx, 4),
            "y": round(cy, 4),
            "count": int(len(idxs)),
        })

    out = {
        "ids": ids,
        "x": [round(float(v), 4) for v in x_norm],
        "y": [round(float(v), 4) for v in y_norm],
        "regions": regions,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
