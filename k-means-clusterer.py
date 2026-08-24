#!/usr/bin/env python3
"""
K-means cluster Smart Connections source embeddings across two vector files.

Reads directly from ./.smart-env (relative to CWD):
  - source metadata + key->{file,file_i,read_hash} from
    .smart-env/smart_sources/*.ajson
  - Float32 vectors from .smart-env/embeddings/<fingerprint>

Per-file embeddings may live in EITHER accepted vector file; each source uses
the most recent valid ref (file accepted, read_hash matches, vector present).

Usage:
    python main.py <k>
    python main.py <k> --files mf_ccarbz mf_4inmye
    python main.py <k> --env .smart-env --seed 42
"""

import argparse
import glob
import json
import os
import re
import struct
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples

DEFAULT_EMBEDDING_TYPE = "default"
EMBEDDINGS_SUBDIR = "smart_sources"          # fixed per plugin layout
SOURCES_SUBDIR = "smart_sources"
DEFAULT_DIMS=1024

# ---------------------------------------------------------------------------
# SWAPPABLE FUNCTIONS
# ---------------------------------------------------------------------------

def read_vector_binary(path):
    """SWAPPABLE: read a Float32 blob -> 1D np.float32. Swap for other source."""
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) % 4 != 0:
        raise ValueError(f"{path}: byte length {len(buf)} not divisible by 4")
    n = len(buf) // 4
    return np.array(struct.unpack(f"<{n}f", buf), dtype=np.float32)


def cluster_algo(matrix, k, seed=42):
    """SWAPPABLE: clustering. Vectors already L2-normalized (cosine~euclidean)."""
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(matrix)
    return labels, km.cluster_centers_


# ---------------------------------------------------------------------------
# AJSON PARSING (last-value-wins, null = tombstone)
# ---------------------------------------------------------------------------

def parse_ajson_files(sources_dir, collection_key="smart_sources"):
    base = os.path.join(sources_dir, f"{collection_key}.ajson")
    numbered = sorted(
        glob.glob(os.path.join(sources_dir, f"{collection_key}_*.ajson")),
        key=lambda p: int(re.search(r"_(\d+)\.ajson$", p).group(1)),
    )
    files = ([base] if os.path.exists(base) else []) + numbered
    if not files:
        raise FileNotFoundError(f"No .ajson shards in {sources_dir}")

    latest = {}
    prefix = f"{collection_key}:"
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        for line in raw.splitlines():
            line = line.strip().rstrip(",")
            if not line:
                continue
            try:
                obj = json.loads("{" + line + "}")
            except json.JSONDecodeError:
                continue
            for full_key, value in obj.items():
                if not full_key.startswith(prefix):
                    continue
                latest[full_key[len(prefix):]] = value  # last wins; null overwrites

    return {k: v for k, v in latest.items() if v is not None}


# ---------------------------------------------------------------------------
# EMBEDDING REF EXTRACTION (multi-fingerprint aware)
# ---------------------------------------------------------------------------

def get_embedding_refs(data, etype=DEFAULT_EMBEDDING_TYPE):
    """Return {fingerprint: ref} for a source. Handles legacy single-ref form."""
    emb = (data.get("embedding") or {}).get(etype)
    if not emb:
        return {}
    if isinstance(emb, dict) and "file" in emb:          # legacy single ref
        fp = emb.get("model_fingerprint") or emb.get("file")
        return {fp: emb}
    return {fp: ref for fp, ref in emb.items()
            if isinstance(ref, dict) and ref.get("file")}


def auto_pick_fingerprints(sources, n=2):
    """Pick the n fingerprints referenced by the most sources."""
    counter = Counter()
    for data in sources.values():
        for fp in get_embedding_refs(data):
            counter[fp] += 1
    if not counter:
        raise RuntimeError("No embedding refs found in any source.")
    picked = [fp for fp, _ in counter.most_common(n)]
    for fp in picked:
        print(f"Auto-picked fingerprint: {fp} ({counter[fp]} sources)")
    return picked


def choose_ref(data, accepted_files, etype=DEFAULT_EMBEDDING_TYPE):
    """
    Pick the best ref for a source among accepted vector files.
    Criteria: file in accepted set, read_hash == last_read.hash, newest `at`.
    Returns (fingerprint, ref) or (None, None).
    """
    read_hash = (data.get("last_read") or {}).get("hash")
    best = (None, None)
    best_at = -1
    for fp, ref in get_embedding_refs(data, etype).items():
        if ref.get("file") not in accepted_files:
            continue
        if read_hash is not None and ref.get("read_hash") != read_hash:
            continue
        at = ref.get("at", 0) or 0
        if at > best_at:
            best_at = at
            best = (fp, ref)
    return best


# ---------------------------------------------------------------------------
# VECTOR FILE LOADING
# ---------------------------------------------------------------------------
def load_vector_file(path, dims):
    """Load binary Float32 file; reshape by known dims. Rows = len/dims."""
    if not os.path.exists(path):
        print(f"WARN: vector file missing: {path}")
        return None, None
    flat = read_vector_binary(path)
    if not dims or dims <= 0:
        raise ValueError("dims must be positive")
    if len(flat) % dims != 0:
        raise ValueError(
            f"{path}: length {len(flat)} not divisible by dims {dims}. "
            f"Wrong --dims? (768 for DenseOn)"
        )
    row_count = len(flat) // dims
    return flat.reshape(row_count, dims), dims



# ---------------------------------------------------------------------------
# BUILD MATRIX ACROSS TWO FILES
# ---------------------------------------------------------------------------

def build_matrix(sources, accepted_files, embeddings_dir, dims):
    chosen = {}
    for key, data in sources.items():
        fp, ref = choose_ref(data, accepted_files)
        if not ref:
            continue
        fi = ref.get("file_i")
        if not isinstance(fi, int) or fi < 0:
            continue
        chosen[key] = (fp, ref)

    if not chosen:
        raise RuntimeError(f"No sources reference accepted files {accepted_files}")

    mats, dims_by_file = {}, {}
    for f in accepted_files:
        path = os.path.join(embeddings_dir, f)
        mat, d = load_vector_file(path, dims)
        if mat is not None:
            mats[f], dims_by_file[f] = mat, d
            print(f"Loaded {f}: {mat.shape[0]} rows x {d} dims")

    if not dims_by_file:
        raise RuntimeError("No usable vector files loaded.")

    target_dims = dims  # fixed
    keys, vecs, meta = [], [], []
    skipped_missing = skipped_zero = skipped_oob = 0
    for key, (fp, ref) in chosen.items():
        f = ref["file"]
        if f not in mats:
            skipped_missing += 1
            continue
        fi = ref["file_i"]
        if fi >= mats[f].shape[0]:
            skipped_oob += 1
            continue
        v = mats[f][fi]
        if not np.any(v):
            skipped_zero += 1
            continue
        keys.append(key)
        vecs.append(v)
        meta.append({"file": f, "file_i": fi, "read_hash": ref.get("read_hash")})

    if not keys:
        raise RuntimeError("No usable vectors after filtering.")

    X = np.vstack(vecs).astype(np.float32)
    print(f"Usable vectors: {len(keys)} (dims={target_dims}) | "
          f"skipped: missing_file={skipped_missing} oob={skipped_oob} zero={skipped_zero}")
    return keys, X, meta, target_dims


def l2_normalize(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("k", type=int, help="number of clusters (fixed)")
    ap.add_argument("--env", default=".smart-env", help="path to .smart-env")
    ap.add_argument("--files", nargs="+", default=None,
                    help="accepted vector filenames (default: auto-pick top 2)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dims", type=int, default=DEFAULT_DIMS,
                    help="embedding dimensions (384 for bge/arctic/e5/granite, 768 for DenseOn)")
    args = ap.parse_args()

    sources_dir = os.path.join(args.env, SOURCES_SUBDIR)
    embeddings_dir = os.path.join(args.env, EMBEDDINGS_SUBDIR)

    sources = parse_ajson_files(sources_dir)
    print(f"Reconstructed {len(sources)} live sources")

    accepted = args.files or auto_pick_fingerprints(sources, n=2)
    print(f"Accepted vector files: {accepted}")

    keys, X, meta, dims = build_matrix(sources, accepted, embeddings_dir, args.dims)


    if args.k < 2 or args.k > len(keys):
        raise SystemExit(f"k must be in [2, {len(keys)}]")

    Xn = l2_normalize(X)
    labels, centroids = cluster_algo(Xn, args.k, seed=args.seed)
    centroids_n = l2_normalize(centroids)

    centroid_sim = np.array([
        float(np.dot(Xn[i], centroids_n[labels[i]])) for i in range(len(keys))
    ])
    sil = silhouette_samples(Xn, labels, metric="euclidean")

    write_report(keys, labels, centroid_sim, sil, meta, accepted, dims, args)


def write_report(keys, labels, centroid_sim, sil, meta, accepted, dims, args):
    now = datetime.now(timezone.utc)
    fname = f"k_means_{now.strftime('%y_%m_%d_%H-%M')}.md"

    k = args.k
    clusters = {c: [] for c in range(k)}
    for i in range(len(keys)):
        clusters[labels[i]].append(i)

    file_dist = Counter(m["file"] for m in meta)

    lines = []
    lines.append(f"# K-Means Clustering — {now.isoformat()}")
    lines.append("")
    lines.append(f"- **k:** {k}")
    lines.append(f"- **accepted vector files:** {', '.join(accepted)}")
    lines.append(f"- **dims:** {dims}")
    lines.append(f"- **nodes:** {len(keys)}")
    lines.append(f"- **vectors per file:** "
                 + ", ".join(f"{f}={file_dist[f]}" for f in accepted if file_dist[f]))
    lines.append(f"- **metric:** cosine (L2-normalized) KMeans")
    lines.append(f"- **fit shown:** centroid cosine similarity + silhouette")
    lines.append(f"- **mean silhouette:** {float(np.mean(sil)):.4f}")
    lines.append("")

    for c in range(k):
        idxs = clusters[c]
        if not idxs:
            lines.append(f"## Cluster {c} — (empty)\n")
            continue
        c_sil = float(np.mean([sil[i] for i in idxs]))
        c_sim = float(np.mean([centroid_sim[i] for i in idxs]))
        lines.append(
            f"## Cluster {c} — {len(idxs)} nodes "
            f"(avg sim {c_sim:.3f}, avg silhouette {c_sil:.3f})"
        )
        lines.append("")
        lines.append("| Node | File | Centroid Sim | Silhouette |")
        lines.append("|------|------|-------------:|-----------:|")
        for i in sorted(idxs, key=lambda j: centroid_sim[j], reverse=True):
            lines.append(
                f"| {keys[i]} | {meta[i]['file']} | "
                f"{centroid_sim[i]:.4f} | {sil[i]:.4f} |"
            )
        lines.append("")

    with open(fname, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {fname}")


if __name__ == "__main__":
    main()
