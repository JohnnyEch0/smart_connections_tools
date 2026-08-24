import json, re, numpy as np

DIM = 1024
AJSON   = ".smart-env/smart_sources/smart_sources.ajson"
SRC_VEC = ".smart-env/smart_sources/mf_vz8277"
BLK_VEC = ".smart-env/smart_blocks/mf_vz8277"

def load_ajson(path):
    """append-only: 'key': {...},  — last value per key wins."""
    objs = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip().rstrip(",")
        if not line or line == "#####":
            continue
        try:
            k, v = json.loads("{" + line + "}").popitem()
        except json.JSONDecodeError:
            continue
        objs[k] = v
    return objs

def fi(entry):
    try:
        return entry["embedding"]["default"]["mf_vz8277"]["file_i"]
    except (KeyError, TypeError):
        return None

data = load_ajson(AJSON)
src_map, blk_map = {}, {}        # file_i -> key

for k, src in data.items():
    path = src.get("path", k.split(":", 1)[-1])
    i = fi(src)
    if i is not None:
        src_map[i] = path
    for bkey, b in src.get("blocks_data", {}).items():
        if b.get("should_embed") and (j := fi(b)) is not None:
            blk_map[j] = b.get("key", path + bkey)

def dump(vec_path, idx_map, collection, out):
    raw = np.fromfile(vec_path, dtype="<f4").reshape(-1, DIM)
    with open(out, "w", encoding="utf-8") as f:
        for i in sorted(idx_map):
            v = raw[i]
            f.write(json.dumps({
                "collection": collection,
                "key": idx_map[i],
                "file_i": i,
                "embedding": v.round(6).tolist(),
            }) + "\n")
    return raw

s = dump(SRC_VEC, src_map, "sources", "sources.jsonl")
b = dump(BLK_VEC, blk_map, "blocks",  "blocks.jsonl")
np.save("sources.npy", s[sorted(src_map)])   # 169×1024
np.save("blocks.npy",  b[sorted(blk_map)])    # 427×1024

# sanity: mxbai is L2-normalized → used rows ~1.0
print("sources used:", len(src_map), "/", s.shape[0])
print("blocks  used:", len(blk_map), "/", b.shape[0])
print("src norm mean:", np.linalg.norm(s[sorted(src_map)], axis=1).mean())
print("blk norm mean:", np.linalg.norm(b[sorted(blk_map)], axis=1).mean())

