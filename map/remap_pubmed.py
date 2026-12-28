"""
Points the paper map at a new yearly PubMed release without building it again.

The map refers to its reference papers by file and row, and a new release changes both.
Each PubMed reference is looked up by PMID in the new release; its position on the map
stays, its code is refreshed, and papers that no longer exist are dropped. The result is
a new map version in --out, which goes live together with the new release.

    python map/remap_pubmed.py --release 27 --work DIR
"""
import argparse
import collections
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mss_env  # noqa: E402
from aux_index import AuxIndex  # noqa: E402
from identifiers import id_key, token_hash  # noqa: E402


def remap(map_dir, old_df, new_embed, index, out):
    """Writes the remapped copy of map_dir to out. Returns (PubMed references, still found)."""
    load = lambda n: np.load(os.path.join(map_dir, n))     # noqa: E731
    codes, xy, ref_file, ref_row = load("ref_codes.npy"), load("ref_xy.npy"), load("ref_file.npy"), load("ref_row.npy")
    with open(os.path.join(map_dir, "stems.json")) as f:
        stems = [tuple(s) for s in json.load(f)]
    keys = [s for s in stems if s[0] != "PubMed"] + [("PubMed", s) for s in index.stems]
    new_id = {s: i for i, s in enumerate(keys)}
    file2 = np.full(len(ref_file), -1, dtype=np.int32)
    row2 = ref_row.copy()
    is_pubmed = np.array([s[0] == "PubMed" for s in stems])[ref_file]
    for i, s in enumerate(stems):
        m = np.flatnonzero(ref_file == i)
        if s[0] != "PubMed":
            file2[m] = new_id[s]
            continue
        if not len(m):
            continue
        pmids = pq.read_table(os.path.join(old_df, s[1] + ".parquet"), columns=["pmid"])["pmid"].to_pylist()
        found, st, rw = index.paper_rows([token_hash(id_key("pmid", pmids[r])) for r in ref_row[m]])
        file2[m[found]] = [new_id[("PubMed", index.stems[int(k)])] for k in st[found]]
        row2[m[found]] = rw[found]
    by_file = collections.defaultdict(list)
    for j in np.flatnonzero(is_pubmed & (file2 >= 0)):
        by_file[int(file2[j])].append(j)
    for f, js in by_file.items():
        arr = np.load(os.path.join(new_embed, keys[f][1] + ".npy"), mmap_mode="r")
        codes[js] = arr[row2[js]]
    keep = file2 >= 0
    os.makedirs(out)
    for name in os.listdir(map_dir):              # tiles, preview, labels
        src = os.path.join(map_dir, name)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(out, name))
        elif not name.startswith(("ref_", "stems", "meta", "zzz_")):
            shutil.copy2(src, out)
    for name, arr in (("ref_codes", codes), ("ref_xy", xy), ("ref_file", file2), ("ref_row", row2)):
        np.save(os.path.join(out, name + ".npy"), np.ascontiguousarray(arr[keep]))
    with open(os.path.join(out, "stems.json"), "w") as f:
        json.dump(keys, f)
    with open(os.path.join(map_dir, "meta.json")) as f:
        meta = dict(json.load(f), version=os.path.basename(out), reference_papers=int(keep.sum()))
    for name in ("meta.json", "zzz_complete.json"):
        with open(os.path.join(out, name), "w") as f:
            json.dump(meta, f)
    return int(is_pubmed.sum()), int((is_pubmed & keep).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True)
    ap.add_argument("--work", required=True, help="the folder of pubmed_rebuild.py")
    a = ap.parse_args()
    root = mss_env.data_root()
    versions = sorted(glob.glob(os.path.join(root, "aux_index", "Map", "*", "zzz_complete.json")))
    index = AuxIndex(os.path.join(a.work, "aux_index"), "PubMed")
    if not versions or not index.refresh():
        sys.exit("The live map or the new exact-term index is missing.")
    out = os.path.join(a.work, "aux_index", "Map", time.strftime("%Y%m%d-%H%M%S"))
    total, found = remap(os.path.dirname(versions[-1]), os.path.join(root, mss_env.pubmed_dir("parquet_files")),
                         os.path.join(a.work, f"pubmed{a.release}_update_embed"), index, out)
    print(f"{found:,} of {total:,} PubMed reference papers found in the new release; map written to {out}")


if __name__ == "__main__":
    main()
