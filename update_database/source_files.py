"""
Shared storage for the newer sources (Structures, GEO, other funders' grants, EU trials):
parquet chunks in <base>/<name>_df/ and row-aligned binary embeddings in
<base>/<name>_embed/ (BAAI/bge-small-en-v1.5, "title. abstract", no query prefix,
np.packbits(emb > 0) -> 48 bytes), the layout of every other source.

sync_rows() brings the files in line with a frame of rows: new rows go into new chunks,
changed rows are rewritten in place (re-embedded only if title or abstract changed) and,
on request, rows that no longer exist are removed. Files are written to a temporary name
and renamed, parquet before .npy.
"""
import glob
import json
import os
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mss_env  # noqa: E402

MODEL_ID = "BAAI/bge-small-en-v1.5"
CHUNK_ROWS = 25_000
ROW_GROUP = 1000
TEXT_COLUMNS = ("title", "abstract")


def clean(text) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    text = re.sub(r"\s*</?(?:su[bp]|i|b|em|strong|u|p|br|span|italic|bold)\s*/?>\s*(?=[^\s\w(]|$)|</?(?:su[bp]|i|b|em|strong|u|span|italic|bold)\s*/?>",
                  "", str(text), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", re.sub(r"</?(?:p|br)\s*/?>", " ", text, flags=re.IGNORECASE)).strip()


def cache_dir(*parts) -> str:
    """Raw downloads live outside the data tree (which is synced to the search server)."""
    root = mss_env.setting("MSS_DOWNLOAD_CACHE", os.path.expanduser("~/.cache/mss"))
    return os.path.join(root, *parts)


def request(method: str, url: str, user_agent: str, attempts: int = 8, **kwargs) -> requests.Response:
    """HTTP with retries on 408/429/5xx and network errors; other 4xx raise at once."""
    kwargs.setdefault("timeout", 180)
    for attempt in range(1, attempts + 1):
        wait = min(300, 15 * attempt)
        try:
            r = requests.request(method, url, headers={"User-Agent": user_agent}, **kwargs)
            if r.status_code in (200, 204):
                return r
            if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                raise RuntimeError(f"HTTP {r.status_code} from {url}: {r.text[:300]}")
            why = f"HTTP {r.status_code}"
            if r.headers.get("Retry-After", "").isdigit():
                wait = int(r.headers["Retry-After"])
        except requests.RequestException as exc:
            why = exc.__class__.__name__
        print(f"  {why}; retry in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"{url} kept failing; try again later.")


def download(url: str, path: str, user_agent: str, connections: int = 4, piece: int = 32 << 20) -> str:
    """A large file in pieces over a few connections; continues where a stopped run ended."""
    for attempt in range(6):
        try:
            head = requests.head(url, timeout=60, headers={"User-Agent": user_agent}, allow_redirects=True)
            head.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(30 * (attempt + 1))
    stamp = {"modified": head.headers.get("Last-Modified"), "size": int(head.headers["Content-Length"])}

    def note(suffix):
        try:
            with open(path + suffix) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}

    def save(suffix, value):
        with open(path + suffix + ".tmp", "w") as f:
            json.dump(value, f)
        os.replace(path + suffix + ".tmp", path + suffix)

    if note(".json") == stamp and os.path.exists(path) and os.path.getsize(path) == stamp["size"]:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part, progress = path + ".part", note(".progress")
    if progress.get("stamp") != stamp or not os.path.exists(part):
        progress = {"stamp": stamp, "done": []}
        with open(part, "wb") as f:
            f.truncate(stamp["size"])
    lock = threading.Lock()
    todo = [k for k in range(0, stamp["size"], piece) if k not in set(progress["done"])]
    print(f"Downloading {os.path.basename(path)}: {len(todo) * piece / 1e6:,.0f} of {stamp['size'] / 1e6:,.0f} MB", flush=True)

    def one(start):
        end = min(start + piece, stamp["size"]) - 1
        for attempt in range(8):
            try:
                r = requests.get(url, timeout=120, headers={"User-Agent": user_agent, "Range": f"bytes={start}-{end}"})
                if r.status_code == 206 and len(r.content) == end - start + 1:
                    with lock:
                        with open(part, "r+b") as f:
                            f.seek(start)
                            f.write(r.content)
                        progress["done"].append(start)
                        save(".progress", progress)
                    return
            except requests.RequestException:
                pass
            time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"{url} kept failing; run again to continue.")

    with ThreadPoolExecutor(connections) as pool:
        list(pool.map(one, todo))
    os.replace(part, path)
    save(".json", stamp)
    os.remove(path + ".progress")
    return path


class Cache:
    """id -> raw JSON record (SQLite)."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, timeout=300)      # a reader may hold it for a while
        self.db.execute("CREATE TABLE IF NOT EXISTS entry (id TEXT PRIMARY KEY, json TEXT NOT NULL)")

    def ids(self) -> set:
        return {r[0] for r in self.db.execute("SELECT id FROM entry")}

    def put(self, records: dict):
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO entry VALUES (?, ?)",
                                [(k, json.dumps(v, separators=(",", ":"))) for k, v in records.items()])

    def drop(self, ids):
        with self.db:
            self.db.executemany("DELETE FROM entry WHERE id = ?", [(i,) for i in ids])

    def __iter__(self):
        for _, text in self.db.execute("SELECT id, json FROM entry ORDER BY id"):
            yield json.loads(text)


def read_state(base: str, name: str) -> dict:
    try:
        with open(os.path.join(base, f"{name}_coordination", "state.json")) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def write_state(base: str, name: str, state: dict):
    path = os.path.join(base, f"{name}_coordination", "state.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(state, f)
    os.replace(path + ".tmp", path)


_MODEL = None


def embed(df: pd.DataFrame) -> np.ndarray:
    global _MODEL
    if _MODEL is None:
        import torch
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.4)      # see fast_embed.py
        kwargs = {"dtype": torch.float16} if device == "cuda" else {}
        _MODEL = SentenceTransformer(MODEL_ID, device=device, model_kwargs=kwargs)
        _MODEL.max_seq_length = 512
        print(f"Embedding model on {device}", flush=True)
    texts = (df["title"].fillna("") + ". " + df["abstract"].fillna("")).tolist()
    emb = _MODEL.encode(texts, batch_size=512, normalize_embeddings=True, convert_to_numpy=True,
                        show_progress_bar=False)
    return np.packbits(emb > 0, axis=1)


def _write_parquet(df: pd.DataFrame, path: str):
    df.to_parquet(path + ".tmp", index=False, row_group_size=ROW_GROUP, compression="zstd")
    os.replace(path + ".tmp", path)


def _write_npy(arr: np.ndarray, path: str):
    np.save(path + ".tmp.npy", arr)
    os.replace(path + ".tmp.npy", path)


def _same(a, b) -> bool:
    return a == b or (pd.isna(a) and pd.isna(b))


def sync_rows(rows: pd.DataFrame, id_column: str, df_dir: str, emb_dir: str, prefix: str,
              remove_missing: bool = False, embed_fn=None) -> dict:
    """See the module docstring. Only files named <prefix>_* are read or changed, so
    several feeds can share one source folder. Returns counts."""
    embed_fn = embed_fn or embed
    os.makedirs(df_dir, exist_ok=True)
    os.makedirs(emb_dir, exist_ok=True)
    columns = list(rows.columns)
    rows = rows.drop_duplicates(id_column, keep="last")
    wanted = dict(zip(rows[id_column], rows.to_dict("records")))
    counts = {"new": 0, "updated": 0, "reembedded": 0, "removed": 0}
    paths = sorted(glob.glob(os.path.join(df_dir, f"{prefix}_*.parquet")))
    if remove_missing and paths:
        stored = sum(len(pd.read_parquet(p, columns=[id_column])) for p in paths)
        if len(wanted) < 0.8 * stored:
            raise RuntimeError(f"{prefix}: only {len(wanted):,} rows for {stored:,} stored; not removing that many.")

    for path in paths:
        df = pd.read_parquet(path).reindex(columns=columns)
        npy = os.path.join(emb_dir, os.path.basename(path)[:-8] + ".npy")
        records, text_changed, changed, keep = df.to_dict("records"), [], 0, []
        for i, old in enumerate(records):
            new = wanted.pop(old[id_column], None)
            keep.append(new is not None or not remove_missing)
            if new is None or all(_same(old[c], new[c]) for c in columns):
                continue
            if any(old[c] != new[c] for c in TEXT_COLUMNS):
                text_changed.append(i)
            records[i] = new
            changed += 1
        removed = len(keep) - sum(keep)
        if not changed and not removed:
            continue
        df = pd.DataFrame(records, columns=columns)
        bits = np.load(npy)
        if len(bits) != len(df):
            raise RuntimeError(f"{path}: {len(df):,} rows but {len(bits):,} embeddings")
        if text_changed:
            bits[text_changed] = embed_fn(df.iloc[text_changed])
        mask = np.array(keep)
        if removed and not mask.any():
            os.remove(npy)
            os.remove(path)
        else:
            _write_parquet(df[mask], path)
            if text_changed or removed:
                _write_npy(bits[mask], npy)
        counts["updated"] += changed
        counts["reembedded"] += len(text_changed)
        counts["removed"] += removed

    fresh = pd.DataFrame(list(wanted.values()), columns=columns)
    run_id = int(time.time())
    while glob.glob(os.path.join(df_dir, f"{prefix}_{run_id}_*")):       # never overwrite an earlier chunk
        run_id += 1
    for n, start in enumerate(range(0, len(fresh), CHUNK_ROWS)):
        part = fresh.iloc[start:start + CHUNK_ROWS].reset_index(drop=True)
        stem = f"{prefix}_{run_id}_chunk_{n}"
        bits = embed_fn(part)
        _write_parquet(part, os.path.join(df_dir, stem + ".parquet"))
        _write_npy(bits, os.path.join(emb_dir, stem + ".npy"))
        print(f"  wrote {stem}: {len(part):,} rows", flush=True)
    counts["new"] = len(fresh)
    return counts
