#!/usr/bin/env python3
"""
Builds a complete new yearly PubMed release next to the one in use.

NCBI replaces its baseline once a year (around the end of January) and re-issues every
record. The nightly update holds the new files back (pubmed_release.py); this script
downloads, parses and embeds all of them into a separate folder (--work, outside the
data root). Nothing that is live changes until `copy` and the switch of
MSS_PUBMED_RELEASE.

    python pubmed_rebuild.py check    --release 27 --work DIR   # is the baseline complete? enough disk?
    python pubmed_rebuild.py build    --release 27 --work DIR   # download, parse, embed, index, verify
    python pubmed_rebuild.py copy     --release 27 --work DIR   # verified files into the data root

Every step can be stopped and started again: finished files are kept, each file is
written under a temporary name and renamed. Running `build` again later adds the update
files that appeared meanwhile. --limit N handles only N files (a rehearsal; it cannot be copied).
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import pyarrow.parquet as pq
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import int8_codes as ic  # noqa: E402
import mss_env  # noqa: E402
from pubmed_release import release_of  # noqa: E402

FTP = "https://ftp.ncbi.nlm.nih.gov/pubmed/"
ROW_GROUP = 1000
NEEDED_GB = 60           # parquet, vectors and exact-term index, with some margin
MIN_PMIDS_FOUND = 0.98   # share of the live papers that must be in the new release
MIN_AGREEMENT = 0.95     # median share of equal sign bits, old against new vector of a paper


def log(msg):
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def number(name: str) -> int:
    return int(re.search(r"n(\d+)", name)[1])


def folders(work, release):
    p = os.path.join(work, f"pubmed{release}_")
    return {"df": p + "parquet_files", "embed": p + "update_embed", "int8": p + "update_embed_int8"}


# --- what NCBI offers -----------------------------------------------------------------

def get(url, **kw):
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=120, headers={"User-Agent": "ManuscriptSearch/2.0"}, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(5 * 2 ** attempt)


def listing(folder: str, release: str) -> list:
    names = set(re.findall(r'href="(pubmed\d+n\d+\.xml\.gz)"', get(FTP + folder).text))
    return sorted(n for n in names if release_of(n) == release)


def baseline_problem(baseline: list, readme: str, release: str) -> str:
    """'' if the baseline is completely published, else the reason to wait."""
    if not baseline:
        return f"NCBI does not offer a 20{release} baseline yet"
    if [number(n) for n in baseline] != list(range(1, len(baseline) + 1)):
        return f"the baseline has gaps ({len(baseline)} files, last {baseline[-1]}); NCBI is probably still uploading"
    m = re.search(rf"pubmed{release}n0001\.xml through pubmed{release}n(\d+)\.xml", readme)
    if not m:
        return f"NCBI's README does not describe the 20{release} baseline yet"
    if int(m[1]) != len(baseline):
        return f"NCBI's README announces {int(m[1])} baseline files, {len(baseline)} are there"
    return ""


def offered_files(release: str) -> list:
    """[(folder, name)] of the complete release; stops if it is not complete."""
    baseline = listing("baseline/", release)
    problem = baseline_problem(baseline, get(FTP + "baseline/README.txt").text, release)
    if problem:
        sys.exit(f"Not ready: {problem}.")
    updates = listing("updatefiles/", release)
    if [number(n) for n in updates] != list(range(len(baseline) + 1, len(baseline) + 1 + len(updates))):
        sys.exit("Not ready: the update files do not follow the baseline without gaps.")
    return [("baseline/", n) for n in baseline] + [("updatefiles/", n) for n in updates]


# --- download and parse ---------------------------------------------------------------

def fetch_and_parse(folder: str, name: str, out: str, release: str) -> tuple:
    """Downloads one file, checks its MD5 and writes its parquet. Returns (name, rows)."""
    os.environ["MSS_PUBMED_RELEASE"] = release       # decides how special characters are treated
    import pubmed_download_parquet as pdp
    gz = out + ".xml.gz.tmp"
    for attempt in range(4):
        want = re.search(r"[0-9a-f]{32}", get(FTP + folder + name + ".md5").text)[0]
        md5 = hashlib.md5()
        with get(FTP + folder + name, stream=True) as r, open(gz, "wb") as f:
            for block in r.iter_content(1 << 20):
                md5.update(block)
                f.write(block)
        if md5.hexdigest() == want:
            break
    else:
        raise RuntimeError(f"{name}: checksum does not match after 4 downloads")
    with gzip.open(gz) as f:
        df = pdp.efficient_process_xml_file(f)
    if df.empty:
        raise RuntimeError(f"{name}: no records could be read")
    tmp = out + ".tmp"
    pdp.save_optimized_parquet(df, tmp, row_group_size=ROW_GROUP)
    if pq.ParquetFile(tmp).metadata.num_rows != len(df):
        raise RuntimeError(f"{name}: parquet is incomplete")
    os.replace(tmp, out)
    os.remove(gz)
    return name, len(df)


def download(files, dirs, release, workers):
    os.makedirs(dirs["df"], exist_ok=True)
    out = {n: os.path.join(dirs["df"], n[:-len(".xml.gz")] + ".parquet") for _, n in files}
    todo = [(f, n) for f, n in files if not os.path.exists(out[n])]
    log(f"download and parse: {len(todo)} of {len(files)} files to do")
    t0, failed = time.time(), []
    with ProcessPoolExecutor(workers) as pool:
        jobs = {pool.submit(fetch_and_parse, f, n, out[n], release): n for f, n in todo}
        for k, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as exc:
                failed.append(jobs[job])
                log(f"PROBLEM: {jobs[job]}: {exc}")
            if k % 25 == 0 or k == len(todo):
                log(f"  {k}/{len(todo)} files, {(time.time() - t0) / k * (len(todo) - k) / 60:.0f} min left")
    if failed:
        sys.exit(f"{len(failed)} file(s) failed; run the same command again to retry them.")


# --- embed ----------------------------------------------------------------------------

def rows_of(path):
    return np.load(path, mmap_mode="r").shape[0] if os.path.exists(path) else -1


def save_npy(path, arr):
    with open(path + ".tmp", "wb") as f:
        np.save(f, arr)
    os.replace(path + ".tmp", path)


def embed(dirs):
    """Binary codes and int8 vectors of every parquet file, from one pass over the GPU."""
    from fast_embed import QUERY_PREFIX, FastEmbedder
    os.makedirs(dirs["embed"], exist_ok=True)
    os.makedirs(dirs["int8"], exist_ok=True)
    todo = []
    for p in sorted(glob.glob(os.path.join(dirs["df"], "*.parquet"))):
        stem = os.path.basename(p)[:-len(".parquet")]
        n = pq.ParquetFile(p).metadata.num_rows
        if not (rows_of(os.path.join(dirs["embed"], stem + ".npy")) == n
                == rows_of(os.path.join(dirs["int8"], stem + ".npy"))):
            todo.append((stem, p, n))
    total = sum(n for *_, n in todo)
    log(f"embed: {len(todo)} files, {total:,} records to do")
    if not todo:
        return

    def texts(path):
        t = pq.read_table(path, columns=["title", "abstract"]).to_pandas().fillna("").astype(str)
        return (QUERY_PREFIX + t["title"] + ". " + t["abstract"]).tolist()

    fe, t0, done = FastEmbedder(), time.time(), 0
    with ThreadPoolExecutor(1) as reader:
        ahead = reader.submit(texts, todo[0][1])
        for k, (stem, _, n) in enumerate(todo):
            batch = ahead.result()
            if k + 1 < len(todo):
                ahead = reader.submit(texts, todo[k + 1][1])
            emb = fe.encode(batch)
            save_npy(os.path.join(dirs["embed"], stem + ".npy"), ic.binary(emb))
            save_npy(os.path.join(dirs["int8"], stem + ".npy"), ic.quantize(emb))     # after the codes: must be newer
            done += n
            if k % 10 == 0 or k == len(todo) - 1:
                rate = done / (time.time() - t0)
                log(f"  {k + 1}/{len(todo)} {stem}: {done:,} records, {rate:,.0f}/s, "
                    f"{(total - done) / rate / 3600:.1f} h left")


# --- index and verify -----------------------------------------------------------------

def build_index(work, release, workers):
    env = dict(os.environ, MSS_PUBMED_RELEASE=release)
    subprocess.run([sys.executable, os.path.join(HERE, "build_aux_indexes.py"), "--sources", "PubMed",
                    "--base", work, "--workers", str(workers)], check=True, env=env)


def file_problems(dirs, names) -> list:
    """Files that are missing or whose text, codes and vectors have different lengths."""
    out = []
    for n in names:
        stem = n[:-len(".xml.gz")]
        p = os.path.join(dirs["df"], stem + ".parquet")
        rows = pq.ParquetFile(p).metadata.num_rows if os.path.exists(p) else None
        got = [rows_of(os.path.join(dirs[k], stem + ".npy")) for k in ("embed", "int8")]
        if rows is None or got != [rows, rows]:
            out.append(f"{stem}: parquet {rows}, codes {got[0]}, int8 {got[1]} rows")
    return out


def compare_with_live(work, dirs, live_root, live_release, n_files=8, per_file=3000) -> tuple:
    """(share of sampled live papers found in the new release, median sign agreement of their vectors)."""
    from aux_index import AuxIndex
    from identifiers import id_key, token_hash
    index = AuxIndex(os.path.join(work, "aux_index"), "PubMed")
    if not index.refresh():
        sys.exit("No exact-term index in the work folder; run the index step first.")
    live = folders(live_root, live_release)
    paths = sorted(glob.glob(os.path.join(live["df"], "*.parquet")))
    rng = np.random.default_rng(0)
    found_all, agreement = [], []
    for path in rng.choice(paths, min(n_files, len(paths)), replace=False):
        stem = os.path.basename(path)[:-len(".parquet")]
        pmids = pq.read_table(path, columns=["pmid"])["pmid"].to_pylist()
        pick = np.sort(rng.choice(len(pmids), min(per_file, len(pmids)), replace=False))
        old = np.load(os.path.join(live["embed"], stem + ".npy"), mmap_mode="r")[pick]
        found, stems, rows = index.paper_rows([token_hash(id_key("pmid", pmids[i])) for i in pick])
        found_all.append(found)
        for s in np.unique(stems[found]):
            m = found & (stems == s)
            new = np.load(os.path.join(dirs["embed"], index.stems[int(s)] + ".npy"), mmap_mode="r")[rows[m]]
            agreement.append(1 - np.unpackbits(old[m] ^ new, axis=1).mean(axis=1))
    return (float(np.concatenate(found_all).mean()),
            float(np.median(np.concatenate(agreement))) if agreement else 0.0)


def verify(work, dirs, files, release, limited):
    marker = os.path.join(work, "verified.json")
    if os.path.exists(marker):
        os.remove(marker)
    names = [n for _, n in files]
    problems = file_problems(dirs, names)
    rows = sum(max(0, rows_of(os.path.join(dirs["embed"], n[:-len(".xml.gz")] + ".npy"))) for n in names)
    share, agree = compare_with_live(work, dirs, mss_env.data_root(), mss_env.pubmed_release())
    log(f"verify: {len(names)} files, {rows:,} records; {share:.1%} of sampled live papers found, "
        f"median vector agreement {agree:.3f}")
    if agree < MIN_AGREEMENT:
        problems.append(f"vectors differ from the live ones (agreement {agree:.3f} < {MIN_AGREEMENT})")
    if share < MIN_PMIDS_FOUND and not limited:
        problems.append(f"only {share:.1%} of the live papers are in the new release")
    for p in problems[:20]:
        log(f"PROBLEM: {p}")
    if problems:
        sys.exit(f"Not verified: {len(problems)} problem(s).")
    if limited:
        log("Rehearsal finished without problems (not marked as verified).")
        return
    with open(marker, "w") as f:
        json.dump({"release": release, "files": names, "records": rows}, f)
    log("Verified.")


# --- copy into the data root ----------------------------------------------------------

def copy(work, dirs, release, root):
    """Vectors and parquet into the data root. The exact-term index stays behind: the server
    would load it at once, so it moves only during the switch."""
    if release == mss_env.pubmed_release():
        sys.exit(f"Release {release} is the one in use; nothing is copied over it.")
    try:
        with open(os.path.join(work, "verified.json")) as f:
            done = json.load(f)
    except OSError:
        sys.exit("The build is not verified; run build first.")
    if done["release"] != release or file_problems(dirs, done["files"]):
        sys.exit("The files changed since they were verified; run build again.")
    target = folders(root, release)
    stems = [n[:-len(".xml.gz")] for n in done["files"]]
    jobs = [(os.path.join(dirs[k], s + ext), os.path.join(target[k], s + ext))
            for k, ext in (("df", ".parquet"), ("embed", ".npy"), ("int8", ".npy")) for s in stems]
    jobs = [(a, b) for a, b in jobs if not (os.path.exists(b) and os.path.getsize(a) == os.path.getsize(b))]
    need = sum(os.path.getsize(a) for a, _ in jobs)
    os.makedirs(root, exist_ok=True)
    if shutil.disk_usage(root).free < need + 10e9:
        sys.exit(f"Not enough space in the data root: {need / 1e9:.0f} GB plus 10 GB reserve needed.")
    for d in target.values():
        os.makedirs(d, exist_ok=True)

    def one(job):
        a, b = job
        shutil.copy2(a, b + ".tmp")             # keeps the times: int8 must stay newer than the codes
        os.replace(b + ".tmp", b)

    log(f"copy: {len(jobs)} files, {need / 1e9:.1f} GB")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, jobs))
    bad = file_problems(target, done["files"])
    if bad:
        sys.exit(f"Copy is incomplete: {bad[:3]}")
    # The nightly embedding job must not go through all these files again.
    queue_dir = os.path.join(root, f"pubmed{release}_update_coordination")
    os.makedirs(queue_dir, exist_ok=True)
    queue = {"pending": [], "in_progress": {}, "failed": {},
             "completed": [os.path.join(target["df"], s + ".parquet") for s in stems]}
    with open(os.path.join(queue_dir, "task_queue.json.tmp"), "w") as f:
        json.dump(queue, f)
    os.replace(os.path.join(queue_dir, "task_queue.json.tmp"), os.path.join(queue_dir, "task_queue.json"))
    log("Copied. The release in use is still " + mss_env.pubmed_release() + ".")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["check", "download", "embed", "index", "verify", "build", "copy"])
    ap.add_argument("--release", required=True, help="two-digit year, e.g. 27")
    ap.add_argument("--work", required=True, help="folder for the new release, outside the data root")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads/parsers")
    ap.add_argument("--limit", type=int, help="rehearsal with N files spread over the release")
    a = ap.parse_args()
    if not re.fullmatch(r"\d\d", a.release):
        ap.error("--release must be two digits")
    work, root = os.path.realpath(a.work), os.path.realpath(mss_env.data_root())
    if os.path.commonpath([work, root]) == root:
        ap.error("--work must be outside the data root, which is synced to the server every night")
    dirs = folders(work, a.release)
    if a.step == "copy":
        if a.limit:
            ap.error("a rehearsal cannot be copied")
        return copy(work, dirs, a.release, root)

    files = offered_files(a.release)
    log(f"NCBI offers a complete 20{a.release} release: {len(files)} files")
    if a.limit:
        files = [files[int(i)] for i in np.unique(np.linspace(0, len(files) - 1, a.limit).astype(int))]
    os.makedirs(work, exist_ok=True)
    free = shutil.disk_usage(work).free / 1e9
    if a.step == "check":
        log(f"free space in the work folder: {free:.0f} GB (needs about {NEEDED_GB}); "
            f"in the data root: {shutil.disk_usage(root).free / 1e9:.0f} GB")
        return
    if a.step in ("download", "build"):
        if free < NEEDED_GB and not a.limit and not glob.glob(os.path.join(dirs["df"], "*.parquet")):
            sys.exit(f"Not enough space: {free:.0f} GB free, about {NEEDED_GB} GB needed.")
        download(files, dirs, a.release, a.workers)
    if a.step in ("embed", "build"):
        embed(dirs)
    if a.step in ("index", "build"):
        build_index(work, a.release, a.workers)
    if a.step in ("verify", "build"):
        verify(work, dirs, files, a.release, bool(a.limit))


if __name__ == "__main__":
    main()
