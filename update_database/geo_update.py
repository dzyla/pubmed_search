"""
NCBI GEO series (functional genomics datasets) -> Manuscript Search (source "GEO").

One row per series (GSE): title, summary, organism, data type, sample count and the
PubMed ids of its papers, from NCBI E-utilities (db=gds, public domain). SuperSeries
whose summary only points to their SubSeries are left out: the SubSeries are indexed.

    python geo_update.py --full     # first run: ~300k series
    python geo_update.py            # weekly: series updated since the last run
"""
import argparse
import os
import re
import sys
import time
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mss_env  # noqa: E402
import source_files as sf  # noqa: E402

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
PAGE, WORKERS, GAP_S = 500, 2, 0.8       # NCBI allows 3 requests/s without a key
LOOKBACK_DAYS = 14
KEEP = ("accession", "title", "summary", "taxon", "gdstype", "n_samples", "pdat", "pubmedids", "bioproject")
COLUMNS = ["geo_id", "title", "abstract", "authors", "journal", "date", "organism", "data_type",
           "n_samples", "pmids", "bioproject", "doi"]
_POINTER = re.compile(r"this superseries is composed of|refer to individual series", re.IGNORECASE)


def to_row(rec: dict):
    title, summary = sf.clean(rec.get("title")), sf.clean(rec.get("summary"))
    if not title or (_POINTER.search(summary) and len(summary) < 150):
        return None
    organism = sf.clean(rec.get("taxon"))
    kind = sf.clean(rec.get("gdstype"))
    n = int(rec.get("n_samples") or 0)
    facts = [f"Organism: {organism}." if organism else "", f"Data type: {kind}." if kind else "",
             f"{n:,} sample{'s' if n != 1 else ''}." if n else ""]
    return {"geo_id": rec["accession"], "title": title, "abstract": sf.clean(" ".join([summary] + facts)),
            "authors": "", "journal": "NCBI GEO", "date": str(rec.get("pdat") or "").replace("/", "-"),
            "organism": organism, "data_type": kind, "n_samples": n,
            "pmids": "; ".join(str(p) for p in rec.get("pubmedids") or []),
            "bioproject": sf.clean(rec.get("bioproject")), "doi": ""}


def from_xml(content: bytes) -> dict:
    """The record of a one-document XML esummary, in the shape of the JSON one."""
    items = {i.get("Name").lower(): i for i in ElementTree.fromstring(content).iterfind("DocSum/Item")}
    rec = {k: (items[k].text or "") if k in items else "" for k in KEEP}
    rec["pubmedids"] = [i.text for i in items["pubmedids"]] if "pubmedids" in items else []
    return {rec["accession"]: rec} if items and items["entrytype"].text == "GSE" else {}


def fetch(cache: sf.Cache, since: str = None, limit: int = None) -> int:
    ua = mss_env.user_agent()
    term = "gse[ETYP]" + (f' AND ("{since.replace("-", "/")}"[UDAT] : "3000"[UDAT])' if since else "")
    found = sf.request("GET", EUTILS + "esearch.fcgi", ua, params={
        "db": "gds", "term": term, "usehistory": "y", "retmode": "json", "retmax": 0}).json()["esearchresult"]
    total = min(int(found["count"]), limit or 10**9)
    print(f"GEO: {total:,} series to read", flush=True)

    def page(start, size=PAGE):
        params = {"db": "gds", "query_key": found["querykey"], "WebEnv": found["webenv"], "retstart": start, "retmax": size}
        for attempt in range(5):
            t0 = time.time()
            r = sf.request("GET", EUTILS + "esummary.fcgi", ua, params={**params, "retmode": "json"})
            time.sleep(max(0, GAP_S - (time.time() - t0)))
            if "cannot be transformed to JSON" in r.text[:2000]:      # series with very long sample lists
                if size == 1:
                    return from_xml(sf.request("GET", EUTILS + "esummary.fcgi", ua, params=params).content)
                half = size // 2
                return {**page(start, half), **page(start + half, size - half)}
            try:
                result = r.json()["result"]
                recs = [result[u] for u in result["uids"]]
                return {x["accession"]: {k: x.get(k) for k in KEEP} for x in recs if x.get("entrytype") == "GSE"}
            except (ValueError, KeyError):          # E-utilities answer some errors with HTTP 200
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"GEO esummary at {start:,} kept failing; try again later.")

    done = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for recs in pool.map(page, range(0, total, PAGE)):
            cache.put(recs)
            done += len(recs)
            if done % 25_000 < PAGE:
                print(f"  {done:,} read", flush=True)
    if done < 0.98 * total:
        raise RuntimeError(f"GEO returned {done:,} of {total:,} series; try again later.")
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=mss_env.data_root())
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--no-fetch", action="store_true", help="rebuild from the local cache")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    started, last = date.today(), sf.read_state(args.base, "geo").get("last_run")
    cache = sf.Cache(sf.cache_dir("geo", "geo.sqlite"))
    since = None
    if not args.full and last:
        since = (date.fromisoformat(last) - timedelta(days=LOOKBACK_DAYS)).isoformat()
    print(f"=== GEO {'updates since ' + since if since else 'full download'} ===", flush=True)
    if not args.no_fetch:
        fetch(cache, since, args.limit)
    if args.fetch_only:
        return
    rows = pd.DataFrame([r for r in map(to_row, cache) if r], columns=COLUMNS)
    counts = sf.sync_rows(rows, "geo_id", os.path.join(args.base, "geo_df"), os.path.join(args.base, "geo_embed"), "geo")
    sf.write_state(args.base, "geo", {"last_run": started.isoformat(),
                                      "finished": datetime.now().isoformat(timespec="seconds")})
    print(f"Done: {counts}; {len(rows):,} series indexed.", flush=True)


if __name__ == "__main__":
    main()
