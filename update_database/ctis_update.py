"""
EU clinical trials (CTIS, the EU Clinical Trials Regulation portal) -> source "ClinicalTrials".

Adds trials that are not on ClinicalTrials.gov: a CTIS trial naming an NCT number is
skipped when that trial is indexed. Rows go into <base>/clinicaltrials_df and
clinicaltrials_embed as ctis_* files with the columns of clinicaltrials_update.py;
nct_id holds the EU CT number (e.g. 2023-509723-41-00).

    python ctis_update.py          # weekly: trials changed since the last run

Source: European Medicines Agency, https://euclinicaltrials.eu (reuse with attribution).
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mss_env  # noqa: E402
import source_files as sf  # noqa: E402

API = "https://euclinicaltrials.eu/ctis-public-api/"
PAGE, WORKERS, GAP_S = 100, 1, 1.0      # faster reading (3 workers, 0.1 s) was answered with HTTP 403
COLUMNS = ["nct_id", "title", "abstract", "authors", "journal", "date", "start_date",
           "completion_date", "last_update", "trial_status", "trial_phase", "study_type",
           "conditions", "interventions", "has_results", "pmids", "doi"]


def _iso(value) -> str:
    m = re.search(r"(\d{2})/(\d{2})/(\d{4})", str(value or ""))
    if m:
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    m = re.match(r"\d{4}-\d{2}-\d{2}", str(value or ""))
    return m.group(0) if m else ""


def phase(text: str) -> str:
    """'Phase I and Phase II (Integrated)- Other' -> 'Phase 1/Phase 2'."""
    roman = {"I": 1, "II": 2, "III": 3, "IV": 4}
    return "/".join(f"Phase {roman[p]}" for p in dict.fromkeys(re.findall(r"\bPhase (IV|III|II|I)\b", str(text or ""))))


STATUS = {"ongoing, recruiting": "Recruiting", "ongoing, recruitment ended": "Active, not recruiting",
          "ongoing": "Active, not recruiting", "authorised, not started": "Not yet recruiting",
          "authorised, recruitment pending": "Not yet recruiting", "ended": "Completed",
          "temporarily halted": "Suspended", "suspended": "Suspended", "halted": "Suspended"}


def detail(raw: dict) -> dict:
    """The few fields of a CTIS trial record that are used."""
    part = ((raw.get("authorizedApplication") or {}).get("authorizedPartI") or {})
    td = part.get("trialDetails") or {}
    info, ident = td.get("trialInformation") or {}, td.get("clinicalTrialIdentifiers") or {}
    objective = info.get("trialObjective") or {}
    return {"status": raw.get("ctStatus"), "publish": raw.get("publishDate"), "decision": raw.get("decisionDate"),
            "title": ident.get("publicTitle") or ident.get("fullTitle"), "full_title": ident.get("fullTitle"),
            "objective": objective.get("mainObjective"),
            "secondary": [o.get("secondaryObjective") for o in objective.get("secondaryObjectives") or []][:4],
            "ncts": sorted(set(re.findall(r"NCT\d{8}", json.dumps(ident))))}


def to_row(item: dict, d: dict):
    title = sf.clean(d.get("title") or item.get("ctTitle"))
    full, objective = sf.clean(d.get("full_title")), sf.clean(d.get("objective"))
    conditions, product = sf.clean(item.get("conditions")), ", ".join(
        dict.fromkeys(sf.clean(item.get("product")).split(", ")))
    if not title:
        return None
    end = lambda s: s if not s or s[-1] in ".!?" else s + "."        # noqa: E731
    parts = [end(full) if full.lower() != title.lower() else "", end(objective),
             end(" ".join(end(sf.clean(s)) for s in d.get("secondary") or [] if s)),
             f"Condition: {end(conditions)}" if conditions else "", f"Treatment: {end(product)}" if product else ""]
    return {"nct_id": item["ctNumber"], "title": title, "abstract": sf.clean(" ".join(p for p in parts if p)),
            "authors": sf.clean(item.get("sponsor")), "journal": "EU Clinical Trials (CTIS)",
            "date": _iso(d.get("decision")) or _iso(item.get("decisionDateOverall")) or _iso(d.get("publish")),
            "start_date": "", "completion_date": "", "last_update": _iso(item.get("lastUpdated")),
            "trial_status": STATUS.get(sf.clean(d.get("status")).lower(), sf.clean(d.get("status"))),
            "trial_phase": phase(item.get("trialPhase")), "study_type": "Interventional", "conditions": conditions,
            "interventions": product, "has_results": sf.clean(item.get("resultsFirstReceived")).lower() == "yes",
            "pmids": "", "doi": ""}


def fetch(cache: sf.Cache) -> int:
    ua, items = mss_env.user_agent(), {}

    def listing(direction, page, size=PAGE):
        return sf.request("POST", API + "search", ua, json={
            "pagination": {"page": page, "size": size}, "sort": {"property": "decisionDate", "direction": direction},
            "searchCriteria": {}}).json()
    total = listing("DESC", 1, 1)["pagination"]["totalRecords"]
    # The portal lists at most 10,000 trials per query, so read from both ends.
    for direction in ("DESC", "ASC"):
        page = 1
        while len(items) < total:
            data = listing(direction, page)
            items.update({x["ctNumber"]: x for x in data.get("data") or []})
            if not data.get("data") or not (data.get("pagination") or {}).get("nextPage"):
                break
            page += 1
            time.sleep(GAP_S)
    if len(items) < 0.98 * total:
        raise RuntimeError(f"CTIS listed {len(items):,} of {total:,} trials; try again later.")
    stamp = lambda x: f"{x.get('lastUpdated')}|{x.get('lastPublicationUpdate')}|{x.get('ctStatus')}"     # noqa: E731
    have = {r["item"]["ctNumber"]: stamp(r["item"]) for r in cache}
    todo = [n for n, x in items.items() if have.get(n) != stamp(x)]
    print(f"CTIS: {len(items):,} trials, {len(todo):,} new or changed", flush=True)

    def one(number):
        d = detail(sf.request("GET", API + "retrieve/" + number, ua).json())
        time.sleep(GAP_S)
        return number, d
    with ThreadPoolExecutor(WORKERS) as pool:
        for k in range(0, len(todo), 50):               # saved in batches; an interrupted run continues
            cache.put({n: {"item": items[n], "detail": d} for n, d in pool.map(one, todo[k:k + 50])})
            if k % 1000 == 0:
                print(f"  {k:,} read", flush=True)
    return len(todo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=mss_env.data_root())
    ap.add_argument("--ctgov-base", default=mss_env.data_root(), help="where the ClinicalTrials.gov files are")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    print("=== EU clinical trials (CTIS) ===", flush=True)
    cache = sf.Cache(sf.cache_dir("ctis", "ctis.sqlite"))
    if not args.no_fetch:
        fetch(cache)
    if args.fetch_only:
        return
    known = set()
    for path in glob.glob(os.path.join(args.ctgov_base, "clinicaltrials_df", "ctgov_*.parquet")):
        known |= set(pd.read_parquet(path, columns=["nct_id"])["nct_id"])
    if not known:
        raise SystemExit("PROBLEM: no ClinicalTrials.gov files found; duplicates cannot be recognised.")
    records = list(cache)
    rows = [to_row(r["item"], r["detail"]) for r in records if not set(r["detail"]["ncts"]) & known]
    rows = [r for r in rows if r]
    counts = sf.sync_rows(pd.DataFrame(rows, columns=COLUMNS), "nct_id", os.path.join(args.base, "clinicaltrials_df"),
                          os.path.join(args.base, "clinicaltrials_embed"), "ctis", remove_missing=True)
    sf.write_state(args.base, "ctis", {"last_run": date.today().isoformat(),
                                       "finished": datetime.now().isoformat(timespec="seconds")})
    print(f"Done: {counts}; {len(rows):,} EU-only trials of {len(records):,} indexed.", flush=True)


if __name__ == "__main__":
    main()
