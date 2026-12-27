"""
Grants of other funders -> Manuscript Search (source "Grants", next to NIH RePORTER):

  eu     European Commission projects, FP6 to Horizon Europe (CORDIS, CC BY 4.0)
  ukri   UK Research and Innovation (Gateway to Research bulk file, Open Government Licence)
  nsf    US National Science Foundation awards since 1989 (NSF Award Search API, public domain)
  snsf   Swiss National Science Foundation grants (SNSF Data Portal, open data)

Rows go into <base>/grants_df and grants_embed as funders-<feed>_* files with the columns
of nih_grants_update.py plus "funder" and "grant_url"; the two scripts never touch each
other's files. grant_id is prefixed ("EU 101069359", "UKRI BB/S000712/1", "NSF 1035431").

    python funders_update.py                    # weekly
    python funders_update.py --feeds eu,ukri    # some feeds only
"""
import argparse
import calendar
import collections
import csv
import io
import json
import os
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mss_env  # noqa: E402
import source_files as sf  # noqa: E402

CORDIS = "https://cordis.europa.eu/data/cordis-{}projects-csv.zip"
PROGRAMMES = ("HORIZON", "h2020", "fp7", "fp6")
UKRI = "https://gtr.ukri.org/downloads/gtr-bulk.zip"
NSF = "https://api.nsf.gov/services/v1/awards.json"
SNSF = "https://data.snf.ch/datasets/grants_with_abstracts.csv"
NSF_FIRST_YEAR = 1989             # earlier awards have almost no abstracts in the API
NSF_PAGE, NSF_CAP, NSF_WORKERS = 100, 10_000, 3
NSF_LOOKBACK_DAYS = 180
MIN_ABSTRACT_CHARS = 50
BOILERPLATE_REPEATS = 20          # the same text on this many UKRI awards describes the scheme, not a project
COLUMNS = ["grant_id", "title", "abstract", "authors", "journal", "date", "start_date", "end_date",
           "fiscal_year", "organization", "org_state", "org_country", "total_cost", "ic", "activity_code",
           "application_type", "project_num", "appl_id", "doi", "funder", "grant_url"]


def _iso(value) -> str:
    text = str(value or "").strip()
    m = re.match(r"(\d{4}-\d{2}-\d{2})", text)
    if m:
        return m.group(1)
    m = re.match(r"(\d{2})/(\d{2})/(\d{4})$", text)      # NSF: MM/DD/YYYY
    return f"{m.group(3)}-{m.group(1)}-{m.group(2)}" if m else ""


def _money(value) -> float:
    try:
        return float(str(value).replace(",", "."))
    except ValueError:
        return float("nan")


def _row(**kw) -> dict:
    row = {c: "" for c in COLUMNS}
    row.update(kw)
    row["date"] = row["start_date"]
    row["fiscal_year"] = int(row["date"][:4]) if row["date"] else 0
    return row


def download(url: str, path: str) -> str:
    """Downloads url unless the local copy has the same size and date."""
    ua = {"User-Agent": mss_env.user_agent()}
    head = requests.head(url, headers=ua, timeout=120, allow_redirects=True)
    head.raise_for_status()
    stamp = f"{head.headers.get('Content-Length')} {head.headers.get('Last-Modified')}"
    if os.path.exists(path) and os.path.exists(path + ".stamp") and open(path + ".stamp").read() == stamp:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with requests.get(url, headers=ua, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(path + ".tmp", "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    if path.endswith(".zip"):
        zipfile.ZipFile(path + ".tmp").close()       # a truncated file fails here
    os.replace(path + ".tmp", path)
    with open(path + ".stamp", "w") as f:
        f.write(stamp)
    return path


# --- European Commission (CORDIS) ---------------------------------------------

def eu_row(p: dict, coordinator: dict):
    title, objective = sf.clean(p.get("title")), sf.clean(p.get("objective"))
    if not title or len(objective) < MIN_ABSTRACT_CHARS:
        return None
    acronym, scheme = sf.clean(p.get("acronym")), sf.clean(p.get("fundingScheme"))
    if acronym and acronym.lower() not in title.lower():
        title = f"{title} ({acronym})"
    keywords = sf.clean(p.get("keywords"))
    programme = {"HORIZON": "Horizon Europe", "H2020": "Horizon 2020"}.get(p.get("frameworkProgramme"), p.get("frameworkProgramme"))
    return _row(grant_id=f"EU {p['id']}", title=title,
                abstract=objective + (f" Keywords: {keywords}." if keywords else ""),
                authors="", journal=f"European Commission ({programme})",
                start_date=_iso(p.get("startDate")) or _iso(p.get("ecSignatureDate")), end_date=_iso(p.get("endDate")),
                organization=sf.clean(coordinator.get("name")), org_country=sf.clean(coordinator.get("country")),
                total_cost=_money(p.get("ecMaxContribution")), ic="EU", activity_code=scheme, project_num=p["id"],
                funder="European Commission", grant_url=f"https://cordis.europa.eu/project/id/{p['id']}")


def eu_rows(cache: str) -> list:
    rows = []
    csv.field_size_limit(10**8)
    for prog in PROGRAMMES:
        path = download(CORDIS.format(prog), os.path.join(cache, f"cordis-{prog}.zip"))
        with zipfile.ZipFile(path) as z:
            read = lambda name: csv.DictReader(io.TextIOWrapper(z.open(                       # noqa: E731
                next(n for n in z.namelist() if n.endswith(name))), "utf-8-sig"), delimiter=";")
            coordinators = {o["projectID"]: o for o in read("organization.csv") if o.get("role") == "coordinator"}
            part = [eu_row(p, coordinators.get(p["id"], {})) for p in read("project.csv")]
        rows += [r for r in part if r]
        print(f"  CORDIS {prog}: {len(part):,} projects", flush=True)
    return rows


# --- UK Research and Innovation -------------------------------------------------

def ukri_row(source: dict):
    a = source.get("awardListItem") or {}
    title = sf.clean(a.get("projectTitle"))
    text = sf.clean((source.get("projectAdditionalData") or {}).get("abstractText"))
    if not title or not a.get("id") or len(text) < MIN_ABSTRACT_CHARS:
        return None
    name = a.get("leadPersonName") or {}
    ref = sf.clean(a.get("grantRefNumber")) or a["id"]
    council = sf.clean(a.get("fundingOrgName")) or "UKRI"
    return _row(grant_id=ref if ref.startswith("UKRI") else f"UKRI {ref}", title=title, abstract=text,
                authors=sf.clean(f"{name.get('firstName') or ''} {name.get('surname') or ''}"),
                journal="UKRI" if council == "UKRI" else f"UKRI ({council})",
                start_date=_iso(a.get("startDate")), end_date=_iso(a.get("endDate")),
                organization=sf.clean(a.get("leadOrgName")), org_country="GB", total_cost=_money(a.get("totalGrantValue")),
                ic=council, activity_code=sf.clean(a.get("grantCategory")), project_num=ref,
                funder="UKRI", grant_url="https://gtr.ukri.org" + a.get("uiPath", ""))


def ukri_rows(cache: str) -> list:
    path = download(UKRI, os.path.join(cache, "ukri.zip"))
    with zipfile.ZipFile(path) as z, z.open(next(n for n in z.namelist() if n.endswith("awards.jsonl"))) as f:
        rows = [r for r in (ukri_row(json.loads(line)["_source"]) for line in f) if r]
    repeats = collections.Counter(r["abstract"] for r in rows)
    kept = [r for r in rows if repeats[r["abstract"]] < BOILERPLATE_REPEATS]
    print(f"  UKRI: {len(rows):,} awards with an abstract, {len(rows) - len(kept):,} with scheme boilerplate left out", flush=True)
    return kept


# --- Swiss National Science Foundation -------------------------------------------

def snsf_row(g: dict):
    """The scientific abstract, or the English lay summary when there is none."""
    title = sf.clean(g.get("TitleEnglish")) or sf.clean(g.get("Title"))
    text = next((t for t in (sf.clean(re.sub(r"<[^>]{1,200}>", " ", g.get(c) or "")) for c in ("Abstract", "LaySummary_En"))
                 if len(t) >= MIN_ABSTRACT_CHARS), "")
    if not title or not text:
        return None
    keywords, instrument, number = sf.clean(g.get("Keywords")), sf.clean(g.get("FundingInstrumentReporting")), g["GrantNumber"].strip()
    return _row(grant_id=f"SNSF {number}", title=title, abstract=text + (f" Keywords: {keywords}." if keywords else ""),
                authors=sf.clean(g.get("ResponsibleApplicantName")), journal=f"SNSF ({instrument})" if instrument else "SNSF",
                start_date=_iso(g.get("EffectiveGrantStartDate")), end_date=_iso(g.get("EffectiveGrantEndDate")),
                organization=sf.clean(g.get("ResearchInstitution")), org_country="CH",
                total_cost=_money(g.get("AmountGrantedAllSets")), ic="SNSF", activity_code=instrument, project_num=number,
                funder="SNSF", grant_url=f"https://data.snf.ch/grants/grant/{number}")


def snsf_rows(cache: str) -> list:
    csv.field_size_limit(10**8)
    path = download(SNSF, os.path.join(cache, "snsf.csv"))
    with open(path, encoding="utf-8-sig", newline="") as f:
        head = f.readline()
        f.seek(0)
        grants = list(csv.DictReader(f, delimiter=";" if head.count(";") > head.count(",") else ","))
    rows = [r for r in map(snsf_row, grants) if r]
    print(f"  SNSF: {len(grants):,} grants, {len(rows):,} with an abstract", flush=True)
    if len(rows) < 0.3 * len(grants) or not rows:
        raise RuntimeError("the SNSF file has changed: too few grants have an abstract")
    return rows


# --- National Science Foundation -------------------------------------------------

def nsf_row(a: dict):
    title, text = sf.clean(a.get("title")), sf.clean(re.sub(r"<br\s*/?>", " ", a.get("abstractText") or ""))
    if not title or len(text) < MIN_ABSTRACT_CHARS:
        return None
    directorate = sf.clean(a.get("dirAbbr"))
    return _row(grant_id=f"NSF {a['id']}", title=title, abstract=text, authors=sf.clean(a.get("pdPIName")),
                journal=f"NSF ({directorate})" if directorate else "NSF",
                start_date=_iso(a.get("date")) or _iso(a.get("startDate")), end_date=_iso(a.get("expDate")),
                organization=sf.clean(a.get("awardeeName")), org_state=sf.clean(a.get("awardeeStateCode")),
                org_country=sf.clean(a.get("awardeeCountryCode")), total_cost=_money(a.get("fundsObligatedAmt")),
                ic=directorate, activity_code=sf.clean(a.get("transType")), project_num=str(a["id"]),
                funder="NSF", grant_url=f"https://www.nsf.gov/awardsearch/show-award?AWD_ID={a['id']}")


NSF_KEEP = ("id", "title", "abstractText", "pdPIName", "date", "startDate", "expDate", "awardeeName", "awardeeStateCode",
            "awardeeCountryCode", "fundsObligatedAmt", "dirAbbr", "transType")


def nsf_window(cache: sf.Cache, start: date, end: date) -> int:
    """Stores all awards dated in [start, end]; windows that hit the API's cap are split."""
    params = {"dateStart": start.strftime("%m/%d/%Y"), "dateEnd": end.strftime("%m/%d/%Y"), "rpp": NSF_PAGE}
    done, offset = 0, 0
    while True:
        r = sf.request("GET", NSF, mss_env.user_agent(), params={**params, "offset": offset}).json().get("response", {})
        awards = r.get("award") or []
        total = int((r.get("metadata") or {}).get("totalCount") or 0)
        if offset == 0 and total >= NSF_CAP and end > start:
            mid = start + (end - start) // 2
            return nsf_window(cache, start, mid) + nsf_window(cache, mid + timedelta(days=1), end)
        if offset < total and not awards:
            raise RuntimeError(f"NSF API returned no awards at {offset:,} of {total:,} for {start}..{end}")
        cache.put({str(a["id"]): {k: a.get(k) for k in NSF_KEEP} for a in awards})
        done += len(awards)
        offset += NSF_PAGE
        if offset >= total:
            return done


def nsf_fetch(path: str, since: str = None):
    """Months not yet complete, and everything since `since`. Finished months are recorded
    in the cache folder, so an interrupted first run continues where it stopped."""
    marks = path + ".months"
    finished = set(open(marks).read().split()) if os.path.exists(marks) else set()
    today, months = date.today(), []
    for y in range(NSF_FIRST_YEAR, today.year + 1):
        for m in range(1, 13):
            first, last = date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])
            if first <= today and (first.isoformat() not in finished or (since and last.isoformat() >= since)):
                months.append((first, last))
    print(f"  NSF: {len(months)} month(s) to read", flush=True)

    def one(window):
        return window[0], nsf_window(sf.Cache(path), *window)       # a connection per thread
    sf.Cache(path)
    total = 0
    with ThreadPoolExecutor(NSF_WORKERS) as pool:
        for k, (first, n) in enumerate(pool.map(one, months)):
            total += n
            with open(marks, "a") as f:
                f.write(first.isoformat() + "\n")
            if (k + 1) % 24 == 0:
                print(f"    {k + 1}/{len(months)} months, {total:,} awards", flush=True)


def nsf_rows(cache: str, since: str = None, fetch: bool = True) -> list:
    path = os.path.join(cache, "nsf.sqlite")
    if fetch:
        nsf_fetch(path, since)
    return [r for r in map(nsf_row, sf.Cache(path)) if r]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=mss_env.data_root())
    ap.add_argument("--feeds", default="eu,ukri,snsf,nsf")
    ap.add_argument("--fetch-only", action="store_true")
    args = ap.parse_args()
    cache, state = sf.cache_dir("funders"), sf.read_state(args.base, "funders")
    print(f"=== Other funders' grants: {args.feeds} ===", flush=True)
    failed = []
    for feed in args.feeds.split(","):
        try:                              # one funder being down must not hold back the others
            since = state.get(feed) and (date.fromisoformat(state[feed]) - timedelta(days=NSF_LOOKBACK_DAYS)).isoformat()
            rows = {"eu": lambda: eu_rows(cache), "ukri": lambda: ukri_rows(cache), "snsf": lambda: snsf_rows(cache),
                    "nsf": lambda: nsf_rows(cache, since)}[feed]()
            if args.fetch_only:
                continue
            counts = sf.sync_rows(pd.DataFrame(rows, columns=COLUMNS), "grant_id", os.path.join(args.base, "grants_df"),
                                  os.path.join(args.base, "grants_embed"), f"funders-{feed}")
            state[feed] = date.today().isoformat()
            sf.write_state(args.base, "funders", state)
            print(f"{feed}: {counts}; {len(rows):,} grants", flush=True)
        except (RuntimeError, requests.RequestException, zipfile.BadZipFile) as exc:
            failed.append(feed)
            print(f"PROBLEM: {feed} grants not updated: {exc}", flush=True)
    print(f"Done {datetime.now():%F %T}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
