"""
Manuscript Search — the web page (web/), served by a small process of its own.

Like the Streamlit page it is a thin client: every search goes to the backend
(search_api.py) over HTTP with the internal key, which never reaches the browser.
This process holds no model and no index. The page is plain HTML/CSS/JavaScript,
so a click does not reload it.

Run:  MSS_INTERNAL_KEY=… python web_app.py      (binds MSS_WEB_HOST:MSS_WEB_PORT, default 127.0.0.1:8502)

/api/* is for this page only (programs use the REST API): requests must come from the
page itself (X-MSS-Page header, which other sites cannot send) and are limited per visitor.
"""
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import List, Literal, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import requests
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import access
import ai_assistant
import catalog
import citations
import structure_query
import textclean
from backend_client import BACKEND_URL, INTERNAL_KEY
from citation_counts import get_citation_count
from identifiers import parse_paper_ids

LOGGER = logging.getLogger(__name__)
HOST = os.environ.get("MSS_WEB_HOST", "127.0.0.1")
PORT = int(os.environ.get("MSS_WEB_PORT", "8502"))
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
MAX_RESULTS = 100
MAX_QUERY_CHARS = 8000

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
_http = requests.Session()
_http.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=32))


# ---------------------------------------------------------------------------
# Who may call, and how often
# ---------------------------------------------------------------------------
class Limiter:
    """Token buckets per visitor: `burst` calls at once, then `per_minute`."""

    def __init__(self, per_minute: float, burst: int, max_visitors: int = 20_000):
        self.rate, self.burst, self.max = per_minute / 60, burst, max_visitors
        self._buckets, self._lock = {}, threading.Lock()

    def allow(self, who: str, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            left, last = self._buckets.get(who, (self.burst, now))
            left = min(self.burst, left + (now - last) * self.rate)
            if len(self._buckets) >= self.max and who not in self._buckets:
                full_after = self.burst / self.rate
                self._buckets = {k: v for k, v in self._buckets.items() if now - v[1] < full_after}
                if len(self._buckets) >= self.max:
                    self._buckets.clear()
            self._buckets[who] = (left - 1 if left >= 1 else left, now)
            return left >= 1


LIMITS = {"search": Limiter(30, 25), "light": Limiter(120, 60), "ai": Limiter(20, 8)}


def visitor(request: Request) -> str:
    """The visitor's address; nginx passes it on, and only a local proxy is believed."""
    host = request.client.host if request.client else ""
    if host in ("127.0.0.1", "::1") and request.headers.get("x-real-ip"):
        return request.headers["x-real-ip"][:64]
    return host or "unknown"


def _guard(kind: str):
    def check(request: Request) -> str:
        if request.headers.get("x-mss-page") != "1":
            raise HTTPException(403, "This address serves the web page only. Programs can use the API: /docs")
        who = visitor(request)
        if not LIMITS[kind].allow(who):
            raise HTTPException(429, "That was a lot of requests in a short time. Wait a few seconds and try again.",
                                headers={"Retry-After": "10"})
        return who
    return Depends(check)


# ---------------------------------------------------------------------------
# The backend
# ---------------------------------------------------------------------------
def backend(method: str, path: str, body: Optional[dict] = None, timeout: float = 90, headers: Optional[dict] = None) -> dict:
    """The backend's JSON answer; errors become messages the page can show as they are."""
    try:
        r = _http.request(method, BACKEND_URL + path, json=body, timeout=timeout,
                          headers={"X-API-Key": INTERNAL_KEY, **(headers or {})})
    except requests.exceptions.Timeout:
        raise HTTPException(504, "The search took too long. Try a shorter question or fewer results.") from None
    except requests.exceptions.RequestException:
        raise HTTPException(502, "The search service is restarting. Try again in a minute.") from None
    if r.status_code != 200:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = None
        status = r.status_code if r.status_code in (404, 422, 429, 503) else 502
        raise HTTPException(status, detail if isinstance(detail, str) else "Something in this request was not understood."
                            if status == 422 else "The search failed. Try again in a moment.")
    return r.json()


_cache: dict = {}


def cached(path: str, ttl: float) -> dict:
    """GET answers kept for a while; an old answer beats an error while the backend restarts."""
    hit = _cache.get(path)
    if hit and time.monotonic() - hit[0] < ttl:
        return hit[1]
    try:
        _cache[path] = (time.monotonic(), backend("GET", path, timeout=10))
    except HTTPException:
        if not hit:
            raise
    return _cache[path][1]


# ---------------------------------------------------------------------------
# Results as the page shows them
# ---------------------------------------------------------------------------
def _text(value) -> str:
    text = "" if value is None else str(value).strip()
    return "" if text.lower() in ("n/a", "nan", "none") else text


def byline(p: dict) -> str:
    """'Zyla et al., Nat Commun 2026': who, where and when, by kind of record."""
    source, year = p.get("source"), p.get("year") or ""
    journal, number = _text(p.get("journal")), _text(p.get("registry_id"))
    journal = catalog._SERVER_NAMES.get(journal.lower(), journal).rstrip(".")
    if source in ("Patents", "ClinicalTrials"):
        owner = catalog._authors_short(_text(p.get("authors")), keep=1).rstrip(".").replace(", et al", " and others")
        parts = [owner, number, str(year)]
    elif source == "GEO":
        parts = ["NCBI GEO", number, str(year)]
    elif source == "Proteins":
        parts = [journal, number]
    else:
        people = citations.parse_authors(_text(p.get("authors")))
        who = people[0][0] if people else ""
        if len(people) == 2:
            who += f" and {people[1][0]}"
        elif len(people) > 2:
            who += " et al."
        parts = [who, " ".join(x for x in (journal, number if source == "Grants" else "", str(year)) if x)]
        if source == "Structures":
            ids = p.get("structure_ids") or [number]
            parts.append(", ".join(ids[:2]) + (f" and {len(ids) - 2} more" if len(ids) > 2 else ""))
    return ", ".join(x for x in parts if x)


def people(p: dict) -> tuple:
    """([full name], whole): every author in order, as the paper gives them (where a surname starts cannot be told
    reliably: Della Marca, Martinez Ceh). `whole` is False when the stored list was cut: bioRxiv and medRxiv lists
    end at 600 characters, those of OpenAlex at 30 names."""
    text = re.sub(r"(?<=\w)'(?=\w)", "\u2019", " ".join(_text(p.get("authors")).split()))      # keeps O'Brien whole
    out = [f"{given} {family}".strip() for family, given in citations.parse_authors("" if text == "N/A" else text)]
    if len(text) == 600:
        return out[:-1], False                                  # the last name may be cut in the middle
    return out, not (p.get("source") == "OpenAlex" and len(out) >= 30)


def facts(p: dict) -> dict:
    """The parts of a result line, each shown in its own way: where (journal or number), who, year."""
    source, number = p.get("source"), _text(p.get("registry_id"))
    journal = _text(p.get("journal"))
    journal = catalog._SERVER_NAMES.get(journal.lower(), journal).rstrip(".")
    journal = "" if journal == "N/A" else journal
    who = ""                                                    # authors have their own line (`authors`)
    where = journal
    if source in ("Patents", "ClinicalTrials"):
        where = number
        who = catalog._authors_short(_text(p.get("authors")), keep=1).rstrip(".").replace(", et al", " and others")
    elif source in ("GEO", "Proteins"):
        where, who = number, ""
    elif source == "Grants":
        where, who = journal, number
    elif source == "Structures":
        ids = p.get("structure_ids") or [number]
        where = ", ".join(ids[:2]) + (f" and {len(ids) - 2} more" if len(ids) > 2 else "")
    return {"where": where, "who": who, "year": str(p.get("year") or ""), "journal": journal}


def shown(answer: dict) -> dict:
    """Adds what the page displays (`show`) to every result and seed."""
    for group in ("results", "seeds"):
        for p in answer.get(group) or []:
            title = textclean.readable(_text(p.get("title"))) or "Untitled"
            p["show"] = {"title": title if title.endswith("..") else title.rstrip("."), "by": byline(p), **facts(p),
                         "authors": [] if p.get("source") in ("Patents", "ClinicalTrials", "GEO", "Proteins") else people(p)[0],
                         "whole": people(p)[1],
                         "text": textclean.readable(_text(p.get("abstract")))}
    return answer


# ---------------------------------------------------------------------------
# API of the page
# ---------------------------------------------------------------------------
class Filters(BaseModel):
    top_k: int = Field(default=20, ge=1, le=MAX_RESULTS)
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    high_quality_only: bool = True
    sources: Optional[List[str]] = Field(default=None, max_length=20)

    def body(self) -> dict:
        return {k: v for k, v in self.model_dump(mode="json").items() if v is not None}


class Search(Filters):
    query: str = Field(min_length=3, max_length=MAX_QUERY_CHARS)
    precise: bool = False
    structure_method: Optional[Literal["X-ray", "Cryo-EM", "NMR"]] = None
    max_resolution: Optional[float] = Field(default=None, gt=0, le=100)
    structure_organism: Optional[str] = Field(default=None, max_length=40)
    antibody_host: Optional[str] = Field(default=None, max_length=40)
    only: List[str] = Field(default_factory=list, max_length=4)


class Similar(Filters):
    refs: List[str] = Field(min_length=1, max_length=20)


class Library(Filters):
    text: str = Field(max_length=5_000_000)


class Citations(BaseModel):
    ref: str = Field(max_length=100)
    direction: Literal["cited_by", "references"]


class Paper(BaseModel):
    """A result as the page got it, sent back for citations, exports and questions."""
    model_config = {"extra": "ignore"}
    title: str = Field(default="", max_length=5000)
    authors: str = Field(default="", max_length=100_000)
    journal: str = Field(default="", max_length=2000)
    abstract: str = Field(default="", max_length=60_000)
    doi: Optional[str] = Field(default=None, max_length=500)
    pmid: Optional[str] = Field(default=None, max_length=50)
    date: Optional[str] = Field(default=None, max_length=50)
    year: Optional[int] = None
    source: str = Field(default="", max_length=50)
    url: Optional[str] = Field(default=None, max_length=2000)
    registry_id: Optional[str] = Field(default=None, max_length=200)
    labels: List[str] = Field(default_factory=list, max_length=30)
    citations: Optional[int] = None
    score: Optional[float] = None


class Related(BaseModel):
    title: str = Field(min_length=3, max_length=5000)
    doi: Optional[str] = Field(default=None, max_length=500)
    pmid: Optional[str] = Field(default=None, max_length=50)


class Counts(BaseModel):
    dois: List[str] = Field(max_length=MAX_RESULTS)


class Cite(BaseModel):
    papers: List[Paper] = Field(min_length=1, max_length=MAX_RESULTS)
    style: str = citations.DEFAULT_STYLE


class Export(BaseModel):
    papers: List[Paper] = Field(min_length=1, max_length=MAX_RESULTS)
    format: Literal["bib", "ris", "csv"]


class Alert(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    sources: Optional[List[str]] = Field(default=None, max_length=20)
    sensitivity: Literal["focused", "balanced", "broad"] = "balanced"


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class Ask(BaseModel):
    provider: str = Field(max_length=30)
    key: str = Field(min_length=8, max_length=500)
    model: str = Field(default="", max_length=200)
    papers: List[Paper] = Field(default_factory=list, max_length=MAX_RESULTS)
    messages: List[Message] = Field(default_factory=list, max_length=60)


def _light(color: str) -> float:
    """Relative luminance (WCAG) of #RRGGBB."""
    parts = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return sum(w * (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for w, v in zip((0.2126, 0.7152, 0.0722), parts))


def _readable(color: str, behind: str = "#ECE8F5") -> str:
    """The colour, darkened until small text in it reads well (4.5:1) on a selected result."""
    while (_light(behind) + 0.05) / (_light(color) + 0.05) < 4.5:
        color = "#" + "".join(f"{int(int(color[i:i + 2], 16) * 0.95):02X}" for i in (1, 3, 5))
    return color


@app.get("/api/config", dependencies=[_guard("light")])
def config():
    """What the page needs to start: databases, "Search in" choices, sizes, options."""
    try:
        stats = cached("/v1/stats", 300)
    except HTTPException:
        stats = {}
    scopes = catalog.available_scopes(stats)
    return {
        "total": stats.get("total_papers", 0), "kinds": catalog._kinds(stats),
        "updated": {s: v.get("updated") for s, v in (stats.get("sources") or {}).items()},
        "scopes": [{"name": n, "sources": m, "note": catalog.SCOPE_NOTES.get(n, ""),
                    "examples": catalog.PAGE_EXAMPLES.get(n, [])} for n, m in scopes.items()],
        "species": list(structure_query.PATTERN_OF),
        "names": catalog.SOURCE_NAMES, "colors": {s: _readable(c) for s, c in catalog.SOURCE_COLORS.items()}, "styles": citations.STYLES,
        "not_papers": sorted(set(catalog.SCOPES["Everything"]) - set(catalog.PAPER_SOURCES) | {"ClinicalTrials"}),
        "providers": [{"id": k, "label": p.label, "model": p.default_model, "url": p.key_url, "note": p.note}
                      for k, p in ai_assistant.PROVIDERS.items()],
    }


@app.post("/api/search", dependencies=[_guard("search")])
def search(req: Search):
    body = req.body()
    if req.start_date and req.end_date and req.start_date > req.end_date:
        body["start_date"], body["end_date"] = body["end_date"], body["start_date"]
    return shown(backend("POST", "/v1/search", body))


@app.post("/api/similar", dependencies=[_guard("search")])
def similar(req: Similar):
    return shown(backend("POST", "/v1/similar", req.body()))


@app.post("/api/library", dependencies=[_guard("search")])
def library(req: Library):
    keys = parse_paper_ids(req.text, limit=500)          # only the identifiers go on
    if not keys:
        raise HTTPException(422, "No DOIs, PubMed ids or arXiv ids found. Add a BibTeX, RIS or PubMed export, "
                                 "or paste one id per line.")
    return shown(backend("POST", "/v1/library", {**req.body(), "text": "\n".join(keys)}))


@app.post("/api/citations", dependencies=[_guard("search")])
def cited(req: Citations):
    return shown(backend("POST", "/v1/citations", {**req.model_dump(), "top_k": 100}))


@app.post("/api/related", dependencies=[_guard("light")])
def related(req: Related):
    """Structures published with this paper: found by its title, kept if they link to the paper itself."""
    doi, pmid = (req.doi or "").lower(), _text(req.pmid)
    if not (doi.startswith("10.") or pmid) or "Structures" not in (cached("/v1/stats", 300).get("sources") or {}):
        return {"results": []}
    found = backend("POST", "/v1/search", {"query": req.title[:2000], "top_k": 10, "sources": ["Structures"],
                                           "high_quality_only": False})

    def same_paper(p):
        urls = [str(x.get("url", "")).lower().rstrip("/") for x in p.get("links") or []]
        return any((doi.startswith("10.") and u.endswith("/" + doi)) or
                   (pmid and re.search(rf"pubmed\D*/{re.escape(pmid)}$", u)) for u in urls)
    return shown({"results": [p for p in found.get("results", []) if same_paper(p)]})


@app.post("/api/counts", dependencies=[_guard("light")])
def counts(req: Counts):
    dois = [d[:300] for d in req.dois]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return {"counts": list(pool.map(get_citation_count, dois))}


def _rows(papers: List[Paper]) -> pd.DataFrame:
    return pd.DataFrame([{**p.model_dump(), "rank": i + 1} for i, p in enumerate(papers)])


@app.post("/api/cite", dependencies=[_guard("light")])
def cite(req: Cite):
    style = req.style if req.style in citations.STYLES else citations.DEFAULT_STYLE
    return {"text": "\n\n".join(citations.format_citation(r, style) for _, r in _rows(req.papers).iterrows())}


@app.post("/api/export", dependencies=[_guard("light")])
def export(req: Export):
    make = {"bib": catalog.generate_bibtex, "ris": catalog.generate_ris, "csv": catalog.results_csv}[req.format]
    return Response(make(_rows(req.papers)), media_type="text/plain; charset=utf-8")


@app.post("/api/alerts")
def create_alert(req: Alert, who: str = _guard("search")):
    return backend("POST", "/v1/alerts", req.model_dump(exclude_none=True), headers={"X-Client-IP": who})


_TOKEN = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


@app.api_route("/api/alerts/{token}", methods=["GET", "DELETE"], dependencies=[_guard("light")])
def alert(token: str, request: Request):
    if not _TOKEN.match(token):
        raise HTTPException(404, "No such alert.")
    return backend(request.method, f"/v1/alerts/{token}", timeout=15)


def _known_provider(req: Ask):
    if req.provider not in ai_assistant.PROVIDERS:
        raise HTTPException(422, "Choose an AI provider under Settings.")


@app.post("/api/ai/models", dependencies=[_guard("ai")])
def ai_models(req: Ask):
    _known_provider(req)
    return {"models": ai_assistant.list_models(req.provider, req.key)}


@app.post("/api/ai/summary", dependencies=[_guard("ai")])
def ai_summary(req: Ask):
    _known_provider(req)
    text, questions = ai_assistant.analyze_results(_rows(req.papers), req.provider, req.key, req.model)
    return {"text": text, "questions": questions}


@app.post("/api/ai/chat", dependencies=[_guard("ai")])
def ai_chat(req: Ask):
    _known_provider(req)
    if not req.messages or req.messages[-1].role != "user":
        raise HTTPException(422, "Type a question first.")
    return {"text": ai_assistant.chat_with_context([m.model_dump() for m in req.messages], _rows(req.papers),
                                                   req.provider, req.key, req.model)}


# ---------------------------------------------------------------------------
# Files of the page, and the map (nginx sends /map/ and /v1/map straight to the backend)
# ---------------------------------------------------------------------------
_CSP = ("default-src 'self'; connect-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' "
        "https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; "
        "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'self'")
_FILES = {"app.js": "text/javascript", "guide.js": "text/javascript", "style.css": "text/css"}


@app.middleware("http")
async def _headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy", _CSP)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.get("/")
def page():
    return FileResponse(os.path.join(WEB, "index.html"), media_type="text/html", headers={"Cache-Control": "no-cache"})


@app.get("/developers")
def developers():
    """How to use the API and MCP, with the limits that apply."""
    with open(os.path.join(WEB, "guide.html"), encoding="utf-8") as f:
        text = f.read()
    try:
        loaded = cached("/v1/stats", 300).get("sources") or {}
    except HTTPException:
        loaded = {}
    if "Patents" not in loaded:                      # promise only what this server can search
        text = re.sub(r"<!--patents-->.*?<!--/patents-->", "", text, flags=re.S)
    for tier, mark in (("anonymous", "{anon}"), ("free", "{free}")):
        text = text.replace(mark, f"{access.LIMITS[tier]:,}")
    return Response(text, media_type="text/html", headers={"Cache-Control": "no-cache"})


@app.get("/web/{name}")
def web_file(name: str):
    if name not in _FILES:
        raise HTTPException(404)
    return FileResponse(os.path.join(WEB, name), media_type=_FILES[name], headers={"Cache-Control": "no-cache"})


@app.get("/map/{path:path}")
@app.get("/v1/map{path:path}")
def map_files(path: str, request: Request):
    """Without nginx in front (local runs): pass the map's tiles and lookups through."""
    if ".." in path:
        raise HTTPException(404)
    try:
        r = _http.get(BACKEND_URL + request.url.path, params=dict(request.query_params), timeout=30)
    except requests.exceptions.RequestException:
        raise HTTPException(502, "The map is not available right now.") from None
    keep = {k: r.headers[k] for k in ("Cache-Control",) if k in r.headers}
    return Response(r.content, r.status_code, media_type=r.headers.get("Content-Type"), headers=keep)


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    uvicorn.run(app, host=HOST, port=PORT, access_log=False, proxy_headers=False)
