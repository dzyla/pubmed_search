"""The web page's own process: who may call it, what it passes on, how results are described."""
import re
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import catalog
import web_app

PAGE = {"X-MSS-Page": "1"}
PAPER = {"title": "Structure of <b>F</b>.", "authors": "Zyla, D.; Marca, R.; Saphire, E.", "journal": "Nat Commun",
         "abstract": "Text.", "doi": "10.1/x", "pmid": "42", "year": 2026, "date": "2026-04-05", "source": "PubMed",
         "score": 0.9, "labels": ["Published"], "links": [], "ref": "PubMed:1"}


@pytest.fixture
def web(monkeypatch):
    calls = []

    def fake(method, path, body=None, timeout=90, headers=None):
        calls.append((method, path, body, headers))
        if path == "/v1/stats":
            return {"total_papers": 5, "sources": {"PubMed": {"updated": "2026-12-27"}, "Structures": {}}}
        return {"results": [dict(PAPER)], "seeds": [], "total_results": 1}
    monkeypatch.setattr(web_app, "backend", fake)
    monkeypatch.setattr(web_app, "_cache", {})
    monkeypatch.setattr(web_app, "LIMITS", {k: web_app.Limiter(60, 5) for k in web_app.LIMITS})
    client = TestClient(web_app.app)
    client.calls = calls
    return client


def test_only_the_page_itself_may_call_the_api(web):
    assert web.post("/api/search", json={"query": "measles"}).status_code == 403
    assert web.post("/api/search", json={"query": "measles"}, headers=PAGE).status_code == 200


def test_visitors_are_limited_separately():
    lim = web_app.Limiter(per_minute=60, burst=2)
    assert [lim.allow("a", 0), lim.allow("a", 0), lim.allow("a", 0)] == [True, True, False]
    assert lim.allow("b", 0) and lim.allow("a", 1.1)


def test_too_many_searches_get_a_message(web):
    codes = [web.post("/api/search", json={"query": "measles"}, headers=PAGE).status_code for _ in range(7)]
    assert codes[:5] == [200] * 5 and codes[-1] == 429


def test_search_passes_filters_and_orders_the_dates(web):
    r = web.post("/api/search", headers=PAGE, json={"query": "measles", "start_date": "2025-01-01", "end_date": "2020-12-31",
                                                    "sources": ["PubMed"]})
    body = web.calls[-1][2]
    assert (body["start_date"], body["end_date"]) == ("2020-12-31", "2025-01-01") and body["sources"] == ["PubMed"]
    assert r.json()["results"][0]["show"] == {"title": "Structure of F", "by": "Zyla et al., Nat Commun 2026",
                                              "where": "Nat Commun", "who": "", "year": "2026", "journal": "Nat Commun",
                                              "authors": ["D. Zyla", "R. Marca", "E. Saphire"], "whole": True,
                                              "text": "Text."}


@pytest.mark.parametrize("record, expected", [
    ({"source": "Structures", "authors": "Bajic, G.; Schmidt, A.", "journal": "", "year": 2021,
      "structure_ids": ["7JIX", "7JIY", "7JIZ"]}, "Bajic and Schmidt, 2021, 7JIX, 7JIY and 1 more"),
    ({"source": "Patents", "authors": "Genentech Inc", "registry_id": "US-1-B2", "year": 2019}, "Genentech Inc, US-1-B2, 2019"),
    ({"source": "GEO", "registry_id": "GSE1", "year": 2020, "authors": "N/A"}, "NCBI GEO, GSE1, 2020"),
    ({"source": "BioRxiv", "journal": "bioRxiv", "authors": "Lee, C.", "year": 2024}, "Lee, bioRxiv 2024")])
def test_byline(record, expected):
    assert web_app.byline(record) == expected


@pytest.mark.parametrize("record, where, who", [
    ({"source": "Structures", "authors": "Bajic, G.; Schmidt, A.", "journal": "Cell", "structure_ids": ["7JIX", "7JIY", "7JIZ"]},
     "7JIX, 7JIY and 1 more", ""),
    ({"source": "Patents", "authors": "Genentech Inc", "registry_id": "US-1-B2", "journal": "Patent"}, "US-1-B2", "Genentech Inc"),
    ({"source": "GEO", "registry_id": "GSE1", "authors": "N/A", "journal": "NCBI GEO"}, "GSE1", ""),
    ({"source": "Grants", "registry_id": "R01AI1", "authors": "Lee, C.", "journal": "NIH RePORTER (NIAID)"}, "NIH RePORTER (NIAID)", "R01AI1"),
    ({"source": "BioRxiv", "journal": "biorxiv", "authors": "N/A"}, "bioRxiv", "")])
def test_result_line_parts(record, where, who):
    got = web_app.facts(record)
    assert (got["where"], got["who"]) == (where, who)


def test_structures_of_the_same_study_must_link_to_the_paper(web, monkeypatch):
    mine = {**PAPER, "source": "Structures", "links": [{"label": "PubMed", "url": "https://pubmed.ncbi.nlm.nih.gov/42/"}]}
    by_doi = {**mine, "links": [{"label": "Paper", "url": "https://doi.org/10.1/X"}]}
    other = {**mine, "links": [{"label": "PubMed", "url": "https://pubmed.ncbi.nlm.nih.gov/142/"},
                               {"label": "Paper", "url": "https://doi.org/10.1/xy"}]}
    base = web_app.backend
    monkeypatch.setattr(web_app, "backend", lambda m, p, *a, **k: {"results": [mine, by_doi, other]} if "search" in p else base(m, p, *a, **k))
    r = web.post("/api/related", headers=PAGE, json={"title": "Structure of F", "doi": "10.1/x", "pmid": "42"})
    assert len(r.json()["results"]) == 2


def test_exports_and_citations(web):
    ask = lambda path, **more: web.post(path, headers=PAGE, json={"papers": [PAPER], **more})
    assert "TY  - JOUR" in ask("/api/export", format="ris").text
    assert "@article{" in ask("/api/export", format="bib").text
    assert "10.1/x" in ask("/api/export", format="csv").text
    assert "10.1/x" in ask("/api/cite", style="APA").json()["text"]


def test_alerts_carry_the_visitors_address_and_check_the_token(web):
    assert web.post("/api/alerts", headers=PAGE, json={"query": "measles"}).status_code == 200
    assert "X-Client-IP" in web.calls[-1][3]
    assert web.get("/api/alerts/..%2Fstats", headers=PAGE).status_code == 404
    assert web.get("/api/alerts/short", headers=PAGE).status_code == 404


def test_old_figures_are_shown_while_the_backend_restarts(web, monkeypatch):
    assert web.get("/api/config", headers=PAGE).json()["total"] == 5
    monkeypatch.setattr(web_app, "_cache", {k: (-1e9, v[1]) for k, v in web_app._cache.items()})

    def down(*a, **k):
        raise HTTPException(502, "down")
    monkeypatch.setattr(web_app, "backend", down)
    config = web.get("/api/config", headers=PAGE).json()
    assert config["total"] == 5 and [s["name"] for s in config["scopes"]] == ["Papers", "Structures", "Everything"]


def test_page_is_protected_and_never_builds_html_from_text(web):
    r = web.get("/")
    assert r.status_code == 200 and "script-src 'self';" in r.headers["content-security-policy"]
    assert web.get("/web/app.js").status_code == 200 and web.get("/web/web_app.py").status_code == 404
    js = (Path(web_app.WEB) / "app.js").read_text()
    assert not re.search(r"innerHTML|insertAdjacentHTML|document\.write|\beval\(", js)


def test_every_choice_has_examples():
    assert set(catalog.PAGE_EXAMPLES) == set(catalog.SCOPES) and all(len(v) == 3 for v in catalog.PAGE_EXAMPLES.values())


def test_web_process_stays_light():
    import subprocess
    import sys
    code = "import web_app, sys; print([m for m in ('streamlit', 'faiss', 'torch', 'search_logic') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(web_app.__file__).parent)
    assert out.stdout.strip() == "[]", out.stderr


def test_guide_names_real_tools_addresses_and_limits(web):
    import access
    import mcp_server
    import search_api
    r = web.get("/developers")
    assert r.status_code == 200 and "{anon}" not in r.text and f"{access.LIMITS['free']:,}" in r.text
    routes = {getattr(x, "path", "") for x in search_api.app.routes}
    assert set(re.findall(r"<code>(?:POST|GET) (/[\w/]+)</code>", r.text)) <= routes
    tools = {t.name for t in search_api.mcp._tool_manager.list_tools()}
    assert set(re.findall(r"<tr><td><code>(\w+)</code>", r.text.split("What the assistant can do")[1].split("</table>")[0])) == tools
    assert all((f"<code>{s}</code>" in r.text) == (s != "Patents") for s in mcp_server.SOURCES)      # not loaded here


def test_database_colours_are_readable_on_a_selected_result():
    for color in catalog.SOURCE_COLORS.values():
        c = web_app._readable(color)
        assert (web_app._light("#ECE8F5") + 0.05) / (web_app._light(c) + 0.05) >= 4.5


def test_people_shows_everyone_and_never_a_wrong_last_author():
    names, whole = web_app.people({"source": "PubMed", "authors": "Ann O'Brien; Roberta Della Marca; Sam Hill Jr"})
    assert names == ["Ann O\u2019Brien", "Roberta Della Marca", "Sam Hill Jr"]
    assert whole
    cut = {"source": "BioRxiv", "authors": ("Lee, C.; " * 80)[:600], "journal": "bioRxiv"}      # as stored: cut at 600 characters
    assert web_app.people(cut)[1] is False and set(web_app.people(cut)[0]) == {"C. Lee"}
    assert web_app.people({"source": "OpenAlex", "authors": ", ".join(["Ann Lee"] * 30)})[1] is False
    assert web_app.people({"source": "GEO", "authors": "N/A"})[0] == []
