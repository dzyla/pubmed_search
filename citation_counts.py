"""How often papers are cited, from Crossref (both web pages)."""
import time

from crossref.restful import Etiquette, Works

import mss_env

# Crossref polite pool: the contact address comes from MSS_CONTACT_EMAIL (none is sent when unset)
_etiquette_args = ('Manuscript Search', '1.0', 'https://www.zylalab.org')
my_etiquette = (Etiquette(*_etiquette_args, mss_env.contact_email()) if mss_env.contact_email()
                else Etiquette(*_etiquette_args))
works = Works(etiquette=my_etiquette)


# DOI -> (fetched_at, count). Successful lookups only, so a Crossref outage is
# retried on the next search. Shared across sessions; plain dict ops are atomic
# under the GIL, which is enough for the worker threads that call this.
_CITATION_CACHE: dict = {}
_CITATION_TTL_S = 24 * 3600
_CITATION_CACHE_MAX = 50_000


def get_citation_count(doi_str):
    if not doi_str or "arxiv" in str(doi_str):
        return 0
    cached = _CITATION_CACHE.get(doi_str)
    if cached and time.time() - cached[0] < _CITATION_TTL_S:
        return cached[1]
    try:
        paper_data = works.doi(doi_str)
    except Exception:
        return 0
    count = paper_data.get("is-referenced-by-count", 0) if paper_data else 0
    if len(_CITATION_CACHE) >= _CITATION_CACHE_MAX:
        _CITATION_CACHE.clear()
    _CITATION_CACHE[doi_str] = (time.time(), count)
    return count
