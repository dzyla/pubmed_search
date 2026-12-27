"""
Keeps PubMed's yearly releases apart.

NCBI replaces the whole baseline once a year (pubmed26nNNNN -> pubmed27nNNNN) and
restarts the update files. The new baseline re-issues every record, so adding its
files to an index built from the previous one would nearly double PubMed. Files of
another release are therefore held back until the new release is built separately
and swapped in.
"""
import re

_NAME = re.compile(r"pubmed(\d{2})n\d+")


def release_of(name: str) -> str:
    """'pubmed26n0001.xml.gz' -> '26'; '' for any other name."""
    m = _NAME.match(name)
    return m.group(1) if m else ""


def split_by_release(files: list, indexed_stems: list) -> tuple:
    """(files of the release already indexed, files held back). With nothing
    indexed yet, the newest release on the server is the one to build."""
    indexed = {release_of(s) for s in indexed_stems} - {""}
    offered = {release_of(f) for f in files} - {""}
    current = max(indexed or offered, default="")
    keep = [f for f in files if release_of(f) == current]
    return keep, [f for f in files if release_of(f) != current]
