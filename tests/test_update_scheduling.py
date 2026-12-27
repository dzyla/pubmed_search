"""PubMed yearly-release guard and the weekly-job runner (catch-up after a missed or failed run)."""
import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "update_database"))
import pubmed_release  # noqa: E402
import run_weekly  # noqa: E402


# --- PubMed: a new year's baseline must not be mixed into the existing index ---

def test_same_release_passes_through():
    files = ["pubmed26n0001.xml.gz", "pubmed26n1780.xml.gz"]
    assert pubmed_release.split_by_release(files, ["pubmed26n0001", "pubmed26n1779"]) == (files, [])


def test_new_release_is_held_back():
    files = ["pubmed27n0001.xml.gz", "pubmed26n1780.xml.gz", "pubmed27n1400.xml.gz"]
    keep, held = pubmed_release.split_by_release(files, ["pubmed26n0001"])
    assert keep == ["pubmed26n1780.xml.gz"]
    assert held == ["pubmed27n0001.xml.gz", "pubmed27n1400.xml.gz"]


def test_empty_index_accepts_the_newest_release_only():
    keep, held = pubmed_release.split_by_release(["pubmed26n0001.xml.gz", "pubmed27n0001.xml.gz"], [])
    assert keep == ["pubmed27n0001.xml.gz"] and held == ["pubmed26n0001.xml.gz"]


# --- weekly jobs ---

SUN, MON, NEXT_SUN = datetime(2026, 12, 13, 2, 5), datetime(2026, 12, 14, 2, 5), datetime(2026, 12, 20, 2, 5)


def test_due_logic_catches_up_and_keeps_the_sunday_rhythm():
    assert run_weekly.is_due(None, SUN)
    assert run_weekly.is_due(datetime(2026, 12, 6, 2, 5), SUN)
    assert not run_weekly.is_due(SUN, MON)                 # succeeded on Sunday
    assert run_weekly.is_due(datetime(2026, 12, 6, 2, 5), MON)   # Sunday was missed
    assert run_weekly.is_due(MON, NEXT_SUN)                # late run does not shift the schedule


def test_runner_records_success_only(tmp_path):
    ok, bad = [sys.executable, "-c", ""], [sys.executable, "-c", "raise SystemExit(3)"]
    assert run_weekly.run("job", bad, state_dir=str(tmp_path), now=SUN) == 3
    assert run_weekly.last_success("job", str(tmp_path)) is None
    assert run_weekly.run("job", ok, state_dir=str(tmp_path), now=MON) == 0
    assert run_weekly.last_success("job", str(tmp_path)) == MON
    # not due any more: the command is not started
    assert run_weekly.run("job", bad, state_dir=str(tmp_path), now=MON) == 0
    assert run_weekly.run("job", bad, state_dir=str(tmp_path), now=NEXT_SUN) == 3


def test_runner_refuses_a_second_copy(tmp_path):
    with run_weekly.lock("job", str(tmp_path)) as got:
        assert got
        marker = tmp_path / "ran"
        cmd = [sys.executable, "-c", f"open({str(marker)!r}, 'w')"]
        assert run_weekly.run("job", cmd, state_dir=str(tmp_path), now=SUN) == 0
        assert not marker.exists()


@pytest.mark.parametrize("name", ["", "../x", "a/b"])
def test_bad_job_names(name):
    with pytest.raises(ValueError):
        run_weekly.last_success(name, "/tmp")
