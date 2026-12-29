# SPDX-License-Identifier: Apache-2.0
"""Experiment harness tests (offline, no checkpoints)."""
import json
import shutil
from pathlib import Path

import pytest

from kogumo import (ExperimentSession, best_experiment,
                    experiment_leaderboard, record_experiment,
                    split_fingerprint, start_experiment_session,
                    write_experiment_report)

FIXTURE = Path(__file__).parent / "fixtures" / "experiment_session"


def test_fingerprint_matches_shared_fixture():
    # Same digest the R mirror produces for these ids; the fixture
    # session was locked with it.
    assert split_fingerprint([101, 102, 103, 104]) == \
        "47bfe0d34ba510c8a641200c705ef441"
    session = json.loads((FIXTURE / "session.json").read_text())
    assert session["split_fingerprint"] == \
        split_fingerprint([101, 102, 103, 104])


def test_fixture_leaderboard_and_best():
    expected = (FIXTURE / "leaderboard.md").read_text()
    assert experiment_leaderboard(FIXTURE) == expected
    best = best_experiment(FIXTURE)
    assert best["name"] == "atto-hgb-boost"
    assert best["score"] == pytest.approx(57.9)


def test_lane_facts_internal_vs_external(tmp_path):
    import shutil
    shutil.copytree(FIXTURE, tmp_path / "s")
    facts = write_experiment_report(tmp_path / "s")
    assert facts["best_internal"]["name"] == "atto-hgb-boost"
    assert facts["best_external"]["name"] == "ridge-external"
    # External worse here: negative improvement, stated plainly.
    assert facts["improvement_external_vs_internal"] == \
        pytest.approx(-1.1)
    assert facts["baseline"]["name"] == "median-baseline"


def test_lane_facts_no_external_is_null(tmp_path):
    session = start_experiment_session(
        tmp_path / "run", task="regression", metric="rmse",
        validation_ids=[1, 2, 3])
    fp = split_fingerprint([1, 2, 3])
    session.record("median-baseline", kind="baseline", score=10.0,
                   fingerprint=fp)
    session.record("atto", kind="tier", score=8.0, fingerprint=fp)
    facts = session.write_report()
    assert facts["best_internal"]["name"] == "atto"
    assert facts["best_external"] is None
    assert facts["improvement_external_vs_internal"] is None


def test_session_loop_and_report(tmp_path):
    session = start_experiment_session(
        tmp_path / "run", task="classification", metric="log_loss",
        validation_ids=["a", "b", "c"], max_experiments=3,
        steering=["user: costs are asymmetric"])
    fp = split_fingerprint(["a", "b", "c"])
    session.record("prior-baseline", kind="baseline", score=0.69,
                   seconds=0.1, fingerprint=fp)
    session.record("nano", kind="tier", score=0.41, seconds=9.0,
                   config={"tier": "nano", "seed": 0},
                   metrics={"brier": 0.13}, fingerprint=fp)
    session.add_steering("user: try lookup features")
    facts = session.write_report()
    assert facts["best"]["name"] == "nano"
    assert facts["improvement_vs_baseline"] == pytest.approx(0.28)
    assert facts["n_success"] == 2
    assert facts["steering"][-1] == "user: try lookup features"
    on_disk = json.loads(
        (tmp_path / "run" / "report_facts.json").read_text())
    assert on_disk["best"]["score"] == pytest.approx(0.41)
    assert (tmp_path / "run" / "leaderboard.md").is_file()
    # Reopening by directory works; state lives in the files.
    assert ExperimentSession(tmp_path / "run").best()["name"] == "nano"


def test_record_refusals(tmp_path):
    session = start_experiment_session(
        tmp_path / "run", task="regression", metric="rmse",
        validation_ids=[1, 2, 3], max_experiments=2)
    fp = split_fingerprint([1, 2, 3])
    session.record("atto", kind="tier", score=10.0, fingerprint=fp)
    with pytest.raises(ValueError, match="already recorded"):
        session.record("atto", kind="tier", score=9.0,
                       fingerprint=fp)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        session.record("other-split", kind="tier", score=1.0,
                       fingerprint=split_fingerprint([9, 9, 9]))
    with pytest.raises(ValueError, match="finite score"):
        session.record("no-score", kind="tier")
    session.record("failed-one", kind="features", status="failed",
                   note="boom")
    with pytest.raises(ValueError, match="budget exhausted"):
        session.record("one-too-many", kind="tier", score=1.0,
                       fingerprint=fp)
    # Failures stay visible, never rank.
    board = session.leaderboard()
    assert "failed-one" in board and "boom" in board
    assert session.best()["name"] == "atto"


def test_start_refusals(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        start_experiment_session(tmp_path / "x", task="regression",
                                 metric="rmse")
    start_experiment_session(tmp_path / "x", task="regression",
                             metric="rmse", validation_ids=[1])
    with pytest.raises(FileExistsError):
        start_experiment_session(tmp_path / "x", task="regression",
                                 metric="rmse", validation_ids=[1])
    start_experiment_session(tmp_path / "x", task="regression",
                             metric="rmse", validation_ids=[2],
                             overwrite=True)


def test_higher_direction_and_functional_api(tmp_path):
    directory = tmp_path / "auc"
    start_experiment_session(directory, task="classification",
                             metric="auc_ovr", direction="higher",
                             fingerprint=split_fingerprint([1, 2]))
    fp = split_fingerprint([1, 2])
    record_experiment(directory, "prior", kind="baseline", score=0.5,
                      fingerprint=fp)
    record_experiment(directory, "nano", kind="tier", score=0.9,
                      fingerprint=fp)
    facts = write_experiment_report(directory)
    assert facts["best"]["name"] == "nano"
    assert facts["improvement_vs_baseline"] == pytest.approx(0.4)


def test_fixture_copies_agree_with_r():
    r_fixture = (Path(__file__).resolve().parents[2] / "r" / "tests" /
                 "testthat" / "fixtures" / "experiment_session")
    if not r_fixture.is_dir():
        pytest.skip("R fixture not present in this install layout")
    for name in ("session.json", "experiments.jsonl",
                 "leaderboard.md"):
        assert (FIXTURE / name).read_bytes() == \
            (r_fixture / name).read_bytes(), name


def test_report_on_copied_fixture(tmp_path):
    target = tmp_path / "fixture-copy"
    shutil.copytree(FIXTURE, target)
    facts = write_experiment_report(target)
    assert facts["n_experiments"] == 6
    assert facts["n_failed"] == 2
    assert facts["failed"][0]["name"] == "broken-features"
    assert facts["improvement_vs_baseline"] == pytest.approx(4.6)
    # Fixture records predate mandatory verification: no
    # fingerprint_verified field, so all six count unverified.
    assert facts["n_unverified_fingerprint"] == 6


def test_fingerprint_mandatory_for_success(tmp_path):
    session = start_experiment_session(
        tmp_path / "run", task="regression", metric="rmse",
        validation_ids=[1, 2, 3])
    with pytest.raises(ValueError, match="needs fingerprint"):
        session.record("atto", kind="tier", score=8.0)
    fp = split_fingerprint([1, 2, 3])
    record = session.record("atto", kind="tier", score=8.0,
                            fingerprint=fp)
    assert record["split_fingerprint"] == fp
    assert record["fingerprint_verified"] is True
    # Failed records may omit it and are never self-stamped.
    failed = session.record("broken", kind="features",
                            status="failed", note="boom")
    assert failed["split_fingerprint"] is None
    assert failed["fingerprint_verified"] is False
    facts = session.write_report()
    assert facts["n_unverified_fingerprint"] == 1


def test_tie_flag_only_rank_one(tmp_path):
    session = start_experiment_session(
        tmp_path / "run", task="regression", metric="rmse",
        validation_ids=[1, 2, 3])
    fp = split_fingerprint([1, 2, 3])
    session.record("first", kind="tier", score=8.0, fingerprint=fp)
    session.record("second", kind="tier", score=8.0, fingerprint=fp)
    session.record("third", kind="tier", score=9.0, fingerprint=fp)
    board = session.leaderboard()
    assert "| 1 | first | tier | 8.000000 |  | best |" in board
    assert "| 2 | second | tier | 8.000000 |  | tied |" in board
    assert board.count("best") == 1
