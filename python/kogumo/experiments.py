# SPDX-License-Identifier: Apache-2.0
"""Experiment-loop bookkeeping: locked split, log, leaderboard, report.

The harness is deliberately thin and dependency-free. It does not run
models; it enforces the bookkeeping an honest experiment loop needs:

- a session directory with ``session.json`` locking the task, the
  primary metric, its direction, and a fingerprint of the validation
  row ids, fixed before the first experiment runs;
- ``experiments.jsonl``, one JSON record per experiment, where a
  successful record must carry the session's split fingerprint
  (a missing or differing fingerprint is refused), duplicate names
  are refused, and an optional experiment budget is enforced.
  Failed records may omit the fingerprint; they are then written
  unverified, never stamped with the locked fingerprint;
- ``leaderboard.md`` and ``report_facts.json`` generated from the
  log, so every number in a report is computed here, not retyped by
  whoever (or whatever agent) writes the prose around it.

The R package mirrors this surface (``kogumo_experiment_session()``
and friends) over the same on-disk schema; a shared fixture proves
both languages read the same log and agree on the best experiment
and the leaderboard text.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
SESSION_FILE = "session.json"
LOG_FILE = "experiments.jsonl"
LEADERBOARD_FILE = "leaderboard.md"
REPORT_FILE = "report_facts.json"

_TASKS = ("regression", "classification")
# Lane kinds. The dumb baseline (kind "baseline") is the reference,
# not a competitor. Internal kinds are kogumo setups; external
# challengers (ridge, trees, other foundation models) record as
# kind "external" so best-internal vs best-external is mechanical.
INTERNAL_KINDS = ("tier", "features", "boost", "ensemble",
                  "conformal", "calibration")
EXTERNAL_KIND = "external"
_DIRECTIONS = ("lower", "higher")
_STATUSES = ("success", "failed")


def split_fingerprint(row_ids) -> str:
    """Fingerprint a locked split from its validation row ids.

    The canonical form is the ids as strings joined by newlines with
    a trailing newline, hashed with MD5. The R mirror
    (``kogumo_split_fingerprint()``) produces the identical digest,
    so a session started in one language accepts records from the
    other. This is an identity check, not a security mechanism.
    """
    ids = [str(row_id) for row_id in row_ids]
    if not ids:
        raise ValueError("row_ids must be non-empty")
    payload = ("\n".join(ids) + "\n").encode("utf-8")
    return hashlib.md5(payload).hexdigest()


def _check_choice(value, choices, name):
    if value not in choices:
        raise ValueError(
            f"{name} must be one of {list(choices)}, got {value!r}")
    return value


def _jsonable(value, name):
    """Return value if it round-trips through JSON, else raise."""
    try:
        text = json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be JSON-serializable: {exc}") from exc
    return json.loads(text)


def _read_session(directory: Path) -> dict:
    path = directory / SESSION_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"no experiment session at {directory} "
            f"(missing {SESSION_FILE}); start one with "
            "start_experiment_session()")
    session = json.loads(path.read_text(encoding="utf-8"))
    if session.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported session schema_version "
            f"{session.get('schema_version')!r} in {path}")
    return session


def _read_records(directory: Path) -> list[dict]:
    path = directory / LOG_FILE
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _resolve_dir(session) -> Path:
    if isinstance(session, ExperimentSession):
        return session.directory
    return Path(session)


def start_experiment_session(directory, *, task, metric,
                             direction="lower", validation_ids=None,
                             fingerprint=None, max_experiments=None,
                             steering=None, overwrite=False):
    """Start an experiment session and lock its split.

    Parameters
    ----------
    directory : str or Path
        Session directory, created if needed. Holds ``session.json``,
        ``experiments.jsonl``, and the generated report files.
    task : {"regression", "classification"}
    metric : str
        Name of the primary selection metric, for example ``"rmse"``
        or ``"log_loss"``. Every successful record's ``score`` is
        this metric on the locked validation rows.
    direction : {"lower", "higher"}
        Whether lower or higher scores are better.
    validation_ids : iterable, optional
        Row ids of the locked validation split; fingerprinted with
        :func:`split_fingerprint`. Exactly one of ``validation_ids``
        and ``fingerprint`` is required.
    fingerprint : str, optional
        A precomputed split fingerprint, for example from R.
    max_experiments : int or None
        Optional budget. Recording beyond it is refused; failed
        experiments count against the budget.
    steering : list of str, optional
        User facts and directions recorded with the session.
    overwrite : bool
        Replace an existing session in ``directory``, discarding its
        log. Without it, an existing session is an error.

    Returns
    -------
    ExperimentSession
    """
    _check_choice(task, _TASKS, "task")
    _check_choice(direction, _DIRECTIONS, "direction")
    if not isinstance(metric, str) or not metric:
        raise ValueError("metric must be a non-empty string")
    if (validation_ids is None) == (fingerprint is None):
        raise ValueError(
            "pass exactly one of validation_ids and fingerprint")
    n_validation = None
    if validation_ids is not None:
        ids = list(validation_ids)
        fingerprint = split_fingerprint(ids)
        n_validation = len(ids)
    if max_experiments is not None:
        if not isinstance(max_experiments, int) or max_experiments < 1:
            raise ValueError("max_experiments must be a positive int")
    steering = list(steering) if steering is not None else []
    if not all(isinstance(note, str) for note in steering):
        raise ValueError("steering must be a list of strings")

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / SESSION_FILE).exists() and not overwrite:
        raise FileExistsError(
            f"experiment session already exists at {directory}; "
            "pass overwrite=True to discard it and start over")
    session = {
        "schema_version": SCHEMA_VERSION,
        "task": task,
        "metric": metric,
        "direction": direction,
        "split_fingerprint": fingerprint,
        "n_validation": n_validation,
        "max_experiments": max_experiments,
        "steering": steering,
        "created_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
    }
    (directory / SESSION_FILE).write_text(
        json.dumps(session, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (directory / LOG_FILE).write_text("", encoding="utf-8")
    return ExperimentSession(directory)


def record_experiment(session, name, *, kind, score=None, metrics=None,
                      config=None, status="success", seconds=None,
                      note="", fingerprint=None):
    """Append one experiment record to a session log.

    ``score`` is the primary metric on the locked validation rows
    and is required for ``status="success"``, as is ``fingerprint``
    (pass ``split_fingerprint(validation_ids)`` for the rows the
    score was computed on); a missing or differing fingerprint is
    refused, so a successful record is always verified against the
    locked split. Failed experiments record ``score=None``, may
    omit ``fingerprint``, and are then written with
    ``split_fingerprint=None`` and ``fingerprint_verified=False``
    instead of being stamped with the locked fingerprint.
    Duplicate names and records beyond the session budget are
    refused. Returns the record as written.
    """
    directory = _resolve_dir(session)
    locked = _read_session(directory)
    _check_choice(status, _STATUSES, "status")
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    if not isinstance(kind, str) or not kind:
        raise ValueError("kind must be a non-empty string")
    if fingerprint is not None and \
            fingerprint != locked["split_fingerprint"]:
        raise ValueError(
            "split fingerprint mismatch: this experiment was scored "
            "on different validation rows than the session locked "
            f"({fingerprint} != {locked['split_fingerprint']}); "
            "refusing to record it on this leaderboard")
    if status == "success":
        if score is None or not math.isfinite(float(score)):
            raise ValueError(
                "a successful experiment needs a finite score")
        score = float(score)
        if fingerprint is None:
            raise ValueError(
                "a successful experiment needs fingerprint="
                "split_fingerprint(validation_ids) for the rows it "
                "was scored on; refusing to record an unverified "
                "score on this leaderboard")
    elif score is not None:
        raise ValueError("a failed experiment records score=None")
    if seconds is not None:
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("seconds must be a non-negative number")
    records = _read_records(directory)
    if any(record["name"] == name for record in records):
        raise ValueError(
            f"experiment {name!r} is already recorded; names are "
            "unique so the leaderboard stays unambiguous")
    budget = locked.get("max_experiments")
    if budget is not None and len(records) >= budget:
        raise ValueError(
            f"experiment budget exhausted ({budget} recorded); "
            "raise max_experiments deliberately or stop and report")
    record = {
        "name": name,
        "kind": kind,
        "status": status,
        "score": score,
        "metrics": _jsonable(metrics or {}, "metrics"),
        "config": _jsonable(config or {}, "config"),
        "seconds": seconds,
        "note": str(note),
        "split_fingerprint": fingerprint,
        "fingerprint_verified": fingerprint is not None,
    }
    with (directory / LOG_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def add_steering(session, note):
    """Record a user fact or direction on the session. Returns it."""
    directory = _resolve_dir(session)
    locked = _read_session(directory)
    locked.setdefault("steering", []).append(str(note))
    (directory / SESSION_FILE).write_text(
        json.dumps(locked, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return locked["steering"]


def _ranked(session, records):
    scored = [r for r in records
              if r["status"] == "success" and r["score"] is not None]
    reverse = session["direction"] == "higher"
    return sorted(scored, key=lambda r: r["score"], reverse=reverse)


def best_experiment(session):
    """Return the best successful record, or None if there is none."""
    directory = _resolve_dir(session)
    ranked = _ranked(_read_session(directory), _read_records(directory))
    return ranked[0] if ranked else None


def _fmt_score(score):
    return f"{score:.6f}"


def experiment_leaderboard(session) -> str:
    """Render the leaderboard as markdown, best first, failures kept."""
    directory = _resolve_dir(session)
    locked = _read_session(directory)
    records = _read_records(directory)
    ranked = _ranked(locked, records)
    ranked_names = {r["name"] for r in ranked}
    failed = [r for r in records if r["name"] not in ranked_names]
    direction = "lower is better" if locked["direction"] == "lower" \
        else "higher is better"
    lines = [
        f"# Leaderboard ({len(ranked)} successful, "
        f"{len(failed)} failed)",
        f"Task: {locked['task']}; metric: {locked['metric']} "
        f"({direction}); split: {locked['split_fingerprint']}",
        "",
        "| rank | experiment | kind | score | seconds | |",
        "|---|---|---|---|---|---|",
    ]
    best_score = ranked[0]["score"] if ranked else None
    for rank, record in enumerate(ranked, 1):
        seconds = "" if record.get("seconds") is None \
            else f"{record['seconds']:.1f}"
        flag = ("best" if rank == 1 else
                "tied" if record["score"] == best_score else "")
        lines.append(
            f"| {rank} | {record['name']} | {record['kind']} | "
            f"{_fmt_score(record['score'])} | {seconds} | {flag} |")
    for record in failed:
        note = (record.get("note") or record["status"]).splitlines()
        lines.append(
            f"| - | {record['name']} | {record['kind']} | - | "
            f"{'' if record.get('seconds') is None else format(record['seconds'], '.1f')} | "
            f"{note[0][:60] if note else record['status']} |")
    return "\n".join(lines) + "\n"


def write_experiment_report(session) -> dict:
    """Write leaderboard.md and report_facts.json; return the facts.

    Every number a report shows comes from this dict, computed from
    the log. Prose around it is the author's; the numbers are not.
    """
    directory = _resolve_dir(session)
    locked = _read_session(directory)
    records = _read_records(directory)
    ranked = _ranked(locked, records)
    best = ranked[0] if ranked else None
    baselines = [r for r in ranked if r["kind"] == "baseline"]
    baseline = baselines[0] if baselines else None
    improvement = None
    if best is not None and baseline is not None:
        if locked["direction"] == "lower":
            improvement = baseline["score"] - best["score"]
        else:
            improvement = best["score"] - baseline["score"]
    internal = [r for r in ranked if r["kind"] in INTERNAL_KINDS]
    external = [r for r in ranked if r["kind"] == EXTERNAL_KIND]
    best_internal = internal[0] if internal else None
    best_external = external[0] if external else None
    improvement_external = None
    if best_internal is not None and best_external is not None:
        if locked["direction"] == "lower":
            improvement_external = (best_internal["score"]
                                    - best_external["score"])
        else:
            improvement_external = (best_external["score"]
                                    - best_internal["score"])
    facts = {
        "schema_version": SCHEMA_VERSION,
        "task": locked["task"],
        "metric": locked["metric"],
        "direction": locked["direction"],
        "split_fingerprint": locked["split_fingerprint"],
        "n_validation": locked.get("n_validation"),
        "n_experiments": len(records),
        "n_success": len(ranked),
        "n_failed": len(records) - len(ranked),
        # Records written before fingerprint verification was
        # mandatory have no fingerprint_verified field; they count
        # as unverified, as do failed records recorded without one.
        "n_unverified_fingerprint": sum(
            1 for r in records
            if not r.get("fingerprint_verified")),
        "max_experiments": locked.get("max_experiments"),
        "steering": locked.get("steering", []),
        "baseline": baseline,
        "best": best,
        "improvement_vs_baseline": improvement,
        "best_internal": best_internal,
        "best_external": best_external,
        "improvement_external_vs_internal": improvement_external,
        "leaderboard": [
            {"rank": rank, "name": r["name"], "kind": r["kind"],
             "score": r["score"], "seconds": r.get("seconds")}
            for rank, r in enumerate(ranked, 1)
        ],
        "failed": [
            {"name": r["name"], "kind": r["kind"],
             "note": r.get("note", "")}
            for r in records
            if r["name"] not in {x["name"] for x in ranked}
        ],
    }
    (directory / LEADERBOARD_FILE).write_text(
        experiment_leaderboard(directory), encoding="utf-8")
    (directory / REPORT_FILE).write_text(
        json.dumps(facts, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return facts


class ExperimentSession:
    """Handle on an experiment session directory.

    Thin wrapper over the module functions; the directory and its
    files are the state, so a session survives across processes,
    agents, and languages.
    """

    def __init__(self, directory):
        self.directory = Path(directory)
        _read_session(self.directory)

    @property
    def session(self) -> dict:
        """The locked session dict from session.json."""
        return _read_session(self.directory)

    def record(self, name, **kwargs) -> dict:
        """Record one experiment; see :func:`record_experiment`."""
        return record_experiment(self.directory, name, **kwargs)

    def add_steering(self, note):
        """Record a user fact or direction on the session."""
        return add_steering(self.directory, note)

    def leaderboard(self) -> str:
        """Leaderboard markdown, best first, failures kept."""
        return experiment_leaderboard(self.directory)

    def best(self):
        """Best successful record, or None."""
        return best_experiment(self.directory)

    def write_report(self) -> dict:
        """Write leaderboard.md and report_facts.json; return facts."""
        return write_experiment_report(self.directory)

    def __repr__(self):
        locked = self.session
        return (f"ExperimentSession({str(self.directory)!r}, "
                f"task={locked['task']!r}, "
                f"metric={locked['metric']!r})")
