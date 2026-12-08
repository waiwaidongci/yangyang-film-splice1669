"""Dedup behaviour of run submission without requiring a live database."""
from contextlib import contextmanager

import pytest
from psycopg.errors import UniqueViolation

from src.domain.stability import run_fingerprint
from src.errors import Problem
from src.models import runs as runs_model
from src.services import runs as runs_service


ACTOR = "analyst-1"
CHECKSUMS = {depth: run_fingerprint("ck", {"max_depth": depth}) for depth in (3, 4, 7)}


class Params:
    def __init__(self, depth):
        self._depth = depth

    def model_dump(self):
        return {"max_depth": self._depth}


def make_input(dataset_id="ds-1", depth=3):
    return type("RunInput", (), {"dataset_id": dataset_id, "parameters": Params(depth)})()


class FakeResult:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class FakeConn:
    def __init__(self):
        self.rows = []
        self.fail_next_insert = False

    @contextmanager
    def transaction(self):
        yield

    def execute(self, sql, args=()):
        statement = sql.strip()
        if statement.startswith("SELECT") and "request_key=%s" in statement:
            actor, key = args
            return FakeResult(next(
                (r for r in self.rows if r["created_by"] == actor and r["request_key"] == key), None,
            ))
        if statement.startswith("SELECT") and "fingerprint=%s" in statement:
            (fingerprint,) = args
            return FakeResult(next((r for r in self.rows if r["fingerprint"] == fingerprint), None))
        if statement.startswith("INSERT"):
            if self.fail_next_insert:
                self.fail_next_insert = False
                raise UniqueViolation("duplicate key value")
            run_id, dataset_id, parameters, actor, key, fingerprint = args
            row = {
                "id": run_id, "dataset_id": dataset_id,
                # Real psycopg returns jsonb as plain Python objects on read.
                "parameters": getattr(parameters, "obj", parameters),
                "state": "queued", "attempts": 0, "created_at": None,
                "finished_at": None, "failure": None,
                "created_by": actor, "request_key": key, "fingerprint": fingerprint,
            }
            self.rows.append(row)
            return FakeResult(row)
        raise AssertionError(f"Unexpected SQL: {statement[:40]}")


@pytest.fixture
def conn():
    return FakeConn()


def test_first_submission_is_created(conn):
    run, created, reason = runs_model.enqueue(conn, make_input(), ACTOR, None, CHECKSUMS[3])

    assert created is True
    assert reason == "new"
    assert len(conn.rows) == 1


def test_retry_without_key_reuses_same_run(conn):
    first, _, _ = runs_model.enqueue(conn, make_input(), ACTOR, None, CHECKSUMS[3])
    second, created, reason = runs_model.enqueue(conn, make_input(), ACTOR, None, CHECKSUMS[3])

    assert created is False
    assert reason == "fingerprint"
    assert second["id"] == first["id"]
    assert len(conn.rows) == 1


def test_same_content_with_another_key_still_reuses(conn):
    first, _, _ = runs_model.enqueue(conn, make_input(), ACTOR, None, CHECKSUMS[3])
    run, created, reason = runs_model.enqueue(conn, make_input(), ACTOR, "some-key", CHECKSUMS[3])

    assert created is False
    assert reason == "fingerprint"
    assert run["id"] == first["id"]
    assert len(conn.rows) == 1


def test_reused_key_with_different_parameters_takes_key_path(conn):
    runs_model.enqueue(conn, make_input(depth=4), ACTOR, "key-xyz", CHECKSUMS[4])
    run, created, reason = runs_model.enqueue(conn, make_input(depth=7), ACTOR, "key-xyz", CHECKSUMS[7])

    assert created is False
    assert reason == "key"
    assert len(conn.rows) == 1


def test_unique_index_race_collapses_onto_existing_run(conn):
    existing, _, _ = runs_model.enqueue(conn, make_input(depth=4), ACTOR, "key-2", CHECKSUMS[4])
    conn.fail_next_insert = True

    run, created, reason = runs_model.enqueue(conn, make_input(depth=4), ACTOR, None, CHECKSUMS[4])

    assert created is False
    assert reason == "fingerprint"
    assert run["id"] == existing["id"]
    assert len(conn.rows) == 1


class _ConnScope:
    def __init__(self, connection):
        self._connection = connection

    def __enter__(self):
        return self._connection

    def __exit__(self, *exc):
        return False


def test_service_raises_conflict_only_for_key_reuse(conn, monkeypatch):
    runs_model.enqueue(conn, make_input(depth=4), ACTOR, "key-xyz", CHECKSUMS[4])
    monkeypatch.setattr(
        runs_service, "pool",
        type("Pool", (), {"connection": staticmethod(lambda: _ConnScope(conn))}),
    )
    monkeypatch.setattr(
        runs_service, "datasets",
        type("Datasets", (), {"retrieve": staticmethod(lambda connection, dataset_id: {"checksum": "ck"})}),
    )
    monkeypatch.setattr(runs_service, "audit", type("Audit", (), {"record": staticmethod(lambda *a, **k: None)}))
    monkeypatch.setattr(runs_service, "wake_worker", lambda: None)

    with pytest.raises(Problem) as exc:
        runs_service.submit(make_input(depth=7), ACTOR, "key-xyz")
    assert exc.value.status == 409
    assert exc.value.code == "request_key_conflict"

    # Same content with no key reuses the run instead of raising.
    reused = runs_service.submit(make_input(depth=4), ACTOR, None)
    parameters = reused["parameters"]
    assert getattr(parameters, "obj", parameters) == {"max_depth": 4}
    assert len(conn.rows) == 1
