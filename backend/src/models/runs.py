from uuid import uuid4

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb


SUMMARY = "id, dataset_id, parameters, state, attempts, created_at, finished_at, failure"


def enqueue(conn, data, actor, key, fingerprint):
    """Insert a run or collapse onto an existing equivalent one.

    An explicit ``Idempotency-Key`` wins first so a reused key with a
    different request still reports a conflict. Otherwise the content
    fingerprint makes re-posting the same batch and parameters return the
    existing run, including requests that carry no key at all. Returns
    ``(run, created, reason)`` with reason in {"new", "key", "fingerprint"}.
    """
    params = Jsonb(data.parameters.model_dump())
    with conn.transaction():
        if key is not None:
            existing = conn.execute(
                f"SELECT {SUMMARY} FROM runs WHERE created_by=%s AND request_key=%s FOR UPDATE",
                (actor, key),
            ).fetchone()
            if existing is not None:
                return existing, False, "key"
        existing = conn.execute(
            f"SELECT {SUMMARY} FROM runs WHERE fingerprint=%s FOR UPDATE", (fingerprint,),
        ).fetchone()
        if existing is not None:
            return existing, False, "fingerprint"
        try:
            with conn.transaction():
                run = conn.execute(
                    f"""INSERT INTO runs(id,dataset_id,parameters,created_by,request_key,fingerprint)
                    VALUES (%s,%s,%s,%s,%s,%s) RETURNING {SUMMARY}""",
                    (uuid4(), data.dataset_id, params, actor, key, fingerprint),
                ).fetchone()
        except UniqueViolation:
            # A concurrent submission won the unique index race; share its run.
            existing = conn.execute(
                f"SELECT {SUMMARY} FROM runs WHERE fingerprint=%s", (fingerprint,),
            ).fetchone()
            if existing is None and key is not None:
                existing = conn.execute(
                    f"SELECT {SUMMARY} FROM runs WHERE created_by=%s AND request_key=%s", (actor, key),
                ).fetchone()
            return existing, False, "fingerprint"
        return run, True, "new"


def retrieve(conn, run_id, lock=False):
    statement = "SELECT * FROM runs WHERE id=%s FOR UPDATE" if lock else "SELECT * FROM runs WHERE id=%s"
    return conn.execute(statement, (run_id,)).fetchone()


def latest(conn, state, limit, offset):
    if state is None:
        query = f"SELECT {SUMMARY} FROM runs"
        args = ()
    else:
        query = f"SELECT {SUMMARY} FROM runs WHERE state=%s"
        args = (state,)
    return conn.execute(query + " ORDER BY created_at DESC,id DESC LIMIT %s OFFSET %s", (*args, limit, offset)).fetchall()


def claim(conn):
    job = conn.execute(
        """WITH candidate AS (
            SELECT id FROM runs
            WHERE state='queued' OR (state='running' AND lease_until<now() AND attempts<3)
            ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1
        ) UPDATE runs r SET state='running', attempts=r.attempts+1, claim_token=%s,
            lease_until=now()+interval '3 minutes'
        FROM candidate c WHERE r.id=c.id RETURNING r.*""", (uuid4(),),
    ).fetchone()
    if job is None:
        conn.execute(
            """UPDATE runs SET state='failed', failure='Worker lease expired three times.',
            finished_at=now(), claim_token=NULL, lease_until=NULL
            WHERE state='running' AND lease_until<now() AND attempts>=3"""
        )
    return job


def finish(conn, run_id, claim_token, report, failure):
    state = "failed" if failure else "succeeded"
    payload = Jsonb(report) if report is not None else None
    return conn.execute(
        """UPDATE runs SET state=%s, report=%s, failure=%s, finished_at=now(),
        lease_until=NULL, claim_token=NULL WHERE id=%s AND claim_token=%s AND state='running' RETURNING id""",
        (state, payload, failure, run_id, claim_token),
    ).fetchone()
