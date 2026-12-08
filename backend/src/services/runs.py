from src.cache import wake_worker
from src.database import pool
from src.domain.stability import run_fingerprint
from src.errors import Problem
from src.models import audit, datasets, runs


def submit(data, actor_id, key):
    with pool.connection() as conn:
        dataset = datasets.retrieve(conn, data.dataset_id)
        if dataset is None:
            raise Problem(404, "dataset_missing", "Observation batch was not found.")
        parameters = data.parameters.model_dump()
        fingerprint = run_fingerprint(dataset["checksum"], parameters)
        run, created, reason = runs.enqueue(conn, data, actor_id, key, fingerprint)
        # Only an explicit Idempotency-Key reused with a different request is a
        # conflict. Same content arriving under no key (or another key) simply
        # reuses the run, so retrying a batch never adds another current result.
        if reason == "key" and (
            run["dataset_id"] != data.dataset_id or run["parameters"] != parameters
        ):
            raise Problem(409, "request_key_conflict", "Use a different idempotency key for this run.")
        if created:
            audit.record(conn, actor_id, "run.queued", run["id"], {"dataset_id": str(data.dataset_id)})
    if created:
        wake_worker()
    return run


def detail(run_id):
    with pool.connection() as conn:
        run = runs.retrieve(conn, run_id)
    if run is None:
        raise Problem(404, "run_missing", "Run was not found.")
    return run


def list_runs(state, limit, offset):
    with pool.connection() as conn:
        return runs.latest(conn, state.value if state else None, limit, offset)
