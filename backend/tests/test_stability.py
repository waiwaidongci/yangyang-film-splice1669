"""Regression tests for order/name-independent batch computation and release.

The scanner team re-exports the same film batch under different file names and
row orders. Holdout membership, holdout recall, the review list and the scanner
route for any given fragment must remain stable, while re-posting a batch must
not create a second current result.
"""
from collections import Counter

import pytest

from src.domain import algorithm
from src.domain.contract import Parameters
from src.domain.decision import handoff
from src.domain.fixture import sample_rows
from src.domain.stability import canonical_checksum, content_digest, run_fingerprint
from src.schemas.datasets import DatasetInput
from src.services.datasets import prepare


@pytest.fixture(scope="module")
def rows():
    return sample_rows()


@pytest.fixture(scope="module")
def params():
    return Parameters()


def by_id(result):
    return {record["id"]: record for record in result["records"]}


def holdout_content(result, source):
    source_by_id = {row["id"]: row for row in source}
    return {content_digest(source_by_id[record["id"]]) for record in result["records"]}


def test_shuffled_upload_is_byte_identical(rows, params):
    base = algorithm.evaluate(rows, params)
    shuffled = algorithm.evaluate(rows[::-1], params)

    assert shuffled == base
    assert by_id(base) == by_id(shuffled)
    # Release records carry a canonical id order, not the upload position.
    assert [record["id"] for record in base["records"]] == sorted(by_id(base))


def test_renamed_upload_keeps_holdout_metrics_and_routes(rows, params):
    base = algorithm.evaluate(rows, params)
    renamed_rows = [{**row, "id": "night-" + row["id"]} for row in rows]
    renamed = algorithm.evaluate(renamed_rows, params)

    # The same fragments land in the holdout regardless of their id labels.
    assert holdout_content(base, rows) == holdout_content(renamed, renamed_rows)
    assert renamed["metrics"] == base["metrics"]
    assert renamed["diagnostics"]["confusion_matrix_tn_fp_fn_tp"] == \
        base["diagnostics"]["confusion_matrix_tn_fp_fn_tp"]
    assert Counter(r["route"] for r in renamed["records"]) == \
        Counter(r["route"] for r in base["records"])

    base_by_content = {
        content_digest(next(row for row in rows if row["id"] == record["id"])): record
        for record in base["records"]
    }
    renamed_lookup = {row["id"]: row for row in renamed_rows}
    for record in renamed["records"]:
        counterpart = base_by_content[content_digest(renamed_lookup[record["id"]])]
        assert record["route"] == counterpart["route"]
        assert record["review"] == counterpart["review"]
        assert record["probability_slow_lane"] == counterpart["probability_slow_lane"]


def test_rename_and_shuffle_combined_is_deterministic(rows, params):
    combo = [{**row, "id": "z9-" + row["id"]} for row in rows[::-1]]
    first = algorithm.evaluate(combo, params)
    second = algorithm.evaluate(combo[::-1], params)

    assert first == second
    assert first["metrics"] == algorithm.evaluate(rows, params)["metrics"]


def test_review_list_and_handoff_are_stable_and_sorted(rows, params):
    base = handoff(algorithm.evaluate(rows, params))
    shuffled = handoff(algorithm.evaluate(rows[::-1], params))

    assert shuffled == base
    assert base["review_ids"] == sorted(base["review_ids"])


def test_checksum_ignores_order_and_file_name(rows):
    _, first = prepare(DatasetInput(name="reel-F38-splices.csv", rows=rows))
    _, reordered = prepare(DatasetInput(name="night-shift-export.csv", rows=rows[::-1]))

    assert first == reordered
    assert first.startswith("sha256-2:")


def test_run_fingerprint_dedupes_same_request_only(rows, params):
    checksum = canonical_checksum(rows)
    same_name_reordered = canonical_checksum(rows[::-1])
    payload = params.model_dump()

    assert run_fingerprint(checksum, payload) == run_fingerprint(same_name_reordered, payload)
    assert run_fingerprint(checksum, {**payload, "max_depth": 4}) != \
        run_fingerprint(checksum, payload)


def test_two_full_runs_finish_under_two_seconds(rows, params):
    import time

    start = time.perf_counter()
    algorithm.evaluate(rows, params)
    algorithm.evaluate(rows[::-1], params)
    assert time.perf_counter() - start < 2.0


@pytest.mark.parametrize("depth", [1, 3, 7])
def test_stability_holds_across_parameter_values(rows, depth):
    params = Parameters(max_depth=depth)
    base = algorithm.evaluate(rows, params)
    shuffled = algorithm.evaluate(rows[::-1], params)

    assert shuffled == base
