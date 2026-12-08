"""Order- and name-independent identity and holdout assignment.

A film batch must keep the same holdout membership, recall, review list and
scanner route for a given fragment even when the scanner software re-exports
the fragments in a different order or under different file names. Identity is
therefore derived from observation content, never from row position, dataset
name, the id label, or process-level hash randomisation.
"""
import hashlib
import json

# Buckets give a deterministic ~25% stratified holdout, mirroring the original
# ``test_size=0.25`` while depending only on fragment content.
HOLDOUT_BUCKETS = 4
HOLDOUT_RANK = 0
CHECKSUM_VERSION = 2
CHECKSUM_PREFIX = "sha256-2:"


def content_key(row):
    """Canonical content of one observation, excluding its export-time id."""
    payload = {field: value for field, value in row.items() if field != "id"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_digest(row):
    return hashlib.sha256(content_key(row).encode("utf-8")).hexdigest()


def canonical_checksum(rows):
    """Hash observation content independently of row order and file name.

    Each row is serialised with sorted keys, and the row-level digests are
    themselves sorted before hashing, so reordering the upload cannot change
    the batch identity. Observation ids stay part of the row payload.
    """
    row_digests = sorted(
        hashlib.sha256(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        for row in rows
    )
    digest = hashlib.sha256("".join(row_digests).encode("ascii")).hexdigest()
    return f"{CHECKSUM_PREFIX}{digest}"


def run_fingerprint(dataset_checksum, parameters):
    """Fingerprint a run request from batch content and algorithm parameters.

    Equal content (regardless of order or file name) plus equal parameters
    yields the same fingerprint, so re-posting a batch never produces a second
    result. File name and row position are deliberately excluded.
    """
    payload = json.dumps(
        {"checksum": dataset_checksum, "parameters": parameters},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_stratified_split(rows, labels):
    """Return deterministic (train, test) position indices keyed by content.

    Within each label class the rows are ranked by the hash of their
    measurement content, and every ``HOLDOUT_BUCKETS``-th row joins the
    holdout. The resulting fragment sets are identical for a reordered upload
    and for one whose ids were renamed, while each class still contributes
    roughly a quarter of its observations to the holdout.
    """
    by_class = {}
    for position, label in enumerate(labels):
        by_class.setdefault(int(label), []).append(position)
    train = []
    test = []
    for positions in by_class.values():
        ordered = sorted(positions, key=lambda i: content_digest(rows[i]))
        for rank, position in enumerate(ordered):
            if rank % HOLDOUT_BUCKETS == HOLDOUT_RANK:
                test.append(position)
            else:
                train.append(position)
    # Sorted indices keep the fitted tree and the exported rows reproducible.
    return sorted(train), sorted(test)
