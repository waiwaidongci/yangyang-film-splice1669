-- Versioned canonical checksums carry a "sha256-2:" prefix and exceed 64 chars.
-- Existing approved batches keep their historical checksum values untouched.
ALTER TABLE datasets ALTER COLUMN checksum TYPE varchar(128);

-- Deterministic content fingerprint for a run request. Re-posting the same
-- batch and parameters reuses the run instead of creating a second result,
-- even when the caller supplies no Idempotency-Key header. A plain unique
-- index still allows the NULLs of runs created before this migration.
ALTER TABLE runs ADD COLUMN IF NOT EXISTS fingerprint char(64);
CREATE UNIQUE INDEX IF NOT EXISTS runs_fingerprint ON runs (fingerprint);
