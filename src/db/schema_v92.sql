-- schema_v92: timestamp proofs (`handbuch/nachweise.md`, plan §4 Teil B). New tables only; nothing existing changes.
--
-- **Never deleted by a cascade from elsewhere:** deleting a document sets `evidence.document_id` to NULL; deleting a
-- collection or folder leaves the rows (`context_id`, `root_id` carry no foreign key). Only deleting the proof itself
-- removes its paths (`evidence_proofs`), and only deleting a case removes its items.
-- Numbers of proofs, rounds and cases are never given again (`AUTOINCREMENT`): cases, other devices and sealed
-- values (their associated data names the row) refer to them.
-- Encrypted columns (`*_enc`) are `enc:v1:` values of `core/src/secrets.rs` under the fixed evidence key of version
-- `key_gen` (`evidence/keys.rs`), associated data `<table>.<column>.<id>`. Open: hashes, times, states.
--
-- `evidence`: one row per stamped version of a file (its five leaves, `evidence/fields.rs`).
--   `sha256`/`byte_size` the file; `meta_sha256` hash of the whole record (finds duplicates, `UNIQUE`).
--   `meta_enc` the record (path, device, place, rest; JSON of `fields::Record`), `nonces_enc` the five nonces (hex).
--   `device_id` the installation that stamped it; `document_id` the document while it exists.
--   `superseded_by` the newer version of the same file (changed). `why` existing | new | changed | capture.
--   `seen_at` device time in ms (a statement only: the date comes from the block). `state` open | sent | stamped.
-- `stamp_rounds`: one Merkle tree sent to the calendars. `root` UNIQUE (a received round is matched by its root).
--   `calendars_enc` JSON {uri: hex of the calendar's timestamp from the root (ops + attestations, `ots.rs`)}.
--   `state` pending | confirming (a block known, its following blocks missing) | complete | failed.
--   `confirmed_by` calendars whose Bitcoin attestation checked, each in its own block (goal 2: two independent ones).
--   `checked_at` last upgrade attempt (unix s), `tries` attempts without news (also failed ones).
-- `stamp_round_blocks`: the blocks a round's calendars confirmed in (calendars bundle on their own, so two may name
--   different blocks): `header` (80 bytes) checked by `evidence/block.rs`, `follow_headers` the 11 following ones
--   (880 bytes; NULL while missing = confirming), so date and depth check without network. The date is the earliest
--   fully checked block.
-- `evidence_lease`: the one pass at work on the proofs (two programs on one data folder never send a round twice);
--   `holder` one running program, `expires_at` (ms) renewed while it works.
-- `evidence_proofs`: per round a row is in, its path from the row's root to the round's root (`ots::encode_ops`).
-- `evidence_cases`/`evidence_case_items`: a case and its items (AP5); the paid fields are the purchase ledger
--   (`handbuch/kauf.md`): `paid` NULL | single | subscription | device, `paid_items` JSON list of file hashes the
--   purchase covers, `refunded_transactions` JSON list of refunded transactions (only grows).
CREATE TABLE evidence (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  sha256 TEXT NOT NULL,
  byte_size INTEGER NOT NULL,
  meta_sha256 TEXT NOT NULL,
  meta_enc TEXT NOT NULL,
  nonces_enc TEXT NOT NULL,
  device_id TEXT NOT NULL,
  document_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
  superseded_by INTEGER REFERENCES evidence(id),
  context_id INTEGER,
  root_id INTEGER,
  why TEXT NOT NULL CHECK (why IN ('existing', 'new', 'changed', 'capture')),
  seen_at INTEGER NOT NULL,
  state TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'sent', 'stamped')),
  key_gen INTEGER NOT NULL,
  UNIQUE (sha256, meta_sha256)
);
CREATE INDEX idx_evidence_open ON evidence(id) WHERE state = 'open';
CREATE INDEX idx_evidence_doc ON evidence(document_id);
CREATE INDEX idx_evidence_sha ON evidence(sha256);

CREATE TABLE stamp_rounds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  root BLOB NOT NULL UNIQUE,
  leaves INTEGER NOT NULL,
  sent_at INTEGER NOT NULL,
  calendars_enc TEXT NOT NULL,
  state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'confirming', 'complete', 'failed')),
  confirmed_by INTEGER NOT NULL DEFAULT 0,
  checked_at INTEGER,
  tries INTEGER NOT NULL DEFAULT 0,
  key_gen INTEGER NOT NULL
);

CREATE TABLE stamp_round_blocks (
  round_id INTEGER NOT NULL REFERENCES stamp_rounds(id),
  height INTEGER NOT NULL,
  header BLOB NOT NULL,
  follow_headers BLOB,
  PRIMARY KEY (round_id, height)
);

CREATE TABLE evidence_lease (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  holder TEXT NOT NULL,
  expires_at INTEGER NOT NULL
);

CREATE TABLE evidence_proofs (
  evidence_id INTEGER NOT NULL REFERENCES evidence(id) ON DELETE CASCADE,
  round_id INTEGER NOT NULL REFERENCES stamp_rounds(id),
  proof_enc TEXT NOT NULL,
  key_gen INTEGER NOT NULL,
  PRIMARY KEY (evidence_id, round_id)
);
CREATE INDEX idx_evidence_proofs_round ON evidence_proofs(round_id);

CREATE TABLE evidence_cases (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  uuid TEXT NOT NULL UNIQUE,
  title_enc TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  paid TEXT CHECK (paid IS NULL OR paid IN ('single', 'subscription', 'device')),
  transaction_id TEXT,
  receipt TEXT,
  paid_at INTEGER,
  paid_items TEXT,
  refunded_transactions TEXT NOT NULL DEFAULT '[]',
  report_path TEXT,
  report_at INTEGER,
  report_lang TEXT,
  key_gen INTEGER NOT NULL
);

CREATE TABLE evidence_case_items (
  case_id INTEGER NOT NULL REFERENCES evidence_cases(id) ON DELETE CASCADE,
  evidence_id INTEGER REFERENCES evidence(id),
  remote_device TEXT,
  remote_evidence INTEGER,
  shown_enc TEXT NOT NULL,
  hash_only INTEGER NOT NULL DEFAULT 0,
  position INTEGER NOT NULL,
  PRIMARY KEY (case_id, position)
);
CREATE INDEX idx_evidence_case_items_evidence ON evidence_case_items(evidence_id);
