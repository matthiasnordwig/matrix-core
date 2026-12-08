-- schema_v94: one proof for the same file in several collections (`handbuch/nachweise.md` „Ablage und Schlüssel“).
--
-- `evidence_documents` links a proof row to every document that holds its file: the same file (bytes, path, device,
-- place, rest of the record but the time it was noted) read into several collections is one row that each document
-- points to, not a row per collection. It replaces the column `evidence.document_id` (one document per row); the
-- links are filled from it here, without the evidence key (nothing sealed is read). Rows that became duplicates
-- before (a copy noted one pass later) stay as they are, each with its document.
--
-- **Still never deleted by a cascade from elsewhere:** deleting a document deletes its links only, the row stays
-- (also without any link: the file was deleted from Matrix, its proof is kept and backed up). Deleting a row deletes
-- its links. Not by a key column `document_id` in `UNIQUE (sha256, meta_sha256)`: rows of a backup have no document,
-- restoring the same backup twice must find them by file and record alone.
CREATE TABLE evidence_documents (
  evidence_id INTEGER NOT NULL REFERENCES evidence(id) ON DELETE CASCADE,
  document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  PRIMARY KEY (evidence_id, document_id)
) WITHOUT ROWID;
CREATE INDEX idx_evidence_documents_doc ON evidence_documents(document_id, evidence_id);

INSERT INTO evidence_documents (evidence_id, document_id)
  SELECT id, document_id FROM evidence WHERE document_id IS NOT NULL AND document_id IN (SELECT id FROM documents);

DROP INDEX idx_evidence_doc;
ALTER TABLE evidence DROP COLUMN document_id;
