-- schema_v88: one document, all its places. The same file added again (an upload of the same bytes, a copy in
-- another shared folder) no longer becomes a second document: it becomes one more row of the document it gave the
-- first time (`services/.../commands/pipeline/places.rs`). So `source_files` gets its own id and holds one row per
-- place (path) of a document; the document counts as missing only when every place of it is missing
-- (`source_files.rs::FILE_PRESENT_SQL`). Duplicates stored before are merged when the database opens
-- (`places.rs::merge_duplicate_files` in core). No row references `source_files`, so the rebuild needs no
-- foreign-key juggling; its triggers and index are created again.
CREATE TABLE source_files_v88 (
    id            INTEGER PRIMARY KEY,
    document_id   INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    context_id    INTEGER NOT NULL REFERENCES contexts(id) ON DELETE CASCADE,
    path          TEXT    NOT NULL,
    byte_size     INTEGER NOT NULL,
    mtime_ns      INTEGER NOT NULL,
    sha256        TEXT    NOT NULL,
    missing_since INTEGER,
    pending       INTEGER NOT NULL DEFAULT 0,
    UNIQUE (document_id, path)
);
INSERT INTO source_files_v88 (document_id, context_id, path, byte_size, mtime_ns, sha256, missing_since, pending)
    SELECT document_id, context_id, path, byte_size, mtime_ns, sha256, missing_since, pending
      FROM source_files ORDER BY document_id;
DROP TABLE source_files;
ALTER TABLE source_files_v88 RENAME TO source_files;
CREATE INDEX idx_source_files_context_path ON source_files(context_id, path);
CREATE INDEX idx_source_files_sha ON source_files(context_id, sha256);

-- Search memory stamps (schema_v80): a place added or removed can show or hide its document, so every insert and
-- delete counts, not only those of a missing row.
CREATE TRIGGER source_files_search_version_ai AFTER INSERT ON source_files BEGIN
    UPDATE contexts SET search_version = search_version + 1 WHERE id = NEW.context_id;
END;
CREATE TRIGGER source_files_search_version_ad AFTER DELETE ON source_files BEGIN
    UPDATE contexts SET search_version = search_version + 1 WHERE id = OLD.context_id;
END;
CREATE TRIGGER source_files_search_version_au AFTER UPDATE OF missing_since, pending, context_id, document_id ON source_files
WHEN NEW.missing_since IS NOT OLD.missing_since OR NEW.pending IS NOT OLD.pending OR NEW.context_id IS NOT OLD.context_id
     OR NEW.document_id IS NOT OLD.document_id BEGIN
    UPDATE contexts SET search_version = search_version + 1 WHERE id IN (OLD.context_id, NEW.context_id);
END;
