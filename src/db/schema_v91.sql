-- schema_v91: a collection reads from folders of this device, without a copy (app and stand-alone program alike).
-- Only columns and one table are added; no table is rebuilt, the search triggers of v80/v88 stay as they are.
--
-- `source_roots` (v71, a file or folder whose files a collection follows):
--   `origin`  who added it: 'mcp' (the stand-alone program's `add_files`, its own sharing rules) or 'app'.
--   `access`  bookmark with the sandbox right to the folder (macOS/iOS); NULL where a path is enough. Every
--             reader of a file below such a root opens it first (services `commands/folders/access.rs`).
--   `excludes` the patterns the walk leaves out, JSON list (the app's defaults are written when it is added;
--             '[]' for the stand-alone program, which keeps its own rules).
--   `state`   'active' | 'paused' (no reading until resumed) | 'offline' (drive, server or bookmark not there:
--             nothing below it is judged missing) | 'no_access' (the right is gone; the user grants it again).
--   `volume`  the drive it lies on when added (`smb:server/share`, volume serial or UUID): offline detection.
--   `complete_at` last time every file of it was read (unix seconds); NULL = never completely.
--   `stamp_unreadable` files no reader understands still get their hash (`hashed_files`), switchable per folder.
--   `cloud_download` cloud placeholders (iCloud "optimise storage", OneDrive on demand) are downloaded to be read;
--             off by default: they stay "in the cloud".
-- `source_files.root_id`: the folder a place belongs to, instead of a prefix match on its path (an iOS bookmark
-- resolves under another path after a reinstall; the paths are then rewritten, `root_id` keeps the link).
-- Existing rows get it in the Rust hook of this step (`migration_hooks.rs`, prefix match on canonical paths).
-- `hashed_files`: files without a document (no reader for their format): only size, time and hash, so they are
-- not hashed again at every listing. No passages, so no search-version trigger.
ALTER TABLE source_roots ADD COLUMN origin TEXT NOT NULL DEFAULT 'mcp';
ALTER TABLE source_roots ADD COLUMN access BLOB;
ALTER TABLE source_roots ADD COLUMN excludes TEXT NOT NULL DEFAULT '[]';
ALTER TABLE source_roots ADD COLUMN state TEXT NOT NULL DEFAULT 'active';
ALTER TABLE source_roots ADD COLUMN volume TEXT;
ALTER TABLE source_roots ADD COLUMN complete_at INTEGER;
ALTER TABLE source_roots ADD COLUMN stamp_unreadable INTEGER NOT NULL DEFAULT 1;
ALTER TABLE source_roots ADD COLUMN cloud_download INTEGER NOT NULL DEFAULT 0;
ALTER TABLE source_files ADD COLUMN root_id INTEGER REFERENCES source_roots(id) ON DELETE SET NULL;
CREATE INDEX idx_source_files_root ON source_files(root_id);
CREATE TABLE hashed_files (
    id            INTEGER PRIMARY KEY,
    context_id    INTEGER NOT NULL REFERENCES contexts(id) ON DELETE CASCADE,
    root_id       INTEGER REFERENCES source_roots(id) ON DELETE CASCADE,
    path          TEXT    NOT NULL,
    byte_size     INTEGER NOT NULL,
    mtime_ns      INTEGER NOT NULL,
    sha256        TEXT    NOT NULL,
    missing_since INTEGER,
    UNIQUE (context_id, path)
);
CREATE INDEX idx_hashed_files_root ON hashed_files(root_id);
