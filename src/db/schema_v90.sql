-- schema_v90: a collection's number (`contexts.id`) is never given again (AUTOINCREMENT). Before, SQLite handed the
-- number of a deleted collection to the next one when it was the highest, and Ask, Tables, the kept choice of saved
-- chats and runs and a search waiting for its turn took the new collection for the deleted one. The work is the Rust
-- hook `migrate_v89_to_v90_context_ids` (`migration_hooks.rs`): a table rebuild with foreign keys off (as v51) and
-- the kept choices that already named a replaced or deleted collection marked as gone. This file is a deliberate no-op.
SELECT 1;
