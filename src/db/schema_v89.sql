-- schema_v89: the collections a chat or a table run searched, kept with it, so reopening a saved chat or loading an
-- earlier run chooses them again (`saved_scope.rs`; services `commands/saved_scope.rs` turns ids into entries and back).
-- JSON list `[{device_id, id, created_at, name, device_name}]`: `device_id` NULL = this device, then `created_at` is the
-- collection's creation time (a later collection reusing the number is not meant); a paired device's collection is kept
-- by that device's id and its number there, never by the virtual id alone. NULL = nothing kept (rows from before v89):
-- they behave as before, the current choice stays.
ALTER TABLE chat_sessions ADD COLUMN scope_json TEXT;
ALTER TABLE grid_run_meta ADD COLUMN scope_json TEXT;
