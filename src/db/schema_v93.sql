-- schema_v93: the author's note of a case (plan 5.12, `handbuch/nachweise.md` „Fälle und Bericht“). Columns only.
--
-- `evidence_cases.note_enc` the note, sealed like the title (`enc:v1:` under the fixed evidence key, associated data
--   `evidence_cases.note_enc.<id>`), as `<key version>:<sealed value>` (the title's `key_gen` is not the note's);
--   NULL = no note. `note_at` time of its last change (ms), NULL without a note. The note is free text of the person,
--   changeable at any time: the report shows it apart from what is proven, with this time, and says the stamps do not
--   cover it.
ALTER TABLE evidence_cases ADD COLUMN note_enc TEXT;
ALTER TABLE evidence_cases ADD COLUMN note_at INTEGER;
