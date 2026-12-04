//! CRUD for `contexts` and their `documents`.
//!
//! `copy_context_chunks` duplicates a context's documents + chunks + graphics
//! page images (verbatim rows, new ids) into an empty target context — used to
//! embed the identical chunk set with a second embedding model for side-by-side
//! retrieval evals (`services/examples/embed_compare.rs`). Embeddings (text and
//! image), prechunks, chunk_refs and ontology rows are NOT copied.

use rusqlite::{params, OptionalExtension, Row};

use super::models::*;
use super::{Database, Result};

fn row_to_context(row: &Row<'_>) -> rusqlite::Result<Context> {
    Ok(Context {
        id: row.get("id")?,
        name: row.get("name")?,
        description: row.get("description")?,
        chunking_strategy: row.get("chunking_strategy")?,
        chunking_profile_id: row.get("chunking_profile_id")?,
        structural_profile_id: row.get("structural_profile_id")?,
        embedding_model_id: row.get("embedding_model_id")?,
        embedding_dim: row.get("embedding_dim")?,
        llm_id: row.get("llm_id")?,
        fallback_llm_id: row.get("fallback_llm_id")?,
        ontology_profile_id: row.get("ontology_profile_id")?,
        ontology_pool_id: row.get("ontology_pool_id")?,
        ontology_extract_llm_id: row.get("ontology_extract_llm_id")?,
        ontology_extract_pool_id: row.get("ontology_extract_pool_id")?,
        ontology_extract_reasoning_effort: row.get("ontology_extract_reasoning_effort")?,
        extract_title_llm: row.get("extract_title_llm")?,
        active_lens_id: row.get("active_lens_id")?,
        status: row.get("status")?,
        embed_images: row.get("embed_images")?,
        image_llm_id: row.get("image_llm_id")?,
        sample_key: row.get("sample_key")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
    })
}

fn row_to_document(row: &Row<'_>) -> rusqlite::Result<Document> {
    Ok(Document {
        id: row.get("id")?,
        context_id: row.get("context_id")?,
        name: row.get("name")?,
        description: row.get("description")?,
        zip_entry: row.get("zip_entry")?,
        byte_size: row.get("byte_size")?,
        page_count: row.get("page_count")?,
        content_hash: row.get("content_hash")?,
        extracted_text: row.get("extracted_text")?,
        ingested_at: row.get("ingested_at")?,
        chunker: row.get("chunker")?,
    })
}

impl Database {
    // --- contexts ----------------------------------------------------------

    pub fn create_context(&self, c: &NewContext) -> Result<Context> {
        self.conn.execute(
            "INSERT INTO contexts
                (name, description, chunking_strategy, chunking_profile_id, structural_profile_id, embedding_model_id, embedding_dim, llm_id, fallback_llm_id, ontology_profile_id, ontology_pool_id, ontology_extract_llm_id, ontology_extract_pool_id, ontology_extract_reasoning_effort, extract_title_llm, image_llm_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            params![
                c.name,
                c.description,
                c.chunking_strategy,
                c.chunking_profile_id,
                c.structural_profile_id,
                c.embedding_model_id,
                c.embedding_dim,
                c.llm_id,
                c.fallback_llm_id,
                c.ontology_profile_id,
                c.ontology_pool_id,
                c.ontology_extract_llm_id,
                c.ontology_extract_pool_id,
                c.ontology_extract_reasoning_effort,
                c.extract_title_llm,
                c.image_llm_id,
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        Ok(self.context(id)?.expect("row just inserted must exist"))
    }

    pub fn context(&self, id: i64) -> Result<Option<Context>> {
        Ok(self
            .conn
            .query_row("SELECT * FROM contexts WHERE id = ?1", [id], row_to_context)
            .optional()?)
    }

    /// Every collection the user made — provisional ones (files attached in Ask,
    /// schema_v72, `provisional.rs`) are left out, so no list ever shows them.
    pub fn list_contexts(&self) -> Result<Vec<Context>> {
        let mut stmt = self.conn.prepare("SELECT * FROM contexts WHERE provisional = 0 ORDER BY name")?;
        let rows = stmt.query_map([], row_to_context)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Internal progress marker, written by the chunking/ingestion/embedding
    /// pipelines; deliberately not exposed as an IPC command or HTTP route.
    pub fn set_context_status(&self, id: i64, status: ContextStatus) -> Result<()> {
        self.conn.execute(
            "UPDATE contexts SET status = ?2, updated_at = unixepoch() WHERE id = ?1",
            params![id, status],
        )?;
        Ok(())
    }

    /// Persist a context's embedding dimension once it is known from the stored
    /// vectors (keeps the scope-pane badge correct without a manual dim field).
    pub fn set_context_embedding_dim(&self, id: i64, dim: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE contexts SET embedding_dim = ?2, updated_at = unixepoch() WHERE id = ?1",
            params![id, dim],
        )?;
        Ok(())
    }

    /// Whether the context embeds graphics pages automatically after a
    /// document's text chunks (schema_v61). Not part of `NewContext`, so
    /// `update_context` leaves it untouched.
    pub fn set_context_embed_images(&self, id: i64, on: bool) -> Result<()> {
        self.conn.execute(
            "UPDATE contexts SET embed_images = ?2, updated_at = unixepoch() WHERE id = ?1",
            params![id, on],
        )?;
        Ok(())
    }

    /// Mark the context as the bundled sample `key` (schema_v69; `None` =
    /// the user's own). Not part of `NewContext`: set by the import of a sample
    /// bundle and the sample-contract setup only.
    pub fn set_context_sample_key(&self, id: i64, key: Option<&str>) -> Result<()> {
        self.conn.execute(
            "UPDATE contexts SET sample_key = ?2, updated_at = unixepoch() WHERE id = ?1",
            params![id, key],
        )?;
        Ok(())
    }

    pub fn update_context(&self, id: i64, c: &NewContext) -> Result<Context> {
        self.conn.execute(
            "UPDATE contexts SET
                name = ?2, description = ?3, chunking_strategy = ?4, chunking_profile_id = ?5,
                structural_profile_id = ?6, embedding_model_id = ?7, embedding_dim = ?8, llm_id = ?9, fallback_llm_id = ?10, ontology_profile_id = ?11, ontology_pool_id = ?12, ontology_extract_llm_id = ?13, ontology_extract_pool_id = ?14, ontology_extract_reasoning_effort = ?15, extract_title_llm = ?16, image_llm_id = ?17, updated_at = unixepoch()
             WHERE id = ?1",
            params![
                id,
                c.name,
                c.description,
                c.chunking_strategy,
                c.chunking_profile_id,
                c.structural_profile_id,
                c.embedding_model_id,
                c.embedding_dim,
                c.llm_id,
                c.fallback_llm_id,
                c.ontology_profile_id,
                c.ontology_pool_id,
                c.ontology_extract_llm_id,
                c.ontology_extract_pool_id,
                c.ontology_extract_reasoning_effort,
                c.extract_title_llm,
                c.image_llm_id,
            ],
        )?;
        self.context(id)?
            .ok_or_else(|| super::CoreError::NotFound(format!("context {id}")))
    }

    /// Delete a context; its sheet tables (`sheet_tables.rs`) are dropped in the same savepoint.
    pub fn delete_context(&self, id: i64) -> Result<bool> {
        self.with_sheet_drop("context_id = ?1", id, || {
            self.conn.execute(
                "DELETE FROM grid_chat_results 
                 WHERE row_ref_type = 'chunk' 
                   AND row_ref_id IN (SELECT id FROM chunks WHERE context_id = ?1)",
                [id],
            )?;
            Ok(self.conn.execute("DELETE FROM contexts WHERE id = ?1", [id])? > 0)
        })
    }

    // --- documents ---------------------------------------------------------

    pub fn create_document(&self, d: &NewDocument) -> Result<Document> {
        self.conn.execute(
            "INSERT INTO documents
                (context_id, name, zip_entry, byte_size, page_count, content_hash, extracted_text)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                d.context_id,
                d.name,
                d.zip_entry,
                d.byte_size,
                d.page_count,
                d.content_hash,
                d.extracted_text,
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        Ok(self.document(id)?.expect("row just inserted must exist"))
    }

    pub fn document(&self, id: i64) -> Result<Option<Document>> {
        Ok(self
            .conn
            .query_row("SELECT * FROM documents WHERE id = ?1", [id], row_to_document)
            .optional()?)
    }

    pub fn list_documents(&self, context_id: i64) -> Result<Vec<Document>> {
        let mut stmt = self
            .conn
            .prepare("SELECT * FROM documents WHERE context_id = ?1 ORDER BY name")?;
        let rows = stmt.query_map([context_id], row_to_document)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Like [`Self::list_documents`] without the document texts: `extracted_text` is `None`, or, with
    /// `head_chars > 0`, only the first `head_chars` characters (enough to tell a document's
    /// language). Lists for the UI and agents use this one — a collection of 500 000 mails must
    /// not be read in full just to show its names.
    pub fn list_documents_light(&self, context_id: i64, head_chars: usize) -> Result<Vec<Document>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, context_id, name, description, zip_entry, byte_size, page_count, content_hash,
                    CASE WHEN ?2 > 0 THEN substr(extracted_text, 1, ?2) END AS extracted_text,
                    ingested_at, chunker
             FROM documents WHERE context_id = ?1 ORDER BY name",
        )?;
        let rows = stmt.query_map(params![context_id, head_chars as i64], row_to_document)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn count_documents(&self, context_id: i64) -> Result<i64> {
        Ok(self
            .conn
            .query_row("SELECT COUNT(*) FROM documents WHERE context_id = ?1", [context_id], |r| r.get(0))?)
    }

    /// Highest document id of a context, 0 for an empty one. New documents get a higher id, so this
    /// marks "everything from here on is new" without loading the context.
    pub fn max_document_id(&self, context_id: i64) -> Result<i64> {
        Ok(self
            .conn
            .query_row(
                "SELECT id FROM documents WHERE context_id = ?1 ORDER BY id DESC LIMIT 1",
                [context_id],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0))
    }

    /// The context's documents with an id above `after_id`, ordered like `list_documents`.
    pub fn documents_after(&self, context_id: i64, after_id: i64) -> Result<Vec<Document>> {
        let mut stmt = self
            .conn
            .prepare("SELECT * FROM documents WHERE context_id = ?1 AND id > ?2 ORDER BY name")?;
        let rows = stmt.query_map(params![context_id, after_id], row_to_document)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Document texts of a context, every one up to `limit` documents, above that an evenly thinned
    /// selection of about `limit`: `list_documents` would load and sort all texts of a large context.
    pub fn document_texts_sample(&self, context_id: i64, limit: i64) -> Result<Vec<String>> {
        let step = (self.count_documents(context_id)? / limit.max(1)).max(1);
        let mut stmt = self.conn.prepare(
            "SELECT extracted_text FROM documents
             WHERE context_id = ?1 AND id % ?2 = 0 AND extracted_text IS NOT NULL",
        )?;
        let rows = stmt.query_map(params![context_id, step], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Set (or clear, with `None`/empty) a document's tool-manifest description
    /// (schema_v54, AP8). An empty string is normalized to `NULL` so the manifest
    /// builder can simply skip files without a description.
    pub fn set_document_description(&self, id: i64, description: Option<&str>) -> Result<bool> {
        let normalized = description.map(str::trim).filter(|s| !s.is_empty());
        Ok(self
            .conn
            .execute(
                "UPDATE documents SET description = ?2 WHERE id = ?1",
                params![id, normalized],
            )?
            > 0)
    }

    /// Rename a document and carry the new name into the denormalised
    /// `metadata.document_title` of its chunks (written at ingest/rechunk time and
    /// shown as the source title in answers) — otherwise a renamed document keeps
    /// answering under its old title. Returns `false` for an unknown id or a blank
    /// name. One transaction: either both places change or neither.
    pub fn rename_document(&self, id: i64, name: &str) -> Result<bool> {
        let name = name.trim();
        if name.is_empty() {
            return Ok(false);
        }
        let tx = self.conn.unchecked_transaction()?;
        let changed = tx.execute("UPDATE documents SET name = ?2 WHERE id = ?1", params![id, name])?;
        if changed == 0 {
            return Ok(false);
        }
        tx.execute(
            "UPDATE chunks SET metadata = json_set(metadata, '$.document_title', ?2)
             WHERE document_id = ?1 AND json_valid(metadata)
               AND json_type(metadata) = 'object'",
            params![id, name],
        )?;
        tx.commit()?;
        Ok(true)
    }

    /// Delete a document; its sheet tables are dropped and its graph evidence
    /// parked in the same savepoint (`ontology/evidence_parking.rs`, which also
    /// has `delete_document_parking` with the counts).
    pub fn delete_document(&self, id: i64) -> Result<bool> {
        Ok(self.delete_document_parking(id)?.deleted)
    }

    /// Copy all documents of context `src` with their chunks (text, offsets,
    /// signature, omitted flag, metadata), page images (without vectors) and
    /// audio/video rows (`media.rs`) into context `dst`, in one
    /// transaction. `dst` must have no documents yet (guards against a double
    /// copy). Returns the number of chunks copied. FTS rows follow via the
    /// `chunks_fts_*` triggers.
    pub fn copy_context_chunks(&self, src: i64, dst: i64) -> Result<usize> {
        if src == dst {
            return Err(super::CoreError::InvalidState("copy source and target are the same context".into()));
        }
        let tx = self.conn.unchecked_transaction()?;
        let existing: i64 =
            tx.query_row("SELECT COUNT(*) FROM documents WHERE context_id = ?1", [dst], |r| r.get(0))?;
        if existing > 0 {
            return Err(super::CoreError::InvalidState(format!(
                "target context {dst} already has {existing} document(s)"
            )));
        }
        let doc_ids: Vec<i64> = {
            let mut stmt = tx.prepare("SELECT id FROM documents WHERE context_id = ?1 ORDER BY id")?;
            let rows = stmt.query_map([src], |r| r.get(0))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        let mut copied = 0usize;
        let mut chunk_map: std::collections::HashMap<i64, i64> = std::collections::HashMap::new();
        for doc_id in doc_ids {
            tx.execute(
                "INSERT INTO documents
                    (context_id, name, zip_entry, byte_size, page_count, content_hash,
                     extracted_text, ingested_at, description, chunker,
                     taken_at_ms, tz_offset_min, time_source, origin, lat, lon, place_id, device,
                     sender, doc_date, folder)
                 SELECT ?2, name, zip_entry, byte_size, page_count, content_hash,
                        extracted_text, ingested_at, description, chunker,
                        taken_at_ms, tz_offset_min, time_source, origin, lat, lon, place_id, device,
                        sender, doc_date, folder
                 FROM documents WHERE id = ?1",
                params![doc_id, dst],
            )?;
            let new_doc = tx.last_insert_rowid();
            copied += tx.execute(
                "INSERT INTO chunks
                    (context_id, document_id, chunk_index, char_start, char_end, text,
                     signature, is_omitted, metadata, created_at, text_key)
                 SELECT ?2, ?3, chunk_index, char_start, char_end, text,
                        signature, is_omitted, metadata, created_at, text_key
                 FROM chunks WHERE document_id = ?1 AND context_id = ?4
                 ORDER BY chunk_index",
                params![doc_id, dst, new_doc, src],
            )?;
            // Old → new chunk id (same document, same index), to point the repeats at the copies.
            let mut stmt = tx.prepare(
                "SELECT o.id, n.id FROM chunks o JOIN chunks n ON n.document_id = ?3 AND n.chunk_index = o.chunk_index \
                 WHERE o.document_id = ?1 AND o.context_id = ?2",
            )?;
            let pairs = stmt.query_map(params![doc_id, src, new_doc], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?;
            for pair in pairs {
                let (old, new) = pair?;
                chunk_map.insert(old, new);
            }
            tx.execute(
                "INSERT INTO page_images
                    (context_id, document_id, page, char_start, char_end, width, height, image, created_at,
                     description_state, description_model, t_start_ms, t_end_ms)
                 SELECT ?2, ?3, page, char_start, char_end, width, height, image, created_at,
                        description_state, description_model, t_start_ms, t_end_ms
                 FROM page_images WHERE document_id = ?1 ORDER BY page",
                params![doc_id, dst, new_doc],
            )?;
            super::media::copy_media_rows(&tx, doc_id, new_doc)?;
            // Scene labels per picture (same page); the vectors are not copied, so their labels count as
            // still to be checked against the copy's own vectors.
            tx.execute(
                "INSERT INTO scene_labels (page_image_id, document_id, source, label)
                 SELECT n.id, ?2, l.source, l.label FROM scene_labels l
                   JOIN page_images o ON o.id = l.page_image_id
                   JOIN page_images n ON n.document_id = ?2 AND n.page = o.page
                  WHERE o.document_id = ?1",
                params![doc_id, new_doc],
            )?;
            tx.execute(
                "INSERT INTO scene_label_state (page_image_id, vectors_model_id, vision)
                 SELECT n.id, NULL, s.vision FROM scene_label_state s
                   JOIN page_images o ON o.id = s.page_image_id
                   JOIN page_images n ON n.document_id = ?2 AND n.page = o.page
                  WHERE o.document_id = ?1",
                params![doc_id, new_doc],
            )?;
        }
        // `duplicate_of` names a chunk of the source; the copy's repeats name the copied chunk.
        let repeats: Vec<(i64, i64)> = {
            let mut stmt = tx.prepare("SELECT id, duplicate_of FROM chunks WHERE context_id = ?1 AND duplicate_of IS NOT NULL")?;
            let rows = stmt.query_map([src], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        for (old, held) in repeats {
            if let (Some(new), Some(new_held)) = (chunk_map.get(&old), chunk_map.get(&held)) {
                tx.execute("UPDATE chunks SET duplicate_of = ?2 WHERE id = ?1", params![new, new_held])?;
            }
        }
        tx.commit()?;
        Ok(copied)
    }
}

#[cfg(test)]
#[path = "rename_tests.rs"]
mod rename_tests;

#[cfg(test)]
#[path = "context_copy_tests.rs"]
mod context_copy_tests;
