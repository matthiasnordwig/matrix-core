-- schema_v95: local image models get the answer budget of the vision preset (app `visionModelPresets.ts`, 2048
-- tokens: the full transcript of a dense text page needs more than 1024). Only endpoints that still carry the
-- preset's old value 1024 move; a preset endpoint is not marked as such, so every local model with an image
-- projector and exactly 1024 counts as one. Any other value was set on purpose and stays. Running it twice
-- changes nothing.
UPDATE llm_endpoints SET output_reserve_tokens = 2048
 WHERE provider = 'gguf' AND supports_vision = 1 AND mmproj_path IS NOT NULL AND output_reserve_tokens = 1024;
