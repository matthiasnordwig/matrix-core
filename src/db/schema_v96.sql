-- schema_v96: the purchases of a case each on their own (`handbuch/kauf.md` „Kaufbuch“). Until v95 a case held one
-- receipt; a later purchase replaced it, and a refund of that one left the case unpaid although an earlier one still
-- paid its files (a single report bought after a subscription ended). Now `purchases` is a JSON list, one entry per
-- purchase: `kind` (single | subscription | device; null = refunded), `transaction_id`, `receipt` (the JWS), `paid_at`
-- (ms, signed purchase date), `items` (SHA-256 of the files it paid). `paid` stays as the summary for lists: what a
-- purchase still paying holds, a single or a device first (those go with the case), else subscription. The four
-- columns of the one receipt move into the list and go (a file list that is no JSON list becomes empty: the receipt
-- still pays, the files it covered are offered again).
ALTER TABLE evidence_cases ADD COLUMN purchases TEXT NOT NULL DEFAULT '[]';
UPDATE evidence_cases
   SET purchases = json_array(json_object(
         'kind', paid,
         'transaction_id', COALESCE(transaction_id, ''),
         'receipt', receipt,
         'paid_at', paid_at,
         'items', json(CASE WHEN json_valid(paid_items) AND json_type(paid_items) = 'array' THEN paid_items ELSE '[]' END)))
 WHERE receipt IS NOT NULL;
ALTER TABLE evidence_cases DROP COLUMN transaction_id;
ALTER TABLE evidence_cases DROP COLUMN receipt;
ALTER TABLE evidence_cases DROP COLUMN paid_at;
ALTER TABLE evidence_cases DROP COLUMN paid_items;
