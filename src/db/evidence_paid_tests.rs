//! Tests for the paid fields of a case (`evidence_cases.rs`, purchases each on their own since schema_v96): saved and
//! read back with the summary for lists, refunded transactions only grow, the migration moves the one receipt of v95
//! into the list.

use rusqlite::Connection;

use super::evidence_tests::keys;
use crate::db::models::*;
use crate::db::Database;

#[test]
fn ledger_fields_round_trip_and_refunds_only_grow() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    db.create_evidence_case(&k, "u-1", "Case", 1).unwrap();
    let buy = |kind: Option<&str>, t: &str, items: &[&str]| CasePurchaseRow {
        kind: kind.map(String::from),
        transaction_id: t.into(),
        receipt: format!("jws-{t}"),
        paid_at: Some(42),
        items: items.iter().map(|s| s.to_string()).collect(),
    };
    let mut c = CasePaidRow {
        uuid: "u-1".into(),
        purchases: vec![buy(Some("subscription"), "t0", &["aa"]), buy(Some("single"), "t1", &["aa", "bb"])],
        refunded_transactions: vec!["t9".into()],
    };
    assert!(db.save_case_paid(&c).unwrap());
    assert_eq!(db.case_paid("u-1").unwrap().unwrap(), c);
    assert_eq!(db.evidence_cases(&k).unwrap()[0].paid.as_deref(), Some("single"), "summary: the single goes with the case");
    c.refunded_transactions = vec!["t1".into()];
    c.purchases[1].kind = None;
    db.save_case_paid(&c).unwrap();
    let back = db.case_paid("u-1").unwrap().unwrap();
    assert_eq!(back.refunded_transactions, vec!["t9".to_string(), "t1".to_string()]);
    assert_eq!(back.purchases, c.purchases, "the refunded purchase stays, the subscription's too");
    assert_eq!(db.evidence_cases(&k).unwrap()[0].paid.as_deref(), Some("subscription"));
    assert!(!db.save_case_paid(&CasePaidRow { uuid: "nope".into(), ..Default::default() }).unwrap());
    assert_eq!(db.cases_paid().unwrap().len(), 1);
}

#[test]
fn migration_to_v96_moves_the_one_receipt_into_the_purchase_list() {
    let mut conn = Connection::open_in_memory().unwrap();
    Database::migrate_until(&mut conn, 95).unwrap();
    conn.execute_batch(
        "INSERT INTO evidence_cases (uuid, title_enc, created_at, key_gen, paid, transaction_id, receipt, paid_at, paid_items)
           VALUES ('paid', 'x', 1, 1, 'single', 't1', 'jws1', 7, '[\"aa\",\"bb\"]');
         INSERT INTO evidence_cases (uuid, title_enc, created_at, key_gen, transaction_id, receipt, paid_at, refunded_transactions)
           VALUES ('refunded', 'x', 1, 1, 't2', 'jws2', 8, '[\"t2\"]');
         INSERT INTO evidence_cases (uuid, title_enc, created_at, key_gen, paid, transaction_id, receipt, paid_items)
           VALUES ('broken', 'x', 1, 1, 'single', 't3', 'jws3', 'no list');
         INSERT INTO evidence_cases (uuid, title_enc, created_at, key_gen) VALUES ('none', 'x', 1, 1);",
    )
    .unwrap();
    Database::migrate_until(&mut conn, 96).unwrap();
    let db = Database::init(conn).unwrap();
    let p = |u: &str| db.case_paid(u).unwrap().unwrap();
    let row = |kind: Option<&str>, t: &str, jws: &str, at: i64, items: &[&str]| CasePurchaseRow {
        kind: kind.map(String::from),
        transaction_id: t.into(),
        receipt: jws.into(),
        paid_at: Some(at),
        items: items.iter().map(|s| s.to_string()).collect(),
    };
    assert_eq!(p("paid").purchases, vec![row(Some("single"), "t1", "jws1", 7, &["aa", "bb"])]);
    assert_eq!(p("refunded").purchases, vec![row(None, "t2", "jws2", 8, &[])]);
    assert_eq!(p("refunded").refunded_transactions, vec!["t2".to_string()]);
    assert!(p("none").purchases.is_empty());
    let broken = &p("broken").purchases[0];
    assert_eq!((broken.kind.as_deref(), broken.paid_at, broken.items.len()), (Some("single"), None, 0), "the receipt stays, the list empty");
}
