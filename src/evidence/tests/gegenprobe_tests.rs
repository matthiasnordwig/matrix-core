//! Cross-check with the official OpenTimestamps client (plan §9 „Gegenprobe“): every `.ots` this test produces — each
//! leaf of each row of random rounds, confirmed, still pending and in two rounds — must be read and written back
//! unchanged by the reference library, pass `ots info`, and `ots verify` must report the expected Bitcoin block
//! against a simulated node (`ots_gegenprobe.py`); the client's `make_merkle_tree` must give our roots, the pinned
//! row root included. The real `.ots` files of AP0/R3 (`fixtures/`) go through the same checks.
//!
//! Two tests: `generated_proofs_check_on_matrix_side` builds every proof and checks it with Matrix's own `verify`
//! (always runs). `official_client_accepts_every_generated_proof` adds the client's checks; it needs the client's venv
//! (`MATRIX_OTS_PYTHON`, its `python`; default the venv of AP0 on the external SSD), so it is `#[ignore]` with that
//! reason — visible in every run as ignored, never skipped silently — and fails loudly when started without the venv.
//! Required after changes in `evidence/` and before every release (`handbuch/arbeitsablauf.md` „Abnahme vor Release“):
//! `python3 ../scripts/testlauf.py cargo --quelle <wer> -- -q -p matrix_core --lib evidence::tests::gegenprobe -- --ignored`.

use std::path::{Path, PathBuf};

use super::attrappe::{self, Calendar, Chain, Rng};
use crate::evidence::fields::{hex, Group, Row};
use crate::evidence::merkle::Tree;
use crate::evidence::proof::{assemble, RoundProof, StoredBlock};

const DEFAULT_PYTHON: &str = "/Volumes/externe SSD/matrix-auslagerung/worktrees/ap0-klaerungen/ots-venv/bin/python";

fn python() -> Option<PathBuf> {
    let p = std::env::var_os("MATRIX_OTS_PYTHON").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(DEFAULT_PYTHON));
    p.exists().then_some(p)
}

struct Out {
    dir: PathBuf,
    files: Vec<serde_json::Value>,
    headers: serde_json::Map<String, serde_json::Value>,
    trees: Vec<serde_json::Value>,
}

impl Out {
    fn file(&mut self, name: &str, content: &[u8], ots: &[u8], height: Option<u32>) {
        std::fs::write(self.dir.join(name), content).unwrap();
        std::fs::write(self.dir.join(format!("{name}.ots")), ots).unwrap();
        self.files.push(serde_json::json!({ "ots": format!("{name}.ots"), "height": height }));
    }
}

/// A row whose file content is known (the client hashes the target file itself).
fn row_with_file(rng: &mut Rng) -> (Row, Vec<u8>) {
    let mut row = attrappe::row(rng);
    let n = rng.below(200) as usize;
    let content = rng.vec(n);
    row.record.sha256 = attrappe::sha(&content);
    (row, content)
}

/// Every proof of the test built and checked by Matrix; the folder with the files and `manifest.json` for the client.
fn write_proofs(tag: &str) -> (PathBuf, Out) {
    let dir = std::env::temp_dir().join(format!("matrix-ots-gegenprobe-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut out = Out { dir: dir.clone(), files: Vec::new(), headers: Default::default(), trees: Vec::new() };
    let mut rng = Rng(0x0715);
    let mut chain = Chain::new(940_000);
    let mut stored: Vec<(u32, Vec<u8>, Vec<u8>)> = Vec::new();
    for round_no in 0..3 {
        let n = [1usize, 7, 13][round_no];
        let rows: Vec<(Row, Vec<u8>)> = (0..n).map(|_| row_with_file(&mut rng)).collect();
        let tree = Tree::build(&rows.iter().map(|(r, _)| r.root().unwrap()).collect::<Vec<_>>()).unwrap();
        let mut stamps = Vec::new();
        let mut heights = Vec::new();
        // round 0: two calendars confirm; round 1: one confirms, one pending; round 2: only pending
        for (k, name) in ["alice", "bob"].iter().enumerate() {
            let mut cal = Calendar::new(name, rng.next());
            if round_no == 2 || (round_no == 1 && k == 1) {
                stamps.push(attrappe::pending(&mut cal, &tree.root()));
            } else {
                let (t, h, _) = attrappe::confirm(&mut cal, &tree.root(), &mut chain, &mut rng);
                let (a, b) = chain.stored(h);
                stored.push((h, a, b));
                stamps.push(t);
                heights.push(h);
            }
        }
        for (i, (row, content)) in rows.iter().enumerate() {
            let path = tree.path(i).unwrap();
            for g in Group::ALL {
                let file = assemble(row, g, &[RoundProof { chain: &path, stamps: &stamps }]).unwrap();
                let blocks: Vec<StoredBlock> = stored.iter().map(|(h, a, b)| StoredBlock { height: *h, header: a, follow: b }).collect();
                let v = attrappe::verify_own(&file, &blocks);
                assert_eq!(v.earliest().map(|b| b.height()), heights.iter().min().copied());
                let body = row.record.group_bytes(g).unwrap().unwrap_or_else(|| content.clone());
                out.file(&format!("r{round_no}-{i}-{g:?}.json"), &body, &file.to_bytes(), heights.iter().min().copied());
            }
        }
    }
    for h in chain.base..chain.next_height() {
        out.headers.insert(h.to_string(), serde_json::Value::String(chain.headers[(h - chain.base) as usize].to_hex()));
    }
    // trees of every size up to 40, and the pinned row of `baum_tests`
    for n in 1..=40 {
        let leaves: Vec<[u8; 32]> = (0..n).map(|_| rng.bytes()).collect();
        let root = Tree::build(&leaves).unwrap().root();
        out.trees.push(serde_json::json!({ "leaves": leaves.iter().map(|l| hex(l)).collect::<Vec<_>>(), "root": hex(&root) }));
    }
    let fixed = super::baum_tests::fixed();
    let leaves = fixed.record.leaves(&fixed.nonces).unwrap();
    out.trees.push(serde_json::json!({ "leaves": leaves.iter().map(|l| hex(l)).collect::<Vec<_>>(), "root": super::baum_tests::PINNED_ROOT }));
    // real files of AP0/R3: pending only (no Bitcoin block yet when they were fetched)
    let fix = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/evidence/tests/fixtures");
    for (name, target) in [("probe.txt.ots", "probe.txt"), ("root.ots", "root.bin")] {
        let content = if target == "root.bin" { hex_bytes(std::fs::read_to_string(fix.join("root.hex")).unwrap().trim()) } else { std::fs::read(fix.join(target)).unwrap() };
        // root.ots's digest is the root itself, not a file's hash: the client compares hashes, so this one only
        // takes the read/info checks (its verify fails on the digest)
        out.file(&format!("real-{target}"), &content, &std::fs::read(fix.join(name)).unwrap(), None);
    }
    let manifest = serde_json::json!({ "headers": out.headers, "files": out.files, "trees": out.trees });
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    (dir, out)
}

#[test]
fn generated_proofs_check_on_matrix_side() {
    let (dir, out) = write_proofs("matrix");
    assert!(out.files.iter().filter(|f| f["height"].is_u64()).count() >= 5 * (1 + 7));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "Gegenprobe mit dem offiziellen OpenTimestamps-Client: braucht dessen venv (MATRIX_OTS_PYTHON); Pflicht nach Änderungen in evidence/ und vor jedem Release"]
fn official_client_accepts_every_generated_proof() {
    let Some(py) = python() else {
        panic!("Gegenprobe nicht möglich: kein venv des OpenTimestamps-Clients ({DEFAULT_PYTHON} oder MATRIX_OTS_PYTHON)");
    };
    let (dir, out) = write_proofs("client");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/evidence/tests/ots_gegenprobe.py");
    let run = std::process::Command::new(py).arg("-I").arg(&script).arg(&dir).output().unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let r: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    let mut checked = 0;
    for (f, want) in r["files"].as_array().unwrap().iter().zip(&out.files) {
        let name = f["ots"].as_str().unwrap();
        assert_eq!(f["rundlauf"], true, "{name}: reference library writes other bytes: {f}");
        assert_eq!(f["info"], true, "{name}: ots info failed: {f}");
        match want["height"].as_u64() {
            Some(h) => {
                assert_eq!(f["verify_code"], 0, "{name}: {f}");
                let line = f["erfolg"][0].as_str().unwrap_or_default();
                assert!(line.starts_with(&format!("Success! Bitcoin block {h} ")), "{name}: {f}");
                checked += 1;
            }
            None => assert_ne!(f["verify_code"], 0, "{name}: pending proof verified: {f}"),
        }
    }
    assert!(checked >= 5 * (1 + 7), "{checked} confirmed proofs checked");
    assert!(r["trees"].as_array().unwrap().iter().all(|t| t == true), "client's tree differs: {}", r["trees"]);
    assert_eq!(r["abfragen"], serde_json::json!(["getblockcount", "getblockhash", "getblockheader"]));
    let _ = std::fs::remove_dir_all(&dir);
}

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
}
