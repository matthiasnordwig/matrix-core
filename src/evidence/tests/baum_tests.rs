//! Tree and leaves (`fields.rs`, `merkle.rs`, `proof.rs`; plan §9 „Baum und Blätter“): the fixed form of the field
//! groups, the tree layout of the OpenTimestamps client, and random rounds through calendar doubles into a mined
//! chain — every field group of every row checks against the root and gets its block; any one changed bit (file,
//! field group, nonce, path, calendar operation, block header, following header) makes the check fail.

use proptest::prelude::*;

use super::attrappe::{self, row, Calendar, Chain, Rng};
use crate::evidence::block::FOLLOW;
use crate::evidence::fields::{Device, FieldError, Group, GroupValue, Place, Record, Rest, Row};
use crate::evidence::merkle::{join, run, Tree};
use crate::evidence::ots::{self, Attestation, DetachedFile, Op, Timestamp};
use crate::evidence::proof::{assemble, verify, ProofError, RoundProof, StoredBlock, Verdict};

pub(super) fn fixed() -> Row {
    Row {
        record: Record {
            sha256: [0x11; 32],
            path: "/Users/a/Bilder/Urlaub 2026/IMG_0001.HEIC".into(),
            device: Device { device_id: "4f1c2e9a".into(), name: Some("Annas \"Mac\"".into()), model: Some("Mac16,7".into()) },
            place: Some(Place { lat: 48.137154, lon: 11.576124, acc: Some(4.5) }),
            rest: Rest { size: 2_345_678, seen_at: 1_796_000_000_000, taken_at: Some(1_795_000_000_000), tz: Some(60), origin: Some("folder".into()) },
        },
        nonces: [[1; 16], [2; 16], [3; 16], [4; 16], [5; 16]],
    }
}

const SHA11: &str = "1111111111111111111111111111111111111111111111111111111111111111";

/// The fixed form (plan §5.7): exact bytes per group. A change here breaks every existing proof.
#[test]
fn field_groups_have_their_fixed_form() {
    let r = fixed().record;
    let g = |g| String::from_utf8(r.group_bytes(g).unwrap().unwrap()).unwrap();
    assert_eq!(g(Group::Path), format!(r#"{{"path":"/Users/a/Bilder/Urlaub 2026/IMG_0001.HEIC","sha256":"{SHA11}","v":1}}"#));
    assert_eq!(g(Group::Device), format!(r#"{{"device_id":"4f1c2e9a","model":"Mac16,7","name":"Annas \"Mac\"","sha256":"{SHA11}","v":1}}"#));
    assert_eq!(g(Group::Place), format!(r#"{{"acc":4.5,"lat":48.137154,"lon":11.576124,"sha256":"{SHA11}","v":1}}"#));
    assert_eq!(
        g(Group::Rest),
        format!(r#"{{"origin":"folder","seen_at":1796000000000,"sha256":"{SHA11}","size":2345678,"taken_at":1795000000000,"tz":60,"v":1}}"#)
    );
    assert_eq!(r.group_bytes(Group::File).unwrap(), None);
    let mut bare = r.clone();
    bare.place = None;
    bare.device.name = None;
    bare.rest.taken_at = None;
    assert_eq!(String::from_utf8(bare.group_bytes(Group::Place).unwrap().unwrap()).unwrap(), format!(r#"{{"sha256":"{SHA11}","v":1}}"#));
    assert!(String::from_utf8(bare.group_bytes(Group::Device).unwrap().unwrap()).unwrap().contains(r#""name":null"#));
    assert!(String::from_utf8(bare.group_bytes(Group::Rest).unwrap().unwrap()).unwrap().contains(r#""taken_at":null"#));
    let mut nan = r;
    nan.place = Some(Place { lat: f64::NAN, lon: 0.0, acc: None });
    assert_eq!(nan.group_bytes(Group::Place), Err(FieldError::NotFinite));
}

/// Leaves and row root of the fixed row, pinned: the same record and nonces give the same root forever.
#[test]
fn fixed_row_root_is_pinned() {
    let row = fixed();
    let leaves = row.record.leaves(&row.nonces).unwrap();
    // leaf = SHA-256(SHA-256(content) ‖ nonce), the file's content digest being its SHA-256
    assert_eq!(leaves[0], attrappe::sha(&[[0x11; 32].as_slice(), &[1; 16]].concat()));
    let path_json = row.record.group_bytes(Group::Path).unwrap().unwrap();
    assert_eq!(leaves[1], attrappe::sha(&[attrappe::sha(&path_json).as_slice(), &[2; 16]].concat()));
    // the client's layout for five: ((l0 l1)(l2 l3)) l4
    let want = join(&join(&join(&leaves[0], &leaves[1]), &join(&leaves[2], &leaves[3])), &leaves[4]);
    assert_eq!(row.root().unwrap(), want);
    assert_eq!(crate::evidence::fields::hex(&want), PINNED_ROOT);
}

pub(super) const PINNED_ROOT: &str = "893b3c4e024bddaef1f332e7d4bd7b8f5b2d5fa6c0ab63415210e416e360e498";

#[test]
fn field_group_reader_refuses_other_forms() {
    let r = fixed().record;
    let path = String::from_utf8(r.group_bytes(Group::Path).unwrap().unwrap()).unwrap();
    assert!(matches!(GroupValue::parse(Group::Path, path.as_bytes()), Ok(GroupValue::Path { .. })));
    let bad: Vec<(String, FieldError)> = vec![
        (path.replace(",", ", "), FieldError::Invalid),
        (path.replace(r#""v":1"#, r#""v":2"#), FieldError::Version),
        (path.replace(&SHA11[..2], "AA"), FieldError::Invalid),
        (format!(r#"{{"sha256":"{SHA11}","path":"x","v":1}}"#), FieldError::NotCanonical),
        (path.replace(r#","v":1"#, r#","v":1,"x":1"#), FieldError::Invalid),
    ];
    for (text, want) in bad {
        assert_eq!(GroupValue::parse(Group::Path, text.as_bytes()), Err(want), "{text}");
    }
    let place = String::from_utf8(r.group_bytes(Group::Place).unwrap().unwrap()).unwrap();
    assert_eq!(GroupValue::parse(Group::Place, place.replace("4.5", "4.50").as_bytes()), Err(FieldError::NotCanonical));
    assert_eq!(GroupValue::parse(Group::Place, place.replace(r#""acc":4.5,"#, "").as_bytes()), Err(FieldError::Invalid));
    let device = String::from_utf8(r.group_bytes(Group::Device).unwrap().unwrap()).unwrap();
    assert_eq!(GroupValue::parse(Group::Device, device.replace(r#""model":"Mac16,7","#, "").as_bytes()), Err(FieldError::Invalid));
    assert_eq!(GroupValue::parse(Group::Path, device.as_bytes()), Err(FieldError::Invalid));
    assert_eq!(GroupValue::parse(Group::File, path.as_bytes()), Err(FieldError::Invalid));
    // a later format with other keys: „not supported“, not „invalid“
    let later = format!(r#"{{"path":"x","sha256":"{SHA11}","v":2,"volume":"a"}}"#);
    assert_eq!(GroupValue::parse(Group::Path, later.as_bytes()), Err(FieldError::Version));
    assert_eq!(GroupValue::parse(Group::Place, br#"{"v":3}"#), Err(FieldError::Version));
}

/// A `.ots` needs at least one round, and every round at least one calendar answer: otherwise it vouches for nothing.
#[test]
fn assemble_refuses_rounds_without_answers() {
    let mut rng = Rng(5);
    let row = attrappe::row(&mut rng);
    let mut cal = Calendar::new("alice", 1);
    let stamp = attrappe::pending(&mut cal, &row.root().unwrap());
    let one = RoundProof { chain: &[], stamps: std::slice::from_ref(&stamp) };
    assert_eq!(assemble(&row, Group::Path, &[]), Err(ProofError::NoRounds));
    assert_eq!(assemble(&row, Group::Path, &[RoundProof { chain: &[], stamps: &[] }]), Err(ProofError::NoStamps(0)));
    assert_eq!(assemble(&row, Group::Path, &[one, RoundProof { chain: &[], stamps: &[] }]), Err(ProofError::NoStamps(1)));
    assert!(assemble(&row, Group::Path, &[one]).is_ok());
}

/// `verify` checks the `.ots` for the file it is given: one made for another file is refused, never dated.
#[test]
fn verify_refuses_the_proof_of_another_file() {
    let mut rng = Rng(6);
    let row = attrappe::row(&mut rng);
    let mut chain = Chain::new(950_000);
    let mut cal = Calendar::new("alice", 2);
    let (stamp, h, _) = attrappe::confirm(&mut cal, &row.root().unwrap(), &mut chain, &mut rng);
    let file = assemble(&row, Group::File, &[RoundProof { chain: &[], stamps: &[stamp] }]).unwrap();
    let (a, b) = chain.stored(h);
    let blocks = [StoredBlock { height: h, header: &a, follow: &b }];
    assert_eq!(check(&file, &[(h, a.clone(), b.clone())]).earliest().map(|c| c.height()), Some(h));
    let mut other = row.record.sha256;
    other[0] ^= 1;
    assert_eq!(verify(&file, &other, &blocks), Err(ProofError::OtherFile));
    // the public check runs under the real bound: these mined headers do not reach it
    assert_eq!(verify(&file, &row.record.sha256, &blocks).unwrap().earliest(), None);
}

/// The OpenTimestamps client's `make_merkle_tree`, ported line by line (reference for the layout).
fn client_root(leaves: &[[u8; 32]]) -> [u8; 32] {
    let mut stamps = leaves.to_vec();
    loop {
        let mut it = stamps.into_iter();
        let mut prev = it.next();
        let mut next = Vec::new();
        for s in it {
            match prev.take() {
                Some(p) => next.push(join(&p, &s)),
                None => prev = Some(s),
            }
        }
        if let Some(p) = prev {
            next.push(p);
        }
        if next.len() == 1 {
            return next[0];
        }
        stamps = next;
    }
}

#[test]
fn tree_layout_is_the_clients() {
    let mut rng = Rng(5);
    for n in 1..=70 {
        let leaves: Vec<[u8; 32]> = (0..n).map(|_| rng.bytes()).collect();
        let tree = Tree::build(&leaves).unwrap();
        assert_eq!(tree.root(), if n == 1 { leaves[0] } else { client_root(&leaves) }, "{n} leaves");
        for (i, l) in leaves.iter().enumerate() {
            assert_eq!(run(l, &tree.path(i).unwrap()).unwrap(), tree.root().to_vec(), "leaf {i} of {n}");
        }
        assert!(tree.path(n).is_none());
    }
    assert!(Tree::build(&[]).is_none());
}

/// One round over `rows` (in this order) through two calendars into `chain`.
struct Round {
    tree: Tree,
    stamps: Vec<Timestamp>,
    /// per calendar: the operations from the root to its block, and the block's height
    chains: Vec<(Vec<Op>, u32)>,
}

fn round(rows: &[Row], chain: &mut Chain, cals: &mut [Calendar], rng: &mut Rng) -> Round {
    let roots: Vec<[u8; 32]> = rows.iter().map(|r| r.root().unwrap()).collect();
    let tree = Tree::build(&roots).unwrap();
    let (mut stamps, mut chains) = (Vec::new(), Vec::new());
    for c in cals.iter_mut() {
        let (t, h, ops) = attrappe::confirm(c, &tree.root(), chain, rng);
        stamps.push(t);
        chains.push((ops, h));
    }
    Round { tree, stamps, chains }
}

fn stored(chain: &Chain) -> Vec<(u32, Vec<u8>, Vec<u8>)> {
    let last = chain.next_height() - FOLLOW as u32;
    (chain.base..last).map(|h| { let (a, b) = chain.stored(h); (h, a, b) }).collect()
}

fn check(file: &DetachedFile, blocks: &[(u32, Vec<u8>, Vec<u8>)]) -> Verdict {
    let sb: Vec<StoredBlock> = blocks.iter().map(|(h, a, b)| StoredBlock { height: *h, header: a, follow: b }).collect();
    attrappe::verify_own(file, &sb)
}

fn flip(b: &mut [u8], bit: usize) {
    let i = bit % (b.len() * 8);
    b[i / 8] ^= 1 << (i % 8);
}

/// The same operations from another start (what a checker computes for a changed file or field group).
fn from_other_digest(file: &DetachedFile, digest: &[u8]) -> DetachedFile {
    DetachedFile { timestamp: Timestamp::read(&file.timestamp.to_bytes(), digest, ots::FILE).unwrap() }
}

proptest! {
    #![proptest_config(crate::props::config())]

    /// Every field group of every row of a random round checks against the round's root and gets its block; the
    /// field groups parse back; the row part has the same shape with and without a place.
    #[test]
    fn every_group_of_every_row_checks(seed: u64, n in 1usize..30, dropped in 0usize..5) {
        let mut rng = Rng(seed);
        let mut all: Vec<Row> = (0..n + dropped).map(|_| row(&mut rng)).collect();
        for _ in 0..dropped {
            let i = rng.below(all.len() as u64) as usize;
            all.remove(i); // rows deleted before the round
        }
        let mut chain = Chain::new(900_000 + rng.below(1000) as u32);
        let mut cals = [Calendar::new("alice", rng.next()), Calendar::new("bob", rng.next())];
        let r = round(&all, &mut chain, &mut cals, &mut rng);
        let blocks = stored(&chain);
        let shape = |ops: &[Op]| ops.iter().map(|o| match o { Op::Sha256 => 0, Op::Append(a) => a.len(), Op::Prepend(a) => 1000 + a.len() }).collect::<Vec<_>>();
        let first_shape: Vec<_> = Group::ALL.iter().map(|g| shape(&all[0].group_path(*g).unwrap())).collect();
        for (i, row) in all.iter().enumerate() {
            let chain_ops = r.tree.path(i).unwrap();
            for g in Group::ALL {
                let file = assemble(row, g, &[RoundProof { chain: &chain_ops, stamps: &r.stamps }]).unwrap();
                let digest = row.record.group_digest(g).unwrap();
                prop_assert_eq!(file.digest(), digest.as_slice());
                let path = row.group_path(g).unwrap();
                prop_assert_eq!(run(file.digest(), &[path.as_slice(), &chain_ops].concat()).unwrap(), r.tree.root().to_vec());
                let v = check(&file, &blocks);
                prop_assert!(v.failed.is_empty() && v.unchecked.is_empty(), "{:?}", v);
                prop_assert_eq!(v.pending, 2);
                prop_assert!(v.earliest().is_some());
                let read = DetachedFile::read(&file.to_bytes(), ots::FILE).unwrap();
                prop_assert_eq!(&read, &file);
                if let Some(json) = row.record.group_bytes(g).unwrap() {
                    let back = GroupValue::parse(g, &json).unwrap();
                    prop_assert_eq!(back.to_bytes(g).unwrap(), json);
                }
                // one tree shape for every row, with or without a place: nothing tells what is missing
                prop_assert_eq!(&shape(&path), &first_shape[g as usize]);
            }
        }
    }

    /// One changed bit anywhere on the way makes the check fail: never a date from a changed proof.
    #[test]
    fn one_changed_bit_fails(seed: u64, n in 1usize..12, what in 0usize..7, bit: usize) {
        let mut rng = Rng(seed);
        let rows: Vec<Row> = (0..n).map(|_| row(&mut rng)).collect();
        let mut chain = Chain::new(800_000);
        let mut cals = [Calendar::new("alice", rng.next())];
        let r = round(&rows, &mut chain, &mut cals, &mut rng);
        let mut blocks = stored(&chain);
        let i = rng.below(n as u64) as usize;
        let g = Group::ALL[rng.below(5) as usize];
        let mut row = rows[i].clone();
        let mut chain_ops = r.tree.path(i).unwrap();
        let mut stamps = r.stamps.clone();
        let good = assemble(&row, g, &[RoundProof { chain: &chain_ops, stamps: &stamps }]).unwrap();
        prop_assert!(check(&good, &blocks).earliest().is_some());
        let file = match what {
            // the file or the field group changed: the checker hashes it and gets another digest. `verify` refuses
            // the `.ots` for it; and the same operations run from that digest (what `ots verify` does) reach no block
            0 => {
                let mut content = row.record.group_bytes(g).unwrap().unwrap_or_else(|| row.record.sha256.to_vec());
                flip(&mut content, bit);
                let digest: [u8; 32] = if g == Group::File { content.as_slice().try_into().unwrap() } else { attrappe::sha(&content) };
                let sb: Vec<StoredBlock> = blocks.iter().map(|(h, a, b)| StoredBlock { height: *h, header: a, follow: b }).collect();
                prop_assert_eq!(verify(&good, &digest, &sb), Err(ProofError::OtherFile));
                Some(from_other_digest(&good, &digest))
            }
            1 => { flip(&mut row.nonces[g as usize], bit); assemble(&row, g, &[RoundProof { chain: &chain_ops, stamps: &stamps }]).ok() }
            2 => {
                let args: Vec<usize> = chain_ops.iter().enumerate().filter(|(_, o)| !matches!(o, Op::Sha256)).map(|(k, _)| k).collect();
                prop_assume!(!args.is_empty());
                if let Op::Append(a) | Op::Prepend(a) = &mut chain_ops[args[bit % args.len()]] { flip(a, bit / 7) }
                assemble(&row, g, &[RoundProof { chain: &chain_ops, stamps: &stamps }]).ok()
            }
            3 => {
                // a calendar operation: rebuild the calendar's stamp with one argument bit changed
                let (mut ops, height) = r.chains[0].clone();
                let args: Vec<usize> = ops.iter().enumerate().filter(|(_, o)| !matches!(o, Op::Sha256)).map(|(k, _)| k).collect();
                if let Op::Append(a) | Op::Prepend(a) = &mut ops[args[bit % args.len()]] { flip(a, bit / 11) }
                stamps[0] = attrappe::stamp(stamps[0].msg(), &ops, Attestation::Bitcoin { height });
                assemble(&row, g, &[RoundProof { chain: &chain_ops, stamps: &stamps }]).ok()
            }
            4 => { flip(&mut blocks[0].1, bit); Some(good) }
            // a following header other than the last: its hash is chained (the last one rests on its work alone,
            // tested with real headers under the real bound in `block_tests.rs`)
            5 => { let k = 80 * (bit % (FOLLOW - 1)); flip(&mut blocks[0].2[k..k + 80], bit / 13); Some(good) }
            _ => {
                // a different block height in the attestation: no stored block, no date
                let (ops, _) = r.chains[0].clone();
                stamps[0] = attrappe::stamp(stamps[0].msg(), &ops, Attestation::Bitcoin { height: chain.base + 1 + (bit % 5) as u32 });
                assemble(&row, g, &[RoundProof { chain: &chain_ops, stamps: &stamps }]).ok()
            }
        };
        if let Some(f) = file {
            prop_assert!(check(&f, &blocks).earliest().is_none());
        }
    }
}
