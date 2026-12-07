//! Merkle tree of a stamp round in the layout of the OpenTimestamps client (`make_merkle_tree` with `cat_sha256`,
//! reference `opentimestamps/core/timestamp.py`, there declared consensus-critical): neighbours are joined in order,
//! the node is SHA-256(left ‖ right); an odd last node moves up a level unchanged. The same layout serves the five
//! leaves of one row and the rows of one round (`handbuch/nachweise.md` „Baum“).
//!
//! The tree keeps its levels (2 × 32 bytes per leaf), not the paths: a round of a million rows needs 64 MB, the
//! paths of all rows at once would be about 0.8 GB. [`Tree::path`] gives one leaf's path as OTS operations.

use sha2::{Digest, Sha256};

use super::ots::Op;

/// SHA-256(left ‖ right): one join of the tree.
pub fn join(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(left);
    h.update(right);
    h.finalize().into()
}

/// A built tree over at least one leaf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tree {
    levels: Vec<Vec<[u8; 32]>>,
}

impl Tree {
    /// The tree over `leaves` in their order; `None` without leaves.
    pub fn build(leaves: &[[u8; 32]]) -> Option<Self> {
        if leaves.is_empty() {
            return None;
        }
        let mut levels = vec![leaves.to_vec()];
        while levels.last().is_some_and(|l| l.len() > 1) {
            let below = levels.last().expect("checked");
            let mut up: Vec<[u8; 32]> = below.chunks_exact(2).map(|p| join(&p[0], &p[1])).collect();
            if below.len() % 2 == 1 {
                up.push(below[below.len() - 1]);
            }
            levels.push(up);
        }
        Some(Self { levels })
    }

    pub fn root(&self) -> [u8; 32] {
        self.levels.last().expect("never empty")[0]
    }

    pub fn len(&self) -> usize {
        self.levels[0].len()
    }

    /// Never true (a tree has at least one leaf); for clippy's `len_without_is_empty`.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The operations from leaf `index` to the root: per joined level the sibling appended or prepended, then
    /// SHA-256. `None` for an index outside the tree.
    pub fn path(&self, index: usize) -> Option<Vec<Op>> {
        if index >= self.len() {
            return None;
        }
        let mut ops = Vec::new();
        let mut i = index;
        for level in &self.levels[..self.levels.len() - 1] {
            if i % 2 == 1 {
                ops.push(Op::Prepend(level[i - 1].to_vec()));
                ops.push(Op::Sha256);
            } else if i + 1 < level.len() {
                ops.push(Op::Append(level[i + 1].to_vec()));
                ops.push(Op::Sha256);
            } // else: odd last node, moves up unchanged
            i /= 2;
        }
        Some(ops)
    }
}

/// The result of `ops` on `msg` (a path checked against a root).
pub fn run(msg: &[u8], ops: &[Op]) -> Result<Vec<u8>, super::ots::OtsError> {
    ops.iter().try_fold(msg.to_vec(), |m, op| op.apply(&m))
}
