//! The fixed evidence key with versions (plan 5.6, E01): one secret per version, the same in every installation and on
//! every platform; each stored value names its version (`key_gen`). Only the procedure is here: the secrets live in
//! the private app repository and come in as parameters through the adapters (`handbuch/nachweise.md` „Schlüssel“);
//! this public crate never holds one (its tests use made-up secrets).
//!
//! A value is an `enc:v1:` string of `secrets.rs` (XChaCha20-Poly1305) under the key derived from the secret of its
//! version, with the associated data `<table>.<column>.<id>`: a value copied into another row or column does not open.
//! New values take the newest version; old versions stay readable for ever (the app repo's test „every key version
//! reads“ keeps a fixed value per version). Honest limit: a hurdle, not a protection — whoever has the program or the
//! app repo opens every value.

use std::collections::BTreeMap;

use sha2::{Digest, Sha256};

use crate::secrets::{self, SecretKey};

/// Shortest accepted secret (bytes).
pub const MIN_SECRET: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KeyError {
    #[error("no evidence key in this build")]
    NoKey,
    #[error("evidence key version {0} given twice")]
    Duplicate(u32),
    #[error("evidence key version {0} is shorter than {MIN_SECRET} bytes")]
    Short(u32),
    #[error("value of evidence key version {0}, which this build does not have")]
    UnknownVersion(u32),
    #[error("evidence value does not open (changed, or moved to another row)")]
    Damaged,
}

/// The versions this build has; [`EvidenceKeys::current`] seals new values.
#[derive(Clone)]
pub struct EvidenceKeys {
    keys: BTreeMap<u32, SecretKey>,
}

impl std::fmt::Debug for EvidenceKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EvidenceKeys(versions {:?})", self.keys.keys().collect::<Vec<_>>())
    }
}

impl EvidenceKeys {
    /// From `(version, secret)` pairs as the adapters embed them; at least one.
    pub fn new<'a>(versions: impl IntoIterator<Item = (u32, &'a [u8])>) -> Result<Self, KeyError> {
        let mut keys = BTreeMap::new();
        for (version, secret) in versions {
            if secret.len() < MIN_SECRET {
                return Err(KeyError::Short(version));
            }
            if keys.insert(version, derive(secret)).is_some() {
                return Err(KeyError::Duplicate(version));
            }
        }
        if keys.is_empty() {
            return Err(KeyError::NoKey);
        }
        Ok(Self { keys })
    }

    /// The newest version: new values are sealed with it.
    pub fn current(&self) -> u32 {
        *self.keys.keys().next_back().expect("at least one version")
    }

    pub fn versions(&self) -> Vec<u32> {
        self.keys.keys().copied().collect()
    }

    /// Seals `plain` for `table.column` of row `id` with the newest version.
    pub fn seal(&self, table: &str, column: &str, id: i64, plain: &str) -> (u32, String) {
        let version = self.current();
        (version, secrets::encrypt(&self.keys[&version], &aad(table, column, id), plain))
    }

    /// Opens a value of version `version` stored in `table.column` of row `id`.
    pub fn open(&self, version: u32, table: &str, column: &str, id: i64, value: &str) -> Result<String, KeyError> {
        let key = self.keys.get(&version).ok_or(KeyError::UnknownVersion(version))?;
        secrets::decrypt(key, &aad(table, column, id), value).map_err(|_| KeyError::Damaged)
    }
}

/// The data key of a secret: SHA-256 over a fixed label and the secret (keeps it apart from any other use of the
/// same bytes).
fn derive(secret: &[u8]) -> SecretKey {
    let mut h = Sha256::new();
    h.update(b"matrix evidence key\0");
    h.update(secret);
    SecretKey::from_bytes(h.finalize().into())
}

fn aad(table: &str, column: &str, id: i64) -> String {
    format!("{table}.{column}.{id}")
}
