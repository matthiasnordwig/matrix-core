//! The record of one stamped file version and its five leaves (`handbuch/nachweise.md` „Baum“, plan §4/§5.7;
//! **fixed for good**: a change breaks every existing proof, so only ever a new `v` per group).
//!
//! Leaves, in this order: the file, then the field groups path, device, place, rest. Each field group is canonical
//! JSON (keys sorted, no spaces, every key always present, `null` for unknown) and holds the file's SHA-256 and its
//! format version `v`, so its own `.ots` shows with the free `ots` tool "belongs to this file", not only "this text
//! existed". A record without a place still has the place group, `{"sha256":…,"v":1}`: one tree shape, nothing tells
//! the absence. Each leaf has its own 16-byte random value, as the OpenTimestamps client gives each file:
//! leaf = SHA-256(SHA-256(content) ‖ nonce), the content being the file or the group's JSON bytes — exactly the chain
//! `ots verify` follows from the file (`append nonce`, `sha256`), so a group's `.json` and its `.ots` verify alone.
//! Without the nonces a neighbour's leaf in a proof would let one guess its path, device or a known file.
//!
//! Units: `seen_at`, `taken_at` Unix milliseconds UTC; `tz` the local-time offset in minutes (as `documents`);
//! `lat`, `lon` WGS 84 degrees, `acc` metres; `size` bytes.

use sha2::{Digest, Sha256};

use super::merkle::Tree;
use super::ots::Op;

/// Length of the random value per leaf (the client's 16 bytes).
pub const NONCE_LEN: usize = 16;
pub type Nonce = [u8; NONCE_LEN];
/// Format version of every group so far.
const V1: u32 = 1;

/// The five leaves of a row, in tree order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    File = 0,
    Path = 1,
    Device = 2,
    Place = 3,
    Rest = 4,
}

impl Group {
    pub const ALL: [Group; 5] = [Group::File, Group::Path, Group::Device, Group::Place, Group::Rest];
}

/// The stamping device (installation id; name and model as the device states them).
#[derive(Debug, Clone, PartialEq)]
pub struct Device {
    pub device_id: String,
    pub name: Option<String>,
    pub model: Option<String>,
}

/// Where the file was made, as its metadata say.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    pub lat: f64,
    pub lon: f64,
    pub acc: Option<f64>,
}

/// The other metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Rest {
    pub size: u64,
    pub seen_at: i64,
    pub taken_at: Option<i64>,
    pub tz: Option<i32>,
    pub origin: Option<String>,
}

/// One file version with everything stamped about it.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    pub sha256: [u8; 32],
    pub path: String,
    pub device: Device,
    pub place: Option<Place>,
    pub rest: Rest,
}

/// Why a field group is not acceptable.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FieldError {
    #[error("number is not finite")]
    NotFinite,
    #[error("field group is no valid JSON of its kind")]
    Invalid,
    #[error("field group is not in canonical form")]
    NotCanonical,
    #[error("unsupported field group version")]
    Version,
}

impl Record {
    /// Whether `other` records the same file: bytes, path, installation, place and the rest, only the time it was
    /// noted (`seen_at`) and the device's stated name and model aside. The same file read into another collection, or
    /// read again after its document was deleted, is this file and shares its proof (`Database::evidence_same_file`);
    /// a copy elsewhere (other path or device) is not.
    pub fn same_file(&self, other: &Record) -> bool {
        let place = match (self.group_bytes(Group::Place), other.group_bytes(Group::Place)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
        self.sha256 == other.sha256
            && self.path == other.path
            && self.device.device_id == other.device.device_id
            && place
            && self.rest == Rest { seen_at: self.rest.seen_at, ..other.rest.clone() }
    }

    /// The canonical JSON of group `g` (`None` for [`Group::File`], whose content is the file itself).
    pub fn group_bytes(&self, g: Group) -> Result<Option<Vec<u8>>, FieldError> {
        let sha = hex(&self.sha256);
        let mut j = Json::default();
        match g {
            Group::File => return Ok(None),
            Group::Path => {
                j.str("path", Some(&self.path));
            }
            Group::Device => {
                j.str("device_id", Some(&self.device.device_id));
                j.str("model", self.device.model.as_deref());
                j.str("name", self.device.name.as_deref());
            }
            Group::Place => {
                if let Some(p) = &self.place {
                    j.float("acc", p.acc)?;
                    j.float("lat", Some(p.lat))?;
                    j.float("lon", Some(p.lon))?;
                }
            }
            Group::Rest => {
                let r = &self.rest;
                j.str("origin", r.origin.as_deref());
                j.int("seen_at", Some(r.seen_at));
            }
        }
        j.str("sha256", Some(&sha));
        if g == Group::Rest {
            let r = &self.rest;
            j.raw("size", &r.size.to_string());
            j.int("taken_at", r.taken_at);
            j.int("tz", r.tz.map(i64::from));
        }
        j.raw("v", &V1.to_string());
        Ok(Some(j.finish()))
    }

    /// What the `.ots` of group `g` starts from: the SHA-256 of the file, or of the group's JSON.
    pub fn group_digest(&self, g: Group) -> Result<[u8; 32], FieldError> {
        Ok(match self.group_bytes(g)? {
            None => self.sha256,
            Some(b) => Sha256::digest(&b).into(),
        })
    }

    /// The five leaves with their random values.
    pub fn leaves(&self, nonces: &[Nonce; 5]) -> Result<[[u8; 32]; 5], FieldError> {
        let mut out = [[0u8; 32]; 5];
        for g in Group::ALL {
            let mut h = Sha256::new();
            h.update(self.group_digest(g)?);
            h.update(nonces[g as usize]);
            out[g as usize] = h.finalize().into();
        }
        Ok(out)
    }

    /// Checksum of the whole record (`evidence.meta_sha256`, only to spot the same record twice): SHA-256 over the
    /// four groups, each preceded by its length (8 bytes big endian).
    pub fn meta_sha256(&self) -> Result<[u8; 32], FieldError> {
        let mut h = Sha256::new();
        for g in &Group::ALL[1..] {
            let b = self.group_bytes(*g)?.expect("field group");
            h.update((b.len() as u64).to_be_bytes());
            h.update(&b);
        }
        Ok(h.finalize().into())
    }
}

/// A record with its random values: the row of a round.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub record: Record,
    pub nonces: [Nonce; 5],
}

impl Row {
    fn tree(&self) -> Result<Tree, FieldError> {
        Ok(Tree::build(&self.record.leaves(&self.nonces)?).expect("five leaves"))
    }

    /// The row's entry in the round tree: the root of its five leaves.
    pub fn root(&self) -> Result<[u8; 32], FieldError> {
        Ok(self.tree()?.root())
    }

    /// The operations from the digest of group `g` ([`Record::group_digest`]) to the row's root.
    pub fn group_path(&self, g: Group) -> Result<Vec<Op>, FieldError> {
        let mut ops = vec![Op::Append(self.nonces[g as usize].to_vec()), Op::Sha256];
        ops.extend(self.tree()?.path(g as usize).expect("five leaves"));
        Ok(ops)
    }
}

/// A field group read back (a report, another device): the file's SHA-256 and the group's values.
#[derive(Debug, Clone, PartialEq)]
pub enum GroupValue {
    Path { sha256: [u8; 32], path: String },
    Device { sha256: [u8; 32], device: Device },
    Place { sha256: [u8; 32], place: Option<Place> },
    Rest { sha256: [u8; 32], rest: Rest },
}

impl GroupValue {
    /// Reads the canonical JSON of group `g` (strict: written back it must give the same bytes). Own reader of the
    /// flat object, not serde: numbers are parsed by Rust's correctly rounded `str::parse`, so a written float reads
    /// back as the same value on every build (serde_json rounds differently unless a crate feature is set).
    pub fn parse(g: Group, bytes: &[u8]) -> Result<Self, FieldError> {
        let o = Obj::read(bytes).ok_or(FieldError::Invalid)?;
        // the version first: a group of a later format is „not supported“, whatever its keys
        let v: u32 = o.num("v")?.ok_or(FieldError::Invalid)?;
        if v != V1 {
            return Err(FieldError::Version);
        }
        let keys: &[&str] = match g {
            Group::File => return Err(FieldError::Invalid),
            Group::Path => &["path", "sha256", "v"],
            Group::Device => &["device_id", "model", "name", "sha256", "v"],
            Group::Place if o.0.len() == 2 => &["sha256", "v"],
            Group::Place => &["acc", "lat", "lon", "sha256", "v"],
            Group::Rest => &["origin", "seen_at", "sha256", "size", "taken_at", "tz", "v"],
        };
        let mut have: Vec<&str> = o.0.iter().map(|(k, _)| *k).collect();
        have.sort_unstable();
        if have != keys {
            return Err(FieldError::Invalid);
        }
        fn need<T>(x: Option<T>) -> Result<T, FieldError> {
            x.ok_or(FieldError::Invalid)
        }
        let sha: String = need(o.text("sha256")?)?;
        let mut parsed = match g {
            Group::File => unreachable!(),
            Group::Path => GroupValue::Path { sha256: [0; 32], path: need(o.text("path")?)? },
            Group::Device => GroupValue::Device {
                sha256: [0; 32],
                device: Device { device_id: need(o.text("device_id")?)?, name: o.text("name")?, model: o.text("model")? },
            },
            Group::Place => {
                let place = match (o.num::<f64>("lat")?, o.num::<f64>("lon")?) {
                    (Some(lat), Some(lon)) => Some(Place { lat, lon, acc: o.num("acc")? }),
                    _ if keys.len() == 2 => None,
                    _ => return Err(FieldError::Invalid),
                };
                GroupValue::Place { sha256: [0; 32], place }
            }
            Group::Rest => GroupValue::Rest {
                sha256: [0; 32],
                rest: Rest {
                    size: need(o.num("size")?)?,
                    seen_at: need(o.num("seen_at")?)?,
                    taken_at: o.num("taken_at")?,
                    tz: o.num("tz")?,
                    origin: o.text("origin")?,
                },
            },
        };
        let s = unhex(&sha).ok_or(FieldError::Invalid)?;
        match &mut parsed {
            GroupValue::Path { sha256, .. }
            | GroupValue::Device { sha256, .. }
            | GroupValue::Place { sha256, .. }
            | GroupValue::Rest { sha256, .. } => *sha256 = s,
        }
        if parsed.to_bytes(g)? != bytes {
            return Err(FieldError::NotCanonical);
        }
        Ok(parsed)
    }

    /// The canonical JSON again (through a [`Record`] with neutral values in the other groups).
    pub fn to_bytes(&self, g: Group) -> Result<Vec<u8>, FieldError> {
        let mut r = Record {
            sha256: [0; 32],
            path: String::new(),
            device: Device { device_id: String::new(), name: None, model: None },
            place: None,
            rest: Rest { size: 0, seen_at: 0, taken_at: None, tz: None, origin: None },
        };
        let kind = match self {
            GroupValue::Path { sha256, path } => {
                r.sha256 = *sha256;
                r.path = path.clone();
                Group::Path
            }
            GroupValue::Device { sha256, device } => {
                r.sha256 = *sha256;
                r.device = device.clone();
                Group::Device
            }
            GroupValue::Place { sha256, place } => {
                r.sha256 = *sha256;
                r.place = *place;
                Group::Place
            }
            GroupValue::Rest { sha256, rest } => {
                r.sha256 = *sha256;
                r.rest = rest.clone();
                Group::Rest
            }
        };
        if kind != g {
            return Err(FieldError::Invalid);
        }
        Ok(r.group_bytes(g)?.expect("field group"))
    }
}

/// A flat JSON object as key and value text (strings still quoted), in input order; `None` if it is not one.
struct Obj<'a>(Vec<(&'a str, &'a str)>);

impl<'a> Obj<'a> {
    fn read(bytes: &'a [u8]) -> Option<Self> {
        let s = std::str::from_utf8(bytes).ok()?;
        let b = s.as_bytes();
        if b.first() != Some(&b'{') {
            return None;
        }
        let mut i = 1;
        let mut out = Vec::new();
        loop {
            if b.get(i) != Some(&b'"') {
                return None;
            }
            let end = i + 1 + s[i + 1..].find('"')?;
            let key = &s[i + 1..end];
            i = end + 1;
            if b.get(i) != Some(&b':') {
                return None;
            }
            i += 1;
            let start = i;
            if b.get(i) == Some(&b'"') {
                i += 1;
                loop {
                    match b.get(i)? {
                        b'\\' => i += 2,
                        b'"' => {
                            i += 1;
                            break;
                        }
                        _ => i += 1,
                    }
                }
            } else {
                while !matches!(b.get(i)?, b',' | b'}') {
                    i += 1;
                }
            }
            // every stop is an ASCII byte, so both ends are character boundaries
            out.push((key, &s[start..i]));
            match b.get(i)? {
                b',' => i += 1,
                b'}' => break,
                _ => return None,
            }
        }
        (i + 1 == b.len()).then_some(Obj(out))
    }

    fn raw(&self, k: &str) -> Option<&'a str> {
        self.0.iter().find(|(key, _)| *key == k).map(|(_, v)| *v).filter(|v| *v != "null")
    }

    fn text(&self, k: &str) -> Result<Option<String>, FieldError> {
        self.raw(k).map(|v| serde_json::from_str(v).map_err(|_| FieldError::Invalid)).transpose()
    }

    fn num<T: std::str::FromStr>(&self, k: &str) -> Result<Option<T>, FieldError> {
        self.raw(k).map(|v| v.parse().map_err(|_| FieldError::Invalid)).transpose()
    }
}

/// Writer of one canonical JSON object; the caller adds keys in sorted order.
#[derive(Default)]
struct Json(String);

impl Json {
    fn key(&mut self, k: &str) {
        self.0.push(if self.0.is_empty() { '{' } else { ',' });
        self.0.push('"');
        self.0.push_str(k);
        self.0.push_str("\":");
    }
    fn raw(&mut self, k: &str, v: &str) {
        self.key(k);
        self.0.push_str(v);
    }
    fn str(&mut self, k: &str, v: Option<&str>) {
        let v = v.map_or_else(|| "null".to_string(), |s| serde_json::to_string(s).expect("string"));
        self.raw(k, &v);
    }
    fn int(&mut self, k: &str, v: Option<i64>) {
        self.raw(k, &v.map_or_else(|| "null".to_string(), |n| n.to_string()));
    }
    fn float(&mut self, k: &str, v: Option<f64>) -> Result<(), FieldError> {
        let s = match v {
            None => "null".to_string(),
            Some(f) if f.is_finite() => serde_json::to_string(&f).expect("finite"),
            Some(_) => return Err(FieldError::NotFinite),
        };
        self.raw(k, &s);
        Ok(())
    }
    fn finish(mut self) -> Vec<u8> {
        self.0.push('}');
        self.0.into_bytes()
    }
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Reads [`hex`] back: lowercase hex digits only, an even count; anything else (`AB`, `+f`, an odd last digit) is
/// `None`, so what is accepted is written back unchanged.
pub(crate) fn unhex_bytes(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    if b.len() % 2 != 0 {
        return None;
    }
    let digit = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    b.chunks_exact(2).map(|p| Some(digit(p[0])? << 4 | digit(p[1])?)).collect()
}

/// Lowercase hex of exactly 32 bytes.
fn unhex(s: &str) -> Option<[u8; 32]> {
    unhex_bytes(s)?.try_into().ok()
}
