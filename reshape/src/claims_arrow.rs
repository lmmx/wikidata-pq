//! The claims column decoded into Arrow in the split: the arrays polars-genson's claims call
//! (process.normalise_claims_direct) gives for a chunk whose claims all fit `claims.avsc`
//! strictly, built from the claims text the reshape has just written (the same text genson
//! would read back from the chunk file), so the chunk file needs no claims column and the
//! pipeline no claims call.
//!
//! It is genson's strict decode (genson-core's `normalise/typed.rs`, `to_arrow_strict`)
//! against the decode plan Python compiles from `claims.avsc` and the target schema (see
//! claims_build.py), then conformed to the target as genson's `conform` does: the target's
//! fields in its order, those `claims.avsc` lacks ("phantom") all null, 64-bit offsets.
//!
//! It is stricter than genson: whatever it does not decode exactly as genson does is a
//! misfit, and a misfit sends the whole part (as genson does a whole chunk) down today's
//! path, its claims written as JSON for genson to decode. Beyond genson's own misfits (a
//! member with no field, a value of another type, a non-null value where the schema saw
//! only nulls, a null at a record that is not nullable), so are: any absent or null value
//! where `claims.avsc` does not allow null; a boolean; a key holding an escape; a repeated
//! key; an empty object where a record is; whitespace between tokens. Genson's rules kept
//! exactly:
//!
//! - empty arrays and maps are null (`empty_as_null`);
//! - maps are lists of {key, value} (`map_encoding="kv"`), in the text's order;
//! - a scalar in place of a record goes to its promoted field (`name__type`): a string to
//!   `__string`; an integer to `__int`/`__integer`/`__long` where the record has one,
//!   else to the float field (`__number`); a fraction to the float field;
//! - numbers are read as genson reads them (`Decoder::number`): up to 18 digits as an
//!   i64, anything else by serde_json's `Number` (whose float parsing is not always the
//!   nearest double: the published claims hold its values);
//! - strings are unescaped to UTF-8.
use crate::{Buffer, Data};
use crate::snaks::{self, Snaks};
use memchr::memchr2;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use std::str::FromStr;

/// A value not decoded exactly as genson's strict decode decodes it
pub(crate) struct Misfit(pub(crate) &'static str);
type M<T = ()> = Result<T, Misfit>;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Promoted {
    No,
    String,
    Boolean,
    Int,
    Float,
}

impl Promoted {
    /// As genson's `Promoted::of` reads a field's name
    fn of(name: &str) -> Self {
        if !name.contains("__") {
            return Promoted::No;
        }
        match name.split("__").last().unwrap_or("") {
            "string" => Promoted::String,
            "boolean" => Promoted::Boolean,
            "int" | "integer" | "long" => Promoted::Int,
            "float" | "double" | "number" => Promoted::Float,
            _ => Promoted::No,
        }
    }
}

/// The decode plan: a node of the target schema, with what claims.avsc says of it
pub(crate) enum Kind {
    Str,
    Int,
    Float,
    /// `["null"]` in claims.avsc (a column of nulls in the target)
    Null,
    /// In the target but not in claims.avsc: always null, and a member for it a misfit
    Phantom(Box<Kind>),
    Record {
        fields: Vec<Field>,
        has_int_field: bool,
        /// The fields an absent member is null at, a bit each (see P::absent)
        nulls: u64,
        /// The field a string in place of the record goes to (see P::promoted), if one
        /// takes it and every other may be null
        string: Option<usize>,
    },
    Array(Box<Node>),
    Map(Box<Node>),
}

pub(crate) struct Node {
    pub(crate) kind: Kind,
    nullable: bool,
}

impl Node {
    /// Whether an absent or null value is null here, not a misfit (see P::absent)
    pub(crate) fn may_be_absent(&self) -> bool {
        self.nullable || matches!(self.kind, Kind::Phantom(_) | Kind::Null)
    }
}

pub(crate) struct Field {
    pub(crate) name: String,
    pub(crate) promoted: Promoted,
    pub(crate) node: Node,
}

/// A bit for each of a record's `n` fields (at most 64)
#[inline]
fn every_field(n: usize) -> u64 {
    u64::MAX.checked_shr(64 - n as u32).unwrap_or(0)
}

/// The plan from Python's nested tuples (claims_build.plan): ("str"|"int"|"float"|"null",
/// nullable), ("phantom", nullable, node), ("record", nullable, [(name, node)]),
/// ("array"|"map", nullable, node)
pub(crate) fn plan_of(obj: &Bound<'_, PyAny>) -> PyResult<Node> {
    let t = obj.downcast::<PyTuple>()?;
    let kind: String = t.get_item(0)?.extract()?;
    let nullable: bool = t.get_item(1)?.extract()?;
    let kind = match kind.as_str() {
        "str" => Kind::Str,
        "int" => Kind::Int,
        "float" => Kind::Float,
        "null" => Kind::Null,
        "phantom" => Kind::Phantom(Box::new(plan_of(&t.get_item(2)?)?.kind)),
        "array" => Kind::Array(Box::new(plan_of(&t.get_item(2)?)?)),
        "map" => Kind::Map(Box::new(plan_of(&t.get_item(2)?)?)),
        "record" => {
            let list = t.get_item(2)?;
            let list = list.downcast::<PyList>()?;
            let mut fields = Vec::with_capacity(list.len());
            for item in list.iter() {
                let pair = item.downcast::<PyTuple>()?;
                let name: String = pair.get_item(0)?.extract()?;
                let node = plan_of(&pair.get_item(1)?)?;
                fields.push(Field {
                    promoted: Promoted::of(&name),
                    name,
                    node,
                });
            }
            // As genson's plan: whether the record (as claims.avsc has it) holds an
            // integer field
            if fields.len() > 64 {
                return Err(pyo3::exceptions::PyValueError::new_err("a record of over 64 fields"));
            }
            let has_int_field = fields
                .iter()
                .any(|f| !matches!(f.node.kind, Kind::Phantom(_)) && f.promoted == Promoted::Int);
            let nulls = fields
                .iter()
                .enumerate()
                .fold(0, |m, (j, f)| m | (f.node.may_be_absent() as u64) << j);
            let mut strings = (0..fields.len())
                .filter(|&j| !matches!(fields[j].node.kind, Kind::Phantom(_)) && fields[j].promoted == Promoted::String);
            let string = match (strings.next(), strings.next()) {
                (Some(j), None) if nulls | 1 << j == every_field(fields.len()) => Some(j),
                _ => None,
            };
            Kind::Record {
                fields,
                has_int_field,
                nulls,
                string,
            }
        }
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown plan node {other}"
            )))
        }
    };
    Ok(Node { kind, nullable })
}

/// A validity bitmap (Arrow's: least significant bit first)
#[derive(Default)]
pub(crate) struct Bits {
    pub(crate) bytes: Vec<u8>,
    pub(crate) len: usize,
    pub(crate) nulls: usize,
    /// Nulls owed: the column's last rows, all null, not yet written (see Col::null)
    pub(crate) lag: usize,
}

impl Bits {
    #[inline]
    fn push(&mut self, valid: bool) {
        if self.len % 8 == 0 {
            self.bytes.push(0);
        }
        if valid {
            *self.bytes.last_mut().unwrap() |= 1 << (self.len % 8);
        } else {
            self.nulls += 1;
        }
        self.len += 1;
    }

    /// `n` bits (at most 57) from `from` on, all written, as the low bits of a word
    #[inline]
    fn window(&self, from: usize, n: usize) -> u64 {
        debug_assert!(n <= 57 && from + n <= self.len);
        let at = from / 8;
        let word = match self.bytes.get(at..at + 8) {
            Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
            None => {
                let mut b = [0; 8];
                let tail = &self.bytes[at.min(self.bytes.len())..];
                b[..tail.len()].copy_from_slice(tail);
                u64::from_le_bytes(b)
            }
        };
        (word >> (from % 8)) & ((1u64 << n) - 1)
    }

    /// Whether the `n` bits from `from` on are all nulls
    #[inline]
    fn all_null(&self, from: usize, n: usize) -> bool {
        let mut i = 0;
        while i < n {
            let k = (n - i).min(57);
            if self.window(from + i, k) != 0 {
                return false;
            }
            i += k;
        }
        true
    }

    /// The `n` bits from `from` on, again (no nulls owed)
    #[inline]
    fn repeat(&mut self, from: usize, n: usize) {
        let mut i = 0;
        while i < n {
            let k = (n - i).min(57);
            self.push_word(self.window(from + i, k), k);
            i += k;
        }
    }

    /// `n` bits at once (at most 57), the low bits of `word`, the rest of it zeros
    #[inline]
    pub(crate) fn push_word(&mut self, word: u64, n: usize) {
        debug_assert!(n <= 57 && word >> n == 0);
        // (at most 57 bits after at most 7 in the last byte: a word holds them)
        let used = self.len % 8;
        let bits = (word << used).to_le_bytes();
        let mut rest = 0;
        if used != 0 {
            *self.bytes.last_mut().unwrap() |= bits[0];
            rest = 1;
        }
        self.len += n;
        let more = self.len.div_ceil(8) - self.bytes.len();
        self.bytes.extend_from_slice(&bits[rest..rest + more]);
        self.nulls += n - word.count_ones() as usize;
    }

    /// `n` nulls at once
    #[inline]
    fn push_nulls(&mut self, n: usize) {
        self.len += n;
        self.nulls += n;
        if self.bytes.is_empty() {
            self.bytes = vec![0; self.len.div_ceil(8)];
        } else {
            self.bytes.resize(self.len.div_ceil(8), 0);
        }
    }
}

/// A column being built, its shape the plan node's. Its nulls owed (`valid.lag`) are where
/// every column has them, so that a null costs the same few instructions whatever it is of
pub(crate) struct Col<'a> {
    pub(crate) valid: Bits,
    pub(crate) body: Body<'a>,
}

pub(crate) enum Body<'a> {
    Str {
        offsets: Vec<i64>,
        data: Vec<u8>,
    },
    Int(Vec<i64>),
    Float(Vec<f64>),
    /// Nulls alone, never written: all of them stay owed
    Null,
    Struct(Vec<Col<'a>>),
    /// Snaks (structs) kept as records until their batch is full (snaks.rs), all written
    Snaks(Box<Snaks<'a>>),
    List {
        offsets: Vec<i64>,
        items: Box<Col<'a>>,
    },
    /// A list of {key, value} entries (no entry is null)
    Map {
        offsets: Vec<i64>,
        keys: Box<Col<'a>>,
        values: Box<Col<'a>>,
    },
}

/// Offsets `from..=from + n`'s lengths again after the last; the items they span
#[inline]
fn repeat_offsets(offsets: &mut Vec<i64>, from: usize, n: usize) -> (usize, usize) {
    let (a, b) = (offsets[from], offsets[from + n]);
    let shift = offsets.last().unwrap() - a;
    offsets.reserve(n);
    for i in from + 1..=from + n {
        offsets.push(offsets[i] + shift);
    }
    (a as usize, b as usize)
}

impl<'a> Col<'a> {
    pub(crate) fn new(kind: &Kind) -> Col<'a> {
        let body = match kind {
            Kind::Str => Body::Str {
                offsets: vec![0],
                data: Vec::new(),
            },
            Kind::Int => Body::Int(Vec::new()),
            Kind::Float => Body::Float(Vec::new()),
            Kind::Null => Body::Null,
            Kind::Phantom(inner) => return Col::new(inner),
            Kind::Record { fields, .. } => Body::Struct(fields.iter().map(|f| Col::new(&f.node.kind)).collect()),
            Kind::Array(item) => Body::List {
                offsets: vec![0],
                items: Box::new(Col::new(&item.kind)),
            },
            Kind::Map(value) => Body::Map {
                offsets: vec![0],
                keys: Box::new(Col::new(&Kind::Str)),
                values: Box::new(Col::new(&value.kind)),
            },
        };
        Col {
            valid: Bits::default(),
            body,
        }
    }

    /// A null (a struct's children each take one, as genson pads them). It is only
    /// counted here (the column's `lag`), and written with the nulls after it when the
    /// column next takes a value or is exported (see settle): a record's absent fields,
    /// and a promoted scalar's other fields, are most of a snak's columns, and most of
    /// them are null row after row
    #[inline(always)]
    pub(crate) fn null(&mut self) {
        self.valid.lag += 1;
    }

    /// `n` nulls owed (see null)
    #[inline(always)]
    pub(crate) fn owe(&mut self, n: usize) {
        self.valid.lag += n;
    }

    /// A string, in a column of them
    #[inline]
    fn push_str(&mut self, s: &[u8]) {
        self.settle();
        let Body::Str { offsets, data } = &mut self.body else { unreachable!("a column of strings") };
        data.extend_from_slice(s);
        offsets.push(data.len() as i64);
        self.valid.push(true);
    }

    /// The nulls owed written (a struct's passed on to its children, owed by them), before
    /// the column takes a value or is exported
    #[inline(always)]
    pub(crate) fn settle(&mut self) {
        if self.valid.lag > 0 {
            self.settle_owed();
        }
    }

    fn settle_owed(&mut self) {
        let Col { valid, body } = self;
        if let Body::Null = body {
            return;
        }
        let n = std::mem::take(&mut valid.lag);
        valid.push_nulls(n);
        match body {
            Body::Null => {}
            Body::Str { offsets, .. } | Body::List { offsets, .. } | Body::Map { offsets, .. } => {
                match offsets.last() {
                    // (nothing before them: zeros as they are allocated, not written here)
                    Some(0) if offsets.len() == 1 => *offsets = vec![0; n + 1],
                    last => offsets.resize(offsets.len() + n, *last.unwrap()),
                }
            }
            Body::Int(values) if values.is_empty() => *values = vec![0; n],
            Body::Int(values) => values.resize(values.len() + n, 0),
            Body::Float(values) if values.is_empty() => *values = vec![0.0; n],
            Body::Float(values) => values.resize(values.len() + n, 0.0),
            Body::Struct(children) => children.iter_mut().for_each(|c| c.owe(n)),
            Body::Snaks(snaks) => snaks.push_nulls(n),
        }
    }

    /// Its rows from `from` on, `n` of them, again after its last: what decoding their text
    /// again would add (see P::raw_reference). Rows all null are owed, as null() owes them
    #[inline]
    fn repeat(&mut self, from: usize, n: usize) {
        if let Body::Snaks(snaks) = &mut self.body {
            snaks.repeat(from, n);
            self.valid.len += n;
            return;
        }
        // (the rows from valid.len on are those owed: null)
        let written = self.valid.len.saturating_sub(from).min(n);
        if written == 0 || self.valid.all_null(from, written) {
            self.valid.lag += n;
        } else {
            self.repeat_rows(from, n);
        }
    }

    fn repeat_rows(&mut self, from: usize, n: usize) {
        self.settle();
        self.valid.repeat(from, n);
        match &mut self.body {
            Body::Null | Body::Snaks(_) => unreachable!("a column of nulls has no value, and snaks are met in repeat"),
            Body::Str { offsets, data } => {
                let (a, b) = repeat_offsets(offsets, from, n);
                data.extend_from_within(a..b);
            }
            Body::Int(values) => values.extend_from_within(from..from + n),
            Body::Float(values) => values.extend_from_within(from..from + n),
            Body::Struct(children) => children.iter_mut().for_each(|c| c.repeat(from, n)),
            Body::List { offsets, items } => {
                let (a, b) = repeat_offsets(offsets, from, n);
                items.repeat(a, b - a);
            }
            Body::Map { offsets, keys, values } => {
                let (a, b) = repeat_offsets(offsets, from, n);
                keys.repeat(a, b - a);
                values.repeat(a, b - a);
            }
        }
    }

    /// The column's buffers, depth first (see claims_build.arrays): each node's length,
    /// null count, validity (if it has a null), offsets and values
    fn export(mut self, py: Python<'_>, out: &mut Vec<PyObject>) -> PyResult<()> {
        self.settle();
        let Col { valid, body } = self;
        match body {
            Body::Str { offsets, data } => node(py, out, valid, Some(offsets), Some(Data::Bytes(data))),
            Body::Int(values) => node(py, out, valid, None, Some(Data::Offsets(values))),
            Body::Float(values) => node(py, out, valid, None, Some(Data::Floats(values))),
            Body::Null => {
                let valid = Bits {
                    bytes: Vec::new(),
                    len: valid.lag,
                    nulls: valid.lag,
                    lag: 0,
                };
                node(py, out, valid, None, None)
            }
            Body::Snaks(_) => unreachable!("snaks are columns once their batch is full (see columns)"),
            Body::Struct(children) => {
                node(py, out, valid, None, None)?;
                children.into_iter().try_for_each(|c| c.export(py, out))
            }
            Body::List { offsets, items } => {
                node(py, out, valid, Some(offsets), None)?;
                items.export(py, out)
            }
            Body::Map { offsets, keys, values } => {
                node(py, out, valid, Some(offsets), None)?;
                keys.export(py, out)?;
                values.export(py, out)
            }
        }
    }
}

/// One node of `Col::export`: (length, null count, validity or None, offsets or None,
/// values or None), each buffer handed over without a copy
fn node(
    py: Python<'_>,
    out: &mut Vec<PyObject>,
    valid: Bits,
    offsets: Option<Vec<i64>>,
    values: Option<Data>,
) -> PyResult<()> {
    let buf = |d: Data| -> PyResult<PyObject> { Ok(Bound::new(py, Buffer(d))?.into_any().unbind()) };
    let (len, nulls) = (valid.len, valid.nulls);
    let valid = if nulls > 0 && !valid.bytes.is_empty() {
        buf(Data::Bytes(valid.bytes))?
    } else {
        py.None()
    };
    let offsets = match offsets {
        Some(o) => buf(Data::Offsets(o))?,
        None => py.None(),
    };
    let values = match values {
        Some(v) => buf(v)?,
        None => py.None(),
    };
    let item = (len, nulls, valid, offsets, values).into_pyobject(py)?;
    out.push(item.into_any().unbind());
    Ok(())
}

/// A number as genson's `Decoder::number` reads it
#[derive(Clone, Copy)]
enum Num {
    Pos(u64),
    Neg(i64),
    Float(f64),
}

impl Num {
    fn read(text: &str) -> M<Num> {
        let (negative, digits) = match text.strip_prefix('-') {
            Some(d) => (true, d),
            None => (false, text),
        };
        if !digits.is_empty()
            && digits.len() <= 18
            && digits.bytes().all(|d| d.is_ascii_digit())
            && (digits.len() == 1 || !digits.starts_with('0'))
            && !(negative && digits == "0")
        {
            let n: i64 = digits.parse().map_err(|_| Misfit("number"))?;
            return Ok(if negative { Num::Neg(-n) } else { Num::Pos(n as u64) });
        }
        let n = serde_json::Number::from_str(text).map_err(|_| Misfit("number"))?;
        Ok(if let Some(u) = n.as_u64() {
            Num::Pos(u)
        } else if let Some(i) = n.as_i64() {
            Num::Neg(i)
        } else {
            Num::Float(n.as_f64().ok_or(Misfit("number"))?)
        })
    }
    fn is_i64(self) -> bool {
        match self {
            Num::Pos(u) => u <= i64::MAX as u64,
            Num::Neg(_) => true,
            Num::Float(_) => false,
        }
    }
    fn is_u64(self) -> bool {
        matches!(self, Num::Pos(_))
    }
    fn is_f64(self) -> bool {
        matches!(self, Num::Float(_))
    }
    fn as_i64(self) -> Option<i64> {
        match self {
            Num::Pos(u) if u <= i64::MAX as u64 => Some(u as i64),
            Num::Neg(i) => Some(i),
            _ => None,
        }
    }
    fn as_f64(self) -> f64 {
        match self {
            Num::Pos(u) => u as f64,
            Num::Neg(i) => i as f64,
            Num::Float(f) => f,
        }
    }
}

/// A JSON value's kind, from its first byte
#[derive(Clone, Copy, PartialEq)]
enum Tok {
    Null,
    Str,
    Num,
    Obj,
    Arr,
}

/// The decoding of one cell of claims text, or (`raw`) of a dump line's claims as the
/// reshape would write them (see `RawBuild`)
pub(crate) struct P<'a> {
    pub(crate) b: &'a [u8],
    pub(crate) i: usize,
    /// The text is the dump line's: its numbers read as the reshape writes them
    raw: bool,
    /// The numbers the reshape would rewrite, so far (see `num`)
    rewrites: u32,
    /// A rewritten number
    scratch: Vec<u8>,
    /// Where each mainsnak's P31 value id the routing regex would take is (see raw_snak)
    pub(crate) matches: Vec<(usize, usize)>,
    /// The references decoded so far in this line (raw_reference)
    refs: Refs,
    /// Where a statement's fields are among its record's, if they are all there
    places: Option<Places>,
}

/// The places of a statement's fields in its record, and of what the dump writes of them (its
/// type and its rank are strings)
#[derive(Clone, Copy)]
struct Places {
    mainsnak: usize,
    kind: usize,
    id: usize,
    rank: usize,
    references: usize,
    qualifiers: usize,
    qualifiers_order: usize,
    reference: ReferencePlaces,
}

/// The places of a reference's
#[derive(Clone, Copy)]
struct ReferencePlaces {
    hash: usize,
    snaks: usize,
    order: usize,
}

impl Places {
    /// Those of the statements of a claims column's `plan`
    fn of(plan: &Node) -> Option<Places> {
        let Kind::Map(statements) = &plan.kind else { return None };
        let Kind::Array(statement) = &statements.kind else { return None };
        let Kind::Record { fields, .. } = &statement.kind else { return None };
        let at = |name: &str| fields.iter().position(|f| f.name == name);
        let string = |name: &str| at(name).filter(|&j| matches!(fields[j].node.kind, Kind::Str));
        let Kind::Array(reference) = &fields[at("references")?].node.kind else { return None };
        let Kind::Record { fields: reference, .. } = &reference.kind else { return None };
        let of_reference = |name: &str| reference.iter().position(|f| f.name == name);
        Some(Places {
            reference: ReferencePlaces {
                hash: of_reference("hash")?,
                snaks: of_reference("snaks")?,
                order: of_reference("snaks-order")?,
            },
            mainsnak: at("mainsnak")?,
            kind: string("type")?,
            id: at("id")?,
            rank: string("rank")?,
            references: at("references")?,
            qualifiers: at("qualifiers")?,
            qualifiers_order: at("qualifiers-order")?,
        })
    }
}

/// The references an entity's claims have given so far, to find one given again. Most are:
/// an entity's statements mostly cite the same few sources, each written out in full every
/// time (over a dump, about 5 references in 6 and 4 bytes in 10 of the JSON are such
/// repeats). Each is where its text is in the line, and its row in the references' column.
/// One slot a hash of 8 bytes of the text (of the reference's own hash, as the dump writes
/// it): a slot taken over only means a repeat decoded again, and a reference is taken as a
/// repeat only if its whole text is the same.
#[derive(Default)]
struct Refs {
    slots: Vec<RefSlot>,
    /// The entity's number: a slot of another's is empty
    entity: u32,
}

#[derive(Clone, Copy, Default)]
struct RefSlot {
    entity: u32,
    start: u32,
    len: u32,
    row: usize,
}

const REF_SLOT_BITS: u32 = 9;

impl Refs {
    /// Every slot emptied, for the next entity
    fn next(&mut self) {
        self.entity = self.entity.wrapping_add(1);
        if self.slots.is_empty() || self.entity == 0 {
            self.slots.clear();
            self.slots.resize(1 << REF_SLOT_BITS, RefSlot::default());
            self.entity = 1;
        }
    }

    /// The slot of the reference at b[at..] (`{"hash":"`, then its hash), if it is long enough
    #[inline]
    fn slot(b: &[u8], at: usize) -> Option<usize> {
        let k = u64::from_le_bytes(b.get(at + 9..at + 17)?.try_into().unwrap());
        Some((k.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - REF_SLOT_BITS)) as usize)
    }

    /// The length and the row of a reference given before with the text at b[at..]
    #[inline]
    fn find(&self, slot: usize, b: &[u8], at: usize) -> Option<(usize, usize)> {
        let s = self.slots.get(slot)?;
        let (start, len) = (s.start as usize, s.len as usize);
        // (the text of a whole object, so no longer one begins with it)
        (s.entity == self.entity && b.get(at..at + len)? == &b[start..start + len]).then_some((len, s.row))
    }

    #[inline]
    fn keep(&mut self, slot: usize, start: usize, end: usize, row: usize) {
        let entity = self.entity;
        if let (Some(s), Ok(start), Ok(len)) =
            (self.slots.get_mut(slot), u32::try_from(start), u32::try_from(end - start))
        {
            *s = RefSlot { entity, start, len, row };
        }
    }
}

impl<'a> P<'a> {
    pub(crate) fn text(b: &'a [u8]) -> Self {
        P {
            b,
            i: 0,
            raw: false,
            rewrites: 0,
            scratch: Vec::new(),
            matches: Vec::new(),
            refs: Refs::default(),
            places: None,
        }
    }
}

impl<'a> P<'a> {
    #[inline]
    fn peek(&self) -> M<u8> {
        self.b.get(self.i).copied().ok_or(Misfit("truncated"))
    }
    #[inline]
    fn eat(&mut self, c: u8) -> M {
        if self.peek()? == c {
            self.i += 1;
            Ok(())
        } else {
            Err(Misfit("syntax"))
        }
    }
    fn tok(&self) -> M<Tok> {
        Ok(match self.peek()? {
            b'n' => Tok::Null,
            b'"' => Tok::Str,
            b'-' | b'0'..=b'9' => Tok::Num,
            b'{' => Tok::Obj,
            b'[' => Tok::Arr,
            b't' | b'f' => return Err(Misfit("a boolean")),
            _ => return Err(Misfit("syntax")),
        })
    }
    fn null(&mut self) -> M {
        if self.b.get(self.i..self.i + 4) == Some(b"null") {
            self.i += 4;
            Ok(())
        } else {
            Err(Misfit("syntax"))
        }
    }
    /// The number here, as its text
    fn number_text(&mut self) -> M<&'a str> {
        let start = self.i;
        while let Some(&c) = self.b.get(self.i) {
            if matches!(c, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                self.i += 1;
            } else {
                break;
            }
        }
        // ASCII; its grammar is checked by Num::read
        std::str::from_utf8(&self.b[start..self.i]).map_err(|_| Misfit("number"))
    }
    /// The string here, unescaped, appended to `out`
    pub(crate) fn string_into(&mut self, out: &mut Vec<u8>) -> M {
        self.eat(b'"')?;
        self.rest_of_string(out)
    }
    /// The string here, its opening quote passed (see string_into)
    #[inline]
    pub(crate) fn rest_of_string(&mut self, out: &mut Vec<u8>) -> M {
        loop {
            let end = crate::find_end(self.b, self.i).ok_or(Misfit("truncated"))?;
            out.extend_from_slice(&self.b[self.i..end]);
            self.i = end;
            if self.b[self.i] == b'"' {
                self.i += 1;
                return Ok(());
            }
            let c = *self.b.get(self.i + 1).ok_or(Misfit("truncated"))?;
            self.i += 2;
            match c {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'/' => out.push(b'/'),
                b'b' => out.push(8),
                b'f' => out.push(12),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' => {
                    let mut cp = self.hex4()?;
                    if (0xd800..0xdc00).contains(&cp) {
                        if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                            return Err(Misfit("a lone surrogate"));
                        }
                        self.i += 2;
                        let lo = self.hex4()?;
                        if !(0xdc00..0xe000).contains(&lo) {
                            return Err(Misfit("a lone surrogate"));
                        }
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    } else if (0xdc00..0xe000).contains(&cp) {
                        return Err(Misfit("a lone surrogate"));
                    }
                    let ch = char::from_u32(cp).ok_or(Misfit("an escape"))?;
                    let mut buf = [0; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                _ => return Err(Misfit("an escape")),
            }
        }
    }
    fn hex4(&mut self) -> M<u32> {
        let h = self.b.get(self.i..self.i + 4).ok_or(Misfit("an escape"))?;
        // four hex digits exactly (from_str_radix would take a sign), as the reshape's hex4
        if !h.iter().all(u8::is_ascii_hexdigit) {
            return Err(Misfit("an escape"));
        }
        let s = std::str::from_utf8(h).map_err(|_| Misfit("an escape"))?;
        let v = u32::from_str_radix(s, 16).map_err(|_| Misfit("an escape"))?;
        self.i += 4;
        Ok(v)
    }

    /// The number here, as genson reads the text of it the reshape writes: the text's
    /// own, or (`raw`) the line's, checked by the reshape's grammar and rewritten as the
    /// reshape rewrites it (lib.rs number_text, write_number)
    fn num(&mut self) -> M<Num> {
        if !self.raw {
            return Num::read(self.number_text()?);
        }
        let start = self.i;
        let (end, verbatim) = crate::scan_number(self.b, start).map_err(|_| Misfit("raw: a number"))?;
        self.i = end;
        let text = &self.b[start..end];
        if verbatim {
            return Num::read(std::str::from_utf8(text).map_err(|_| Misfit("number"))?);
        }
        self.rewrites += 1;
        let mut out = std::mem::take(&mut self.scratch);
        out.clear();
        crate::write_number(&mut out, text).map_err(|_| Misfit("raw: a number"))?;
        let n = Num::read(std::str::from_utf8(&out).map_err(|_| Misfit("number"))?);
        self.scratch = out;
        n
    }
    /// An object key (one holding an escape is a misfit): its text
    fn key(&mut self) -> M<&'a [u8]> {
        self.eat(b'"')?;
        let end = crate::find_end(self.b, self.i).ok_or(Misfit("truncated"))?;
        if self.b[end] == b'\\' {
            return Err(Misfit("a key holding an escape"));
        }
        let key = &self.b[self.i..end];
        self.i = end + 1;
        self.eat(b':')?;
        Ok(key)
    }
    /// Past `key` (its quotes and its colon with it) if it is here
    #[inline(always)]
    fn at_key<const N: usize>(&mut self, key: &[u8; N]) -> bool {
        let here = snaks::at(self.b, self.i, key);
        if here {
            self.i += N;
        }
        here
    }
    /// The field of `fields` whose key is here, its key passed: `next` the likeliest, its
    /// name looked for in place before the key is read
    #[inline]
    fn field(&mut self, fields: &[Field], next: usize) -> M<usize> {
        if let Some(f) = fields.get(next) {
            let (name, b) = (f.name.as_bytes(), &self.b[self.i..]);
            let n = name.len();
            if b.len() > n + 2 && b[0] == b'"' && &b[1..1 + n] == name && b[1 + n] == b'"' && b[2 + n] == b':' {
                // (a plan's names hold no quote or escape: the key is the name)
                self.i += n + 3;
                return Ok(next);
            }
        }
        let k = self.key()?;
        field_index(fields, k, next)
    }
    /// Past `open`; true if the container is empty (and past its close)
    fn open(&mut self, open: u8, close: u8) -> M<bool> {
        self.eat(open)?;
        if self.peek()? == close {
            self.i += 1;
            return Ok(true);
        }
        Ok(false)
    }
    /// After a member or item: true at a comma, false past the close
    fn more(&mut self, close: u8) -> M<bool> {
        let c = self.peek()?;
        self.i += 1;
        if c == b',' {
            Ok(true)
        } else if c == close {
            Ok(false)
        } else {
            Err(Misfit("syntax"))
        }
    }

    /// Decode the value here against `node` into `col`
    fn put(&mut self, node: &Node, col: &mut Col) -> M {
        let tok = self.tok()?;
        if tok == Tok::Null {
            self.null()?;
            return self.absent(node, col);
        }
        col.settle();
        let Col { valid, body } = col;
        match (&node.kind, body) {
            (Kind::Phantom(_), _) => return Err(Misfit("a field claims.avsc lacks")),
            (Kind::Null, _) => return Err(Misfit("a value where claims.avsc has only nulls")),
            (Kind::Str, Body::Str { offsets, data }) => {
                if tok != Tok::Str {
                    return Err(Misfit("a non-string at a string"));
                }
                self.string_into(data)?;
                offsets.push(data.len() as i64);
                valid.push(true);
            }
            (Kind::Int, Body::Int(values)) => {
                if tok != Tok::Num {
                    return Err(Misfit("a non-number at an integer"));
                }
                let n = self.num()?;
                values.push(n.as_i64().ok_or(Misfit("a fraction or too large an integer"))?);
                valid.push(true);
            }
            (Kind::Float, Body::Float(values)) => {
                if tok != Tok::Num {
                    return Err(Misfit("a non-number at a number"));
                }
                values.push(self.num()?.as_f64());
                valid.push(true);
            }
            (Kind::Record { fields, has_int_field, nulls, string }, Body::Struct(children)) => {
                match (tok, string) {
                    (Tok::Obj, _) => self.record(fields, *nulls, children)?,
                    (Tok::Str, Some(j)) => {
                        // (as promoted(), which would find field j and null the others)
                        for c in children.iter_mut() {
                            c.null();
                        }
                        children[*j].valid.lag -= 1;
                        self.put(&fields[*j].node, &mut children[*j])?;
                    }
                    (Tok::Str | Tok::Num, _) => self.promoted(fields, *has_int_field, children, tok)?,
                    _ => return Err(Misfit("an array at a record")),
                }
                valid.push(true);
            }
            (Kind::Array(item), Body::List { offsets, items }) => {
                if tok != Tok::Arr {
                    return Err(Misfit("a non-array at an array"));
                }
                let mut n = 0;
                if self.open(b'[', b']')? {
                    // empty_as_null
                    valid.push(false);
                    offsets.push(*offsets.last().unwrap());
                    return Ok(());
                }
                loop {
                    self.put(item, items)?;
                    n += 1;
                    if !self.more(b']')? {
                        break;
                    }
                }
                offsets.push(offsets.last().unwrap() + n);
                valid.push(true);
            }
            (Kind::Map(value), Body::Map { offsets, keys, values }) => {
                if tok != Tok::Obj {
                    return Err(Misfit("a non-object at a map"));
                }
                if self.open(b'{', b'}')? {
                    // empty_as_null
                    valid.push(false);
                    offsets.push(*offsets.last().unwrap());
                    return Ok(());
                }
                let Col {
                    valid: kvalid,
                    body: Body::Str {
                        offsets: koffsets,
                        data: kdata,
                    },
                } = &mut **keys
                else {
                    unreachable!("a map's keys are strings")
                };
                // the keys so far: the first 16 in place, then in a set (made only then)
                let mut seen: [&[u8]; 16] = [&[]; 16];
                let mut set: Option<std::collections::HashSet<&[u8]>> = None;
                let mut n = 0;
                loop {
                    let k = self.key()?;
                    // a repeated key (genson keeps its first place and its last value)
                    let repeat = match &mut set {
                        None => {
                            let m = n as usize;
                            let r = seen[..m].contains(&k);
                            seen[m] = k;
                            if m + 1 == 16 {
                                set = Some(seen.iter().copied().collect());
                            }
                            r
                        }
                        Some(set) => !set.insert(k),
                    };
                    if repeat {
                        return Err(Misfit("a repeated key"));
                    }
                    kdata.extend_from_slice(k);
                    koffsets.push(kdata.len() as i64);
                    kvalid.push(true);
                    self.put(value, values)?;
                    n += 1;
                    if !self.more(b'}')? {
                        break;
                    }
                }
                offsets.push(offsets.last().unwrap() + n);
                valid.push(true);
            }
            _ => unreachable!("a column is its node's"),
        }
        Ok(())
    }

    /// A null, or an absent member: null where claims.avsc allows it
    fn absent(&mut self, node: &Node, col: &mut Col) -> M {
        if !node.may_be_absent() {
            return Err(Misfit("a null where claims.avsc has no null"));
        }
        col.null();
        Ok(())
    }

    /// An object's members into its record's fields (by name, mostly in order)
    fn record(&mut self, fields: &[Field], nulls: u64, children: &mut [Col]) -> M {
        if self.open(b'{', b'}')? {
            return Err(Misfit("an empty object at a record"));
        }
        let mut seen: u64 = 0;
        let mut next = 0;
        loop {
            let j = self.field(fields, next)?;
            if seen & (1 << j) != 0 {
                return Err(Misfit("a repeated key"));
            }
            seen |= 1 << j;
            self.put(&fields[j].node, &mut children[j])?;
            next = j + 1;
            if !self.more(b'}')? {
                break;
            }
        }
        Self::absent_fields(nulls, children, seen)
    }

    /// The fields of a record not `seen`: absent, null where `nulls` lets them be
    #[inline]
    fn absent_fields(nulls: u64, children: &mut [Col], seen: u64) -> M {
        let mut left = !seen & every_field(children.len());
        if left & !nulls != 0 {
            return Err(Misfit("a null where claims.avsc has no null"));
        }
        while left != 0 {
            children[left.trailing_zeros() as usize].null();
            left &= left - 1;
        }
        Ok(())
    }

    /// A scalar in place of a record: to the promoted field genson's `field_input` gives
    /// it, every other field null
    fn promoted(&mut self, fields: &[Field], has_int_field: bool, children: &mut [Col], tok: Tok) -> M {
        let start = self.i;
        let num = if tok == Tok::Num {
            Some(self.num()?)
        } else {
            None
        };
        self.i = start;
        let matches = |p: Promoted| match (tok, p, num) {
            (Tok::Str, Promoted::String, _) => true,
            (Tok::Num, Promoted::Int, Some(n)) => n.is_i64() || n.is_u64(),
            (Tok::Num, Promoted::Float, Some(n)) => n.is_f64() || !has_int_field,
            _ => false,
        };
        let mut taken = None;
        for (j, f) in fields.iter().enumerate() {
            if f.promoted != Promoted::No && !matches!(f.node.kind, Kind::Phantom(_)) && matches(f.promoted) {
                if taken.is_some() {
                    return Err(Misfit("a scalar two promoted fields take"));
                }
                taken = Some(j);
            }
        }
        let j = taken.ok_or(Misfit("a scalar at a record no promoted field takes"))?;
        for (k, (f, c)) in fields.iter().zip(children.iter_mut()).enumerate() {
            if k == j {
                self.put(&f.node, c)?;
            } else {
                self.absent(&f.node, c)?;
            }
        }
        Ok(())
    }
}

/// The claims of rows `rows` (each a cell of claims text, the map {property: [statement]})
/// as one batch's column against `plan`
fn batch(plan: &Node, rows: &[&[u8]]) -> M<Col<'static>> {
    let mut col = Col::new(&plan.kind);
    for row in rows {
        let mut p = P::text(row);
        p.put(plan, &mut col)?;
        if p.i != row.len() {
            return Err(Misfit("text after the claims"));
        }
    }
    Ok(col)
}

/// The claims column of a part (its text: `data`, and `offsets` from `first` on; its rows
/// those at `index`, int64 positions from `first`, if given, else the `rows` from `first`)
/// decoded in batches of `batch_rows` rows, each batch's arrays as `Col::export`
/// lists them (and None), or None and the reason a value does not fit, for the part to
/// take today's path
#[pyfunction]
#[pyo3(signature = (plan, data, offsets, first, rows, batch_rows, index=None))]
pub(crate) fn claims_batches<'py>(
    py: Python<'py>,
    plan: &Bound<'py, PyAny>,
    data: pyo3::buffer::PyBuffer<i8>,
    offsets: pyo3::buffer::PyBuffer<i8>,
    first: usize,
    rows: usize,
    batch_rows: usize,
    index: Option<pyo3::buffer::PyBuffer<i8>>,
) -> PyResult<(Option<Vec<Vec<PyObject>>>, Option<String>)> {
    let plan = plan_of(plan)?;
    if !data.is_c_contiguous() || !offsets.is_c_contiguous() {
        return Err(pyo3::exceptions::PyValueError::new_err("a buffer not contiguous"));
    }
    // SAFETY: C-contiguous buffers of bytes (pyarrow's are signed, format "b"), held for
    // the call
    let data: &[u8] = unsafe { std::slice::from_raw_parts(data.buf_ptr() as *const u8, data.len_bytes()) };
    let raw: &[u8] = unsafe { std::slice::from_raw_parts(offsets.buf_ptr() as *const u8, offsets.len_bytes()) };
    let offs: Vec<i64> = raw
        .chunks_exact(8)
        .skip(first)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let positions: Vec<usize> = match &index {
        Some(ix) => {
            if !ix.is_c_contiguous() {
                return Err(pyo3::exceptions::PyValueError::new_err("an index not contiguous"));
            }
            // SAFETY: as above
            let raw: &[u8] = unsafe { std::slice::from_raw_parts(ix.buf_ptr() as *const u8, ix.len_bytes()) };
            raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as usize).collect()
        }
        None => (0..rows).collect(),
    };
    if positions.len() != rows
        || batch_rows == 0
        || positions.iter().any(|&r| r + 1 >= offs.len())
        || offs.iter().any(|&o| o < 0 || o as usize > data.len())
    {
        return Err(pyo3::exceptions::PyValueError::new_err("rows out of range"));
    }
    let cells: Vec<&[u8]> = positions
        .iter()
        .map(|&r| &data[offs[r] as usize..offs[r + 1] as usize])
        .collect();
    let built = py.allow_threads(|| {
        cells
            .chunks(batch_rows)
            .map(|part| batch(&plan, part))
            .collect::<M<Vec<Col>>>()
    });
    match built {
        Err(Misfit(why)) => Ok((None, Some(why.to_string()))),
        Ok(cols) => {
            let mut out = Vec::with_capacity(cols.len());
            for col in cols {
                let mut nodes = Vec::new();
                col.export(py, &mut nodes)?;
                out.push(nodes);
            }
            Ok((Some(out), None))
        }
    }
}

/// The threads in reshape's rayon pool: genson's (in the pipeline's worker) are as many
/// (rayon's default: RAYON_NUM_THREADS, else the CPUs available), and its batches of a
/// chunk's claims are `rows.div_ceil(threads * 4)` rows
#[pyfunction]
pub(crate) fn rayon_threads() -> usize {
    rayon::current_num_threads()
}

// The claims built from the dump line itself, in the reshape's one scan (lib.rs
// entity_row): no claims text is written, and none is decoded again. The value built is
// the one the text path builds: the decode of the claims text the reshape would write
// (claims.rs) from that line, by the same decoder (`P`, `raw`), with the reshape's
// changes of shape made as the line is read:
//
// - a map (the claims, a statement's qualifiers, a reference's snaks) given as `[]` or
//   null is `{}` (dump._map);
// - a snak's datavalue {value, type} is its `datavalue` and `datavalue_type` fields;
// - a reference without snaks has `"snaks":{}`;
// - a number is read from the text the reshape writes of it (write_number).
//
// Whatever the reshape would leave to dump.entity_row, or the decoder would find a misfit,
// is a misfit here, as is anything this path does not mirror exactly (a datavalue member
// other than value and type, a map given as another non-object): the chunk then takes
// the text path from its start, so its rows, parts and files are the text path's.
//
// The routing (scholarly.is_scholarly, a regex over the claims text) is taken from the
// same scan (`raw_snak`, `item_id`): a row is scholarly if a mainsnak's text would match
// the regex with a value id in SCHOLARLY_CLASSES. scripts/test_split_claims.py checks the
// flags against the regex on every line of the dump slices it is given.

/// What a map's or a list's items are, in the reshape's changes of shape
#[derive(Clone, Copy)]
enum Item {
    Statement,
    Snak,
    Reference,
}

/// The value the routing regex's datavalue begins with (scholarly.P31_SNAK)
const ITEM_PREFIX: &[u8] = b"{\"entity-type\":\"item\",\"numeric-id\":";

/// Where the value id is in a datavalue value's text `v` (at `at` in the line), if the
/// text begins as P31_SNAK's datavalue does: `{"entity-type":"item","numeric-id":\d+,"id":"(Q\d+)"`
/// (with ASCII digits in the id: one with other digits is in no scholarly class, so is
/// no match here as the regex's capture of it is in none)
pub(crate) fn item_id(v: &[u8], at: usize) -> Option<(usize, usize)> {
    let rest = v.strip_prefix(ITEM_PREFIX)?;
    let digits = rest.iter().take_while(|c| c.is_ascii_digit()).count();
    if digits == 0 {
        return None;
    }
    let id = rest[digits..].strip_prefix(b",\"id\":\"")?;
    let q = at + (v.len() - id.len());
    let n = id.strip_prefix(b"Q")?.iter().take_while(|c| c.is_ascii_digit()).count();
    if n == 0 || id.get(1 + n) != Some(&b'"') {
        return None;
    }
    Some((q, q + 1 + n))
}

/// The field named `k` of a record's fields (`next` the likeliest), as record() finds it
fn field_index(fields: &[Field], k: &[u8], next: usize) -> M<usize> {
    if fields.get(next).is_some_and(|f| f.name.as_bytes() == k) {
        return Ok(next);
    }
    fields
        .iter()
        .position(|f| f.name.as_bytes() == k)
        .ok_or(Misfit("a member with no field"))
}

/// The last value of a string column, if its last row is one (not null)
fn last_str<'c>(col: &'c Col<'_>) -> Option<&'c [u8]> {
    match &col.body {
        Body::Str { offsets, data } if col.valid.lag == 0 && offsets.len() >= 2 => {
            let n = offsets.len();
            Some(&data[offsets[n - 2] as usize..offsets[n - 1] as usize])
        }
        _ => None,
    }
}

impl<'a> P<'a> {
    /// The value `text` (of the reshape's own writing: `{}`, null) decoded against `node`
    fn lit(node: &Node, col: &mut Col, text: &'static [u8]) -> M {
        let mut q = P::text(text);
        q.put(node, col)?;
        Ok(())
    }

    /// A record node and its column's fields and children (settled), or a misfit
    fn record_parts<'n, 'c>(
        node: &'n Node,
        col: &'n mut Col<'c>,
    ) -> M<(&'n [Field], u64, &'n mut [Col<'c>], &'n mut Bits)> {
        col.settle();
        let Col { valid, body } = col;
        match (&node.kind, body) {
            (Kind::Record { fields, nulls, .. }, Body::Struct(children)) => Ok((fields, *nulls, children, valid)),
            _ => Err(Misfit("raw: a record the plan does not have")),
        }
    }

    /// A map of lists of `item` (dump._map: `[]` or null is `{}`)
    fn raw_map(&mut self, node: &Node, col: &mut Col<'a>, item: Item) -> M {
        match self.peek()? {
            b'{' => {}
            b'[' if self.b.get(self.i + 1) == Some(&b']') => {
                self.i += 2;
                return Self::lit(node, col, b"{}");
            }
            b'n' => {
                self.null()?;
                return Self::lit(node, col, b"{}");
            }
            _ => return Err(Misfit("raw: a map that is neither an object, [] nor null")),
        }
        col.settle();
        let Col { valid, body } = col;
        let (Kind::Map(value), Body::Map { offsets, keys, values }) = (&node.kind, body) else {
            return Err(Misfit("raw: a map the plan does not have"));
        };
        if self.open(b'{', b'}')? {
            valid.push(false);
            offsets.push(*offsets.last().unwrap());
            return Ok(());
        }
        let Col {
            valid: kvalid,
            body: Body::Str {
                offsets: koffsets,
                data: kdata,
            },
        } = &mut **keys
        else {
            unreachable!("a map's keys are strings")
        };
        let mut seen: [&[u8]; 16] = [&[]; 16];
        let mut set: Option<std::collections::HashSet<&[u8]>> = None;
        let mut n = 0;
        loop {
            let k = self.key()?;
            let repeat = match &mut set {
                None => {
                    let m = n as usize;
                    let r = seen[..m].contains(&k);
                    seen[m] = k;
                    if m + 1 == 16 {
                        set = Some(seen.iter().copied().collect());
                    }
                    r
                }
                Some(set) => !set.insert(k),
            };
            if repeat {
                return Err(Misfit("a repeated key"));
            }
            kdata.extend_from_slice(k);
            koffsets.push(kdata.len() as i64);
            kvalid.push(true);
            self.raw_list(value, values, item)?;
            n += 1;
            if !self.more(b'}')? {
                break;
            }
        }
        offsets.push(offsets.last().unwrap() + n);
        valid.push(true);
        Ok(())
    }

    /// A list of `item` (the reshape's list(): anything but an array is entity_row's)
    fn raw_list(&mut self, node: &Node, col: &mut Col<'a>, item: Item) -> M {
        if self.peek()? != b'[' {
            return Err(Misfit("raw: a list that is not an array"));
        }
        col.settle();
        let Col { valid, body } = col;
        let (Kind::Array(it), Body::List { offsets, items }) = (&node.kind, body) else {
            return Err(Misfit("raw: a list the plan does not have"));
        };
        if self.open(b'[', b']')? {
            valid.push(false);
            offsets.push(*offsets.last().unwrap());
            return Ok(());
        }
        let mut n = 0;
        loop {
            match item {
                Item::Statement => self.raw_statement(it, items)?,
                Item::Snak => self.raw_snak(it, items, false)?,
                Item::Reference => self.raw_reference(it, items)?,
            }
            n += 1;
            if !self.more(b']')? {
                break;
            }
        }
        offsets.push(offsets.last().unwrap() + n);
        valid.push(true);
        Ok(())
    }

    /// A statement (dump._statement): its mainsnak, qualifiers and references reshaped
    fn raw_statement(&mut self, node: &Node, col: &mut Col<'a>) -> M {
        if self.peek()? != b'{' {
            return Err(Misfit("raw: a statement that is not an object"));
        }
        let (fields, nulls, children, valid) = Self::record_parts(node, col)?;
        if self.open(b'{', b'}')? {
            return Err(Misfit("raw: a statement without a mainsnak"));
        }
        let (mut seen, mut next, mut mainsnak, mut more) = (0u64, 0, false, true);
        if let Some(at) = self.places {
            // The fields as the dump orders them, each if it is there: from the first that is
            // not, the loop below takes them by name
            if self.at_key(b"\"mainsnak\":") {
                if self.peek()? != b'{' {
                    return Err(Misfit("raw: a mainsnak that is not an object"));
                }
                mainsnak = true;
                self.raw_snak(&fields[at.mainsnak].node, &mut children[at.mainsnak], true)?;
                seen |= 1 << at.mainsnak;
                if self.at_key(b",\"type\":\"statement\"") {
                    children[at.kind].push_str(b"statement");
                    seen |= 1 << at.kind;
                }
                if self.at_key(b",\"qualifiers\":") {
                    self.raw_map(&fields[at.qualifiers].node, &mut children[at.qualifiers], Item::Snak)?;
                    seen |= 1 << at.qualifiers;
                }
                if self.at_key(b",\"qualifiers-order\":") {
                    self.put(&fields[at.qualifiers_order].node, &mut children[at.qualifiers_order])?;
                    seen |= 1 << at.qualifiers_order;
                }
                if self.at_key(b",\"id\":") {
                    self.put(&fields[at.id].node, &mut children[at.id])?;
                    seen |= 1 << at.id;
                }
                if self.at_key(b",\"rank\":\"normal\"") {
                    children[at.rank].push_str(b"normal");
                    seen |= 1 << at.rank;
                }
                if self.at_key(b",\"references\":") {
                    self.raw_list(&fields[at.references].node, &mut children[at.references], Item::Reference)?;
                    seen |= 1 << at.references;
                }
                more = self.more(b'}')?;
            }
        }
        while more {
            let j = self.field(fields, next)?;
            if seen & (1 << j) != 0 {
                return Err(Misfit("a repeated key"));
            }
            seen |= 1 << j;
            let (f, c) = (&fields[j].node, &mut children[j]);
            match fields[j].name.as_bytes() {
                b"mainsnak" => {
                    if self.peek()? != b'{' {
                        return Err(Misfit("raw: a mainsnak that is not an object"));
                    }
                    mainsnak = true;
                    self.raw_snak(f, c, true)?;
                }
                b"qualifiers" => self.raw_map(f, c, Item::Snak)?,
                b"references" => self.raw_list(f, c, Item::Reference)?,
                _ => self.put(f, c)?,
            }
            next = j + 1;
            more = self.more(b'}')?;
        }
        if !mainsnak {
            return Err(Misfit("raw: a statement without a mainsnak"));
        }
        Self::absent_fields(nulls, children, seen)?;
        valid.push(true);
        Ok(())
    }

    /// A snak: kept as a record, or decoded where the column is one of decoded snaks
    #[inline]
    fn raw_snak(&mut self, node: &Node, col: &mut Col<'a>, main: bool) -> M {
        col.settle();
        if let Body::Snaks(snaks) = &mut col.body {
            self.keep_snak(node, snaks, main)?;
            col.valid.len += 1;
            return Ok(());
        }
        self.decode_snak(node, col, main)
    }

    /// A snak (dump._snak): its datavalue's value and type as its `datavalue` and
    /// `datavalue_type`. A mainsnak's (`main`) text is matched as the routing regex
    /// matches it (see the comment above Item): `"mainsnak":\{[^{}]*"property":"P31"[^{}]*"datavalue":\{`
    /// then the value's beginning (item_id). In the reshape's text the snak's other
    /// fields come first, then `"datavalue":` and the value, so the regex matches if they
    /// hold no brace, one is `"property":"P31"`, and the value is an object that begins
    /// as item_id's. A value whose text the reshape would rewrite (an escape, a number it
    /// rewrites) in a snak that could match is a misfit, as is a non-string field.
    pub(crate) fn decode_snak(&mut self, node: &Node, col: &mut Col, main: bool) -> M {
        if self.peek()? != b'{' {
            return Err(Misfit("raw: a snak that is not an object"));
        }
        if self.b.get(self.i + 1) == Some(&b'}') {
            return self.put(node, col); // {} as it is
        }
        let (fields, nulls, children, valid) = Self::record_parts(node, col)?;
        self.eat(b'{')?;
        let (mut seen, mut next, mut datavalue) = (0u64, 0, false);
        let (mut p31, mut braces, mut uncertain, mut value_obj) = (false, false, false, false);
        let mut id = None;
        loop {
            if self.at_key(b"\"datavalue\":") {
                if datavalue {
                    return Err(Misfit("a repeated key"));
                }
                datavalue = true;
                if self.peek()? != b'{' {
                    return Err(Misfit("raw: a datavalue that is not an object"));
                }
                let jv = field_index(fields, b"datavalue", 0)?;
                let jt = field_index(fields, b"datavalue_type", 0)?;
                if seen & (1 << jv | 1 << jt) != 0 {
                    return Err(Misfit("raw: a datavalue beside a datavalue_type"));
                }
                seen |= 1 << jv | 1 << jt;
                let (mut value, mut kind) = (false, false);
                if !self.open(b'{', b'}')? {
                    loop {
                        match () {
                            _ if !value && self.at_key(b"\"value\":") => {
                                value = true;
                                let (at, r0) = (self.i, self.rewrites);
                                let obj = self.peek()? == b'{';
                                self.put(&fields[jv].node, &mut children[jv])?;
                                if main && obj {
                                    value_obj = true;
                                    let v = &self.b[at..self.i];
                                    uncertain = self.rewrites != r0 || memchr::memchr(b'\\', v).is_some();
                                    id = item_id(v, at);
                                }
                            }
                            _ if !kind && self.at_key(b"\"type\":") => {
                                kind = true;
                                self.put(&fields[jt].node, &mut children[jt])?;
                            }
                            _ => return Err(Misfit("raw: a datavalue member other than one value and one type")),
                        }
                        if !self.more(b'}')? {
                            break;
                        }
                    }
                }
                if !value {
                    Self::lit(&fields[jv].node, &mut children[jv], b"null")?;
                }
                if !kind {
                    Self::lit(&fields[jt].node, &mut children[jt], b"null")?;
                }
            } else {
                let j = self.field(fields, next)?;
                let k = fields[j].name.as_bytes();
                if seen & (1 << j) != 0 {
                    return Err(Misfit(if k == b"datavalue_type" {
                        "raw: a datavalue beside a datavalue_type"
                    } else {
                        "a repeated key"
                    }));
                }
                seen |= 1 << j;
                let null = self.peek()? == b'n';
                self.put(&fields[j].node, &mut children[j])?;
                if main && !null {
                    let s = last_str(&children[j]).ok_or(Misfit("raw: a mainsnak field not a string"))?;
                    p31 |= k == b"property" && s == b"P31";
                    braces |= memchr2(b'{', b'}', s).is_some();
                }
                next = j + 1;
            }
            if !self.more(b'}')? {
                break;
            }
        }
        Self::absent_fields(nulls, children, seen)?;
        valid.push(true);
        if main && p31 && !braces && value_obj {
            if uncertain {
                return Err(Misfit("raw: a P31 value the reshape would rewrite"));
            }
            if let Some(span) = id {
                self.matches.push(span);
            }
        }
        Ok(())
    }

    /// A reference: its rows again if the entity gave the same text before (Refs), else
    /// decoded. What a decode adds is a function of the text alone, so the rows are the same.
    /// (A decode's other effects, `rewrites` and `matches`, are read only for mainsnaks.)
    fn raw_reference(&mut self, node: &Node, col: &mut Col<'a>) -> M {
        let (start, row) = (self.i, col.len());
        let Some(slot) = Refs::slot(self.b, start) else {
            return self.new_reference(node, col);
        };
        if let Some((len, from)) = self.refs.find(slot, self.b, start) {
            col.repeat(from, 1);
            self.i += len;
            return Ok(());
        }
        self.new_reference(node, col)?;
        self.refs.keep(slot, start, self.i, row);
        Ok(())
    }

    /// A reference decoded: its snaks reshaped, `"snaks":{}` if it has none
    fn new_reference(&mut self, node: &Node, col: &mut Col<'a>) -> M {
        if self.peek()? != b'{' {
            return Err(Misfit("raw: a reference that is not an object"));
        }
        if self.b.get(self.i + 1) == Some(&b'}') {
            self.i += 2;
            return Self::lit(node, col, b"{\"snaks\":{}}");
        }
        let (fields, nulls, children, valid) = Self::record_parts(node, col)?;
        self.eat(b'{')?;
        let (mut seen, mut next, mut snaks, mut more) = (0u64, 0, false, true);
        if let Some(at) = self.places.map(|p| p.reference) {
            // The fields as the dump orders them (as in raw_statement)
            if self.at_key(b"\"hash\":") {
                self.put(&fields[at.hash].node, &mut children[at.hash])?;
                seen |= 1 << at.hash;
                if self.at_key(b",\"snaks\":") {
                    snaks = true;
                    self.raw_map(&fields[at.snaks].node, &mut children[at.snaks], Item::Snak)?;
                    seen |= 1 << at.snaks;
                    if self.at_key(b",\"snaks-order\":") {
                        self.put(&fields[at.order].node, &mut children[at.order])?;
                        seen |= 1 << at.order;
                    }
                }
                more = self.more(b'}')?;
            }
        }
        while more {
            let j = self.field(fields, next)?;
            if seen & (1 << j) != 0 {
                return Err(Misfit("a repeated key"));
            }
            seen |= 1 << j;
            if fields[j].name == "snaks" {
                snaks = true;
                self.raw_map(&fields[j].node, &mut children[j], Item::Snak)?;
            } else {
                self.put(&fields[j].node, &mut children[j])?;
            }
            next = j + 1;
            more = self.more(b'}')?;
        }
        if !snaks {
            let j = field_index(fields, b"snaks", 0)?;
            Self::lit(&fields[j].node, &mut children[j], b"{}")?;
            seen |= 1 << j;
        }
        Self::absent_fields(nulls, children, seen)?;
        valid.push(true);
        Ok(())
    }
}

impl Bits {
    #[inline]
    pub(crate) fn get(&self, j: usize) -> bool {
        self.bytes[j / 8] >> (j % 8) & 1 == 1
    }

    /// The first `n` bits alone (no nulls owed)
    fn truncate(&mut self, n: usize) {
        self.nulls -= (n..self.len).filter(|&j| !self.get(j)).count();
        self.len = n;
        self.bytes.truncate(n.div_ceil(8));
        if n % 8 != 0 {
            *self.bytes.last_mut().unwrap() &= (1u8 << (n % 8)) - 1;
        }
    }

    /// `other`'s `n` bits from `from` on, after its own (no nulls owed in either)
    fn extend(&mut self, other: &Bits, from: usize, n: usize) {
        for j in from..from + n {
            self.push(other.get(j));
        }
    }
}

impl<'a> Col<'a> {
    /// Its rows, the nulls owed among them
    pub(crate) fn len(&self) -> usize {
        self.valid.len + self.valid.lag
    }

    /// Every null owed, down the whole column, written
    pub(crate) fn settle_all(&mut self) {
        self.settle();
        match &mut self.body {
            Body::Struct(children) => children.iter_mut().for_each(Col::settle_all),
            Body::List { items, .. } => items.settle_all(),
            Body::Map { keys, values, .. } => {
                keys.settle_all();
                values.settle_all();
            }
            _ => {}
        }
    }

    /// The first `n` rows alone (the column settled, down the whole of it)
    fn truncate(&mut self, n: usize) {
        fn cut(offsets: &mut Vec<i64>, n: usize) -> usize {
            offsets.truncate(n + 1);
            offsets[n] as usize
        }
        match &mut self.body {
            Body::Null => {
                self.valid.lag = n;
                return;
            }
            Body::Snaks(snaks) => {
                snaks.truncate(n);
                self.valid.len = n;
                return;
            }
            Body::Str { offsets, data } => data.truncate(cut(offsets, n)),
            Body::Int(values) => values.truncate(n),
            Body::Float(values) => values.truncate(n),
            Body::Struct(children) => children.iter_mut().for_each(|c| c.truncate(n)),
            Body::List { offsets, items } => items.truncate(cut(offsets, n)),
            Body::Map { offsets, keys, values } => {
                let end = cut(offsets, n);
                keys.truncate(end);
                values.truncate(end);
            }
        }
        self.valid.truncate(n);
    }

    /// `other`'s `n` rows from `from` on (of the same plan, settled, its snaks columns) after
    /// its own
    pub(crate) fn append_rows(&mut self, other: &Col, from: usize, n: usize) {
        fn more_offsets(offsets: &mut Vec<i64>, other: &[i64], from: usize, n: usize) -> (usize, usize) {
            let (a, last) = (other[from], *offsets.last().unwrap());
            offsets.extend(other[from + 1..=from + n].iter().map(|o| o - a + last));
            (a as usize, (other[from + n] - a) as usize)
        }
        if let Body::Null = &mut self.body {
            self.owe(n);
            return;
        }
        self.settle();
        match (&mut self.body, &other.body) {
            (Body::Str { offsets, data }, Body::Str { offsets: o, data: d }) => {
                let (a, len) = more_offsets(offsets, o, from, n);
                data.extend_from_slice(&d[a..a + len]);
            }
            (Body::Int(values), Body::Int(x)) => values.extend_from_slice(&x[from..from + n]),
            (Body::Float(values), Body::Float(x)) => values.extend_from_slice(&x[from..from + n]),
            (Body::Struct(children), Body::Struct(c)) => {
                children.iter_mut().zip(c).for_each(|(a, b)| a.append_rows(b, from, n))
            }
            (Body::List { offsets, items }, Body::List { offsets: o, items: i }) => {
                let (a, len) = more_offsets(offsets, o, from, n);
                items.append_rows(i, a, len);
            }
            (Body::Map { offsets, keys, values }, Body::Map { offsets: o, keys: k, values: v }) => {
                let (a, len) = more_offsets(offsets, o, from, n);
                keys.append_rows(k, a, len);
                values.append_rows(v, a, len);
            }
            _ => unreachable!("columns of one plan"),
        }
        self.valid.extend(&other.valid, from, n);
    }

    /// A column whose snaks are kept as records (see Snaks), where they can be
    fn keeping_snaks(kind: &Kind) -> Col<'a> {
        let body = match kind {
            _ if snaks::kept(kind) => Body::Snaks(Box::new(Snaks::new(kind))),
            Kind::Phantom(_) => return Col::new(kind),
            Kind::Record { fields, .. } => {
                Body::Struct(fields.iter().map(|f| Col::keeping_snaks(&f.node.kind)).collect())
            }
            Kind::Array(item) => Body::List {
                offsets: vec![0],
                items: Box::new(Col::keeping_snaks(&item.kind)),
            },
            Kind::Map(value) => Body::Map {
                offsets: vec![0],
                keys: Box::new(Col::new(&Kind::Str)),
                values: Box::new(Col::keeping_snaks(&value.kind)),
            },
            _ => return Col::new(kind),
        };
        Col { valid: Bits::default(), body }
    }

    /// The columns of its snaks written where enough are kept (at the end of a row: see
    /// Snaks::repeat)
    fn write_snaks(&mut self, kind: &Kind) {
        match (&mut self.body, kind) {
            (Body::Snaks(snaks), _) => snaks.write_if_full(kind),
            (Body::Struct(children), Kind::Record { fields, .. }) => {
                children.iter_mut().zip(fields).for_each(|(c, f)| c.write_snaks(&f.node.kind))
            }
            (Body::List { items, .. }, Kind::Array(item)) => items.write_snaks(&item.kind),
            (Body::Map { values, .. }, Kind::Map(value)) => values.write_snaks(&value.kind),
            _ => {}
        }
    }

    /// The column with its snaks' columns written from their records
    fn columns(mut self, kind: &Kind) -> Col<'a> {
        self.settle();
        self.body = match (self.body, kind) {
            (Body::Snaks(snaks), _) => return snaks.column(kind),
            (Body::Struct(children), Kind::Record { fields, .. }) => {
                Body::Struct(children.into_iter().zip(fields).map(|(c, f)| c.columns(&f.node.kind)).collect())
            }
            (Body::List { offsets, items }, Kind::Array(item)) => Body::List {
                offsets,
                items: Box::new(items.columns(&item.kind)),
            },
            (Body::Map { offsets, keys, values }, Kind::Map(value)) => Body::Map {
                offsets,
                keys,
                values: Box::new(values.columns(&value.kind)),
            },
            (body, _) => body,
        };
        self
    }
}

/// What a row's first P31 statement begins with (RawBuild::guess)
const GUESS_P31: &[u8] = b"\"P31\":[{\"mainsnak\":{\"snaktype\":\"value\",\"property\":\"P31\",\"";

/// A chunk's claims built from its lines (see the comment above Item), by set: the main
/// set's (0) and the scholarly set's (1), each row in the set the routing gives it. Each
/// set's are cut into batches of about `batch_bytes` of the lines' claims, each its own
/// arrays (as the text path's batches are: a row group written from a slice of one
/// part-long batch costs the Parquet writer more, as if for the whole batch)
pub(crate) struct RawBuild<'a> {
    plan: Node,
    scholarly: std::collections::HashSet<Vec<u8>>,
    sets: [Col<'a>; 2],
    /// The full batches, their snaks written as columns
    done: [Vec<Col<'a>>; 2],
    bytes: [usize; 2],
    batch_bytes: usize,
    /// Each row's set
    pub(crate) flags: Vec<u8>,
    /// Why the chunk takes the text path
    pub(crate) misfit: Option<&'static str>,
    scratch: Vec<u8>,
    refs: Refs,
    p31: memchr::memmem::Finder<'static>,
    places: Option<Places>,
}

impl<'a> RawBuild<'a> {
    pub(crate) fn new(plan: Node, scholarly: std::collections::HashSet<Vec<u8>>, batch_bytes: usize) -> Self {
        let places = Places::of(&plan);
        let sets = [Col::keeping_snaks(&plan.kind), Col::keeping_snaks(&plan.kind)];
        RawBuild {
            plan,
            scholarly,
            sets,
            done: [Vec::new(), Vec::new()],
            bytes: [0, 0],
            batch_bytes: batch_bytes.max(1),
            flags: Vec::new(),
            misfit: None,
            scratch: Vec::new(),
            refs: Refs::default(),
            p31: memchr::memmem::Finder::new(GUESS_P31),
            places,
        }
    }

    /// The set the row whose claims are at b[at..] will most likely be in: its first P31
    /// statement's value, where the dump writes it as usual. Only where the row is built
    /// first: the scan itself finds its set, and a row guessed wrong is moved (place)
    fn guess(&self, b: &[u8], at: usize) -> usize {
        const VALUE: &[u8] = b"datavalue\":{\"value\":";
        let Some(p) = self.p31.find(&b[at..]) else {
            return 0;
        };
        // (a hash comes between in some statements)
        let rest = &b[at + p + GUESS_P31.len()..];
        let rest = &rest[..rest.len().min(256)];
        let Some(v) = memchr::memmem::find(rest, VALUE) else {
            return 0;
        };
        let from = v + VALUE.len();
        item_id(&rest[from..], from).is_some_and(|(s, e)| self.scholarly.contains(&rest[s..e])) as usize
    }

    /// The row's claims, the value at b[at..]: built, its set found; where the value
    /// ends, or None (and `misfit` says why) if the chunk takes the text path
    pub(crate) fn row(&mut self, b: &'a [u8], at: usize) -> Option<usize> {
        let set = self.guess(b, at);
        let start = self.sets[set].len();
        let (end, want) = self.build(b, at, set)?;
        if want != set {
            // the guess was wrong (rarely): the row taken out, and built in its own set
            self.sets[set].settle_all();
            self.sets[set].truncate(start);
            self.build(b, at, want)?;
        }
        self.place(want, end - at);
        Some(end)
    }

    /// The claims at b[at..] built in `set`: where they end and the set they are of
    fn build(&mut self, b: &'a [u8], at: usize, set: usize) -> Option<(usize, usize)> {
        let mut p = P {
            b,
            i: at,
            raw: true,
            rewrites: 0,
            scratch: std::mem::take(&mut self.scratch),
            matches: Vec::new(),
            refs: std::mem::take(&mut self.refs),
            places: self.places,
        };
        p.refs.next();
        if let Err(Misfit(why)) = p.raw_map(&self.plan, &mut self.sets[set], Item::Statement) {
            self.misfit = Some(why);
            return None;
        }
        let scholarly = p.matches.iter().any(|&(s, e)| self.scholarly.contains(&b[s..e]));
        self.scratch = p.scratch;
        self.refs = p.refs;
        Some((p.i, scholarly as usize))
    }

    /// A row without claims: `{}`, as the reshape writes it, in the main set
    pub(crate) fn no_claims(&mut self) {
        if let Err(Misfit(why)) = P::lit(&self.plan, &mut self.sets[0], b"{}") {
            self.misfit = Some(why);
            return;
        }
        self.place(0, 2);
    }

    /// The row just built in `set` (`bytes` of the line) counted in it, and the set's batch
    /// let go once it holds `batch_bytes`
    fn place(&mut self, set: usize, bytes: usize) {
        self.flags.push(set as u8);
        self.bytes[set] += bytes;
        if self.bytes[set] >= self.batch_bytes {
            self.full(set);
        } else {
            self.sets[set].write_snaks(&self.plan.kind);
        }
    }

    fn full(&mut self, set: usize) {
        let batch = std::mem::replace(&mut self.sets[set], Col::keeping_snaks(&self.plan.kind));
        self.done[set].push(batch.columns(&self.plan.kind));
        self.bytes[set] = 0;
    }

    /// The last batches let go, once every row is built
    pub(crate) fn finish(&mut self) {
        for set in 0..2 {
            if self.sets[set].len() > 0 || self.done[set].is_empty() {
                self.full(set);
            }
        }
    }

    /// Each set's batches, each as Col::export lists its arrays (after `finish`)
    pub(crate) fn export(self, py: Python<'_>) -> PyResult<[Vec<Vec<PyObject>>; 2]> {
        let mut out = [Vec::new(), Vec::new()];
        for (s, done) in self.done.into_iter().enumerate() {
            for col in done {
                let mut nodes = Vec::new();
                col.export(py, &mut nodes)?;
                out[s].push(nodes);
            }
        }
        Ok(out)
    }
}
