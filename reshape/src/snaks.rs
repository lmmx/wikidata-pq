//! The snaks of a batch of claims as the scan keeps them: one small record each, saying where
//! its values are in its line, and their columns written from the records once the batch is
//! full (`Snaks::column`), a column at a time.
//!
//! A snak has some 30 columns, of which its value fills about 8. Built a snak at a time, each
//! column is met, tested and grown for every snak. From the records, a column is one loop
//! over the snaks, written at its exact size, and a column none of them fills costs nothing
//! a snak. A snak given again (a repeated reference's: claims_arrow.rs Refs) is its record's
//! index again.
//!
//! Records are made only of snaks in the layouts the dump writes nearly all of them in
//! (`P::layout`): a value of an item, a string, a time, a quantity without bounds or a text
//! in a language, every key in its usual place. Any other snak is decoded as before, into
//! columns of its own (`other`), its row there kept in its record. So a layout only has to
//! be one the decoder reads the same way: whatever is not certain is left to the decoder.
use crate::claims_arrow::{Bits, Body, Col, Field, Kind, Node, Promoted, P};
use memchr::memchr2;

/// A string's place: in the line, or (`UNESCAPED` set in `len`) in `Snaks::text`
#[derive(Clone, Copy, Default)]
struct Text {
    at: u32,
    len: u32,
}

const UNESCAPED: u32 = 1 << 31;

/// What a snak's value is
#[derive(Clone, Copy, PartialEq)]
enum Value {
    Item,
    String,
    Time,
    Quantity,
    Text,
    /// Decoded into `Snaks::other`, at the row `number`
    Other,
}

struct Snak<'a> {
    line: &'a [u8],
    value: Value,
    /// In `Snaks::names`: the datatype, and a time's calendar model
    datatype: u8,
    model: u8,
    property: Short<8>,
    /// An item's id, or a time
    id: Short<24>,
    /// Where the hash's 40 characters are in the line (0: it has none)
    hash: u32,
    /// A string, an amount or a text
    first: Text,
    /// An amount's unit or a text's language
    second: Text,
    /// An item's numeric id (or see Value::Other)
    number: i64,
    /// A time's timezone, before, after and precision
    time: [i32; 4],
}

const HASH: usize = 40;

/// A short string itself, so that writing it does not go back to its line, by then often out
/// of the nearest caches
#[derive(Clone, Copy)]
struct Short<const N: usize> {
    text: [u8; N],
    len: u8,
}

impl<const N: usize> Short<N> {
    const NONE: Self = Short { text: [0; N], len: 0 };

    /// b[from..to], if it is short enough
    #[inline(always)]
    fn of(b: &[u8], from: usize, to: usize) -> Option<Self> {
        let text = *b.get(from..from + N)?.first_chunk()?;
        (to - from <= N).then_some(Short { text, len: (to - from) as u8 })
    }
}

/// The few strings that a field has nearly always (the datatypes, the calendar models), each
/// kept once: as it is in a line, its closing quote with it, and as it is in its column
#[derive(Default)]
struct Names<'a>(Vec<(&'a [u8], [u8; NAME], usize)>);

const NAME: usize = 48;

impl<'a> Names<'a> {
    /// The number of the string whose content is at b[i..], the first tried `likely`, and
    /// where it ends, its closing quote passed. None if it is long, or there are too many
    #[inline(always)]
    fn find(&mut self, b: &'a [u8], i: usize, likely: u8) -> Option<(u8, usize)> {
        let here = b.get(i..)?;
        match self.0.get(likely as usize) {
            Some((raw, ..)) if here.starts_with(raw) => Some((likely, i + raw.len())),
            _ => self.find_or_add(here).map(|(n, len)| (n, i + len)),
        }
    }

    fn find_or_add(&mut self, here: &'a [u8]) -> Option<(u8, usize)> {
        if let Some(n) = self.0.iter().position(|(raw, ..)| here.starts_with(raw)) {
            return Some((n as u8, self.0[n].0.len()));
        }
        let (mut p, mut out, mut text) = (P::text(here), Vec::new(), [0; NAME]);
        p.rest_of_string(&mut out).ok()?;
        let end = p.i;
        text.get_mut(..out.len())?.copy_from_slice(&out);
        if self.0.len() == 64 {
            return None;
        }
        self.0.push((&here[..end], text, out.len()));
        Some((self.0.len() as u8 - 1, end))
    }
}

/// A null in `Snaks::rows`
const NULL: u32 = u32::MAX;

pub(crate) struct Snaks<'a> {
    /// Each row's snak, in `snaks`
    rows: Vec<u32>,
    snaks: Vec<Snak<'a>>,
    names: Names<'a>,
    /// The number in `names` of each value's last datatype, and of the last calendar model
    likely: [u8; 6],
    model: u8,
    /// The strings that hold escapes in their lines, unescaped
    text: Vec<u8>,
    other: Col<'a>,
    /// The columns of the rows before `rows`, written
    done: Col<'a>,
}

/// The datavalue fields the layouts fill
const STRINGS: [&str; 10] = [
    "id", "datavalue__string", "text", "language", "amount", "unit", "time", "calendarmodel", "entity-type",
    "datavalue__string",
];
const INTEGERS: [&str; 4] = ["timezone", "before", "after", "numeric-id"];

/// The one field of `fields` that claims.avsc has and that takes a promoted scalar `p`
fn promoted(fields: &[Field], p: Promoted) -> Option<&Field> {
    let mut found = fields.iter().filter(|f| f.promoted == p && !matches!(f.node.kind, Kind::Phantom(_)));
    found.next().filter(|_| found.next().is_none())
}

/// Whether snaks of `kind` can be kept as records: whether the layouts' fields are all there,
/// of their types, and every other may be null. (They are in claims.avsc; a release's later
/// schema may add fields, which are then null in a layout's snak, or decoded.)
pub(crate) fn kept(kind: &Kind) -> bool {
    let Kind::Record { fields, .. } = kind else { return false };
    let find = |fields: &[Field], name: &str| fields.iter().position(|f| f.name == name);
    let is = |fields: &[Field], name: &str, want: fn(&Kind) -> bool| {
        find(fields, name).is_some_and(|j| want(&fields[j].node.kind))
    };
    let string: fn(&Kind) -> bool = |k| matches!(k, Kind::Str);
    let set = ["snaktype", "property", "datavalue", "datavalue_type", "datatype"];
    if !["snaktype", "property", "hash", "datavalue_type", "datatype"].iter().all(|n| is(fields, n, string))
        || !fields.iter().all(|f| f.node.may_be_absent() || set.contains(&f.name.as_str()))
    {
        return false;
    }
    let Some(Kind::Record { fields: value, .. }) = find(fields, "datavalue").map(|j| &fields[j].node.kind) else {
        return false;
    };
    let Some(Kind::Record { fields: precision, has_int_field: true, .. }) =
        find(value, "precision").map(|j| &value[j].node.kind)
    else {
        return false;
    };
    STRINGS.iter().all(|n| is(value, n, string))
        && INTEGERS.iter().all(|n| is(value, n, |k| matches!(k, Kind::Int)))
        && value.iter().chain(precision).all(|f| f.node.may_be_absent())
        && promoted(value, Promoted::String).is_some_and(|f| f.name == "datavalue__string")
        && promoted(precision, Promoted::Int)
            .is_some_and(|f| f.name == "precision__integer" && matches!(f.node.kind, Kind::Int))
}

/// Whether `lit` is at b[i..]
#[inline(always)]
pub(crate) fn at<const N: usize>(b: &[u8], i: usize, lit: &[u8; N]) -> bool {
    b.get(i..i + N).is_some_and(|x| x == lit)
}

/// The integer of 1 to `most` digits at b[i..], written as JSON writes one, and where it ends
#[inline(always)]
fn digits(b: &[u8], i: usize, most: usize) -> Option<(i64, usize)> {
    let (mut n, mut j) = (0i64, i);
    while let Some(d) = b.get(j).map(|c| c.wrapping_sub(b'0')).filter(|&d| d < 10) {
        if j - i == most {
            return None;
        }
        n = n * 10 + d as i64;
        j += 1;
    }
    (j > i && (b[i] != b'0' || j == i + 1)).then_some((n, j))
}

impl<'a> P<'a> {
    /// The string whose content is at `i`, its closing quote passed
    #[inline(always)]
    fn text_at(&mut self, i: usize, text: &mut Vec<u8>) -> Option<(Text, usize)> {
        let end = crate::find_end(self.b, i)?;
        if self.b[end] == b'"' {
            return Some((Text { at: i as u32, len: (end - i) as u32 }, end + 1));
        }
        let from = text.len();
        self.i = i - 1;
        self.string_into(text).ok()?;
        let (at, len) = (u32::try_from(from).ok()?, text.len() - from);
        (len < UNESCAPED as usize).then_some((Text { at, len: len as u32 | UNESCAPED }, self.i))
    }

    /// The snak here if it is in one of the layouts, and passed; else None, and the scan may
    /// be anywhere. A mainsnak's (`main`) value is matched as raw_snak matches it for the
    /// row's set; one of P31 that is not an item in the usual layout is left to raw_snak
    #[inline]
    fn layout(&mut self, snaks: &mut Snaks<'a>, main: bool) -> Option<Snak<'a>> {
        let (b, text) = (self.b, &mut snaks.text);
        let mut i = self.i;
        macro_rules! eat {
            ($lit:literal) => {
                if !at(b, i, $lit) {
                    return None;
                }
                i += $lit.len();
            };
        }
        eat!(b"{\"snaktype\":\"value\",\"property\":\"");
        let from = i;
        i = crate::find_end(b, i)?;
        let property = Short::of(b, from, i)?;
        let p31 = main && &b[from..i] == b"P31";
        eat!(b"\",");
        let mut hash = 0;
        if at(b, i, b"\"hash\":\"") {
            hash = i + 8;
            i = hash + HASH;
            if crate::find_end(b, hash)? != i {
                return None;
            }
            eat!(b"\",");
        }
        eat!(b"\"datavalue\":{\"value\":");
        let value_at = i;
        let (mut id, mut model) = (Short::NONE, 0);
        let (value, first, second, number, time) = match (b.get(i)?, b.get(i + 2)?) {
            (b'"', _) => {
                let (s, end) = self.text_at(i + 1, text)?;
                i = end;
                eat!(b",\"type\":\"string\"},\"datatype\":\"");
                (Value::String, s, Text::default(), 0, [0; 4])
            }
            (b'{', b'e') => {
                eat!(b"{\"entity-type\":\"item\",\"numeric-id\":");
                let (n, end) = digits(b, i, 18)?;
                i = end;
                eat!(b",\"id\":\"");
                let from = i;
                i = crate::find_end(b, i)?;
                id = Short::of(b, from, i)?;
                eat!(b"\"},\"type\":\"wikibase-entityid\"},\"datatype\":\"");
                (Value::Item, Text::default(), Text::default(), n, [0; 4])
            }
            (b'{', b't') if at(b, i, b"{\"time\":\"") => {
                eat!(b"{\"time\":\"");
                let from = i;
                i = crate::find_end(b, i)?;
                id = Short::of(b, from, i)?;
                let mut time = [0; 4];
                macro_rules! number {
                    ($lit:literal, $n:expr) => {
                        eat!($lit);
                        let (n, end) = digits(b, i, 9)?;
                        time[$n] = n as i32;
                        i = end;
                    };
                }
                number!(b"\",\"timezone\":", 0);
                number!(b",\"before\":", 1);
                number!(b",\"after\":", 2);
                number!(b",\"precision\":", 3);
                eat!(b",\"calendarmodel\":\"");
                (model, i) = snaks.names.find(b, i, snaks.model)?;
                snaks.model = model;
                eat!(b"},\"type\":\"time\"},\"datatype\":\"");
                (Value::Time, Text::default(), Text::default(), 0, time)
            }
            (b'{', b't') => {
                eat!(b"{\"text\":\"");
                let (first, end) = self.text_at(i, text)?;
                i = end;
                eat!(b",\"language\":\"");
                let (second, end) = self.text_at(i, text)?;
                i = end;
                eat!(b"},\"type\":\"monolingualtext\"},\"datatype\":\"");
                (Value::Text, first, second, 0, [0; 4])
            }
            (b'{', b'a') => {
                eat!(b"{\"amount\":\"");
                let (first, end) = self.text_at(i, text)?;
                i = end;
                eat!(b",\"unit\":\"");
                let (second, end) = self.text_at(i, text)?;
                i = end;
                eat!(b"},\"type\":\"quantity\"},\"datatype\":\"");
                (Value::Quantity, first, second, 0, [0; 4])
            }
            _ => return None,
        };
        let from = i;
        let likely = &mut snaks.likely[value as usize];
        let (datatype, end) = snaks.names.find(b, i, *likely)?;
        *likely = datatype;
        i = end;
        eat!(b"}");
        if p31 {
            if value != Value::Item && value != Value::String {
                return None;
            }
            if value == Value::Item && memchr2(b'{', b'}', &b[from..end]).is_none() {
                self.matches.extend(crate::claims_arrow::item_id(&b[value_at..i], value_at));
            }
        }
        self.i = i;
        Some(Snak { line: b, value, datatype, model, property, id, hash: hash as u32, first, second, number, time })
    }

    /// The snak here, kept in `snaks`
    #[inline]
    pub(crate) fn keep_snak(&mut self, node: &Node, snaks: &mut Snaks<'a>, main: bool) -> Result<(), crate::claims_arrow::Misfit> {
        let (start, text) = (self.i, snaks.text.len());
        let snak = if self.b.len() < UNESCAPED as usize { self.layout(snaks, main) } else { None };
        let snak = match snak {
            Some(snak) => snak,
            None => {
                self.i = start;
                snaks.text.truncate(text);
                let number = snaks.other.len() as i64;
                self.decode_snak(node, &mut snaks.other, main)?;
                let none = Text::default();
                Snak {
                    line: self.b, value: Value::Other, datatype: 0, model: 0, property: Short::NONE,
                    id: Short::NONE, hash: 0, first: none, second: none, number, time: [0; 4],
                }
            }
        };
        snaks.rows.push(snaks.snaks.len() as u32);
        snaks.snaks.push(snak);
        Ok(())
    }
}

/// The rows whose snaks are of one value: their places in `Snaks::rows`, and a bit for each
/// row, 32 to a word
#[derive(Default)]
struct Places {
    rows: Vec<u32>,
    bits: Vec<u64>,
}

impl Places {
    /// The bits as the validity of the next `n` rows
    fn push_to(&self, valid: &mut Bits, n: usize) {
        for (i, &word) in self.bits.iter().enumerate() {
            valid.push_word(word, (n - i * 32).min(32));
        }
    }
}

/// A string to write: `len` bytes of `from`, from `at` on
#[derive(Clone, Copy)]
struct Piece<'s> {
    from: &'s [u8],
    at: usize,
    len: usize,
}

/// `text` (at most 32 bytes) with room after it, for Piece::write
const fn padded(text: &[u8]) -> ([u8; 32], usize) {
    let mut out = [0; 32];
    let mut i = 0;
    while i < text.len() {
        out[i] = text[i];
        i += 1;
    }
    (out, text.len())
}

macro_rules! constant {
    ($text:literal) => {{
        static TEXT: ([u8; 32], usize) = padded($text);
        Piece { from: &TEXT.0, at: 0, len: TEXT.1 }
    }};
}

/// A string to write after a column's last byte
trait Put {
    fn len(&self) -> usize;
    /// Most are short, and some fixed number of bytes at once, those past the string's end
    /// taken off again, cost less than a copy of its exact length
    fn write(self, out: &mut Vec<u8>);
}

impl<const N: usize> Put for &Short<N> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len as usize
    }
    #[inline(always)]
    fn write(self, out: &mut Vec<u8>) {
        let end = out.len() + self.len as usize;
        out.extend_from_slice(&self.text);
        out.truncate(end);
    }
}

/// One of Snaks::names
struct Name<'s>(&'s [u8; NAME], usize);

impl Put for Name<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.1
    }
    #[inline(always)]
    fn write(self, out: &mut Vec<u8>) {
        let end = out.len() + self.1;
        out.extend_from_slice(self.0);
        out.truncate(end);
    }
}

impl Put for Piece<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len
    }
    #[inline(always)]
    fn write(self, out: &mut Vec<u8>) {
        let Piece { from, at, len } = self;
        match from.get(at..at + 32) {
            Some(w) if len <= 32 => {
                let end = out.len() + len;
                out.extend_from_slice(w);
                out.truncate(end);
            }
            _ => out.extend_from_slice(&from[at..at + len]),
        }
    }
}

/// The snaks kept at which their columns are written (once the entity's row is whole): few
/// enough that they, and most of their lines' text, are still in the cache
const FULL: usize = 2048;

impl<'a> Snaks<'a> {
    pub(crate) fn new(kind: &Kind) -> Self {
        Snaks { rows: Vec::new(), snaks: Vec::new(), names: Names::default(), likely: [0; 6], model: 0, text: Vec::new(),
            other: Col::new(kind), done: Col::new(kind),
        }
    }

    /// Rows `from..from + n` again after the last (none of them yet written)
    #[inline(always)]
    pub(crate) fn repeat(&mut self, from: usize, n: usize) {
        let from = from - self.done.len();
        self.rows.extend_from_within(from..from + n);
    }

    pub(crate) fn push_nulls(&mut self, n: usize) {
        self.rows.resize(self.rows.len() + n, NULL);
    }

    /// The first `n` rows alone (those written among them)
    pub(crate) fn truncate(&mut self, n: usize) {
        self.rows.truncate(n - self.done.len());
    }

    #[inline(always)]
    fn piece<'s>(&'s self, snak: &'s Snak, t: Text) -> Piece<'s> {
        let from = if t.len & UNESCAPED == 0 { snak.line } else { &self.text[..] };
        Piece { from, at: t.at as usize, len: (t.len & !UNESCAPED) as usize }
    }

    #[inline(always)]
    fn name(&self, n: u8) -> Name<'_> {
        let (_, text, len) = &self.names.0[n as usize];
        Name(text, *len)
    }

    /// The snaks' column, as the decoder builds it
    pub(crate) fn column(mut self, kind: &Kind) -> Col<'a> {
        self.write(kind);
        self.done
    }

    /// The columns of the snaks kept written, if there are enough of them
    #[inline]
    pub(crate) fn write_if_full(&mut self, kind: &Kind) {
        if self.rows.len() >= FULL {
            self.write(kind);
        }
    }

    fn write(&mut self, kind: &Kind) {
        self.other.settle_all();
        let mut done = std::mem::replace(&mut self.done, Col { valid: Bits::default(), body: Body::Null });
        self.write_snaks(kind, &mut done);
        self.done = done;
        self.rows.clear();
        self.snaks.clear();
        self.text.clear();
        if self.other.len() > 0 {
            self.other = Col::new(kind);
        }
    }

    fn write_snaks(&self, kind: &Kind, out: &mut Col<'a>) {
        let has = self.places();
        let any = has[..Value::Other as usize].iter().any(|p| !p.rows.is_empty());
        let (fields, others, columns) = parts(kind, &self.other, out);
        for ((f, other), out) in fields.iter().zip(others).zip(columns) {
            match f.name.as_str() {
                // (nearly always every snak's)
                "snaktype" if has[Value::Other as usize].rows.is_empty() && !self.rows.contains(&NULL) => {
                    out.settle();
                    let Body::Str { offsets, data } = &mut out.body else { unreachable!("a column of strings") };
                    let (n, end) = (self.rows.len(), data.len());
                    data.extend_from_slice(&b"value".repeat(n));
                    offsets.extend((1..=n).map(|i| (end + i * b"value".len()) as i64));
                    (0..n).step_by(32).for_each(|i| {
                        let k = (n - i).min(32);
                        out.valid.push_word((1 << k) - 1, k);
                    });
                }
                "snaktype" => self.strings(any, other, out, |_| Some(constant!(b"value"))),
                "property" => self.strings(any, other, out, |s| Some(&s.property)),
                "hash" => self.strings(self.snaks.iter().any(|s| s.hash != 0), other, out, |s| {
                    (s.hash != 0).then_some(Piece { from: s.line, at: s.hash as usize, len: HASH })
                }),
                "datatype" => self.strings(any, other, out, |s| Some(self.name(s.datatype))),
                "datavalue_type" => self.strings(any, other, out, |s| {
                    Some(match s.value {
                        Value::Item => constant!(b"wikibase-entityid"),
                        Value::String => constant!(b"string"),
                        Value::Time => constant!(b"time"),
                        Value::Quantity => constant!(b"quantity"),
                        Value::Text => constant!(b"monolingualtext"),
                        Value::Other => return None,
                    })
                }),
                "datavalue" => self.write_values(&f.node.kind, other, out, &has),
                _ => self.decoded(other, out),
            }
        }
        for rows in self.rows.chunks(32) {
            out.valid.push_word(word(rows, |r| r != NULL), rows.len());
        }
    }

    /// Where the rows of each value are
    fn places(&self) -> [Places; 6] {
        let mut out: [Places; 6] = Default::default();
        for (i, rows) in self.rows.chunks(32).enumerate() {
            let mut bits = [0; 6];
            for (j, &r) in rows.iter().enumerate() {
                if let Some(s) = self.at(r) {
                    out[s.value as usize].rows.push((i * 32 + j) as u32);
                    bits[s.value as usize] |= 1 << j;
                }
            }
            out.iter_mut().zip(bits).for_each(|(p, b)| p.bits.push(b));
        }
        out
    }

    fn write_values(&self, kind: &Kind, other: &Col<'a>, out: &mut Col<'a>, has: &[Places; 6]) {
        let (fields, others, columns) = parts(kind, other, out);
        for ((f, other), out) in fields.iter().zip(others).zip(columns) {
            macro_rules! strings {
                ($value:ident, $s:ident => $piece:expr) => {
                    self.strings_at(&has[Value::$value as usize], Value::$value, other, out, |$s| $piece)
                };
            }
            macro_rules! integers {
                ($value:ident, $s:ident => $n:expr) => {
                    self.integers_at(&has[Value::$value as usize], Value::$value, other, out, |$s| $n)
                };
            }
            match f.name.as_str() {
                "id" => strings!(Item, s => &s.id),
                "entity-type" => strings!(Item, _s => constant!(b"item")),
                "numeric-id" => integers!(Item, s => s.number),
                "datavalue__string" => strings!(String, s => self.piece(s, s.first)),
                "time" => strings!(Time, s => &s.id),
                "calendarmodel" => strings!(Time, s => self.name(s.model)),
                "timezone" => integers!(Time, s => s.time[0] as i64),
                "before" => integers!(Time, s => s.time[1] as i64),
                "after" => integers!(Time, s => s.time[2] as i64),
                "precision" => {
                    let time = &has[Value::Time as usize];
                    if time.rows.is_empty() {
                        self.decoded(other, out);
                        continue;
                    }
                    let (fields, others, columns) = parts(&f.node.kind, other, out);
                    for ((f, other), out) in fields.iter().zip(others).zip(columns) {
                        match f.name.as_str() {
                            "precision__integer" => {
                                self.integers_at(time, Value::Time, other, out, |s| s.time[3] as i64)
                            }
                            _ => self.decoded(other, out),
                        }
                    }
                    self.valid(other, out, |s| s.value == Value::Time);
                }
                "amount" => strings!(Quantity, s => self.piece(s, s.first)),
                "unit" => strings!(Quantity, s => self.piece(s, s.second)),
                "text" => strings!(Text, s => self.piece(s, s.first)),
                "language" => strings!(Text, s => self.piece(s, s.second)),
                _ => self.decoded(other, out),
            }
        }
        self.valid(other, out, |s| s.value != Value::Other);
    }

    /// `strings`, of the snaks of one value, which are at `places`: met alone, as most of a
    /// value's columns are null at most rows
    #[inline(always)]
    fn strings_at<'s, T: Put>(
        &'s self,
        places: &Places,
        value: Value,
        other: &'s Col<'a>,
        out: &mut Col<'a>,
        of: impl Fn(&'s Snak<'a>) -> T,
    ) {
        if !all_null(other) || places.rows.is_empty() {
            return self.strings(!places.rows.is_empty(), other, out, |s| (s.value == value).then(|| of(s)));
        }
        out.settle();
        let Body::Str { offsets, data } = &mut out.body else { unreachable!("a column of strings") };
        let (first, mut end) = (offsets.len(), data.len() as i64);
        // (each string's length at its row, then the lengths summed)
        offsets.resize(first + self.rows.len(), 0);
        let lengths = &mut offsets[first..];
        for &i in &places.rows {
            let piece = of(&self.snaks[self.rows[i as usize] as usize]);
            lengths[i as usize] = piece.len() as i64;
            piece.write(data);
        }
        for o in lengths {
            end += *o;
            *o = end;
        }
        places.push_to(&mut out.valid, self.rows.len());
    }

    /// `integers`, of the snaks of one value (see strings_at)
    #[inline(always)]
    fn integers_at(
        &self,
        places: &Places,
        value: Value,
        other: &Col<'a>,
        out: &mut Col<'a>,
        of: impl Fn(&Snak) -> i64,
    ) {
        if !all_null(other) || places.rows.is_empty() {
            return self.integers(!places.rows.is_empty(), other, out, |s| (s.value == value).then(|| of(s)));
        }
        out.settle();
        let Body::Int(values) = &mut out.body else { unreachable!("a column of integers") };
        let first = values.len();
        values.resize(first + self.rows.len(), 0);
        let values = &mut values[first..];
        for &i in &places.rows {
            values[i as usize] = of(&self.snaks[self.rows[i as usize] as usize]);
        }
        places.push_to(&mut out.valid, self.rows.len());
    }

    /// The snak of `rows`' `r`, or None at a null (whose index is past the last snak)
    #[inline(always)]
    fn at(&self, r: u32) -> Option<&Snak<'a>> {
        self.snaks.get(r as usize)
    }

    /// The rows' validity in the struct `out`: `of` its snak, or the decoded one's in `other`
    fn valid(&self, other: &Col, out: &mut Col, of: impl Fn(&Snak) -> bool) {
        for rows in self.rows.chunks(32) {
            let word = word(rows, |r| match self.at(r) {
                Some(s) if s.value == Value::Other => other.valid.get(s.number as usize),
                Some(s) => of(s),
                None => false,
            });
            out.valid.push_word(word, rows.len());
        }
    }

    /// A column that no layout fills: the decoded snaks' rows of `other`, null elsewhere
    fn decoded(&self, other: &Col<'a>, out: &mut Col<'a>) {
        if all_null(other) {
            return out.owe(self.rows.len());
        }
        for &r in &self.rows {
            match self.at(r) {
                Some(s) if s.value == Value::Other => out.append_rows(other, s.number as usize, 1),
                _ => out.null(),
            }
        }
    }

    /// A column of strings: `of` each snak in a layout, the decoded ones' from `other`. All
    /// null unless `any` snak in a layout has one, or a decoded one
    #[inline(always)]
    fn strings<'s, T: Put>(
        &'s self,
        any: bool,
        other: &'s Col<'a>,
        out: &mut Col<'a>,
        of: impl Fn(&'s Snak<'a>) -> Option<T>,
    ) {
        if !any && all_null(other) {
            return out.owe(self.rows.len());
        }
        out.settle();
        let (Body::Str { offsets: ends, data: text }, Body::Str { offsets, data }) = (&other.body, &mut out.body)
        else {
            unreachable!("a column of strings")
        };
        for rows in self.rows.chunks(32) {
            let word = word(rows, |r| {
                let there = match self.at(r) {
                    Some(s) if s.value == Value::Other => {
                        let k = s.number as usize;
                        let there = other.valid.get(k);
                        if there {
                            data.extend_from_slice(&text[ends[k] as usize..ends[k + 1] as usize]);
                        }
                        there
                    }
                    Some(s) => of(s).map(|s| s.write(data)).is_some(),
                    None => false,
                };
                offsets.push(data.len() as i64);
                there
            });
            out.valid.push_word(word, rows.len());
        }
    }

    /// As `strings`, a column of integers
    #[inline(always)]
    fn integers(&self, any: bool, other: &Col<'a>, out: &mut Col<'a>, of: impl Fn(&Snak) -> Option<i64>) {
        if !any && all_null(other) {
            return out.owe(self.rows.len());
        }
        out.settle();
        let (Body::Int(others), Body::Int(values)) = (&other.body, &mut out.body) else {
            unreachable!("a column of integers")
        };
        for rows in self.rows.chunks(32) {
            let word = word(rows, |r| {
                let v = match self.at(r) {
                    Some(s) if s.value == Value::Other => {
                        let k = s.number as usize;
                        other.valid.get(k).then(|| others[k])
                    }
                    Some(s) => of(s),
                    None => None,
                };
                values.push(v.unwrap_or(0));
                v.is_some()
            });
            out.valid.push_word(word, rows.len());
        }
    }
}

/// A bit for each of `rows` (at most 32), the first the lowest
#[inline(always)]
fn word(rows: &[u32], mut f: impl FnMut(u32) -> bool) -> u64 {
    rows.iter().enumerate().fold(0, |w, (j, &r)| w | (f(r) as u64) << j)
}

/// Whether a settled column holds nulls alone (Body::Null never writes any)
fn all_null(c: &Col) -> bool {
    c.valid.nulls == c.valid.len
}

/// A record's fields, with their columns in `other` and (settled) in `out`
fn parts<'n, 'c, 'a>(
    kind: &'n Kind,
    other: &'c Col<'a>,
    out: &'c mut Col<'a>,
) -> (&'n [Field], &'c [Col<'a>], &'c mut [Col<'a>]) {
    out.settle();
    match (kind, &other.body, &mut out.body) {
        (Kind::Record { fields, .. }, Body::Struct(others), Body::Struct(columns)) => (fields, others, columns),
        _ => unreachable!("snaks, their values and precisions are records"),
    }
}
