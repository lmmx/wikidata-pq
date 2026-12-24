//! The term and sitelink tables built in the reshape's scan of the dump's lines (lib.rs
//! entity_row): each label, description, alias and link goes from the line to its key's rows
//! (terms::Column), as the Parquet file will have them. No JSON text of them is written, to be
//! read again a part at a time (`terms::build`, `links::build`) and gathered by key.
//!
//! The rows are those that path builds. Only the layout the dump writes is read here:
//! `"en":{"language":"en","value":"..."}`, an alias the same in a list, and
//! `"enwiki":{"site":"enwiki","title":"...","badges":[...]}`. Anything else (another field or
//! order, a term whose language is not its key's, a value that is not a string, a key repeated
//! or holding an escape, an empty list of aliases, an escape orjson refuses, ...) gives the
//! chunk up to that path, from its start (`Scan::why`): what it makes of the line, a misfit
//! included, is then what it always made.

use super::super::{find_end, Fallback, Line, R};
use super::terms::{plain, Column, Fx, Keys};
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::ops::Range;

pub(crate) const DESCRIPTIONS: usize = 1;
const ALIASES: usize = 2;
const LINKS: usize = 3;

/// A table being built: its keys, and for each set (0 main, 1 scholarly) their rows
#[derive(Default)]
struct Table {
    keys: Keys,
    /// By key: what the dump writes from the key's opening quote to its first value's, to be
    /// compared whole (`"en":{"language":"en","value":"`)
    opening: Vec<Vec<u8>>,
    /// By key: the key that last came after it in a map (the next is most often the same)
    after: Vec<u32>,
    /// By key: the last entity (its number, from 1) that had it, to find one repeated
    seen: Vec<u32>,
    /// The key the last map began with
    first: u32,
    columns: [Vec<Column>; 2],
    /// Each set's entities whose cell is empty, counted apart from the rows
    empty: [u64; 2],
    written: [bool; 2],
}

impl Table {
    /// The index of the key `name`
    fn key(&mut self, links: bool, name: &[u8]) -> R<u32> {
        let k = self.keys.intern(name).map_err(|_| Fallback)?;
        if k as usize == self.opening.len() {
            let (field, value): (&[u8], &[u8]) = if links { (b"site", b"title") } else { (b"language", b"value") };
            self.opening.push([b"\"", name, b"\":{\"", field, b"\":\"", name, b"\",\"", value, b"\":\""].concat());
            self.after.push(k + 1);
            self.seen.push(0);
            self.columns.iter_mut().for_each(|c| c.push(Column::default()));
        }
        Ok(k)
    }
}

/// A chunk's tables
#[derive(Default)]
pub(crate) struct Tables {
    tables: [Table; 4],
    entities: u32,
}

impl Tables {
    pub(crate) fn entities(&self) -> usize {
        self.entities as usize
    }
    /// Table `t`'s keys, its rows in `set` and the set's entities with none; once
    pub(crate) fn take(&mut self, t: usize, set: usize) -> Option<(&Keys, Vec<Column>, u64)> {
        let table = &mut self.tables[t];
        if std::mem::replace(&mut table.written[set], true) {
            return None;
        }
        Some((&table.keys, std::mem::take(&mut table.columns[set]), table.empty[set]))
    }
    pub(crate) fn has_links(&self) -> bool {
        !self.tables[LINKS].keys.names.is_empty()
    }
}

/// Where a string's text is: in the line, or (if it held an escape) decoded in `Scan::text`
#[derive(Clone, Copy)]
struct Value {
    start: usize,
    end: usize,
    decoded: bool,
}

/// A row of the line at hand (a description's aside, see Scan), kept until the line's set is known (its claims come after)
struct Row {
    table: usize,
    key: u32,
    value: Value,
    /// A link's badges: from where in `Scan::badges`, and how many
    badges: (usize, u32),
}

/// Descriptions a line of the chunk gave (as lib.rs Cells): their text, and where their rows
/// are in `Scan::descriptions`
#[derive(Clone)]
struct Given<'a> {
    text: &'a [u8],
    rows: Range<usize>,
}

/// The tables being built, and the line at hand
#[derive(Default)]
pub(crate) struct Scan<'a> {
    built: Tables,
    rows: Vec<Row>,
    /// Strings decoded, and badges (each its place in the line), of the line's rows
    text: Vec<u8>,
    badges: Vec<(usize, usize)>,
    /// The tables whose cell in the line is not empty
    filled: [bool; 4],
    /// The descriptions decoded, a row after another: its key, then its value as PLAIN has it.
    /// Those of a cell long enough to be found again are kept for the chunk, to be read in one
    /// run each time
    descriptions: Vec<u8>,
    given: HashMap<u64, Given<'a>, BuildHasherDefault<Fx>>,
    /// The line's descriptions there, and whether they are its alone, not kept for a repeat: a
    /// line with none leaves the others be
    cell: (Range<usize>, bool),
    /// Why the chunk is given up to the text path
    pub(crate) why: Option<&'static str>,
}

/// An i-th hex digit's value by its byte, or over 15 if it is not one
const HEX: [u8; 256] = {
    let mut t = [0xff; 256];
    let mut i = 0;
    while i < 16 {
        t[b"0123456789abcdef"[i] as usize] = i as u8;
        t[b"0123456789ABCDEF"[i] as usize] = i as u8;
        i += 1;
    }
    t
};

/// The 4 hex digits at b[at..]
#[inline]
fn hex4(b: &[u8], at: usize) -> R<u32> {
    let h: &[u8; 4] = b.get(at..at + 4).and_then(|h| h.try_into().ok()).ok_or(Fallback)?;
    let [a, b, c, d] = h.map(|c| HEX[c as usize] as u32);
    if a | b | c | d > 15 {
        return Err(Fallback);
    }
    Ok(a << 12 | b << 8 | c << 4 | d)
}

/// The string at b[i..] (past its opening quote) decoded onto the end of `out`; past its
/// closing quote
fn unescape(out: &mut Vec<u8>, b: &[u8], mut i: usize) -> R<usize> {
    loop {
        match *b.get(i).ok_or(Fallback)? {
            b'"' => return Ok(i + 1),
            b'\\' => {
                let c = *b.get(i + 1).ok_or(Fallback)?;
                i += 2;
                let c = match c {
                    b'"' | b'\\' | b'/' => c,
                    b'b' => 8,
                    b'f' => 12,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    b'u' => {
                        let mut cp = hex4(b, i)?;
                        i += 4;
                        if (0xd800..0xdc00).contains(&cp) {
                            if b.get(i..i + 2) != Some(b"\\u") {
                                return Err(Fallback);
                            }
                            let lo = hex4(b, i + 2)?;
                            if !(0xdc00..0xe000).contains(&lo) {
                                return Err(Fallback);
                            }
                            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                            i += 6;
                        }
                        // (a low surrogate alone is no char)
                        let ch = char::from_u32(cp).ok_or(Fallback)?;
                        out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                        continue;
                    }
                    _ => return Err(Fallback),
                };
                out.push(c);
            }
            _ => {
                let end = find_end(b, i).ok_or(Fallback)?;
                out.extend_from_slice(&b[i..end]);
                i = end;
            }
        }
    }
}

impl<'a> Scan<'a> {
    /// The string whose opening quote is just before the scan, passed
    #[inline]
    fn string(&mut self, p: &mut Line) -> R<Value> {
        let start = p.i;
        let end = find_end(p.b, start).ok_or(Fallback)?;
        if p.b[end] == b'"' {
            p.i = end + 1;
            return Ok(Value { start, end, decoded: false });
        }
        let at = self.text.len();
        p.i = unescape(&mut self.text, p.b, start)?;
        Ok(Value { start: at, end: self.text.len(), decoded: true })
    }

    /// The cell of table `t` (0 labels, 1 descriptions, 2 aliases, 3 sitelinks) at the scan,
    /// its rows kept for `line`. Not an object, it is empty (dump._map)
    pub(crate) fn cell(&mut self, p: &mut Line<'a>, t: usize, sink: &mut Vec<u8>) -> R {
        if p.peek()? != b'{' {
            return p.skip(sink);
        }
        if t == DESCRIPTIONS {
            let (at, from) = (p.i, self.descriptions.len());
            let hash = super::super::cell_hash(p.b, at);
            if let Some(given) = hash.and_then(|h| self.given.get(&h)) {
                // (a whole object's text, so no longer one begins with it)
                if p.b[at..].starts_with(given.text) {
                    p.i = at + given.text.len();
                    self.cell = (given.rows.clone(), false);
                    self.filled[t] = true;
                    return Ok(());
                }
            }
            self.map(p, t)?;
            let rows = from..self.descriptions.len();
            self.cell = (rows.clone(), hash.is_none());
            if let Some(hash) = hash {
                self.given.insert(hash, Given { text: &p.b[at..p.i], rows });
            }
            return Ok(());
        }
        self.map(p, t)
    }

    fn map(&mut self, p: &mut Line, t: usize) -> R {
        if p.open(b'{', b'}')? {
            return Ok(());
        }
        self.filled[t] = true;
        let number = self.built.entities + 1;
        let (b, links) = (p.b, t == LINKS);
        // The likeliest key, and the key it is expected after
        let (mut next, mut last) = (self.built.tables[t].first, None::<u32>);
        loop {
            let table = &mut self.built.tables[t];
            let likely = table.opening.get(next as usize).is_some_and(|o| {
                let n = if t == ALIASES { table.keys.names[next as usize].len() + 3 } else { o.len() };
                b[p.i..].starts_with(&o[..n])
            });
            let k = if likely {
                next
            } else {
                p.eat(b'"')?;
                let start = p.i;
                let end = find_end(b, start).ok_or(Fallback)?;
                if b[end] != b'"' {
                    return Err(Fallback); // a key holding an escape
                }
                p.i = start - 1;
                let k = table.key(links, &b[start..end])?;
                match last {
                    Some(l) => table.after[l as usize] = k,
                    None => table.first = k,
                }
                k
            };
            if std::mem::replace(&mut table.seen[k as usize], number) == number {
                return Err(Fallback); // a repeated key
            }
            (next, last) = (table.after[k as usize], Some(k));
            if t == ALIASES {
                // `"en":`, then the list, each item as the opening goes on
                let at = table.keys.names[k as usize].len() + 3;
                if !likely && !b[p.i..].starts_with(&table.opening[k as usize][..at]) {
                    return Err(Fallback);
                }
                p.i += at;
                p.eat(b'[')?;
                loop {
                    let term = &self.built.tables[t].opening[k as usize][at..];
                    if !b[p.i..].starts_with(term) {
                        return Err(Fallback); // (an empty list among them)
                    }
                    p.i += term.len();
                    self.row(p, t, k)?;
                    if !p.more(b']')? {
                        break;
                    }
                }
            } else {
                let opening = &table.opening[k as usize];
                if !likely && !b[p.i..].starts_with(opening) {
                    return Err(Fallback);
                }
                p.i += opening.len();
                self.row(p, t, k)?;
            }
            if !p.more(b'}')? {
                return Ok(());
            }
        }
    }

    /// The rest of a term or link, from past its value's opening quote: a row
    #[inline]
    fn row(&mut self, p: &mut Line, t: usize, key: u32) -> R {
        if t == DESCRIPTIONS {
            let out = &mut self.descriptions;
            out.extend_from_slice(&key.to_le_bytes());
            let (at, start) = (out.len(), p.i);
            out.extend_from_slice(&[0; 4]);
            p.i = unescape(out, p.b, start)?;
            let len = (out.len() - at - 4) as u32;
            out[at..at + 4].copy_from_slice(&len.to_le_bytes());
            return p.eat(b'}');
        }
        let value = self.string(p)?;
        let mut badges = (0, 0);
        if t == LINKS {
            const BADGES: &[u8] = b",\"badges\":";
            if !p.b[p.i..].starts_with(BADGES) {
                return Err(Fallback);
            }
            p.i += BADGES.len();
            badges.0 = self.badges.len();
            if !p.open(b'[', b']')? {
                loop {
                    p.eat(b'"')?;
                    let start = p.i;
                    let end = find_end(p.b, start).ok_or(Fallback)?;
                    if p.b[end] != b'"' {
                        return Err(Fallback); // a badge holding an escape
                    }
                    p.i = end + 1;
                    self.badges.push((start, end));
                    badges.1 += 1;
                    if !p.more(b']')? {
                        break;
                    }
                }
            }
        }
        self.rows.push(Row { table: t, key, value, badges });
        p.eat(b'}')
    }

    /// The end of the line `b`, whose row is in `set`: its rows into the set's columns
    pub(crate) fn line(&mut self, b: &'a [u8], set: usize) {
        let entity = self.built.entities;
        self.built.entities += 1;
        for (table, filled) in self.built.tables.iter_mut().zip(std::mem::take(&mut self.filled)) {
            table.empty[set] += !filled as u64;
        }
        for r in self.rows.drain(..) {
            let c = &mut self.built.tables[r.table].columns[set][r.key as usize];
            c.entities.push(entity);
            let text = if r.value.decoded { &self.text } else { b };
            plain(&mut c.values, &text[r.value.start..r.value.end]);
            if r.table == LINKS {
                let (from, n) = r.badges;
                c.badge_counts.push(n);
                for &(s, e) in &self.badges[from..from + n as usize] {
                    plain(&mut c.badges, &b[s..e]);
                }
            }
        }
        self.text.clear();
        self.badges.clear();
        let (rows, once) = std::mem::take(&mut self.cell);
        let columns = &mut self.built.tables[DESCRIPTIONS].columns[set];
        let mut left = &self.descriptions[rows.clone()];
        while let Some((&[key, len], _)) = left.as_chunks::<4>().0.split_first_chunk::<2>() {
            let c = &mut columns[u32::from_le_bytes(key) as usize];
            c.entities.push(entity);
            let size = 4 + u32::from_le_bytes(len) as usize;
            // (most are short: a copy of a fixed size, its end then cut)
            match left[4..].first_chunk::<32>() {
                Some(v) if size <= 32 => {
                    let end = c.values.len() + size;
                    c.values.extend_from_slice(v);
                    c.values.truncate(end);
                }
                _ => c.values.extend_from_slice(&left[4..4 + size]),
            }
            left = &left[4 + size..];
        }
        if once {
            self.descriptions.truncate(rows.start);
        }
    }

    pub(crate) fn done(self) -> Tables {
        self.built
    }
}
