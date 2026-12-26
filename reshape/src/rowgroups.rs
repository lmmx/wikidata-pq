//! Fast, byte-for-byte Parquet row-group merger replacing the pure-Python Thrift
//! path in `wikidata.partitioning.rowgroups` (`ChunkFooter` + `merge_row_groups`).
//!
//! Reads footers and merges each key's consecutive row groups in parallel via Rayon
//! with the GIL released (`FileExt::read_exact_at` — lock-free `pread`). Any footer
//! field outside the subset the split's writer produces raises `ValueError` prefixed
//! with `"unsupported:"` so Python falls back cleanly to `Footer` / `copy_row_groups`.

use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

const MAGIC: &[u8; 4] = b"PAR1";
const STOP: u8 = 0;
const TRUE: u8 = 1;
const FALSE: u8 = 2;
const BYTE: u8 = 3;
const I16: u8 = 4;
const I32: u8 = 5;
const I64: u8 = 6;
const DOUBLE: u8 = 7;
const BINARY: u8 = 8;
const LIST: u8 = 9;
const SET: u8 = 10;
const MAP: u8 = 11;
const STRUCT: u8 = 12;

#[derive(Debug)]
enum MergeErr {
    Unsupported(String),
    Fallback(String),
    Io(io::Error),
}

impl From<io::Error> for MergeErr {
    fn from(e: io::Error) -> Self {
        MergeErr::Io(e)
    }
}

#[inline]
fn uvarint(b: &[u8], mut i: usize) -> Result<(u64, usize), MergeErr> {
    let mut n = 0u64;
    let mut shift = 0u32;
    loop {
        let c = *b.get(i).ok_or_else(|| MergeErr::Unsupported("truncated varint".into()))?;
        i += 1;
        n |= ((c & 0x7F) as u64) << shift;
        if c < 0x80 {
            return Ok((n, i));
        }
        shift += 7;
        if shift >= 70 {
            return Err(MergeErr::Unsupported("varint overflow".into()));
        }
    }
}

#[inline]
fn zigzag_decode(n: u64) -> i64 {
    ((n >> 1) as i64) ^ -((n & 1) as i64)
}

#[inline]
fn put_varint(out: &mut Vec<u8>, mut n: u64) {
    while n >= 0x80 {
        out.push(((n & 0x7F) as u8) | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
}

#[inline]
fn zigzag_encode_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
fn zigzag_encode_i16(v: i16) -> u64 {
    ((v as i64) << 1 ^ (v as i64 >> 15)) as u64
}

#[inline]
fn header(b: &[u8], mut i: usize, fid: i64) -> Result<(i64, u8, usize), MergeErr> {
    let h = *b.get(i).ok_or_else(|| MergeErr::Unsupported("truncated field header".into()))?;
    i += 1;
    if h == STOP {
        return Ok((fid, STOP, i));
    }
    let t = h & 0x0F;
    let delta = (h >> 4) as i64;
    if delta != 0 {
        Ok((fid + delta, t, i))
    } else {
        let (n, ni) = uvarint(b, i)?;
        Ok((zigzag_decode(n), t, ni))
    }
}

#[inline]
fn list_header(b: &[u8], mut i: usize) -> Result<(usize, u8, usize), MergeErr> {
    let h = *b.get(i).ok_or_else(|| MergeErr::Unsupported("truncated list header".into()))?;
    i += 1;
    let n = (h >> 4) as usize;
    let et = h & 0x0F;
    if n == 15 {
        let (v, ni) = uvarint(b, i)?;
        Ok((v as usize, et, ni))
    } else {
        Ok((n, et, i))
    }
}

/// Skip a Thrift compact-protocol value and return the position immediately after it.
fn skip_value(b: &[u8], mut i: usize, t: u8) -> Result<usize, MergeErr> {
    match t {
        TRUE | FALSE => Ok(i),
        BYTE => {
            if i + 1 > b.len() {
                return Err(MergeErr::Unsupported("truncated byte".into()));
            }
            Ok(i + 1)
        }
        I16 | I32 | I64 => {
            let (_, ni) = uvarint(b, i)?;
            Ok(ni)
        }
        DOUBLE => {
            if i + 8 > b.len() {
                return Err(MergeErr::Unsupported("truncated double".into()));
            }
            Ok(i + 8)
        }
        BINARY => {
            let (n, ni) = uvarint(b, i)?;
            let end = ni
                .checked_add(n as usize)
                .filter(|&e| e <= b.len())
                .ok_or_else(|| MergeErr::Unsupported("truncated binary".into()))?;
            Ok(end)
        }
        LIST | SET => {
            let (n, et, ni) = list_header(b, i)?;
            i = ni;
            for _ in 0..n {
                if et == TRUE || et == FALSE {
                    if i + 1 > b.len() {
                        return Err(MergeErr::Unsupported("truncated bool list".into()));
                    }
                    i += 1;
                } else {
                    i = skip_value(b, i, et)?;
                }
            }
            Ok(i)
        }
        MAP => {
            let (n, ni) = uvarint(b, i)?;
            i = ni;
            if n == 0 {
                return Ok(i);
            }
            let kv = *b.get(i).ok_or_else(|| MergeErr::Unsupported("truncated map header".into()))?;
            i += 1;
            let kt = kv >> 4;
            let vt = kv & 0x0F;
            for _ in 0..n {
                i = skip_value(b, i, kt)?;
                i = skip_value(b, i, vt)?;
            }
            Ok(i)
        }
        STRUCT => {
            let mut fid = 0i64;
            loop {
                let (nfid, ft, ni) = header(b, i, fid)?;
                i = ni;
                if ft == STOP {
                    return Ok(i);
                }
                fid = nfid;
                i = skip_value(b, i, ft)?;
            }
        }
        _ => Err(MergeErr::Unsupported(format!("unknown thrift type {t}"))),
    }
}

/// Parse a dictionary page header struct and return `(header_end_offset, uncompressed_page_size)`.
fn dict_page_uncompressed(b: &[u8]) -> Result<(usize, i64), MergeErr> {
    let mut i = 0usize;
    let mut fid = 0i64;
    let mut unc: Option<i64> = None;
    loop {
        let (nfid, ft, ni) = header(b, i, fid)?;
        i = ni;
        if ft == STOP {
            let u = unc.ok_or_else(|| MergeErr::Fallback("dict page header missing uncompressed size".into()))?;
            return Ok((i, u));
        }
        fid = nfid;
        if fid == 2 && ft == I32 {
            let (v, ni) = uvarint(b, i)?;
            unc = Some(zigzag_decode(v));
            i = ni;
        } else {
            i = skip_value(b, i, ft)?;
        }
    }
}

#[derive(Clone)]
struct ColumnMeta {
    typ: i64,
    encodings: Vec<i64>,
    path: Vec<u8>,
    codec: i64,
    values: i64,
    unc: i64,
    comp: i64,
    data: i64,
    dictionary: Option<i64>,
    nulls: Option<i64>,
    min: Option<Vec<u8>>,
    max: Option<Vec<u8>>,
    min_exact: bool,
    max_exact: bool,
    start: i64,
    end: i64,
}

fn parse_column(b: &[u8], mut i: usize) -> Result<(ColumnMeta, usize), MergeErr> {
    let mut typ = None;
    let mut codec = None;
    let mut values = None;
    let mut unc = None;
    let mut comp = None;
    let mut data = None;
    let mut dictionary = None;
    let mut encodings = None;
    let mut path = None;
    let mut nulls = None;
    let mut min_v = None;
    let mut max_v = None;
    let mut min_exact = false;
    let mut max_exact = false;
    let mut fid = 0i64;

    loop {
        let (nfid, t, ni) = header(b, i, fid)?;
        i = ni;
        if t == STOP {
            break;
        }
        fid = nfid;
        match (fid, t) {
            (1, I32) => {
                let (n, ni) = uvarint(b, i)?;
                typ = Some(zigzag_decode(n));
                i = ni;
            }
            (4, I32) => {
                let (n, ni) = uvarint(b, i)?;
                codec = Some(zigzag_decode(n));
                i = ni;
            }
            (5, I64) => {
                let (n, ni) = uvarint(b, i)?;
                values = Some(zigzag_decode(n));
                i = ni;
            }
            (6, I64) => {
                let (n, ni) = uvarint(b, i)?;
                unc = Some(zigzag_decode(n));
                i = ni;
            }
            (7, I64) => {
                let (n, ni) = uvarint(b, i)?;
                comp = Some(zigzag_decode(n));
                i = ni;
            }
            (9, I64) => {
                let (n, ni) = uvarint(b, i)?;
                data = Some(zigzag_decode(n));
                i = ni;
            }
            (11, I64) => {
                let (n, ni) = uvarint(b, i)?;
                dictionary = Some(zigzag_decode(n));
                i = ni;
            }
            (2, LIST) => {
                let (n, _et, ni) = list_header(b, i)?;
                i = ni;
                let mut enc = Vec::with_capacity(n);
                for _ in 0..n {
                    let (v, ni) = uvarint(b, i)?;
                    enc.push(zigzag_decode(v));
                    i = ni;
                }
                encodings = Some(enc);
            }
            (3, LIST) => {
                let start = i;
                let (n, _et, ni) = list_header(b, i)?;
                i = ni;
                for _ in 0..n {
                    let (v, ni) = uvarint(b, i)?;
                    i = ni + (v as usize);
                }
                if i > b.len() {
                    return Err(MergeErr::Unsupported("truncated path_in_schema".into()));
                }
                path = Some(b[start..i].to_vec());
            }
            (12, STRUCT) => {
                let mut sfid = 0i64;
                loop {
                    let (nsfid, st, ni) = header(b, i, sfid)?;
                    i = ni;
                    if st == STOP {
                        break;
                    }
                    sfid = nsfid;
                    match (sfid, st) {
                        (3, I64) => {
                            let (n, ni) = uvarint(b, i)?;
                            nulls = Some(zigzag_decode(n));
                            i = ni;
                        }
                        (5, BINARY) => {
                            let (n, ni) = uvarint(b, i)?;
                            let end = ni + (n as usize);
                            if end > b.len() {
                                return Err(MergeErr::Unsupported("truncated max stat".into()));
                            }
                            max_v = Some(b[ni..end].to_vec());
                            i = end;
                        }
                        (6, BINARY) => {
                            let (n, ni) = uvarint(b, i)?;
                            let end = ni + (n as usize);
                            if end > b.len() {
                                return Err(MergeErr::Unsupported("truncated min stat".into()));
                            }
                            min_v = Some(b[ni..end].to_vec());
                            i = end;
                        }
                        (7, TRUE) => max_exact = true,
                        (7, FALSE) => max_exact = false,
                        (8, TRUE) => min_exact = true,
                        (8, FALSE) => min_exact = false,
                        _ => return Err(MergeErr::Unsupported(format!("statistics field {sfid}"))),
                    }
                }
            }
            _ => return Err(MergeErr::Unsupported(format!("column metadata field {fid}"))),
        }
    }

    let (Some(typ), Some(codec), Some(values), Some(unc), Some(comp), Some(data), Some(encodings), Some(path)) =
        (typ, codec, values, unc, comp, data, encodings, path)
    else {
        return Err(MergeErr::Unsupported("column metadata without a required field".into()));
    };
    if let Some(d) = dictionary {
        if d >= data {
            return Err(MergeErr::Unsupported("a dictionary page not before the data pages".into()));
        }
    }
    let start = dictionary.unwrap_or(data);
    let end = start + comp;
    Ok((
        ColumnMeta {
            typ,
            encodings,
            path,
            codec,
            values,
            unc,
            comp,
            data,
            dictionary,
            nulls,
            min: min_v,
            max: max_v,
            min_exact,
            max_exact,
            start,
            end,
        },
        i,
    ))
}

struct RowGroupMeta {
    rows: i64,
    columns: Vec<ColumnMeta>,
    start: i64,
    end: i64,
    ordinal: Option<i64>,
}

fn parse_row_group(b: &[u8], mut i: usize) -> Result<(RowGroupMeta, usize), MergeErr> {
    let mut columns = Vec::new();
    let mut total_byte_size = None;
    let mut rows = None;
    let mut file_offset = None;
    let mut total_comp = None;
    let mut ordinal = None;
    let mut fid = 0i64;

    loop {
        let (nfid, t, ni) = header(b, i, fid)?;
        i = ni;
        if t == STOP {
            break;
        }
        fid = nfid;
        match (fid, t) {
            (2, I64) => {
                let (n, ni) = uvarint(b, i)?;
                total_byte_size = Some(zigzag_decode(n));
                i = ni;
            }
            (3, I64) => {
                let (n, ni) = uvarint(b, i)?;
                rows = Some(zigzag_decode(n));
                i = ni;
            }
            (5, I64) => {
                let (n, ni) = uvarint(b, i)?;
                file_offset = Some(zigzag_decode(n));
                i = ni;
            }
            (6, I64) => {
                let (n, ni) = uvarint(b, i)?;
                total_comp = Some(zigzag_decode(n));
                i = ni;
            }
            (7, I16) => {
                let (n, ni) = uvarint(b, i)?;
                ordinal = Some(zigzag_decode(n));
                i = ni;
            }
            (1, LIST) => {
                let (n, _et, ni) = list_header(b, i)?;
                i = ni;
                columns.reserve(n);
                for _ in 0..n {
                    let mut cfid = 0i64;
                    let mut offset = None;
                    let mut col = None;
                    loop {
                        let (ncfid, ct, ni) = header(b, i, cfid)?;
                        i = ni;
                        if ct == STOP {
                            break;
                        }
                        cfid = ncfid;
                        match (cfid, ct) {
                            (2, I64) => {
                                let (v, ni) = uvarint(b, i)?;
                                offset = Some(zigzag_decode(v));
                                i = ni;
                            }
                            (3, STRUCT) => {
                                let (c, ni) = parse_column(b, i)?;
                                col = Some(c);
                                i = ni;
                            }
                            _ => return Err(MergeErr::Unsupported(format!("column chunk field {cfid}"))),
                        }
                    }
                    let Some(c) = col else {
                        return Err(MergeErr::Unsupported("column chunk without meta_data".into()));
                    };
                    if offset != Some(c.start) {
                        return Err(MergeErr::Unsupported("a column chunk's file_offset not its first page".into()));
                    }
                    columns.push(c);
                }
            }
            _ => return Err(MergeErr::Unsupported(format!("row group field {fid}"))),
        }
    }

    let Some(rows) = rows else {
        return Err(MergeErr::Unsupported("a row group without columns or rows".into()));
    };
    if columns.is_empty() {
        return Err(MergeErr::Unsupported("a row group without columns or rows".into()));
    }
    let start = columns[0].start;
    let end = columns.last().unwrap().end;
    if columns.windows(2).any(|w| w[0].end != w[1].start) {
        return Err(MergeErr::Unsupported("a row group's column chunks not contiguous".into()));
    }
    let sum_unc: i64 = columns.iter().map(|c| c.unc).sum();
    let sum_comp: i64 = columns.iter().map(|c| c.comp).sum();
    if file_offset != Some(start) || total_byte_size != Some(sum_unc) || total_comp != Some(sum_comp) {
        return Err(MergeErr::Unsupported("a row group's offset or sizes not its columns'".into()));
    }
    Ok((
        RowGroupMeta {
            rows,
            columns,
            start,
            end,
            ordinal,
        },
        i,
    ))
}

struct ChunkFooter {
    path: PathBuf,
    fields: Vec<(i64, u8, Vec<u8>)>,
    groups: Vec<RowGroupMeta>,
    schema: Vec<u8>,
}

fn parse_footer(path: &Path) -> Result<(ChunkFooter, File), MergeErr> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    if len < 8 {
        return Err(MergeErr::Unsupported(format!("{}: too short", path.display())));
    }
    let mut tail = [0u8; 8];
    f.read_exact_at(&mut tail, len - 8)?;
    if &tail[4..8] != MAGIC {
        return Err(MergeErr::Unsupported(format!("{}: not a parquet file", path.display())));
    }
    let meta_len = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as u64;
    if len < 8 + meta_len {
        return Err(MergeErr::Unsupported(format!("{}: truncated footer", path.display())));
    }
    let mut b = vec![0u8; meta_len as usize];
    f.read_exact_at(&mut b, len - 8 - meta_len)?;

    let mut fields = Vec::new();
    let mut groups = Vec::new();
    let mut schema = None;
    let mut fid = 0i64;
    let mut i = 0usize;
    loop {
        let (nfid, t, ni) = header(&b, i, fid)?;
        i = ni;
        if t == STOP {
            break;
        }
        fid = nfid;
        if fid == 4 && t == LIST {
            let (k, _et, ni) = list_header(&b, i)?;
            i = ni;
            groups.reserve(k);
            for _ in 0..k {
                let (g, ni) = parse_row_group(&b, i)?;
                i = ni;
                groups.push(g);
            }
        } else if matches!(fid, 1 | 2 | 3 | 5 | 6 | 7) {
            let end = skip_value(&b, i, t)?;
            let raw = b[i..end].to_vec();
            if fid == 2 {
                schema = Some(raw.clone());
            }
            fields.push((fid, t, raw));
            i = end;
        } else {
            return Err(MergeErr::Unsupported(format!("file metadata field {fid}")));
        }
    }
    let Some(schema) = schema else {
        return Err(MergeErr::Unsupported(format!("{}: missing schema", path.display())));
    };
    Ok((
        ChunkFooter {
            path: path.to_path_buf(),
            fields,
            groups,
            schema,
        },
        f,
    ))
}

fn write_all_chunks(out: &mut File, pieces: &[&[u8]]) -> io::Result<()> {
    let total: usize = pieces.iter().map(|p| p.len()).sum();
    if total == 0 {
        return Ok(());
    }
    let mut buf = Vec::with_capacity(total);
    for p in pieces {
        buf.extend_from_slice(p);
    }
    out.write_all(&buf)
}

fn encode_column_meta(
    out: &mut Vec<u8>,
    typ: i64,
    encodings: &[i64],
    path: &[u8],
    codec: i64,
    values: i64,
    unc: i64,
    comp: i64,
    data_offset: i64,
    dict_offset: Option<i64>,
    nulls: Option<i64>,
    min_max: Option<(&[u8], &[u8], bool, bool)>,
) {
    // field 1: type (I32)
    out.push((1 << 4) | I32);
    put_varint(out, zigzag_encode_i64(typ));
    // field 2: encodings (LIST<I32>)
    out.push((1 << 4) | LIST);
    if encodings.len() < 15 {
        out.push(((encodings.len() as u8) << 4) | I32);
    } else {
        out.push(0xF0 | I32);
        put_varint(out, encodings.len() as u64);
    }
    for &e in encodings {
        put_varint(out, zigzag_encode_i64(e));
    }
    // field 3: path_in_schema (copied as encoded)
    out.push((1 << 4) | LIST);
    out.extend_from_slice(path);
    // field 4: codec (I32)
    out.push((1 << 4) | I32);
    put_varint(out, zigzag_encode_i64(codec));
    // field 5: num_values (I64)
    out.push((1 << 4) | I64);
    put_varint(out, zigzag_encode_i64(values));
    // field 6: total_uncompressed_size (I64)
    out.push((1 << 4) | I64);
    put_varint(out, zigzag_encode_i64(unc));
    // field 7: total_compressed_size (I64)
    out.push((1 << 4) | I64);
    put_varint(out, zigzag_encode_i64(comp));
    // field 9: data_page_offset (I64) (delta from 7 = 2)
    out.push((2 << 4) | I64);
    put_varint(out, zigzag_encode_i64(data_offset));
    let mut fid = 9i64;
    // field 11: dictionary_page_offset (I64)
    if let Some(doff) = dict_offset {
        out.push((((11 - fid) as u8) << 4) | I64);
        put_varint(out, zigzag_encode_i64(doff));
        fid = 11;
    }
    // field 12: statistics (STRUCT)
    if nulls.is_some() || min_max.is_some() {
        out.push((((12 - fid) as u8) << 4) | STRUCT);
        let mut sfid = 0i64;
        if let Some(nl) = nulls {
            out.push((3 << 4) | I64);
            put_varint(out, zigzag_encode_i64(nl));
            sfid = 3;
        }
        if let Some((lo, hi, min_exact, max_exact)) = min_max {
            out.push((((5 - sfid) as u8) << 4) | BINARY);
            put_varint(out, hi.len() as u64);
            out.extend_from_slice(hi);
            out.push((1 << 4) | BINARY);
            put_varint(out, lo.len() as u64);
            out.extend_from_slice(lo);
            out.push((1 << 4) | if max_exact { TRUE } else { FALSE });
            out.push((1 << 4) | if min_exact { TRUE } else { FALSE });
        }
        out.push(STOP);
    }
    out.push(STOP);
}

fn merge_one_key(
    dst: &Path,
    footers: &[Option<ChunkFooter>],
    files: &[Option<File>],
    parts: &[(usize, usize, usize)],
    max_rows: i64,
) -> Result<i64, MergeErr> {
    if parts.is_empty() {
        return Err(MergeErr::Fallback("empty parts".into()));
    }
    let base = footers[parts[0].0]
        .as_ref()
        .ok_or_else(|| MergeErr::Fallback("missing base footer".into()))?;
    let mut out = File::create(dst)?;
    out.write_all(MAGIC)?;
    let mut at = MAGIC.len() as i64;
    let mut total_rows = 0i64;
    let mut encoded_groups: Vec<Vec<u8>> = Vec::new();

    // Pre-read byte buffers for each part in `parts`, keeping them alive across a flush
    let mut part_bufs: Vec<Vec<u8>> = Vec::with_capacity(parts.len());
    for &(fi, first, n) in parts {
        if n == 0 {
            part_bufs.push(Vec::new());
            continue;
        }
        let footer = footers[fi].as_ref().unwrap();
        if footer.schema != base.schema {
            return Err(MergeErr::Fallback("schema mismatch".into()));
        }
        let sel = &footer.groups[first..first + n];
        let start = sel[0].start as u64;
        let end = sel.last().unwrap().end as u64;
        let mut buf = vec![0u8; (end - start) as usize];
        if let Some(ref f) = files[fi] {
            f.read_exact_at(&mut buf, start)?;
        } else {
            let f = File::open(&footer.path)?;
            f.read_exact_at(&mut buf, start)?;
        }
        part_bufs.push(buf);
    }

    // Build runs of (part_idx, rg_idx, buf_start_offset_for_part)
    let mut run: Vec<(&RowGroupMeta, &[u8])> = Vec::new();
    let mut run_rows = 0i64;

    let flush = |run: &mut Vec<(&RowGroupMeta, &[u8])>,
                 at: &mut i64,
                 encoded_groups: &mut Vec<Vec<u8>>,
                 out: &mut File|
     -> Result<(), MergeErr> {
        if run.is_empty() {
            return Ok(());
        }
        let n_cols = run[0].0.columns.len();
        let mut encoded = Vec::with_capacity(256 + n_cols * 64);
        encoded.push((1 << 4) | LIST);
        if n_cols < 15 {
            encoded.push(((n_cols as u8) << 4) | STRUCT);
        } else {
            encoded.push(0xF0 | STRUCT);
            put_varint(&mut encoded, n_cols as u64);
        }
        let rg_start = *at;
        let mut unc_total = 0i64;
        let mut comp_total = 0i64;
        let mut body: Vec<&[u8]> = Vec::with_capacity(n_cols * (run.len() + 1));

        for c in 0..n_cols {
            let first_g = run[0].0;
            let first_col = &first_g.columns[c];
            let first_slice = &run[0].1[(first_col.start - first_g.start) as usize..(first_col.end - first_g.start) as usize];
            let dict_len = (first_col.data - first_col.start) as usize;
            let mut dict_unc = 0i64;
            let dict_page: &[u8] = if dict_len > 0 {
                let (hdr_end, page_unc) = dict_page_uncompressed(&first_slice[..dict_len])?;
                dict_unc = hdr_end as i64 + page_unc;
                let dp = &first_slice[..dict_len];
                body.push(dp);
                dp
            } else {
                &[]
            };
            let mut values = 0i64;
            let mut unc = 0i64;
            let mut comp = 0i64;
            let mut nulls: Option<i64> = Some(0);
            let mut encodings: Vec<i64> = Vec::with_capacity(first_col.encodings.len());
            let mut all_minmax = true;
            let mut lo: Option<&[u8]> = None;
            let mut hi: Option<&[u8]> = None;
            let mut min_exact = false;
            let mut max_exact = false;

            for &(g, data) in run.iter() {
                let col = &g.columns[c];
                if col.typ != first_col.typ || col.path != first_col.path || col.codec != first_col.codec {
                    return Err(MergeErr::Fallback("column type, path or codec mismatch".into()));
                }
                let slice = &data[(col.start - g.start) as usize..(col.end - g.start) as usize];
                if (col.data - col.start) as usize != dict_len || (dict_len > 0 && &slice[..dict_len] != dict_page) {
                    return Err(MergeErr::Fallback("dictionary page mismatch".into()));
                }
                body.push(&slice[dict_len..]);
                values += col.values;
                unc += col.unc - dict_unc;
                comp += col.comp - (dict_len as i64);
                nulls = match (nulls, col.nulls) {
                    (Some(a), Some(b)) => Some(a + b),
                    _ => None,
                };
                for &e in &col.encodings {
                    if !encodings.contains(&e) {
                        encodings.push(e);
                    }
                }
                match (&col.min, &col.max) {
                    (Some(cmin), Some(cmax)) => {
                        match lo {
                            None => {
                                lo = Some(cmin.as_slice());
                                min_exact = col.min_exact;
                            }
                            Some(cur) if cmin.as_slice() < cur => {
                                lo = Some(cmin.as_slice());
                                min_exact = col.min_exact;
                            }
                            Some(cur) if cmin.as_slice() == cur => {
                                min_exact = min_exact || col.min_exact;
                            }
                            _ => {}
                        }
                        match hi {
                            None => {
                                hi = Some(cmax.as_slice());
                                max_exact = col.max_exact;
                            }
                            Some(cur) if cmax.as_slice() > cur => {
                                hi = Some(cmax.as_slice());
                                max_exact = col.max_exact;
                            }
                            Some(cur) if cmax.as_slice() == cur => {
                                max_exact = max_exact || col.max_exact;
                            }
                            _ => {}
                        }
                    }
                    _ => all_minmax = false,
                }
            }
            unc += dict_unc;
            comp += dict_len as i64;
            encoded.push((2 << 4) | I64);
            put_varint(&mut encoded, zigzag_encode_i64(*at));
            encoded.push((1 << 4) | STRUCT);
            let min_max = if all_minmax {
                if let (Some(l), Some(h)) = (lo, hi) {
                    Some((l, h, min_exact, max_exact))
                } else {
                    None
                }
            } else {
                None
            };
            encode_column_meta(
                &mut encoded,
                first_col.typ,
                &encodings,
                &first_col.path,
                first_col.codec,
                values,
                unc,
                comp,
                *at + dict_len as i64,
                (dict_len > 0).then_some(*at),
                nulls,
                min_max,
            );
            encoded.push(STOP);
            *at += comp;
            unc_total += unc;
            comp_total += comp;
        }
        let rg_rows: i64 = run.iter().map(|&(g, _)| g.rows).sum();
        // Fields after columns (1): 2 total_byte_size, 3 num_rows, 5 file_offset, 6 total_compressed_size, optional 7 ordinal
        encoded.push((1 << 4) | I64);
        put_varint(&mut encoded, zigzag_encode_i64(unc_total));
        encoded.push((1 << 4) | I64);
        put_varint(&mut encoded, zigzag_encode_i64(rg_rows));
        encoded.push((2 << 4) | I64);
        put_varint(&mut encoded, zigzag_encode_i64(rg_start));
        encoded.push((1 << 4) | I64);
        put_varint(&mut encoded, zigzag_encode_i64(comp_total));
        if run[0].0.ordinal.is_some() {
            encoded.push((1 << 4) | I16);
            put_varint(&mut encoded, zigzag_encode_i16(encoded_groups.len() as i16));
        }
        encoded.push(STOP);
        encoded_groups.push(encoded);
        write_all_chunks(out, &body)?;
        run.clear();
        Ok(())
    };

    for (pi, &(fi, first, n)) in parts.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let footer = footers[fi].as_ref().unwrap();
        let sel = &footer.groups[first..first + n];
        let buf_start = sel[0].start;
        let data = &part_bufs[pi];
        for g in sel {
            if !run.is_empty() && run_rows + g.rows > max_rows {
                flush(&mut run, &mut at, &mut encoded_groups, &mut out)?;
                run_rows = 0;
            }
            let slice = &data[(g.start - buf_start) as usize..(g.end - buf_start) as usize];
            run.push((g, slice));
            run_rows += g.rows;
            total_rows += g.rows;
        }
    }
    flush(&mut run, &mut at, &mut encoded_groups, &mut out)?;

    // Encode FileMetaData footer in exact same field order as rowgroups.py
    let mut meta = Vec::with_capacity(base.schema.len() + encoded_groups.len() * 256 + 64);
    let mut fid = 0i64;
    for (f, t, raw) in &base.fields {
        if *f < 3 {
            meta.push((((*f - fid) as u8) << 4) | t);
            meta.extend_from_slice(raw);
            fid = *f;
        }
    }
    meta.push((((3 - fid) as u8) << 4) | I64);
    put_varint(&mut meta, zigzag_encode_i64(total_rows));
    meta.push((1 << 4) | LIST);
    if encoded_groups.len() < 15 {
        meta.push(((encoded_groups.len() as u8) << 4) | STRUCT);
    } else {
        meta.push(0xF0 | STRUCT);
        put_varint(&mut meta, encoded_groups.len() as u64);
    }
    for g in &encoded_groups {
        meta.extend_from_slice(g);
    }
    fid = 4;
    for (f, t, raw) in &base.fields {
        if *f > 4 {
            meta.push((((*f - fid) as u8) << 4) | t);
            meta.extend_from_slice(raw);
            fid = *f;
        }
    }
    meta.push(STOP);
    out.write_all(&meta)?;
    out.write_all(&(meta.len() as u32).to_le_bytes())?;
    out.write_all(MAGIC)?;
    Ok(total_rows)
}

/// Merge every key of a group's built files in parallel without the GIL.
///
/// `paths`: file path (or empty string if file has no keys) indexed by `file_idx`.
/// `jobs`: `(key, [(file_idx, first_rg, n_rgs), ...])`.
/// `out_dir`: directory receiving `{key}/{group_name}.parquet`.
/// Returns `(merged_keys, fallback_keys)` where `fallback_keys` hit a per-key mismatch
/// (e.g., differing dictionary page) and must be copied by Python's `copy_row_groups`.
/// Raises `ValueError("unsupported: ...")` if any input footer cannot be parsed by ChunkFooter.
#[pyfunction]
#[pyo3(signature = (paths, jobs, out_dir, group_name, max_rows, threads=4))]
fn merge_built_keys(
    py: Python<'_>,
    paths: Vec<String>,
    jobs: Vec<(String, Vec<(usize, usize, usize)>)>,
    out_dir: String,
    group_name: String,
    max_rows: i64,
    threads: usize,
) -> PyResult<(Vec<String>, Vec<String>)> {
    let out_root = PathBuf::from(&out_dir);
    let result: Result<(Vec<String>, Vec<String>), MergeErr> = py.allow_threads(|| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build()
            .map_err(|e| MergeErr::Io(io::Error::new(io::ErrorKind::Other, e)))?;

        // Parse every referenced footer in parallel
        let parsed: Vec<Result<Option<(ChunkFooter, File)>, MergeErr>> = pool.install(|| {
            paths
                .par_iter()
                .map(|p| {
                    if p.is_empty() {
                        Ok(None)
                    } else {
                        parse_footer(Path::new(p)).map(Some)
                    }
                })
                .collect()
        });
        let mut footers: Vec<Option<ChunkFooter>> = Vec::with_capacity(paths.len());
        let mut files: Vec<Option<File>> = Vec::with_capacity(paths.len());
        let mut n_open = 0usize;
        for item in parsed {
            match item? {
                Some((ft, f)) => {
                    footers.push(Some(ft));
                    files.push(Some(f));
                    n_open += 1;
                }
                None => {
                    footers.push(None);
                    files.push(None);
                }
            }
        }
        // Keep open FDs bounded on very large groups (fall back to per-read open above 256)
        if n_open > 256 {
            for f in &mut files {
                *f = None;
            }
        }

        let merged = Mutex::new(Vec::with_capacity(jobs.len()));
        let fallback = Mutex::new(Vec::new());
        let first_err: Mutex<Option<MergeErr>> = Mutex::new(None);

        pool.install(|| {
            jobs.par_iter().for_each(|(key, parts)| {
                if first_err.lock().unwrap().is_some() {
                    return;
                }
                let kdir = out_root.join(key);
                if let Err(e) = fs::create_dir_all(&kdir) {
                    let mut guard = first_err.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(MergeErr::Io(e));
                    }
                    return;
                }
                let dst = kdir.join(&group_name);
                match merge_one_key(&dst, &footers, &files, parts, max_rows) {
                    Ok(_) => merged.lock().unwrap().push(key.clone()),
                    Err(MergeErr::Fallback(_)) => {
                        let _ = fs::remove_file(&dst);
                        fallback.lock().unwrap().push(key.clone());
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&dst);
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                    }
                }
            });
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        Ok((merged.into_inner().unwrap(), fallback.into_inner().unwrap()))
    });

    match result {
        Ok(pair) => Ok(pair),
        Err(MergeErr::Unsupported(msg)) => Err(PyValueError::new_err(format!("unsupported: {msg}"))),
        Err(MergeErr::Fallback(msg)) => Err(PyValueError::new_err(msg)),
        Err(MergeErr::Io(e)) => Err(PyOSError::new_err(e.to_string())),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(merge_built_keys, m)?)
}
