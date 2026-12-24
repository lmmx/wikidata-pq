//! The dump's lines, cut from the decoded blocks where they lie. `Cutter` takes a decoder's
//! blocks in order and gives `Lines`: a chunk's lines as places in those blocks, which the
//! chunk keeps until its reshape is done with them (`Lines.release`). A line is copied only
//! where it runs over the end of a block. So no line is a Python object, and no byte is copied
//! into a reader's buffer, out of it a line at a time, and again without its comma.
//!
//! The pass that finds the line ends also finds the lines that hold only ASCII with no control
//! character (all of a dump's), which the reshape then need not look for (`Text::plain`).

use pyo3::exceptions::{PyIndexError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The blocks' buffers let go by the chunks done with them, for the decoder to write later
/// blocks in. Bounded by the chunks held at once: every block taken gives one back
#[derive(Default)]
struct Pool(Mutex<Spare>);

#[derive(Default)]
struct Spare {
    buffers: Vec<Vec<u8>>,
    /// No block is to come: buffers are freed, not kept
    ended: bool,
}

/// Text that lines lie in: a decoded block, or one line joined from the blocks it runs over
struct Block {
    bytes: Vec<u8>,
    /// Where its buffer goes back to (a joined line's is freed)
    pool: Option<Arc<Pool>>,
}

impl Drop for Block {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            let mut spare = lock(&pool.0);
            if !spare.ended {
                spare.buffers.push(std::mem::take(&mut self.bytes));
            }
        }
    }
}

/// Where a line is: `blocks[block].bytes[start..end]`
struct Place {
    block: u32,
    start: u32,
    end: u32,
    plain: bool,
}

/// A line's text; `plain` if it is known to be ASCII with no byte below 0x20
#[derive(Clone, Copy)]
pub(crate) struct Text<'a> {
    pub b: &'a [u8],
    pub plain: bool,
}

/// A chunk's lines
#[derive(Default)]
pub(crate) struct Chunk {
    blocks: Vec<Arc<Block>>,
    places: Vec<Place>,
    /// The lines' bytes
    size: usize,
}

impl Chunk {
    fn line(&self, i: usize) -> Option<Text<'_>> {
        let p = self.places.get(i)?;
        let b = &self.blocks[p.block as usize].bytes[p.start as usize..p.end as usize];
        Some(Text { b, plain: p.plain })
    }

    pub(crate) fn texts(&self) -> Vec<Text<'_>> {
        (0..self.places.len()).filter_map(|i| self.line(i)).collect()
    }

    /// The line at start..end of the last block, if it is an entity's: without the comma and
    /// line end after it, and beginning with a brace (not the dump's own `[` and `]`)
    fn add(&mut self, start: usize, end: usize, plain: bool) {
        let Some(block) = self.blocks.len().checked_sub(1) else { return };
        let mut text = &self.blocks[block].bytes[start..end];
        while let [rest @ .., b',' | b'\r' | b'\n'] = text {
            text = rest;
        }
        if text.first() == Some(&b'{') {
            self.size += text.len();
            let end = start + text.len();
            // (a block's length fits: `Cutter::block` refuses one that does not)
            self.places.push(Place { block: block as u32, start: start as u32, end: end as u32, plain });
        }
    }
}

/// The first line end in b[from..], if there is one, and whether the bytes before it (or all
/// of them) are plain
fn line_end(b: &[u8], from: usize) -> (Option<usize>, bool) {
    // As an i8, a byte below 0x20 is a control character or past ASCII: 64 bytes at a time
    // are looked through for one, and nearly always hold none
    let odd = |c: u8| (c as i8) < 0x20;
    let mut plain = true;
    let mut at = from;
    for part in b[from..].chunks(64) {
        if part.iter().fold(false, |any, &c| any | odd(c)) {
            for (i, &c) in part.iter().enumerate() {
                if c == b'\n' {
                    return (Some(at + i), plain);
                }
                plain &= !odd(c);
            }
        }
        at += part.len();
    }
    (None, plain)
}

/// The decoder's blocks cut into lines, from one call for a chunk to the next
#[derive(Default)]
pub(crate) struct Cutter {
    pool: Arc<Pool>,
    /// The block being cut, and where its next line starts
    block: Option<Arc<Block>>,
    at: usize,
    /// The start of a line that runs over the end of the last block, and whether it is plain
    begun: Vec<u8>,
    begun_plain: bool,
    /// The chunk so far
    chunk: Chunk,
}

impl Cutter {
    /// A buffer to give back to the decoder for the next block (empty if none is spare)
    pub(crate) fn spent(&self) -> Vec<u8> {
        lock(&self.pool.0).buffers.pop().unwrap_or_default()
    }

    /// Lines cut from the block at hand, until the chunk has `lines` of them (true) or
    /// another block is needed (false)
    pub(crate) fn cut(&mut self, lines: usize) -> bool {
        let Some(block) = self.block.clone() else {
            return self.chunk.places.len() >= lines;
        };
        let b = &block.bytes;
        let mut held = false; // (whether the chunk holds this block)
        while self.chunk.places.len() < lines {
            let (end, plain) = line_end(b, self.at);
            let Some(end) = end else {
                if self.begun.is_empty() {
                    self.begun_plain = true;
                }
                self.begun.extend_from_slice(&b[self.at..]);
                self.begun_plain &= plain;
                self.block = None;
                return false;
            };
            if self.begun.is_empty() {
                if !held {
                    self.chunk.blocks.push(block.clone());
                    held = true;
                }
                self.chunk.add(self.at, end, plain);
            } else {
                // (only a block's first line: nothing is held of it yet)
                self.begun.extend_from_slice(&b[..end]);
                self.join(plain);
            }
            self.at = end + 1;
        }
        true
    }

    /// The line begun in an earlier block, now whole, as a block of its own
    fn join(&mut self, plain: bool) {
        // (its exact size: the buffer it grew in is kept for the next)
        let bytes = self.begun.as_slice().to_vec();
        self.begun.clear();
        let end = bytes.len();
        self.chunk.blocks.push(Arc::new(Block { bytes, pool: None }));
        self.chunk.add(0, end, self.begun_plain && plain);
    }

    /// The next block, whose lines `cut` cuts. Err if a place in it could not be kept
    pub(crate) fn block(&mut self, bytes: Vec<u8>) -> Result<(), &'static str> {
        if u32::try_from(bytes.len() + self.begun.len()).is_err() {
            return Err("a line or block over 4 GiB");
        }
        self.block = Some(Arc::new(Block { bytes, pool: Some(self.pool.clone()) }));
        self.at = 0;
        Ok(())
    }

    /// No block is to come: a last line without a line end is a line
    pub(crate) fn end(&mut self) {
        if !self.begun.is_empty() {
            self.join(true);
        }
        let mut spare = lock(&self.pool.0);
        spare.ended = true;
        spare.buffers = Vec::new();
    }

    /// The chunk cut, and a new one begun; None if it has no line
    pub(crate) fn take(&mut self) -> Option<Lines> {
        let chunk = std::mem::take(&mut self.chunk);
        let (count, nbytes) = (chunk.places.len(), chunk.size);
        (count > 0).then(|| Lines { chunk: Mutex::new(Some(Arc::new(chunk))), count, nbytes })
    }
}

/// A chunk's dump lines (Bz2Decoder.lines): a sequence of bytes to Python (each made as it is
/// asked for), read where they are by entity_rows and entity_rows_built
#[pyclass(frozen)]
pub(crate) struct Lines {
    chunk: Mutex<Option<Arc<Chunk>>>,
    count: usize,
    /// The lines' bytes
    #[pyo3(get)]
    nbytes: usize,
}

impl Lines {
    pub(crate) fn chunk(&self) -> PyResult<Arc<Chunk>> {
        lock(&self.chunk).clone().ok_or_else(|| PyRuntimeError::new_err("the lines were released"))
    }
}

#[pymethods]
impl Lines {
    fn __len__(&self) -> usize {
        self.count
    }

    fn __getitem__<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyBytes>> {
        let chunk = self.chunk()?;
        let line = chunk.line(i).ok_or_else(|| PyIndexError::new_err("line out of range"))?;
        Ok(PyBytes::new(py, line.b))
    }

    /// Let the lines go (their count and size stay): their blocks' buffers go back to the
    /// decoder
    fn release(&self, py: Python<'_>) {
        let chunk = lock(&self.chunk).take();
        py.allow_threads(|| drop(chunk));
    }
}
