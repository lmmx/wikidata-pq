"""Doc comments for PyO3 objects. Keep Python help and internal notes in step."""

def populate(pr):
    p = 'reshape/src/bz2_py.rs'
    def methods(a, b, s):
        pr.comments(p, a, b, s, '    /// ')
    methods(28, 30, """
        Decoded bytes in order. With a nonempty buffer, 0 means end.
        Errors in the stream can surface after earlier output.
    """)
    methods(36, 36, """
        Stop writes and signal cancellation. A reader can already be at the end.
    """)
    pr.comments(p, 83, 83, 'Open the named backend with a thread and window request.', '/// ')
    attr = '#[pyclass(frozen, name = "Bz2Decoder")]'
    pr.change(p, attr, """/// Ask the native backend for `threads` (positive) and `slots` (default
/// twice that request). Its plan can adjust both. See `threads` on the
/// decoder for the count it reports.
///
/// A feeder can write compressed bytes while one reader drains the decoder.
/// Use either `readinto` for bytes or `lines` for batches of dump lines.
/// They share the stream and `lines` can keep part of a block for later.
/// Leaving a with block closes input. Drain before calling `join`, which
/// cancels the decode before it waits.
""" + attr, 'Bz2Decoder class')
    methods(110, 111, """
        Request the thread count and window. The only in-process backend here is native.
    """)
    methods(122, 123, """
        Write compressed `bytes` and return their length. A full input queue
        can block the writer. BrokenPipeError on closed or stopped input.
    """)
    methods(147, 149, """
        Read decoded bytes into a writable C-contiguous buffer of unsigned bytes.
        Return the number written. With a nonempty buffer, zero means end of
        stream. An empty buffer can return zero before the first write.
        A bad stream can raise RuntimeError after earlier output.
    """)
    methods(166, 169, """
        Ask for `count` lines (positive). Keep lines starting with { and
        strip trailing commas, CR and LF. No JSON check. The last batch
        can be short. Return None past the end. A bad stream can raise
        RuntimeError after earlier batches.
    """)
    methods(199, 199, """
        Stop writes and signal cancellation. The line reader can still
        return lines from its current block. Cancellation can surface on
        the next request to the backend as RuntimeError.
    """)
    methods(204, 204, 'Cancel the decode and wait for its threads.')
    p = 'reshape/src/lines.rs'
    pr.comments(p, 216, 217, """
        A batch from Bz2Decoder.lines. Reshape can read the retained lines
        in place. Each nonnegative integer index makes Python bytes for
        that line. Negative indices and slices are unsupported.
        nbytes counts the retained line bytes, without the removed endings.
    """, '/// ')
    methods(245, 246, """
        Drop this batch's reference. Blocks can be shared. The count and
        nbytes stay available, reading a line now raises RuntimeError.
    """)
