# mibz2 0.5.32's in-memory reader in the split: no gain off the i9 (negative result)

**Verdict:** on a 4-core machine, `BzReader::parallel_in_memory` over a memory map of the
complete dump doesn't speed up the split. Split wall time, CPU and time to the first record
are the same within noise; only the decoder's own finish moves, and only when nothing
backpressures it. The mapped file's pages add about 220–250 MB of file-backed RSS on a
268 MB slice. Parity holds everywhere. The opt-in path (`WIKIDATA_BZ2_DECODER=native-mem`)
stays on its branch as a reproducible prototype, and the defaults are unchanged.

## Why it can't gain here (from mibz2's source, 0.5.32)

`parallel_in_memory(data, threads)` runs its whole-block pool only where
`pool_workers_here` admits it. That means 10 or more threads, unpinned, on the measured
i9-10900K (vendor, family, model, name, 10 cores, 20 MiB L3, no quota, AVX2+CLMUL). Everywhere
else it is `BzReader::parallel(Cursor::new(data), threads)`: the same `StreamDecoder` the split
already runs, built by the same `StreamDecoder::new` plan. The split caps the decoder at
`min(physical cores, 4)` threads, so on every machine the split targets, including the i9 at the
cap, the in-memory reader reduces to three small differences:

- mibz2's own feeder thread copies 4 MiB chunks out of the map. Today a Python thread reads
  8 MiB chunks, `Bz2Decoder.write` copies each once more, and the thread takes the GIL per chunk.
- 4 blocks in flight per thread (`SLOTS_PER_THREAD`) against `Bz2Decoder`'s 2.
- No overlap with a download: the file must be whole on disk.

## The bridge (smallest one)

mibz2's own Python package exposes only `BzReader::parallel` (`mibz2.open`, `BZ2Reader`). The
split's `wikidata_reshape.Bz2Decoder` is push-based (`write`/`close`/`readinto` behind a
`Backend` trait), and can't express a reader that owns its input. The bridge is a second
`Backend`, not a new API:

- `Bz2Decoder(threads, backend="native-mem", path=...)` maps the file with `memmap2`
  (`MADV_SEQUENTIAL`), builds `BzReader::parallel_in_memory(map, threads)`, and serves
  `readinto` from `fill_buf`/`consume`. `write` fails as a stopped decoder's does, and
  `cancel`/`join` drop the reader. Its `Drop` cancels the decode, but unlike `native`'s
  `join` it doesn't wait for the decoder's threads to exit, which a prototype tolerates.
- `dump._in_process_lines`: with `WIKIDATA_BZ2_DECODER=native-mem` and the dump whole (the path
  exists and no `.part` does), there's no feeder thread. Otherwise, with the download still
  being written, it streams as `native` does.
- It needs mibz2 0.5.7 → 0.5.32 in `reshape/Cargo.toml`. That bump changes the default
  `native` path's code too. Both arms here run 0.5.32, so the bump's own effect isn't measured
  by this experiment. CI's paired bench on the PR measures it, master at 0.5.7 against the
  branch.

## The input: the real dump's own blocks

- The first 256 MiB of `wikidata-20261214-all.json.bz2`, by HTTP range from dumps.wikimedia.org.
  Hub data wasn't used.
- `mibz2::scan` found 3,533 complete blocks (level 9, one stream). The first 3,532 were copied
  bit for bit into one stream, with its end-of-stream marker and combined CRC appended
  (`scripts/mibz2_in_memory/cut`).
- The last partial line was completed from the next block, followed by `]`, as a second
  84,004-byte stream (`finish.py`).
- That gives 268,269,335 bytes of bz2, decoding to 2,671,284,004 bytes and 78,898 entities. The
  first entities are large: about 34 KB a line.
- Python's own `bz2` decoded it independently (every block CRC and both stream CRCs). Its sha256,
  `96f83130…`, is the reference.

## Parity

- **Decoded bytes, decode only:** both paths gave the reference sha256 at read sizes of 4,093,
  65,537, 131,071, 900,001, 999,983, 1,048,575 and 16 MiB bytes, and at 1, 2, 3 and 4 threads.
  Each odd read size straddles all 3,532 block boundaries at different offsets, and the
  stream-to-stream boundary too (`results-boundary.jsonl`).
- **Errors:** on a 100,000,000-byte truncation both paths delivered the same 993,600,000 bytes
  (the same sha256), then the same error: `unexpected end of input (truncated) (block 1396, at
  bit 799365264)`.
- **The split:** all 24 runs of `dump.split()` (which routes at its end) wrote the same 116 files,
  byte for byte (one digest, `dd0f817c…`). That covers both sets' chunks, the built tables and
  the manifests.
- **The fallback:** with only `.part` present and renamed 3 s in, `native-mem` logged `the native
  decoder`, followed the download, and wrote the same 116 files.

## Measurements (measured figures, not a model)

The machine: 4 cores (4 physical, Xeon @ 2.30 GHz, AVX2+CLMUL), 15 GB RAM, no other job
running, and the slice warm in the page cache for every run. Each configuration ran 6 rounds,
ABBA-ordered, each run a fresh process and directory. The ratio is native-mem over native,
paired by round: the geometric mean with its 95% t-interval.

**The split as shipped.** The 2.67 GB slice fits inside the 4 GiB pending window, so the
decoder is never backpressured:

| figure | native | native-mem | ratio [95%] |
|---|---|---|---|
| time to first record (s) | 0.019 | 0.013 | 0.71 [0.52, 0.98] |
| decoder done (s) | 3.82 | 3.37 | 0.85 [0.73, 0.99] |
| split wall (s) | 13.72 | 13.61 | 0.97 [0.87, 1.09] |
| CPU (s) | 35.8 | 34.6 | 0.97 [0.89, 1.05] |
| peak VmRSS (MB) | 4,689 | 4,702 | 1.00 [1.00, 1.01] |
| peak RssAnon (MB) | 4,547 | 4,560 | 1.00 [1.00, 1.02] |
| peak RssFile (MB) | 142 | 365 | 2.55 [2.47, 2.63] |

**Backpressured.** `HARNESS_MAX_PENDING_BYTES` is 1 GiB here, a harness-only override applied
to both arms alike, so the split throttles the decoder as it does over most of a release:

| figure | native | native-mem | ratio [95%] |
|---|---|---|---|
| time to first record (s) | 0.018 | 0.015 | 0.80 [0.64, 1.00] |
| decoder done (s) | 9.60 | 9.18 | 0.98 [0.92, 1.03] |
| split wall (s) | 13.96 | 13.45 | 0.99 [0.93, 1.06] |
| CPU (s) | 36.5 | 35.3 | 0.97 [0.91, 1.05] |
| peak VmRSS (MB) | 3,367 | 3,570 | 1.06 [1.05, 1.07] |
| peak RssAnon (MB) | 3,226 | 3,204 | 0.99 [0.98, 1.00] |
| peak RssFile (MB) | 142 | 395 | 2.78 [2.76, 2.79] |

How to read them:

- **Time to first record** is a few milliseconds either way (opening the map against starting a
  thread). Its lower bound in a release is set by the download: native-mem can't start until
  the dump is whole, while `native` starts with the first downloaded bytes.
- **The decoder finishes 0.45 s sooner unthrottled, and the split doesn't.** The split is
  bound by its consumer (parsing and writing chunks), not by decoding. Under backpressure the
  decoder's advantage vanishes too.
- **Memory:** the anonymous memory is unchanged. The map's pages show as file-backed RSS. In a
  release they would grow with what the kernel keeps resident of a ~104 GB map. That memory is
  reclaimable, but VmRSS and the bench's `tree_rss_mb` would count it.

## Leads, not tested

- Decode-only single samples at 1–3 threads favoured native-mem (1 thread 7.45 s against
  9.33 s; 2 threads 5.62 against 6.26 s). The likely cause is its 4 blocks per thread against
  `Bz2Decoder`'s default 2, which the streaming path can already take (`slots=`). The split
  runs 2 threads on 2-core SMT runners, so `slots=4*threads` on the streaming path is a
  candidate for its own CI-measured experiment. It is one sample per cell, so this is no claim.
- Whether the bump from 0.5.7 to 0.5.32 alone helps the default path is for CI's bench on this
  PR to say.
- The pool path itself (10+ threads on the i9) wasn't measured here, by instruction. It would
  also need the split's 4-thread cap lifted. Earlier i9 runs found that 4 threads beat 20 for the
  split as a whole (docs/journal/2026-10-28-bz2-threads.md).

## Reproduce

See `scripts/mibz2_in_memory/README.md`. The raw results are beside it, in
`results-default.jsonl`, `results-backpressure.jsonl` and `results-boundary.jsonl`.
