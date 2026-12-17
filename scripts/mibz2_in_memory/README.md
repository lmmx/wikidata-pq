# mibz2's in-memory reader against the streaming decoder, through the split

The experiment behind docs/journal/2026-12-17-mibz2-in-memory-reader.md. The opt-in decoder is
`WIKIDATA_BZ2_DECODER=native-mem` (`reshape/src/bz2_py.rs`, `dump._in_process_lines`). Run each
step on its own (no other heavy job running). Downloads and outputs go in a scratch directory,
not here.

1. The first 256 MiB of a real dump (dumps.wikimedia.org; not the Hub):

       curl -r 0-268435455 -o $W/dump/prefix.bz2 \
         https://dumps.wikimedia.org/wikidatawiki/entities/20261214/wikidata-20261214-all.json.bz2

2. Its complete blocks except the last, bit for bit, as one stream (`mibz2::scan` finds them;
   the end-of-stream marker and combined CRC are appended):

       cargo run --release --manifest-path cut/Cargo.toml -- $W/dump/prefix.bz2 $W/dump/body.bz2 x

3. The last partial line completed from the next block, and `]`, as a second small stream
   (`slice.json.bz2`); the reference sha256 of its decoded bytes by Python's own bz2:

       python3 -I finish.py $W/dump

4. Decode-only parity at odd read sizes, thread counts, and a truncated input:

       .venv/bin/python -I decode.py {native,native-mem} $W/dump/slice.json.bz2 BUFSIZE THREADS

5. The split itself (`dump.split()`, which routes at its end), ABBA over the rounds, each
   arm's files hashed and compared:

       .venv/bin/python -I driver.py $PWD/src $W/dump/slice.json.bz2 $W/split-default 6
       HARNESS_MAX_PENDING_BYTES=$((1<<30)) .venv/bin/python -I driver.py ... $W/split-backpressure 6
       python3 analyse.py $W/split-*/results.jsonl

`HARNESS_MAX_PENDING_BYTES` (harness only, both arms alike) shrinks the split's pending
window from 4 GiB to 1 GiB, so the 2.67 GB slice is backpressured as a release's split is.
