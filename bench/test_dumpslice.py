"""The bench's dump slice (dumpslice.py) against a line of the dump itself: an entity's line
in wikidata-20261214-all.json.bz2 (bench/testdata/), made a row as the split makes one
(dump.entity_row), then a line again, must be the same bytes. The reshape reads a line's
usual layout faster than any other, so a slice laid out otherwise times other code than a
release runs. The entity has references, qualifiers, a time, a coordinate, a text in a
language and escapes.

    WIKIDATA_RELEASE=20261012 .venv/bin/python bench/test_dumpslice.py
"""

import sys
import unittest
from pathlib import Path

import orjson

BENCH = Path(__file__).resolve().parent
sys.path[:0] = [str(BENCH), str(BENCH.parent / "src")]

from dumpslice import entity_line  # noqa: E402
from wikidata import dump  # noqa: E402


class DumpSlice(unittest.TestCase):
    def test_a_dump_line_comes_back(self):
        line = (BENCH / "testdata" / "Q52734216.json").read_bytes().rstrip(b"\n")
        for part in (b'"references"', b'"qualifiers"', b'"type":"time"', b'"globecoordinate"', b'"monolingualtext"',
                     b"\\u", b"\\/"):
            self.assertIn(part, line)
        row = dump.entity_row(orjson.loads(line), [0], {"entity": set(), "sitelink": set()})
        self.assertEqual(entity_line(dict(zip(dump.COLUMNS, row))), line)


if __name__ == "__main__":
    unittest.main()
