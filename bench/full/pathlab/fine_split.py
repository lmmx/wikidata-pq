"""Exercise the existing split and follow path with about 30 groups per set."""
import sys

from wikidata import dump

if __name__ == "__main__":
    dump.CHUNK_ENTITIES = 2557
    sys.exit(dump.run_split())
