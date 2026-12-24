"""The dump's lines as the decoder cuts them (Bz2Decoder.lines, reshape/src/lines.rs) against
the reading they replace: a readline loop, each line without the comma and line end after it,
those that begin with a brace.

The texts are compressed as many small bz2 streams end to end, so that the decoded blocks end
anywhere: inside a line, at its end, in its `,\\r\\n`, inside a character. Lines longer than a
block, a text without a last line end, empty texts and lines, control characters and bytes past
ASCII are among them, each read at several chunk sizes. Then: the reshape's rows of the lines
where they are and of the same lines as bytes (a line's check for ASCII is made as it is cut);
Lines as Python sees them, released and not; and a stream corrupted partway, whose whole chunks
before the bad block are given before it raises.

Usage: python scripts/test_split_lines.py [ROUNDS]
"""

import bz2
import io
import random
import sys
import threading

from wikidata_reshape import Bz2Decoder, entity_rows

ENTITY = '{{"id":"Q{}","labels":{{"en":{{"language":"en","value":"{}"}}}}}}'


def want(text: bytes) -> list[bytes]:
    lines = (line.rstrip(b",\r\n") for line in io.BytesIO(text))
    return [line for line in lines if line.startswith(b"{")]


def chunks(data: bytes, count: int):
    dec = Bz2Decoder(2)

    def feed():
        try:
            dec.write(data)
        except BrokenPipeError:
            pass
        dec.close()

    feeder = threading.Thread(target=feed)
    feeder.start()
    try:
        while (lines := dec.lines(count)) is not None:
            yield lines
        assert dec.lines(count) is None  # (still at its end)
    finally:
        dec.cancel()
        feeder.join()
        dec.join()


def streams(text: bytes, rng: random.Random, size: int) -> bytes:
    out, at = [], 0
    while at < len(text) or not out:
        n = rng.randint(1, size)
        out.append(bz2.compress(text[at : at + n], 1))
        at += n
    return b"".join(out)


def text_of(rng: random.Random) -> bytes:
    bits = ["x", "é", "日本", "\t", "\x01", "\x7f", "\\u00e9", "\\n", ",", "\r", "{", "}", " ", '\\"']
    lines = ["["]
    for i in range(rng.randint(0, 30)):
        value = "".join(rng.choices(bits, k=rng.choice([0, 3, 40, 400])))
        if rng.random() < 0.5:
            value = "".join(c for c in value if " " <= c < "\x7f")
        line = rng.choice([ENTITY.format(i, value)] * 8 + ["", ",", "]", "x{", "{", " {}"])
        lines.append(line + rng.choice([",", ",", ",", "", ",,"]) + rng.choice(["", "", "", "\r"]))
    lines.append("]")
    text = "\n".join(lines) + rng.choice(["\n", ""])
    if rng.random() < 0.3:
        text = text[: rng.randint(0, len(text))]
    return text.encode()


def rows(lines) -> tuple:
    columns, *rest = entity_rows(lines)
    return [(bytes(data), bytes(offsets)) for data, offsets in columns], *rest


def check(text: bytes, data: bytes, count: int) -> int:
    expected, got = want(text), []
    for lines in chunks(data, count):
        batch = list(lines)
        assert len(lines) == len(batch) and lines.nbytes == sum(map(len, batch))
        assert rows(lines) == rows(batch)
        got.append(batch)
        lines.release()
        assert len(lines) == len(batch)
        try:
            lines[0]
            raise AssertionError("read after its release")
        except RuntimeError:
            pass
    assert [x for b in got for x in b] == expected, (count, text[:500])
    assert all(len(b) == count for b in got[:-1])
    return len(expected)


def main(rounds: int) -> None:
    rng, total = random.Random(5), 0
    for i in range(rounds):
        text = text_of(rng)
        data = streams(text, rng, rng.choice([3, 60, 2000]) if len(text) < 3000 else 2000)
        total += check(text, data, rng.choice([1, 2, 7, 1000]))
    print(f"{rounds} texts, {total} lines: as readline gives them")

    # blocks of the size the dump's are, and lines over several of them
    big = [ENTITY.format(i, "".join(rng.choices("abcdef", k=rng.choice([10, 9000, 9000, 250_000])))) for i in range(400)]
    text = ("[\n" + ",\n".join(big) + "\n]\n").encode()
    data = bz2.compress(text, 1)
    for count in (1, 64, 10_000):
        assert check(text, data, count) == 400
    print(f"{len(text):,} bytes, lines over several blocks: as readline gives them")

    bad = bytearray(data)
    bad[len(bad) // 2] ^= 0x10
    got = []
    try:
        for lines in chunks(bytes(bad), 8):
            got += list(lines)
        raise AssertionError("a corrupted stream read to its end")
    except RuntimeError as e:
        said = str(e)
    assert got and len(got) % 8 == 0 and got == want(text)[: len(got)]
    print(f"a corrupted stream: {len(got)} lines, then {said!r}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
    print("all passed")
