"""Reproducible local inputs for transfer and restart tests. No external data."""
import base64, sys, bz2, random
from pathlib import Path
from release import line,item,pl
if __name__=='__main__':
    d=Path(sys.argv[1])
    # The older-merge case in test_handover addresses group 0..0 literally.
    pl.read_parquet(d/'chunks/chunk_0.parquet').head(2000).write_parquet(d/'one.parquet')
    rng=random.Random(1)
    with bz2.open(d/'slice.json.bz2','wb') as f:
        f.write(b'[\n')
        for i in range(1,50001):
            row=item(i,i%3==0)
            row['descriptions']['en']['value']=base64.b64encode(rng.randbytes(336)).decode('ascii')
            if i>1:f.write(b',\n')
            f.write(line(row))
        f.write(b'\n]\n')
