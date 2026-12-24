# arms4.sh DUMP OUT ROUNDS: every arm imports one pq-glue wheel (the encoder on parquet 60.2.0) and
# polars-genson 1.6.0. base and b write claims with shared_levels=False, a and ab with True.
W=~/w; P=/home/user/wikidata-pq; G=PYTHONPATH=$W/pqg602
$P/.venv/bin/python $P/scripts/split_account/driver.py --src $W/arms/off/src --dump $1 --out $2 --rounds $3 \
  base,ext=$W/ext0,$G a,ext=$W/ext0,src=$W/arms/on/src,$G b,ext=$W/extb,$G ab,ext=$W/extb,src=$W/arms/on/src,$G
