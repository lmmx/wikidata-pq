# pairs6.sh DUMP OUT ROUNDS: master 1152c121 with this change, its claims written with shared_levels=False (base)
# and True (a). One pq-glue build (the encoder on parquet 60.2.0) and one reshape build in both
W=~/w; P=/home/user/wikidata-pq; G=PYTHONPATH=$W/pqg602
$P/.venv/bin/python $W/wpq/scripts/split_account/driver.py --src $W/arms/off/src --dump $1 --out $2 --rounds $3 \
  base,ext=$W/extm,$G a,ext=$W/extm,src=$W/arms/on/src,$G
