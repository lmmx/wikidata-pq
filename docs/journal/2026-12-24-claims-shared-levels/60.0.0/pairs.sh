# pairs3.sh DUMP OUT ROUNDS: ship (84cdad0, pq-glue 0.3.0), first (peer A's encoder in reshape), port (pq-glue's shared_levels)
W=~/w; P=/home/user/wikidata-pq
$P/.venv/bin/python $P/scripts/split_account/driver.py --src $W/srcbase/src --dump $1 --out $2 --rounds $3 \
  ship,ext=$W/ext0 first,ext=$W/ext2,src=$P/src port,ext=$W/ext0,src=$W/wpq/src,PYTHONPATH=$W/pqg
