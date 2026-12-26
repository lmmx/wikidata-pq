#!/bin/bash
# pipe.sh ARM ROUND OUT: the whole pipeline on the 598 MB corpus, the stages one after another, each metered
# (wall, CPU, the process tree's peak summed RssAnon), in a fresh directory: split-dump, process-wikidata for the
# scholarly set and the main one, finalise-release-runs to the stand-in Hub of bench/full. A line a run in OUT.
set -e; W0=/home/user/work; a=$1; W=$W0/pipe/$a; rm -rf $W; mkdir -p $W/releases/20261214/dump
ln $W0/win.json.bz2 $W/releases/20261214/dump/wikidata-20261214-all.json.bz2
export WORK=$W REPO=$W0/arms/${a/S35/M35} WIKIDATA_RELEASE=20261214 WIKIDATA_GROUP_SOURCE_GB=0.08 WIKIDATA_WORKERS=${WK:-}
[ -z "$WIKIDATA_WORKERS" ] && unset WIKIDATA_WORKERS
export BENCH_FULL_HUB=$W/fakehub BENCH_FULL_CARDS=0 BENCH_FULL_SPANS=$W/spans.jsonl BENCH_FULL_CARD_FIGURES=$W/card-figures WIKIDATA_CARD_FIGURES_DIR=$W/card-figures/main
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_ENDPOINT=http://127.0.0.1:9 HF_TOKEN= PATH=$W0/venv/$a/bin:$PATH
export PYTHONPATH=$W0/site FIN_IN_MEMORY_GB=2
cd $W; sync; sleep 1
m(){ n=$1; shift; "$W0/venv/$a/bin/python" -S $W0/meter.py $W/$n.json "$@" > $W/$n.log 2>&1 || { echo "$a $n failed"; tail -20 $W/$n.log; exit 1; }; }
t0=$(date +%s.%N)
m split split-dump
WIKIDATA_SCHOLAR=1 WIKIDATA_CARD_FIGURES_DIR=$W/card-figures/scholar m scholar process-wikidata
m main process-wikidata
m finalise finalise-release-runs
t1=$(date +%s.%N)
d=$(cd fakehub && find . -name '*.parquet' | sort | xargs -d '\n' sha256sum | sha256sum | cut -c1-16); n=$(find fakehub -name '*.parquet' | wc -l)
"$W0/venv/$a/bin/python" - $a $2 $d $n $t0 $t1 $3 <<'P'
import json,sys
a,r,d,n,t0,t1,out=sys.argv[1:]; s={k:json.load(open(k+'.json')) for k in ('split','scholar','main','finalise')}
e=dict(arm=a,round=int(r),digest=d,files=int(n),wall=round(sum(x['wall'] for x in s.values()),2),elapsed=round(float(t1)-float(t0),2),cpu=round(sum(x['cpu'] for x in s.values()),2),anon_peak=max(x['anon_peak'] for x in s.values()),stages=s)
open(out,'a').write(json.dumps(e)+'\n'); print(a,r,d,n,'wall',e['wall'],'cpu',e['cpu'],{k:(v['wall'],v['cpu'],round(v['anon_peak']/1e9,2)) for k,v in s.items()},flush=True)
P
