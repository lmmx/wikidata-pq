import sys
from pyspark.sql import SparkSession
s=SparkSession.builder.master("local[2]").config("spark.ui.enabled","false").getOrCreate(); s.sparkContext.setLogLevel("ERROR")
d=s.read.parquet(sys.argv[1])
for q in ("array_contains(xs,250000L)","exists(ys, y -> y.a = 'v0250000')","id = 250000"):
    r=d.where(q); print("spark",s.version,q,r.count())
    p=r._jdf.queryExecution().executedPlan().toString(); print("  pushed:",[l.split("PushedFilters:")[1][:90] for l in p.splitlines() if "PushedFilters" in l])
