import org.apache.hadoop.fs.Path; import org.apache.parquet.filter2.compat.FilterCompat; import org.apache.parquet.filter2.predicate.*;
import org.apache.parquet.hadoop.*; import org.apache.parquet.hadoop.example.GroupReadSupport; import org.apache.parquet.io.api.Binary; import org.apache.parquet.schema.*;
import static org.apache.parquet.filter2.predicate.FilterApi.*;
/** Count FILE COLUMN VALUE: rows whose list column holds VALUE, with the page index used and not. */
public class Count { public static void main(String[] a) throws Exception {
  FilterPredicate p=contains(eq(binaryColumn(a[1]),Binary.fromString(a[2])));
  for (boolean ci: new boolean[]{true,false}) { long n=0;
    try (var r=ParquetReader.builder(new GroupReadSupport(), new Path(a[0])).withFilter(FilterCompat.get(p)).useColumnIndexFilter(ci).build()) { while (r.read()!=null) n++; }
    System.out.println(a[0]+" "+a[2]+" page index "+(ci?"used":"off")+": "+n+" rows"); } } }
