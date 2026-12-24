import org.apache.hadoop.conf.Configuration; import org.apache.hadoop.fs.Path;
import org.apache.parquet.filter2.predicate.*; import org.apache.parquet.filter2.compat.FilterCompat;
import org.apache.parquet.hadoop.*; import org.apache.parquet.hadoop.example.GroupReadSupport; import org.apache.parquet.io.api.Binary;
import static org.apache.parquet.filter2.predicate.FilterApi.*;
public class Contains {
  static long count(String f, FilterPredicate p, boolean ci) throws Exception {
    long n=0; try (var r=ParquetReader.builder(new GroupReadSupport(), new Path(f)).withFilter(FilterCompat.get(p)).useColumnIndexFilter(ci).build()) { while (r.read()!=null) n++; } return n; }
  public static void main(String[] a) throws Exception {
    String f=a[0], x=a.length>1?a[1]:"xs.list.element", y=a.length>1?a[2]:"ys.list.element.a";
    var px=contains(eq(longColumn(x),250000L)); var py=contains(eq(binaryColumn(y),Binary.fromString("v0250000"))); var id=eq(longColumn("id"),250000L);
    for (boolean ci: new boolean[]{true,false}) { System.out.println("parquet-java column index "+(ci?"on ":"off")+"  xs contains 250000: "+count(f,px,ci)+"  ys.a contains: "+count(f,py,ci)+"  id = 250000: "+count(f,id,ci)); }
  } }
