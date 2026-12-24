"""near.py FILE...: for the pages of list columns: how many hold values, and their rows against their nulls (from the histograms)."""
import sys; sys.path[:0]=['/home/user/wikidata-pq/scripts','/home/user/wikidata-pq/src']
import check_page_index as c, struct
from collections import Counter
for f in sys.argv[1:]:
    b=open(f,'rb').read(); n=struct.unpack('<I',b[-8:-4])[0]; t=c._struct(b[-8-n:-8]); L=c._leaves(t[2]); N=Counter(); rows=[]; close=[]
    for g,rg in enumerate(t[4]):
        for ch,(name,d,r) in zip(rg[1],L):
            if not r: continue
            N['chunks']+=1
            if 6 not in ch: N['chunks without a column index']+=1; continue
            ix=c._struct(b[ch[6]:ch[6]+ch[7]]); loc=c._struct(b[ch[4]:ch[4]+ch[5]])[1]; h=ix[7]
            for p in range(len(loc)):
                R=(loc[p+1][3] if p+1<len(loc) else rg[3])-loc[p].get(3,0); lv=h[p*(d+1):(p+1)*(d+1)]; E=sum(lv); V=lv[d]
                N['pages']+=1; rows.append(R)
                if V: N['pages holding values']+=1; close.append((abs(E-V-R)/max(R,1),E-V-R,R,g,p,name))
    rows.sort(); close.sort()
    print(f.split('/')[-4:],dict(N),'rows/page min,median,max',rows[0],rows[len(rows)//2],rows[-1]); 
    for x in close[:4]: print('   nulls-rows',x[1],'of',x[2],'rows',x[3:])
    print('   pages within 1%:',sum(x[0]<.01 for x in close),'within 10%:',sum(x[0]<.1 for x in close))
