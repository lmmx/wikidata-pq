"""density.py FILE...: list pages holding values, by |nulls - rows|; distinct (row group, page rows, difference) so a struct's identical siblings count once."""
import sys; sys.path[:0]=['/home/user/wikidata-pq/scripts','/home/user/wikidata-pq/src']
import check_page_index as c, struct
for f in sys.argv[1:]:
    b=open(f,'rb').read(); n=struct.unpack('<I',b[-8:-4])[0]; t=c._struct(b[-8-n:-8]); L=c._leaves(t[2]); D=[]
    for g,rg in enumerate(t[4]):
        for ch,(name,d,r) in zip(rg[1],L):
            if not r or 6 not in ch: continue
            ix=c._struct(b[ch[6]:ch[6]+ch[7]]); loc=c._struct(b[ch[4]:ch[4]+ch[5]])[1]; h=ix[7]
            for p in range(len(loc)):
                R=(loc[p+1][3] if p+1<len(loc) else rg[3])-loc[p].get(3,0); lv=h[p*(d+1):(p+1)*(d+1)]
                if lv[d]: D.append((sum(lv)-lv[d]-R,g,R))
    print(f.split('/')[-4][11:], f.split('/')[-1],'pages',len(D),'distinct',len(set(D)), {k:(sum(abs(x[0])<=k for x in D),len({x for x in D if abs(x[0])<=k})) for k in (0,10,30,100,300,1000)})
