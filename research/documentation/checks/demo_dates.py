"""Separate the heuristics in the date demos from a date calculation."""
from inventory import ROOT
import sys
sys.path.insert(0,str(ROOT/'demos'))
import polars as pl
import divisions,timeline
years=['-200000','-100001','-0044','+0047','+1666','+899999','+900000']
values=pl.DataFrame({'v':[dict(time=y+'-02-03T00:00:00Z',precision=dict(precision__integer=11)) for y in years]})
keys=values.select(timeline.sort_key(pl.col('v')).alias('key'),timeline.date(pl.col('v')).alias('date'))
assert keys['key'][0]>keys['key'][1] and keys['key'][-2]>keys['key'][-1]
assert keys['key'][2]<keys['key'][3]<keys['key'][4]
assert keys['date'][2:5].to_list()==['44 BC','0047-02-03','1666-02-03']
assert keys['date'][-1]=='900000-02-'
print('signed years, computed key and day display')
for y,(k,d) in zip(years,keys.iter_rows()):print(y,k,d)
f=pl.DataFrame({'id':['Q1']*4,'property':['P1082']*4,'rank':['normal','normal','preferred','preferred'],
                'as_of':['+2040','+2026','+2044','+2020'],'start':[None]*4,'ended':[None,None,'+2999',None]})
assert divisions.current(f,True)['as_of'].to_list()==['+2020']
assert divisions.current(f.filter(pl.col('rank')=='normal'),True)['as_of'].to_list()==['+2040']
print('preferred 2044 with end 2999 excluded, preferred 2020 beats normal 2040. Without preferred, future 2040 wins.')
