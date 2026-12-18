import pandas as pd, numpy as np
s=pd.read_csv('sales.csv',usecols=['date','item_id','quantity','price_base','sum_total','store_id'],
   dtype={'item_id':'category','store_id':'int8','quantity':'float32','price_base':'float32','sum_total':'float32'})
print(s.shape); print(s.isna().sum()); print('dups',s.duplicated().sum())
print(s.describe())
print('neg qty',(s.quantity<0).sum(),'zero',(s.quantity==0).sum(), 'neg price',(s.price_base<=0).sum())
s['date']=pd.to_datetime(s.date)
print(s.groupby('store_id').agg(rows=('quantity','size'),qty=('quantity','sum'),rev=('sum_total','sum'),items=('item_id','nunique'),d0=('date','min'),d1=('date','max')))
d=s.groupby('date').quantity.sum(); print('days',len(d), 'missing days', pd.date_range(d.index.min(),d.index.max()).difference(d.index))
s.to_parquet('sales.parquet')
