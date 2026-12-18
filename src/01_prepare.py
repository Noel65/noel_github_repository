"""Step 1: build the item-store-day panel and engineered features."""
import pandas as pd, numpy as np
RNG = 42
sales = pd.read_parquet('sales.parquet')
sales['item_id'] = sales['item_id'].astype(str)
sales['quantity'] = sales['quantity'].clip(lower=0)          # returns -> 0
stores = pd.read_csv('stores.csv', index_col=0)
store_start = sales.groupby('store_id').date.min()
n_days = {st: (sales.date.max() - d0).days + 1 for st, d0 in store_start.items()}

# --- series selection: top-50 items per store by volume, sold on >=80% of days
pos = sales[sales.quantity > 0]
cov = pos.groupby(['store_id', 'item_id']).agg(days=('date', 'nunique'), qty=('quantity', 'sum')).reset_index()
cov['coverage'] = cov.apply(lambda r: r.days / n_days[r.store_id], axis=1)
sel = (cov[cov.coverage >= 0.8].sort_values('qty', ascending=False)
       .groupby('store_id').head(50)[['store_id', 'item_id']])
print('Selected series:', len(sel), sel.groupby('store_id').size().to_dict())

# --- complete daily calendar per series (missing day = zero sales)
end = sales.date.max()
frames = []
for st, grp in sel.groupby('store_id'):
    dates = pd.date_range(store_start[st], end, freq='D')
    idx = pd.MultiIndex.from_product([[st], grp.item_id, dates], names=['store_id', 'item_id', 'date'])
    frames.append(pd.DataFrame(index=idx).reset_index())
panel = pd.concat(frames, ignore_index=True)
panel = panel.merge(sales[['store_id', 'item_id', 'date', 'quantity', 'price_base']],
                    on=['store_id', 'item_id', 'date'], how='left')
panel['quantity'] = panel['quantity'].fillna(0.0)
panel.loc[panel.price_base <= 0, 'price_base'] = np.nan
panel['price'] = panel.groupby(['store_id', 'item_id']).price_base.transform(lambda x: x.ffill().bfill())

# --- promotions
disc = pd.read_csv('discounts_history.csv', usecols=['date', 'item_id', 'store_id',
                   'sale_price_before_promo', 'sale_price_time_promo'])
disc = disc[disc.date <= str(end.date())]
disc['date'] = pd.to_datetime(disc.date)
disc['discount_pct'] = (1 - disc.sale_price_time_promo / disc.sale_price_before_promo).clip(0, 0.9)
disc = disc.groupby(['store_id', 'item_id', 'date']).discount_pct.max().reset_index()
panel = panel.merge(disc, on=['store_id', 'item_id', 'date'], how='left')
panel['is_promo'] = panel.discount_pct.notna().astype('int8')
panel['discount_pct'] = panel.discount_pct.fillna(0.0)

# --- catalogue
cat = pd.read_csv('catalog.csv', index_col=0, usecols=[0, 1, 2])
panel = panel.merge(cat, on='item_id', how='left')
panel['dept_code'] = panel.dept_name.astype('category').cat.codes
panel['item_code'] = panel.item_id.astype('category').cat.codes

# --- calendar features (Russian public holidays)
hol_md = {(1, d) for d in range(1, 9)} | {(2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4), (12, 31)}
panel['dayofweek'] = panel.date.dt.dayofweek
panel['day'] = panel.date.dt.day
panel['month'] = panel.date.dt.month
panel['weekofyear'] = panel.date.dt.isocalendar().week.astype(int)
panel['quarter'] = panel.date.dt.quarter
panel['year'] = panel.date.dt.year
panel['is_weekend'] = (panel.dayofweek >= 5).astype('int8')
panel['is_holiday'] = [int((m, d) in hol_md) for m, d in zip(panel.month, panel.day)]

# --- lag and rolling features (shifted so only past information is used)
panel = panel.sort_values(['store_id', 'item_id', 'date']).reset_index(drop=True)
g = panel.groupby(['store_id', 'item_id']).quantity
for L in [1, 7, 14, 28]:
    panel[f'lag_{L}'] = g.shift(L)
past = g.shift(1)
for w in [7, 14, 28]:
    panel[f'roll_mean_{w}'] = past.groupby([panel.store_id, panel.item_id]).transform(lambda x: x.rolling(w).mean())
for w in [7, 28]:
    panel[f'roll_std_{w}'] = past.groupby([panel.store_id, panel.item_id]).transform(lambda x: x.rolling(w).std())
panel['price_change_7'] = panel.price / panel.groupby(['store_id', 'item_id']).price.shift(7) - 1
panel = panel.dropna(subset=['roll_mean_28', 'lag_28']).reset_index(drop=True)
panel['price_change_7'] = panel.price_change_7.fillna(0)
panel = panel.drop(columns=['price_base'])
panel.to_parquet('panel.parquet')
print('Panel shape:', panel.shape)
print('Date range:', panel.date.min().date(), '->', panel.date.max().date())
print('Zero-sales share: %.3f' % (panel.quantity == 0).mean())
print('Promo-day share: %.3f' % panel.is_promo.mean())
print(panel.quantity.describe().round(2))
