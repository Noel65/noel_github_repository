"""Step 5: combine results, error analysis by store, and simulated inventory outcomes."""
import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
MODELS = ['Linear Regression','Random Forest','XGBoost','LSTM']
p = pd.read_parquet('panel.parquet')
te = pd.read_parquet('test_preds_tree.parquet')
te = te.join(pd.read_parquet('test_preds_lstm.parquet').set_index('row'))
va = pd.read_parquet('val_preds_tree.parquet').join(pd.read_parquet('val_preds_lstm.parquet').set_index('row'))
te = te.join(p[['dept_name','is_promo']]); assert te[MODELS].notna().all().all()
res = {**json.load(open('results_tree.json')), 'LSTM': json.load(open('results_lstm.json'))}
mean_y = te.quantity.mean()
print('Test mean daily units per series: %.2f' % mean_y)
rows = []
for m in MODELS:
    r = res[m]; rows.append([m, r['train']['RMSE'], r['train']['MAE'], r['train']['MAPE'], r['train']['R2'],
                             r['test']['RMSE'], r['test']['MAE'], r['test']['MAPE'], r['test']['R2'],
                             r['test']['MAE']/mean_y*100])
tab = pd.DataFrame(rows, columns=['Model','RMSE_tr','MAE_tr','MAPE_tr','R2_tr','RMSE_te','MAE_te','MAPE_te','R2_te','WAPE_te'])
print(tab.round(3).to_string(index=False)); tab.to_csv('table_metrics.csv', index=False)
# by store (RMSE / WAPE)
bs = te.groupby('store_id').apply(lambda g: pd.Series({m: np.sqrt(((g.quantity-g[m])**2).mean()) for m in MODELS}))
print('Test RMSE by store'); print(bs.round(2))
bw = te.groupby('store_id').apply(lambda g: pd.Series({m: (g.quantity-g[m]).abs().sum()/g.quantity.sum()*100 for m in MODELS}))
print('Test WAPE % by store'); print(bw.round(2)); bw.to_csv('table_wape_store.csv')
pr = te.groupby('is_promo').apply(lambda g: pd.Series({m: (g.quantity-g[m]).abs().sum()/g.quantity.sum()*100 for m in MODELS}))
print('Test WAPE % promo vs non-promo'); print(pr.round(2)); pr.to_csv('table_wape_promo.csv')
bias = {m: float((te[m]-te.quantity).sum()/te.quantity.sum()*100) for m in MODELS}
print('Forecast bias % (positive = over-forecast)', {k: round(v,2) for k,v in bias.items()})
# ---------------- inventory simulation ----------------
Z = 1.645  # 95% cycle service level
keys = ['store_id','item_id']
inv = []
for m in MODELS:
    sigma = va.assign(e=va.quantity-va[m]).groupby(keys).e.std().rename('sigma')
    d = te.join(sigma, on=keys)
    d['ss'] = Z * d.sigma
    d['avail'] = d[m] + d.ss
    d['sold'] = np.minimum(d.quantity, d.avail)
    d['lost'] = (d.quantity - d.avail).clip(lower=0)
    d['over'] = (d.avail - d.quantity).clip(lower=0)
    inv.append(dict(Model=m, avg_safety_stock=d.ss.mean(), fill_rate=d.sold.sum()/d.quantity.sum()*100,
                    stockout_days=(d.lost > 0).mean()*100, lost_units=d.lost.sum(), overstock_units=d.over.sum(),
                    stock_issued=d.avail.sum()))
inv = pd.DataFrame(inv)
base = inv.set_index('Model').loc['Linear Regression']
inv['overstock_vs_LR_%'] = (inv.overstock_units/base.overstock_units - 1)*100
inv['lost_vs_LR_%'] = (inv.lost_units/base.lost_units - 1)*100
print('Inventory simulation (test period, 200 series x 88 days, z=1.645):')
print(inv.round(2).to_string(index=False)); inv.to_csv('table_inventory.csv', index=False)
# ---------------- figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].bar(MODELS, tab.RMSE_te, color=['#7f7f7f','#3b6ea5','#c0504d','#9bbb59']); ax[0].set_title('Test RMSE (units)'); ax[0].tick_params(axis='x', rotation=20)
ax[1].bar(MODELS, tab.WAPE_te, color=['#7f7f7f','#3b6ea5','#c0504d','#9bbb59']); ax[1].set_title('Test WAPE (%)'); ax[1].tick_params(axis='x', rotation=20)
for a in ax: a.grid(axis='y', alpha=.3)
plt.tight_layout(); plt.savefig('fig4_3_model_comparison.png', dpi=200)
imp = pd.read_csv('feature_importance.csv', index_col=0)
top = imp.sort_values('Random Forest', ascending=True).tail(10)
fig, ax = plt.subplots(figsize=(8, 3.8)); y = np.arange(len(top))
ax.barh(y-0.2, top['Random Forest'], 0.4, label='Random Forest', color='#3b6ea5'); ax.barh(y+0.2, top['XGBoost'], 0.4, label='XGBoost', color='#c0504d')
ax.set_yticks(y); ax.set_yticklabels(top.index); ax.set_title('Top-10 feature importances'); ax.legend(); ax.grid(axis='x', alpha=.3)
plt.tight_layout(); plt.savefig('fig4_4_feature_importance.png', dpi=200)
# example series: highest-volume series in store 2
sid = te[te.store_id == 2].groupby('item_id').quantity.sum().idxmax()
s = te[(te.store_id == 2) & (te.item_id == sid)].set_index('date')
fig, ax = plt.subplots(figsize=(9, 3.4)); ax.plot(s.index, s.quantity, 'k-', lw=1.6, label='Actual')
for m, c in zip(['Random Forest','XGBoost','LSTM'], ['#3b6ea5','#c0504d','#9bbb59']): ax.plot(s.index, s[m], lw=1, color=c, label=m)
ax.set_title(f'Actual vs forecast, test period - top-selling series in Store 2 ({s.dept_name.iloc[0]})'); ax.legend(ncol=4, fontsize=8); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig('fig4_5_actual_vs_forecast.png', dpi=200)
print('Example series dept:', s.dept_name.iloc[0])
