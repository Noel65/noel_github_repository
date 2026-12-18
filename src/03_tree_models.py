"""Step 3: Linear Regression, Random Forest, XGBoost - rolling-origin tuning, final test."""
import pandas as pd, numpy as np, json, time, joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterSampler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
RNG = 42
p = pd.read_parquet('panel.parquet')
FEATURES = ['store_id','item_code','dept_code','price','price_change_7','is_promo','discount_pct',
            'dayofweek','day','month','weekofyear','quarter','year','is_weekend','is_holiday',
            'lag_1','lag_7','lag_14','lag_28','roll_mean_7','roll_mean_14','roll_mean_28','roll_std_7','roll_std_28']
TARGET = 'quantity'
TEST_START = pd.Timestamp('2024-07-01')
FOLDS = [('2024-01-01','2024-02-29'), ('2024-03-01','2024-04-30'), ('2024-05-01','2024-06-30')]

def evaluate(y, yhat):
    yhat = np.clip(yhat, 0, None)
    nz = y > 0
    return dict(RMSE=float(np.sqrt(mean_squared_error(y, yhat))), MAE=float(mean_absolute_error(y, yhat)),
                MAPE=float(np.mean(np.abs((y[nz]-yhat[nz])/y[nz]))*100), R2=float(r2_score(y, yhat)))

def fold_data(v0, v1):
    tr = p[p.date < v0]; va = p[(p.date >= v0) & (p.date <= v1)]
    return tr[FEATURES], tr[TARGET].values, va[FEATURES], va[TARGET].values

def cv_score(make_model):
    scores = []
    for v0, v1 in FOLDS:
        Xtr, ytr, Xva, yva = fold_data(v0, v1)
        m = make_model(); m.fit(Xtr, ytr)
        scores.append(evaluate(yva, m.predict(Xva))['RMSE'])
    return float(np.mean(scores)), scores

log = {}
# ---- Linear Regression (no hyperparameters; CV for reference)
t = time.time(); s, f = cv_score(LinearRegression)
log['LinearRegression'] = dict(best_params={}, cv_rmse=s, fold_rmse=f)
print(f'LR rolling-origin CV RMSE {s:.3f} {np.round(f,3)} ({time.time()-t:.0f}s)', flush=True)

# ---- Random Forest: randomised search
rf_space = dict(n_estimators=[100,200], max_depth=[12,18,None], min_samples_leaf=[1,3,5],
                max_features=[0.33,0.5,0.8], max_samples=[0.5])
best = (1e9, None)
for prm in ParameterSampler(rf_space, n_iter=6, random_state=RNG):
    t = time.time()
    s, f = cv_score(lambda: RandomForestRegressor(random_state=RNG, n_jobs=-1, **prm))
    print(f'RF {prm} -> {s:.3f} ({time.time()-t:.0f}s)', flush=True)
    if s < best[0]: best = (s, prm, f)
log['RandomForest'] = dict(best_params=best[1], cv_rmse=best[0], fold_rmse=best[2])

# ---- XGBoost: randomised search
xgb_space = dict(n_estimators=[300,600,900], learning_rate=[0.03,0.05,0.1], max_depth=[4,6,8],
                 subsample=[0.7,0.8,1.0], colsample_bytree=[0.6,0.8,1.0], min_child_weight=[1,5])
best = (1e9, None)
for prm in ParameterSampler(xgb_space, n_iter=12, random_state=RNG):
    t = time.time()
    s, f = cv_score(lambda: xgb.XGBRegressor(tree_method='hist', random_state=RNG, n_jobs=-1, **prm))
    print(f'XGB {prm} -> {s:.3f} ({time.time()-t:.0f}s)', flush=True)
    if s < best[0]: best = (s, prm, f)
log['XGBoost'] = dict(best_params=best[1], cv_rmse=best[0], fold_rmse=best[2])
json.dump(log, open('tuning_log.json','w'), indent=2, default=str)

# ---- Final refit on all data before TEST_START, single evaluation on test
train = p[p.date < TEST_START]; test = p[p.date >= TEST_START]
last_fold = p[(p.date >= FOLDS[-1][0]) & (p.date <= FOLDS[-1][1])]
models = {'Linear Regression': LinearRegression(),
          'Random Forest': RandomForestRegressor(random_state=RNG, n_jobs=-1, **log['RandomForest']['best_params']),
          'XGBoost': xgb.XGBRegressor(tree_method='hist', random_state=RNG, n_jobs=-1, **log['XGBoost']['best_params'])}
results, preds = {}, test[['store_id','item_id','date','quantity']].copy()
val_preds = last_fold[['store_id','item_id','date','quantity']].copy()
pre_last = p[p.date < FOLDS[-1][0]]
for name, m in models.items():
    # out-of-sample validation residuals (for safety stock)
    mv = type(m)(**m.get_params()); mv.fit(pre_last[FEATURES], pre_last[TARGET])
    val_preds[name] = np.clip(mv.predict(last_fold[FEATURES]), 0, None)
    t = time.time(); m.fit(train[FEATURES], train[TARGET])
    tr_m = evaluate(train[TARGET].values, m.predict(train[FEATURES]))
    yhat = m.predict(test[FEATURES]); preds[name] = np.clip(yhat, 0, None)
    te_m = evaluate(test[TARGET].values, yhat)
    results[name] = dict(train=tr_m, test=te_m, fit_seconds=time.time()-t)
    joblib.dump(m, f'model_{name.replace(" ","_").lower()}.joblib')
    print(name, 'TRAIN', {k: round(v,3) for k,v in tr_m.items()}, 'TEST', {k: round(v,3) for k,v in te_m.items()}, flush=True)
json.dump(results, open('results_tree.json','w'), indent=2)
preds.to_parquet('test_preds_tree.parquet'); val_preds.to_parquet('val_preds_tree.parquet')
# feature importance
imp = pd.DataFrame({'Random Forest': models['Random Forest'].feature_importances_,
                    'XGBoost': models['XGBoost'].feature_importances_}, index=FEATURES)
imp.to_csv('feature_importance.csv'); print(imp.sort_values('XGBoost', ascending=False).round(4).head(12))
lr = pd.Series(models['Linear Regression'].coef_, index=FEATURES); print('LR coefs'); print(lr.round(3))
print('Train rows', len(train), 'Test rows', len(test))
