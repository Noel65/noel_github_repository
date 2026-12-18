"""Step 4: LSTM - sliding-window sequences, Optuna tuning, walk-forward validation, final test."""
import os; os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import pandas as pd, numpy as np, json, time, optuna
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
tf.random.set_seed(42); np.random.seed(42)
p = pd.read_parquet('panel.parquet').sort_values(['store_id','item_id','date']).reset_index(drop=True)
TEST_START = pd.Timestamp('2024-07-01')
FOLDS = [('2024-01-01','2024-02-29'), ('2024-03-01','2024-04-30'), ('2024-05-01','2024-06-30')]
p['dow_sin'] = np.sin(2*np.pi*p.dayofweek/7); p['dow_cos'] = np.cos(2*np.pi*p.dayofweek/7)
p['mon_sin'] = np.sin(2*np.pi*p.month/12);   p['mon_cos'] = np.cos(2*np.pi*p.month/12)
SEQ_COLS = ['q_scaled','is_promo','discount_pct','dow_sin','dow_cos','is_holiday']
KNOWN_COLS = ['is_promo','discount_pct','dow_sin','dow_cos','mon_sin','mon_cos','is_holiday','s1','s2','s3','s4']
for s in range(1,5): p[f's{s}'] = (p.store_id == s).astype('float32')

def evaluate(y, yhat):
    yhat = np.clip(yhat, 0, None); nz = y > 0
    return dict(RMSE=float(np.sqrt(mean_squared_error(y, yhat))), MAE=float(mean_absolute_error(y, yhat)),
                MAPE=float(np.mean(np.abs((y[nz]-yhat[nz])/y[nz]))*100), R2=float(r2_score(y, yhat)))

def build(cutoff, L):
    """Per-series scaling uses only data before `cutoff` (no leakage)."""
    scale = p[p.date < cutoff].groupby(['store_id','item_id']).quantity.mean().rename('scale')
    d = p.join(scale, on=['store_id','item_id'], how='inner'); d['q_scaled'] = d.quantity / d.scale  # series with no history before cutoff are skipped
    seq, known, y, sc, dates, keys = [], [], [], [], [], []
    for (_, _), g in d.groupby(['store_id','item_id'], sort=False):
        S = g[SEQ_COLS].values.astype('float32'); K = g[KNOWN_COLS].values.astype('float32')
        idx = np.arange(L, len(g))
        win = np.lib.stride_tricks.sliding_window_view(S, (L, S.shape[1]))[:, 0][:len(idx)]
        seq.append(win); known.append(K[idx]); y.append(g.q_scaled.values[idx].astype('float32'))
        sc.append(g.scale.values[idx]); dates.append(g.date.values[idx]); keys.append(g.index.values[idx])
    return (np.concatenate(seq), np.concatenate(known), np.concatenate(y),
            np.concatenate(sc), pd.to_datetime(np.concatenate(dates)), np.concatenate(keys))

def make_model(L, units, layers, dropout, lr):
    a = keras.Input((L, len(SEQ_COLS))); b = keras.Input((len(KNOWN_COLS),))
    x = a
    for i in range(layers):
        x = keras.layers.LSTM(units, return_sequences=(i < layers-1))(x)
        x = keras.layers.Dropout(dropout)(x)
    h = keras.layers.Concatenate()([x, b]); h = keras.layers.Dense(32, activation='relu')(h)
    out = keras.layers.Dense(1)(h)
    m = keras.Model([a, b], out); m.compile(keras.optimizers.Adam(lr), loss='mse'); return m

def fit_eval(prm, train_end, v0, v1, epochs=15, return_model=False):
    S, K, y, sc, dt, keys = build(pd.Timestamp(v0), prm['L'])
    tr = dt < pd.Timestamp(train_end); va = (dt >= pd.Timestamp(v0)) & (dt <= pd.Timestamp(v1))
    m = make_model(prm['L'], prm['units'], prm['layers'], prm['dropout'], prm['lr'])
    es = keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    # early-stopping monitor: last 30 days of the training window (keeps validation fold unseen)
    es_mask = tr & (dt >= pd.Timestamp(train_end) - pd.Timedelta(days=30)); fit_mask = tr & ~es_mask
    h = m.fit([S[fit_mask], K[fit_mask]], y[fit_mask], validation_data=([S[es_mask], K[es_mask]], y[es_mask]),
              epochs=epochs, batch_size=prm['batch'], callbacks=[es], verbose=0)
    yhat = m.predict([S[va], K[va]], batch_size=2048, verbose=0).ravel() * sc[va]
    ytrue = y[va] * sc[va]
    out = (evaluate(ytrue, yhat), len(h.history['loss']))
    if return_model: return out + (m, S, K, y, sc, dt, keys, tr, va, yhat)
    return out

log = {'trials': []}
def objective(trial):
    prm = dict(L=trial.suggest_categorical('L', [14, 28]), units=trial.suggest_categorical('units', [32, 64]),
               layers=trial.suggest_int('layers', 1, 2), dropout=trial.suggest_float('dropout', 0.0, 0.3, step=0.1),
               lr=trial.suggest_float('lr', 5e-4, 5e-3, log=True), batch=trial.suggest_categorical('batch', [256, 512]))
    t = time.time(); r, ep = fit_eval(prm, FOLDS[-1][0], *FOLDS[-1])
    print(f'Trial {trial.number} {prm} -> val RMSE {r["RMSE"]:.3f} epochs {ep} ({time.time()-t:.0f}s)', flush=True)
    log['trials'].append(dict(params=prm, rmse=r['RMSE'], epochs=ep)); return r['RMSE']
if os.environ.get('BEST'):   # resume: reuse the configuration selected by a completed Optuna search
    best = json.loads(os.environ['BEST']); log['trials'] = json.load(open('optuna_trials.json'))
else:
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=int(os.environ.get('NTRIALS', 6)))
    best = dict(study.best_params); json.dump(log['trials'], open('optuna_trials.json','w'))
print('Best LSTM params', best, flush=True)
# walk-forward CV score for the selected configuration
fold_rmse = []
for v0, v1 in FOLDS:
    r, ep = fit_eval(best, v0, v0, v1); fold_rmse.append(r['RMSE']); print('fold', v0, round(r['RMSE'],3), flush=True)
log.update(best_params=best, cv_rmse=float(np.mean(fold_rmse)), fold_rmse=fold_rmse)
# out-of-sample predictions on last validation fold (for safety stock sizing)
r, ep, m, S, K, y, sc, dt, keys, tr, va, yhat = fit_eval(best, FOLDS[-1][0], *FOLDS[-1], return_model=True)
pd.DataFrame({'row': keys[va], 'LSTM': np.clip(yhat,0,None)}).to_parquet('val_preds_lstm.parquet')
# final: train on everything before TEST_START, evaluate once on test
t = time.time()
r_te, ep, m, S, K, y, sc, dt, keys, tr, te, yhat = fit_eval(best, TEST_START, TEST_START, '2024-09-26', epochs=20, return_model=True)
yhat_tr = m.predict([S[tr], K[tr]], batch_size=2048, verbose=0).ravel() * sc[tr]
r_tr = evaluate(y[tr]*sc[tr], yhat_tr)
print('LSTM TRAIN', {k: round(v,3) for k,v in r_tr.items()}, 'TEST', {k: round(v,3) for k,v in r_te.items()}, f'epochs {ep}', flush=True)
json.dump(dict(train=r_tr, test=r_te, fit_seconds=time.time()-t, epochs=ep), open('results_lstm.json','w'), indent=2)
json.dump(log, open('tuning_log_lstm.json','w'), indent=2, default=str)
pd.DataFrame({'row': keys[te], 'LSTM': np.clip(yhat,0,None)}).to_parquet('test_preds_lstm.parquet')
m.save('model_lstm.keras'); print('params', m.count_params())
