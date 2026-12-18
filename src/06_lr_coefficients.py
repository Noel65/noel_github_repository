"""Re-fit the Linear Regression exactly as in 03_tree_models.py and save its coefficients."""
import pandas as pd
from sklearn.linear_model import LinearRegression
p = pd.read_parquet('panel.parquet')
FEATURES = ['store_id','item_code','dept_code','price','price_change_7','is_promo','discount_pct',
            'dayofweek','day','month','weekofyear','quarter','year','is_weekend','is_holiday',
            'lag_1','lag_7','lag_14','lag_28','roll_mean_7','roll_mean_14','roll_mean_28','roll_std_7','roll_std_28']
train = p[p.date < pd.Timestamp('2024-07-01')]
test = p[p.date >= pd.Timestamp('2024-07-01')]
print('Number of features:', len(FEATURES))
print('Train rows:', len(train), train.date.min().date(), train.date.max().date())
print('Test rows:', len(test), test.date.min().date(), test.date.max().date())
m = LinearRegression().fit(train[FEATURES], train.quantity)
coef = pd.Series(m.coef_, index=FEATURES, name='coefficient')
coef.to_csv('lr_coefficients.csv')
print(coef.round(3).to_string()); print('intercept', round(m.intercept_, 3))
