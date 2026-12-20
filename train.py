import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

rng = np.random.default_rng(42)
n=500
duration = rng.uniform(1, 24, n)
stops = rng.integers(0, 3, n)
days_left = rng.integers(1, 120, n)
price = 1500 + duration * 700 + stops * -400 + (60 - days_left) * 35 + rng.normal(0, 200, n)

x = np.column_stack([duration, stops, days_left])
model = RandomForestRegressor(n_estimators=50, random_state=42).fit(x, price)
joblib.dump(model, "model_6079.joblib")
print("Model trained and saved as model_6079.joblib")
