# -*- coding: utf-8 -*-
# Improved Samsung Stock Prediction Script

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("Samsung Dataset.csv")

# Feature Engineering
df['MA_10'] = df['Close'].rolling(window=10).mean()
df['MA_50'] = df['Close'].rolling(window=50).mean()
df['STD_20'] = df['Close'].rolling(window=20).std()
df['lag_1'] = df['Close'].shift(1)
df['lag_2'] = df['Close'].shift(2)

df.dropna(inplace=True)

features = ['Close', 'MA_10', 'MA_50', 'STD_20', 'lag_1', 'lag_2']
X = df[features]
y = df['Close'].shift(-1).dropna()
X = X.iloc[:-1, :]  # align with y

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

# Baseline Model (Naive): Predict today's close for tomorrow
y_pred_naive = X_test['Close'].values
mse_naive = mean_squared_error(y_test, y_pred_naive)

# Gradient Boosting Model
model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=3)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)

print(f"Naive Baseline MSE: {mse_naive:.2f}")
print(f"Gradient Boosting MSE: {mse:.2f}")
print(f"Gradient Boosting RMSE: {rmse:.2f}")
print(f"Gradient Boosting MAE: {mae:.2f}")

# Plot predictions
plt.figure(figsize=(10,6))
plt.plot(y_test.values, label='True values')
plt.plot(y_pred, label='Predicted values')
plt.title("Samsung Stock Closing Price Prediction")
plt.xlabel("Time")
plt.ylabel("Closing Price")
plt.legend()
plt.show()

# Plot feature importance
plt.figure(figsize=(8,5))
plt.barh(X.columns, model.feature_importances_)
plt.title("Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.show()

# Plot deviance (training error)
test_score = np.zeros((model.n_estimators,), dtype=np.float64)
for i, y_pred_stage in enumerate(model.staged_predict(X_test)):
    test_score[i] = mean_squared_error(y_test, y_pred_stage)

plt.figure(figsize=(10,6))
plt.title("Training Loss over Boosting Iterations")
plt.plot(test_score, label="Test Set Deviance")
plt.xlabel("Iterations")
plt.ylabel("Deviance (MSE)")
plt.legend()
plt.show()
