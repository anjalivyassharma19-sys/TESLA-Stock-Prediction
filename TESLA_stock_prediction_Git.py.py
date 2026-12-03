#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# 1. Load the dataset
data = pd.read_csv("TSLA.csv")

# 2. Check required columns
required_columns = ["Date", "Open", "High", "Low", "Close", "Volume"]

missing_columns = [
    col for col in required_columns if col not in data.columns
]

if missing_columns:
    raise ValueError(f"Missing columns in dataset: {missing_columns}")

# 3. Data preprocessing
data = data[required_columns].copy()

data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

numeric_columns = ["Open", "High", "Low", "Close", "Volume"]

for col in numeric_columns:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna()
data = data.sort_values("Date").reset_index(drop=True)

# 4. Feature engineering
data["body"] = (data["Close"] - data["Open"]) / data["Open"]

data["range"] = (data["High"] - data["Low"]) / data["Open"]

data["return"] = data["Close"].pct_change()

data["return1"] = data["return"].shift(1)
data["return2"] = data["return"].shift(2)
data["return3"] = data["return"].shift(3)

data["sma_5"] = data["Close"].rolling(window=5).mean()
data["sma_20"] = data["Close"].rolling(window=20).mean()

data["momentum_5"] = data["Close"].pct_change(periods=5)
data["momentum_20"] = data["Close"].pct_change(periods=20)

# 5. Create target variable
# Predict the next available trading day's closing price
data["target"] = data["Close"].shift(-1)

# 6. Select features
features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "body",
    "range",
    "return1",
    "return2",
    "return3",
    "momentum_5",
    "momentum_20",
    "sma_5",
    "sma_20"
]

# Remove rows containing missing feature or target values
data = data.dropna(subset=features + ["target"]).copy()

X = data[features]
y = data["target"]

print("Dataset shape:", data.shape)
print("Selected features:", features)

# 7. Chronological train-test split
split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 8. Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 9. Make predictions
predictions = model.predict(X_test)

# 10. Evaluate the model
rmse = np.sqrt(mean_squared_error(y_test, predictions))
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

rmse_percent = (rmse / y_test.mean()) * 100

print("\nModel Evaluation Results")
print("------------------------")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R2 Score: {r2:.4f}")
print(f"RMSE Percentage: {rmse_percent:.2f}%")

# 11. Save the trained model
joblib.dump(model, "tesla_stock_model.joblib")
print("\nModel saved as tesla_stock_model.joblib")

# 12. Plot actual vs predicted prices
plt.figure(figsize=(12, 6))

plt.plot(
    data["Date"].iloc[split_index:],
    y_test,
    label="Actual Closing Price"
)

plt.plot(
    data["Date"].iloc[split_index:],
    predictions,
    label="Predicted Closing Price"
)

plt.title("Tesla Stock Price Prediction")
plt.xlabel("Date")
plt.ylabel("Stock Price")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("tesla_stock_prediction.png")
plt.show()


# In[ ]:




