# TESLA-Stock-Prediction
A Machine Learning project that predicts Tesla's next-day closing stock price using historical stock market data, feature engineering, and Linear Regression.

Project Overview

This project focuses on predicting Tesla's (TSLA) next-day closing stock price using Machine Learning techniques.

It uses the Linear Regression algorithm to predict future closing prices based on historical stock market data and engineered financial features.

The main objective is to explore how machine learning can analyse historical stock market trends and estimate the next available trading day's closing price.

Dataset Information

The project uses the TSLA.csv dataset containing historical Tesla stock market information.

The dataset includes the following columns:

Date: Trading date

Open: Opening stock price

High: Highest stock price during the trading day

Low: Lowest stock price during the trading day

Close: Closing stock price

Volume: Number of shares traded

Technologies and Libraries Used

Python

Pandas

NumPy

Scikit-learn

Matplotlib

Joblib

Linear Regression

Project Workflow

Data Loading: Import Tesla historical stock data using Pandas.

Data Exploration: Examine the dataset and check for missing values.

Data Preprocessing: Convert dates, handle missing values, and arrange records chronologically.

Feature Engineering: Create additional features such as daily returns, price body, price range, moving averages, and momentum.

Target Creation: Use the next available trading day's closing price as the target variable.

Data Splitting: Divide the dataset chronologically into training and testing sets.

Model Training: Train a Linear Regression model using historical stock features.

Model Evaluation: Evaluate predictions using RMSE, MAE, and R² score.

Visualization: Compare actual and predicted closing prices using a graph.

Feature Engineering

The project creates the following additional features:

Body: Difference between closing and opening prices relative to the opening price.

Range: Difference between high and low prices relative to the opening price.

Returns: Percentage change in closing prices.

Lagged Returns: Previous trading days' returns.

SMA 5: Five-day simple moving average.

SMA 20: Twenty-day simple moving average.

Momentum 5: Five-day price momentum.

Momentum 20: Twenty-day price momentum.

Machine Learning Algorithm

Linear Regression

Linear Regression is a supervised machine learning algorithm used for predicting continuous numerical values.

In this project, it estimates Tesla's next available trading day's closing stock price using historical prices, trading volume, and engineered features.

Model Evaluation

The model is evaluated using the following metrics:

Metric

Description

RMSE

Measures the average prediction error, giving greater weight to larger errors

MAE

Measures the average absolute prediction error

R² Score

Measures how well the model explains variation in the target values

RMSE Percentage

Expresses RMSE as a percentage of the average actual test price

The actual evaluation scores are generated when the Python script is executed.

Installation and Setup

1. Clone the Repository
   https://github.com/anjalivyassharma19-sys/TESLA-Stock-Prediction

2. Navigate to the Project Folder

cd Tesla-Stock-Price-Prediction

3. Install Required Libraries

pip install -r requirements.txt

4. Run the Python Script

python tesla_stock_prediction.py

Make sure TSLA.csv is available in the project folder before running the script.

Project Files

tesla_stock_prediction.py – Python script containing the machine learning implementation.

TSLA.csv – Historical Tesla stock market dataset.

requirements.txt – Required Python libraries.

.gitignore – Specifies files Git should ignore.

README.md – Project documentation.

Output Files

After running the Python script, the following files will be generated:

tesla_stock_model.joblib – Saved Linear Regression model.

tesla_stock_prediction.png – Graph comparing actual and predicted stock prices.

Conclusion

This project demonstrates the application of supervised machine learning for stock price prediction. By using historical Tesla stock data and feature engineering techniques, the Linear Regression model attempts to estimate the next available trading day's closing price.

It also demonstrates the importance of chronological data splitting when working with time-series datasets.

Disclaimer

This project is developed for educational and learning purposes only. Stock market predictions are uncertain and should not be considered financial advice or a guarantee of future stock performance.
