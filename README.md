# Demand Forecasting with LSTM - PyTorch

**Business Problem:** How much demand / sales will there be in next 30 days?
PostNord needs to know parcels, Fortum needs electricity demand, Aira needs heat pumps. If company knows demand early, it can plan stock, staff, delivery.

**Method:** LSTM in PyTorch - Use last 30 days -> Predict next day -> Feed back -> Forecast next 30 days.
Same time-series thinking as GAPF model (W(t), X(t) over time), now applied to business data.

**Data:** 2 years daily sales (730 days) - Weekly seasonality + Yearly trend + Noise

**Model:** LSTM 2 layers, 64 hidden, Adam, MSE Loss

## How to run
```
pip install -r requirements.txt
python Demand-Forecasting-Colorful.py
```

## Results

### Next 30 Days Forecast - The Main Graph
[Next30](forecast_3_next30.png)

### True vs Predicted
[TrueVsPred](forecast_2_true_vs_pred.png)

### Weekly Seasonality - Weekend Higher
[Weekly](forecast_4_weekly.png)

### Training Loss
[Loss](forecast_1_loss.png)

### Error + Regression
[ErrorRegression](forecast_5_error_regression.png)
