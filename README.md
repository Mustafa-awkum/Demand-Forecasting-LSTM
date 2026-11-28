# Demand Forecasting with LSTM — PyTorch

> **For Swedish Companies:** Predict next 30 days demand from last 30 days sales, so stock never runs out and waste is reduced.

## Business Impact
- **Retail / E-commerce (H&M, IKEA, ICA):** Know how much stock to order next month.
- **Logistics / Energy (Volvo, Vattenfall):** Plan deliveries and production in advance.
- **Result:** Company can reduce overstock and stock-outs by forecasting demand early.

## What This Project Does
- Input: Last 30 days daily sales
- Output: Next 30 days forecasted demand
- Model: LSTM — 2 layers, 64 hidden units, PyTorch
- Data: 2 years daily sales with weekly seasonality (weekend peaks)

## Results
- Model learns weekly pattern — weekend demand higher than weekdays
- Forecast follows true demand closely on test set
- Graphs: Forecast vs True, Weekly Pattern, Error Distribution, Regression

## Tech Stack
Python • PyTorch • NumPy • Matplotlib • Pandas

## How to Run
```bash
pip install -r requirements.txt
python demand_forecasting_lstm.py
python demand_forecasting_colorful.py
```

## Files
- `demand_forecasting_lstm.py` — Main LSTM model
- `demand_forecasting_colorful.py` — 5 colorful graphs for presentation
- `requirements.txt`

## Author
**Mustafa Kamal** — MPhil Applied Mathematics, Abdul Wali Khan University Mardan
[GitHub](https://github.com/Mustafa-awkum) | [LinkedIn](https://www.linkedin.com/in/mustafa-kamal-8b5a7124a/) | mustafa113226@gmail.com
