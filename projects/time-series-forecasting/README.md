# Time Series Forecasting from First Principles

**Courses:** Time Series and Applications · Statistics and Random Processes (MSc) · Data Analysis and Regression · Introduction to Econometrics (BSc)

An AR($p$) model is fitted by least squares, $y_t = c + \sum_{k=1}^{p}\phi_k y_{t-k} + \varepsilon_t$, after removing a period-12 seasonal mean. The order is chosen by BIC and the residuals are checked with the Ljung–Box test. The model is then evaluated on a 24-step held-out forecast.

## Results (synthetic series with a known AR(2) structure)
- BIC recovers the true order, $p = 2$.
- Ljung–Box p-value of 0.56, so there is no remaining autocorrelation in the residuals.
- Test RMSE is **1.00**, against **3.45** for a seasonal-naive baseline.
- The fitted coefficients (0.74, −0.44) differ from the true values (0.6, −0.3) because removing the seasonal component adds bias. Fitting both at once with SARIMA is the natural next step.

![results](forecast_results.png)

## Run
```bash
pip install numpy scipy matplotlib
python forecast.py
```
