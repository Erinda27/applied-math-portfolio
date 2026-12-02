# Time Series Forecasting from First Principles

**Courses:** Time Series and Applications · Statistics and Random Processes (MSc) · Data Analysis and Regression · Introduction to Econometrics (BSc)

I wanted to build a forecast without a library doing the work for me. I take out the monthly seasonal pattern, fit $y_t = c + \sum_{k=1}^{p}\phi_k y_{t-k} + \varepsilon_t$ by least squares, let BIC choose $p$, and check the leftovers with the Ljung–Box test. Then I forecast 24 steps I kept hidden from the model.

## Results (synthetic series with a known AR(2) structure)
- BIC recovers the true order, $p = 2$.
- Ljung–Box p-value 0.56: nothing obvious left in the residuals.
- Test RMSE is **1.00**, against **3.45** for a seasonal-naive baseline.
- The coefficients came out at 0.74 and −0.44, not the true 0.6 and −0.3. Taking the seasonality out first biases them a bit. Next time I'd fit both together with SARIMA.

![results](forecast_results.png)

## Run
```bash
pip install numpy scipy matplotlib
python forecast.py
```
