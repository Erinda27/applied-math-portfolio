# Seasonal Time-Series Forecasting from First Principles

**Courses:** Time Series and Applications · Statistics and Random Processes (MSc) · Data Analysis and Regression · Introduction to Econometrics (BSc)

I build a seasonal autoregressive forecast with plain linear algebra, no forecasting library. Then I test whether its uncertainty statements can be trusted. The data are simulated from a known model, so every estimate can be checked against the truth.

![results](forecast_results.png)

## Model

The series is $y_t = s_t + x_t$: a monthly pattern $s_t$ plus an AR(2) process $x_t = 0.6\,x_{t-1} - 0.3\,x_{t-2} + \varepsilon_t$. Substituting gives

$$y_t = \phi_1 y_{t-1} + \phi_2 y_{t-2} + m_t + \varepsilon_t, \qquad m_t = s_t - \phi_1 s_{t-1} - \phi_2 s_{t-2},$$

and $m_t$ is again periodic. So a single OLS regression of $y_t$ on two lags and twelve monthly dummies estimates everything at once.

## Results on one series (276 months to fit, 24 held out)

- **Order:** BIC chooses $p = 2$, the true order.
- **Coefficients:** $\hat\phi_1 = 0.679$ (95% CI 0.567 to 0.790) and $\hat\phi_2 = -0.403$ (95% CI −0.515 to −0.291). Both intervals contain the true values.
- **Residuals:** Ljung–Box $Q(12) = 8.04$, p = 0.63, with degrees of freedom reduced by the two fitted AR terms. No leftover autocorrelation.
- **Forecast:** test RMSE 1.38, against 1.97 for a seasonal-naive forecast (repeat last year), so 30% lower. 21 of the 24 held-out points (88%) fall inside the 95% prediction interval.

The prediction intervals come from the MA(∞) form of the model: the $h$-step forecast variance is $\sigma^2 \sum_{j<h}\psi_j^2$, where the $\psi_j$ follow the AR recursion.

## Do the uncertainty statements hold? A Monte Carlo check

One series can't tell you whether a 95% interval really covers 95% of the time, so I simulated 500 independent series and refitted everything on each one.

| | Result |
|---|---|
| Mean $\hat\phi$ (truth 0.6, −0.3) | 0.594, −0.300 |
| Coverage of the 95% prediction interval | 94.6% overall; 95.2% at $h = 1$, 94.4% at $h = 24$ |

The intervals are well calibrated at every horizon (right panel). The small shortfall in $\hat\phi_1$ is the known downward bias of least squares in autoregressions, of order $1/n$.

## Two things I corrected along the way

1. **The baseline.** An earlier version built the seasonal-naive forecast with `np.repeat` where it needed `np.tile`. That repeated each month twice instead of repeating the year, which made the baseline look worse than it is (RMSE 3.45 instead of 1.97). There is now a test for it.
2. **A wrong explanation.** On a single series, the estimates from "subtract monthly means, then fit an AR" sat noticeably off the truth, and I had blamed the deseasonalising step. The Monte Carlo says otherwise: over 500 series that shortcut and the joint regression give the same mean estimates (0.594, −0.300). The gap on one series was sampling noise, and the confidence interval already covered it (middle panel).

## Run

```bash
pip install -r ../requirements.txt
python forecast.py
```

It runs in about two seconds, including the Monte Carlo.
