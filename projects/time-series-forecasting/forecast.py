"""AR(p) forecasting from first principles: least-squares fitting, BIC order
selection, residual diagnostics (Ljung-Box) and out-of-sample evaluation.

Course link: Time Series and Applications; Statistics and Random Processes (MSc);
Data Analysis and Regression; Introduction to Econometrics (BSc).
Data: a synthetic seasonal series with a known AR(2) structure, so the method
can be checked against the truth. Swap in a real CSV via load_series().
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(42)


def load_series(n=300):
    e = rng.normal(0, 1, n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.6 * y[t - 1] - 0.3 * y[t - 2] + e[t]
    return y + 3 * np.sin(2 * np.pi * np.arange(n) / 12)


def deseasonalise(y, period=12):
    idx = np.arange(len(y)) % period
    means = np.array([y[idx == k].mean() for k in range(period)])
    return y - means[idx], means


def fit_ar(y, p):
    X = np.column_stack([np.ones(len(y) - p)] + [y[p - k - 1:len(y) - k - 1] for k in range(p)])
    beta, *_ = np.linalg.lstsq(X, y[p:], rcond=None)
    resid = y[p:] - X @ beta
    sigma2 = resid @ resid / len(resid)
    aic = len(resid) * np.log(sigma2) + np.log(len(resid)) * (p + 1)  # BIC penalty
    return beta, resid, aic


def ljung_box(resid, lags=10):
    n = len(resid); r = resid - resid.mean()
    acf = np.array([r[k:] @ r[:-k] / (r @ r) for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(acf**2 / (n - np.arange(1, lags + 1)))
    return q, 1 - stats.chi2.cdf(q, lags)


def main():
    y = load_series()
    train, test = y[:-24], y[-24:]
    z, season = deseasonalise(train)
    crit = {p: fit_ar(z, p)[2] for p in range(1, 9)}
    p = min(crit, key=crit.get)
    beta, resid, _ = fit_ar(z, p)
    q, pval = ljung_box(resid)
    print(f"BIC-selected order p={p}; coefficients={np.round(beta[1:], 3)} (true: 0.6, -0.3)")
    print(f"Ljung-Box Q={q:.2f}, p-value={pval:.3f} (large p => residuals look like white noise)")

    hist = list(z); preds = []
    for h in range(len(test)):
        nxt = beta[0] + sum(beta[k + 1] * hist[-k - 1] for k in range(p))
        hist.append(nxt); preds.append(nxt + season[(len(train) + h) % 12])
    preds = np.array(preds)
    rmse = np.sqrt(np.mean((preds - test) ** 2))
    naive = np.sqrt(np.mean((train[-12:].repeat(2)[:24] - test) ** 2))
    print(f"Test RMSE: {rmse:.3f}  vs seasonal-naive RMSE: {naive:.3f}")

    plt.figure(figsize=(10, 4))
    plt.plot(range(len(y)), y, lw=1, label="series")
    plt.plot(range(len(train), len(y)), preds, "r--", label=f"AR({p}) + seasonal forecast")
    plt.axvline(len(train), color="grey", ls=":"); plt.legend(); plt.title("24-step forecast")
    plt.tight_layout(); plt.savefig("forecast_results.png", dpi=120)


if __name__ == "__main__":
    main()
