"""Seasonal AR(p) forecasting from first principles.

Course link: Time Series and Applications; Statistics and Random Processes (MSc);
Data Analysis and Regression; Introduction to Econometrics (BSc).

Model. If y_t = s_t + x_t with s_t periodic (period 12) and x_t an AR(p) process,
then y_t = sum_k phi_k y_{t-k} + m_t + e_t, where m_t = s_t - sum_k phi_k s_{t-k}
is again periodic. So one OLS regression of y_t on 12 monthly dummies and p lags
estimates everything at once and is consistent. A common shortcut is to subtract
monthly means first and then fit the AR; the Monte Carlo below checks whether
that shortcut costs anything at this sample size (it does not).

What the script does:
  * BIC order selection, OLS standard errors and 95% confidence intervals.
  * Ljung-Box test on the residuals.
  * 24-step forecasts with prediction intervals from the MA(inf) weights.
  * Monte Carlo (500 series): bias of joint vs two-step fitting, and the
    empirical coverage of the 95% prediction intervals.
Data are simulated from a known model so every claim can be checked against
the truth. Swap in a real series through load_series().
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

PERIOD, H = 12, 24
PHI_TRUE = np.array([0.6, -0.3])


def load_series(rng, n=300):
    e = rng.normal(0, 1, n + 100)
    x = np.zeros(n + 100)
    for t in range(2, n + 100):
        x[t] = PHI_TRUE[0] * x[t - 1] + PHI_TRUE[1] * x[t - 2] + e[t]
    x = x[100:]                                # drop burn-in
    return x + 3 * np.sin(2 * np.pi * np.arange(n) / PERIOD)


def design(y, p):
    n = len(y)
    months = np.arange(p, n) % PERIOD
    dummies = (months[:, None] == np.arange(PERIOD)).astype(float)
    lags = np.column_stack([y[p - k - 1:n - k - 1] for k in range(p)])
    return np.hstack([lags, dummies]), y[p:]


def fit_joint(y, p):
    """OLS of y_t on p lags and 12 monthly dummies. Returns phi, seasonal
    intercepts, standard errors of phi, residuals, sigma^2 and BIC."""
    X, target = design(y, p)
    beta, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ beta
    n, k = X.shape
    sigma2 = resid @ resid / (n - k)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    bic = n * np.log(resid @ resid / n) + k * np.log(n)
    return beta[:p], beta[p:], np.sqrt(np.diag(cov)[:p]), resid, sigma2, bic


def fit_two_step(y, p):
    """Shortcut: subtract monthly means, then OLS AR(p) with an intercept."""
    idx = np.arange(len(y)) % PERIOD
    z = y - np.array([y[idx == k].mean() for k in range(PERIOD)])[idx]
    X = np.column_stack([np.ones(len(z) - p)] + [z[p - k - 1:len(z) - k - 1] for k in range(p)])
    beta, *_ = np.linalg.lstsq(X, z[p:], rcond=None)
    return beta[1:]


def select_order(y, pmax=8):
    bics = {p: fit_joint(y, p)[5] for p in range(1, pmax + 1)}
    return min(bics, key=bics.get)


def ljung_box(resid, lags=12, fitted=0):
    n = len(resid); r = resid - resid.mean()
    acf = np.array([r[k:] @ r[:-k] / (r @ r) for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(acf**2 / (n - np.arange(1, lags + 1)))
    return q, stats.chi2.sf(q, lags - fitted)


def psi_weights(phi, h):
    """MA(inf) weights of the AR polynomial: psi_0 = 1, psi_j = sum_k phi_k psi_{j-k}."""
    psi = np.zeros(h); psi[0] = 1
    for j in range(1, h):
        psi[j] = sum(phi[k] * psi[j - k - 1] for k in range(min(len(phi), j)))
    return psi


def forecast(y, phi, season, sigma2, h=H, level=0.95):
    """Recursive point forecasts and Gaussian prediction intervals."""
    p = len(phi); hist = list(y); n = len(y); preds = []
    for i in range(h):
        nxt = season[(n + i) % PERIOD] + sum(phi[k] * hist[-k - 1] for k in range(p))
        hist.append(nxt); preds.append(nxt)
    se = np.sqrt(sigma2 * np.cumsum(psi_weights(phi, h) ** 2))
    z = stats.norm.ppf(0.5 + level / 2)
    preds = np.array(preds)
    return preds, preds - z * se, preds + z * se


def seasonal_naive(train, h=H):
    """Repeat the last observed year."""
    return np.tile(train[-PERIOD:], h // PERIOD + 1)[:h]


def monte_carlo(reps=500, seed=1):
    rng = np.random.default_rng(seed)
    joint, two, covered = [], [], []
    for _ in range(reps):
        y = load_series(rng)
        train, test = y[:-H], y[-H:]
        phi, season, _, _, s2, _ = fit_joint(train, 2)
        joint.append(phi); two.append(fit_two_step(train, 2))
        _, lo, hi = forecast(train, phi, season, s2)
        covered.append((test >= lo) & (test <= hi))
    return np.array(joint), np.array(two), np.array(covered)


def main():
    rng = np.random.default_rng(42)
    y = load_series(rng)
    train, test = y[:-H], y[-H:]

    p = select_order(train)
    phi, season, se, resid, sigma2, _ = fit_joint(train, p)
    print(f"BIC-selected order: p = {p}")
    for k in range(p):
        print(f"  phi_{k + 1} = {phi[k]:+.3f}  (s.e. {se[k]:.3f}, 95% CI "
              f"[{phi[k] - 1.96 * se[k]:+.3f}, {phi[k] + 1.96 * se[k]:+.3f}])  true {PHI_TRUE[k]:+.1f}")
    print(f"  two-step estimate for comparison: {np.round(fit_two_step(train, p), 3)}")
    q, pval = ljung_box(resid, fitted=p)
    print(f"Ljung-Box Q(12) = {q:.2f}, p-value = {pval:.3f}")

    preds, lo, hi = forecast(train, phi, season, sigma2)
    rmse = np.sqrt(np.mean((preds - test) ** 2))
    rmse_naive = np.sqrt(np.mean((seasonal_naive(train) - test) ** 2))
    inside = np.mean((test >= lo) & (test <= hi))
    print(f"24-step test RMSE: {rmse:.3f}  vs seasonal naive {rmse_naive:.3f}  "
          f"({100 * (1 - rmse / rmse_naive):.0f}% lower); {100 * inside:.0f}% of points inside the 95% interval")

    joint, two, covered = monte_carlo()
    print("Monte Carlo, 500 simulated series:")
    print(f"  mean phi, joint OLS: {np.round(joint.mean(0), 3)}   two-step: {np.round(two.mean(0), 3)}   true {PHI_TRUE}")
    print(f"  95% interval coverage: {100 * covered.mean():.1f}% overall, "
          f"{100 * covered[:, 0].mean():.1f}% at h=1, {100 * covered[:, -1].mean():.1f}% at h=24")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [2, 1, 1]})
    t = np.arange(len(y)); tf = t[-H:]
    ax[0].plot(t[-96:], y[-96:], "k", lw=1, label="series")
    ax[0].fill_between(tf, lo, hi, color="tab:red", alpha=0.2, label="95% prediction interval")
    ax[0].plot(tf, preds, "r--", label=f"AR({p}) + seasonal forecast")
    ax[0].plot(tf, seasonal_naive(train), ":", color="grey", label="seasonal naive")
    ax[0].axvline(len(train) - 0.5, color="grey", lw=0.8); ax[0].legend(fontsize=8)
    ax[0].set_title(f"24-step forecast (RMSE {rmse:.2f} vs {rmse_naive:.2f})")
    for k, col in ((0, "tab:blue"), (1, "tab:orange")):
        ax[1].hist(joint[:, k], bins=30, alpha=0.6, color=col, label=f"joint $\\hat\\phi_{k + 1}$")
        ax[1].hist(two[:, k], bins=30, alpha=0.6, color=col, histtype="step", lw=1.5,
                   label=f"two-step $\\hat\\phi_{k + 1}$")
        ax[1].axvline(PHI_TRUE[k], color="k", ls="--", lw=1)
    ax[1].set_title("Joint vs two-step estimates (500 series)"); ax[1].legend(fontsize=7)
    ax[2].plot(np.arange(1, H + 1), 100 * covered.mean(0), "o-", ms=3)
    ax[2].axhline(95, color="k", ls="--", lw=1); ax[2].set_ylim(85, 100)
    ax[2].set_xlabel("horizon h"); ax[2].set_ylabel("coverage (%)")
    ax[2].set_title("95% interval coverage by horizon")
    fig.tight_layout(); fig.savefig("forecast_results.png", dpi=120)


if __name__ == "__main__":
    main()
