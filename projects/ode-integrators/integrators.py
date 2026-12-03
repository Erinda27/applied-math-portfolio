"""Numerical integration of ODEs: accuracy and long-time structure.

Course link: Numerical Integration of ODEs and Models for Applications (MSc, 7/10);
Integration Methods for Differential Equations (BSc).

Experiments:
  1. Convergence of Euler and RK4 on x'' = -x, orders from a least-squares fit.
  2. Backward error analysis: velocity Verlet does not conserve the energy
     H = (x^2 + v^2)/2, but it conserves a nearby "shadow" energy
     H_h = ((1 - h^2/4) x^2 + v^2)/2 exactly. RK4 conserves neither, and its
     energy error grows linearly in time.
  3. Lotka-Volterra: in log variables (p, q) = (ln x, ln y) the system is
     Hamiltonian with separable H = c e^p - d p + b e^q - a q, so Stormer-Verlet
     applies explicitly. RK4 is more accurate per step but its error in H grows
     linearly in time; Verlet's error is larger but bounded. The script measures
     the drift rate and the time at which Verlet becomes the better choice.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A, B, C, D = 1.0, 0.1, 0.075, 1.5          # Lotka-Volterra parameters


def euler(f, y0, t):
    y = np.zeros((len(t), len(y0))); y[0] = y0
    for i in range(len(t) - 1):
        y[i + 1] = y[i] + (t[i + 1] - t[i]) * f(t[i], y[i])
    return y


def rk4(f, y0, t):
    y = np.zeros((len(t), len(y0))); y[0] = y0
    for i in range(len(t) - 1):
        h = t[i + 1] - t[i]
        k1 = f(t[i], y[i]); k2 = f(t[i] + h / 2, y[i] + h / 2 * k1)
        k3 = f(t[i] + h / 2, y[i] + h / 2 * k2); k4 = f(t[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def verlet(y0, t):
    """Velocity Verlet for x'' = -x."""
    y = np.zeros((len(t), 2)); y[0] = y0; h = t[1] - t[0]
    for i in range(len(t) - 1):
        x, v = y[i]
        v_half = v - h / 2 * x
        x_new = x + h * v_half
        y[i + 1] = x_new, v_half - h / 2 * x_new
    return y


def energy(y):
    return 0.5 * (y[:, 0] ** 2 + y[:, 1] ** 2)


def shadow_energy(y, h):
    """Quadratic invariant of velocity Verlet on the harmonic oscillator.
    The step matrix M = [[a, h], [-h c, a]] with a = 1 - h^2/2, c = 1 - h^2/4
    satisfies a^2 + h^2 c = 1, which makes c x^2 + v^2 exactly invariant."""
    return 0.5 * ((1 - h**2 / 4) * y[:, 0] ** 2 + y[:, 1] ** 2)


osc = lambda t, y: np.array([y[1], -y[0]])
lotka = lambda t, y: np.array([A * y[0] - B * y[0] * y[1], C * y[0] * y[1] - D * y[1]])


def lv_invariant(x, y):
    return C * x - D * np.log(x) + B * y - A * np.log(y)


def lv_verlet(x0, y0, t):
    """Stormer-Verlet in log variables: p = ln x (momentum), q = ln y (position)."""
    h = t[1] - t[0]; p, q = np.log(x0), np.log(y0)
    out = np.zeros((len(t), 2)); out[0] = x0, y0
    dV = lambda q: B * np.exp(q) - A                 # dH/dq
    dT = lambda p: C * np.exp(p) - D                 # dH/dp
    for i in range(1, len(t)):
        p -= h / 2 * dV(q); q += h * dT(p); p -= h / 2 * dV(q)
        out[i] = np.exp(p), np.exp(q)
    return out


def observed_order(h, err):
    return np.polyfit(np.log(h), np.log(err), 1)[0]


def convergence():
    ns = np.array([20, 40, 80, 160, 320]); res = {}
    for name, method in (("Euler", euler), ("RK4", rk4)):
        errs = np.array([np.linalg.norm(method(osc, [1.0, 0.0], np.linspace(0, 1, n + 1))[-1]
                                        - [np.cos(1), -np.sin(1)]) for n in ns])
        res[name] = errs
    return 1 / ns, res


def main():
    h, res = convergence()
    for name, errs in res.items():
        print(f"{name:5s} errors: {', '.join(f'{e:.2e}' for e in errs)}  order {observed_order(h, errs):.2f}")

    hstep = 0.05; t = np.arange(0, 1000 + hstep / 2, hstep)
    y_rk, y_ve = rk4(osc, [1.0, 0.0], t), verlet([1.0, 0.0], t)
    e_rk, e_ve = energy(y_rk) - 0.5, energy(y_ve) - 0.5
    s_ve = shadow_energy(y_ve, hstep) - shadow_energy(y_ve[:1], hstep)[0]
    slope = np.polyfit(t, e_rk, 1)[0]
    print(f"Harmonic oscillator, h={hstep}, t=1000:")
    print(f"  RK4 energy error grows linearly: slope {slope:.2e} per unit time, final {e_rk[-1]:.2e}")
    print(f"  Verlet energy error bounded: max {np.max(np.abs(e_ve)):.2e} (theory h^2/8 = {hstep**2 / 8:.2e})")
    print(f"  Verlet shadow energy H_h conserved to {np.max(np.abs(s_ve)):.1e} (rounding level)")

    hl = 0.2; tl = np.arange(0, 20000 + hl / 2, hl)
    lv_rk, lv_ve = rk4(lotka, [10.0, 5.0], tl), lv_verlet(10.0, 5.0, tl)
    H0 = lv_invariant(10.0, 5.0)
    d_rk = lv_invariant(lv_rk[:, 0], lv_rk[:, 1]) - H0
    d_ve = lv_invariant(lv_ve[:, 0], lv_ve[:, 1]) - H0
    drift = np.polyfit(tl, d_rk, 1)[0]; bound = np.max(np.abs(d_ve))
    print(f"Lotka-Volterra, h={hl}, t=20000:")
    print(f"  RK4 invariant error drifts at {drift:.2e} per unit time, final {abs(d_rk[-1]):.2e}")
    print(f"  Stormer-Verlet (log variables) error bounded by {bound:.2e}")
    print(f"  Verlet becomes more accurate after t = {bound / abs(drift):.0f}")

    worst = lambda e: np.maximum.accumulate(np.abs(e)) + 1e-17   # worst error so far
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].semilogy(t, worst(e_rk), label="RK4: energy")
    ax[0].semilogy(t, worst(e_ve), label="Verlet: energy")
    ax[0].semilogy(t, worst(s_ve), "k", label="Verlet: shadow energy $H_h$")
    ax[0].set_xlabel("t"); ax[0].set_ylabel("worst error so far")
    ax[0].set_title(f"Harmonic oscillator, h = {hstep}"); ax[0].legend(fontsize=8)
    ax[1].semilogy(tl, worst(d_rk), label="RK4")
    ax[1].semilogy(tl, worst(d_ve), label="Stormer-Verlet (log variables)")
    ax[1].axvline(bound / abs(drift), color="grey", ls=":", label="crossover")
    ax[1].set_xlabel("t"); ax[1].set_ylabel("worst error in H so far")
    ax[1].set_title(f"Lotka-Volterra, h = {hl}"); ax[1].legend(fontsize=8)
    ax[1].set_xticks([0, 5000, 10000, 15000, 20000])
    short = tl <= 30
    ax[2].plot(tl[short], lv_ve[short, 0], label="prey")
    ax[2].plot(tl[short], lv_ve[short, 1], label="predators")
    ax[2].set_xlabel("t"); ax[2].set_title("Lotka-Volterra cycles"); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("ode_results.png", dpi=120)


if __name__ == "__main__":
    main()
