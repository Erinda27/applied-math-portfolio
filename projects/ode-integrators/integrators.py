"""Numerical integration of ODEs: Euler, RK4 and symplectic (velocity Verlet)
methods compared on the harmonic oscillator and the Lotka-Volterra
predator-prey model. Shows convergence order and long-time energy behaviour.

Course link: Numerical Integration of ODEs and Models for Applications (MSc, 7/10);
Integration Methods for Differential Equations (BSc).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
    """Velocity Verlet for x'' = -x (symplectic: energy error stays bounded)."""
    y = np.zeros((len(t), 2)); y[0] = y0; h = t[1] - t[0]
    for i in range(len(t) - 1):
        x, v = y[i]
        v_half = v - h / 2 * x
        x_new = x + h * v_half
        y[i + 1] = x_new, v_half - h / 2 * x_new
    return y


osc = lambda t, y: np.array([y[1], -y[0]])
lotka = lambda t, y: np.array([1.0 * y[0] - 0.1 * y[0] * y[1], 0.075 * y[0] * y[1] - 1.5 * y[1]])


def main():
    for name, method in (("Euler", euler), ("RK4", rk4)):
        errs = []
        for n in (10, 20, 40):
            t = np.linspace(0, 1, n + 1)
            y = method(osc, [1.0, 0.0], t)[-1]
            errs.append(np.linalg.norm(y - [np.cos(1), -np.sin(1)]))
        print(f"{name}: errors {", ".join(f"{e:.2e}" for e in errs)}  observed order {np.log2(errs[1] / errs[2]):.2f}")

    t = np.linspace(0, 200, 4001)
    energy = lambda y: 0.5 * (y[:, 0] ** 2 + y[:, 1] ** 2)
    e_rk4 = energy(rk4(osc, [1.0, 0.0], t)); e_ver = energy(verlet([1.0, 0.0], t))
    print(f"Energy drift after t=200: RK4 {abs(e_rk4[-1] - 0.5):.2e}, Verlet max error {np.max(abs(e_ver - 0.5)):.2e}")

    tl = np.linspace(0, 30, 3001)
    pop = rk4(lotka, [10.0, 5.0], tl)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(t, e_rk4 - 0.5, label="RK4"); ax[0].plot(t, e_ver - 0.5, label="Verlet")
    ax[0].set_title("Energy error, harmonic oscillator"); ax[0].legend()
    ax[1].plot(tl, pop[:, 0], label="prey"); ax[1].plot(tl, pop[:, 1], label="predators")
    ax[1].set_title("Lotka-Volterra (RK4)"); ax[1].legend()
    fig.tight_layout(); fig.savefig("ode_results.png", dpi=120)


if __name__ == "__main__":
    main()
