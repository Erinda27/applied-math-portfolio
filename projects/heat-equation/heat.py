"""Finite-difference solvers for the 1D heat equation u_t = alpha * u_xx on [0, 1].

Course link: Numerical Methods for PDEs; Numerical Analysis and MATLAB (MSc, University of Tirana).
Compares the explicit (FTCS) scheme with Crank-Nicolson against the exact solution
u(x, t) = exp(-alpha * pi^2 * t) * sin(pi * x), and measures convergence order.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHA, T_END = 1.0, 0.1


def fmt(errs):
    """Format a list of errors for printing."""
    return ", ".join(f"{e:.2e}" for e in errs)


def exact(x, t):
    return np.exp(-ALPHA * np.pi**2 * t) * np.sin(np.pi * x)


def explicit(nx, dt):
    x = np.linspace(0, 1, nx + 1); dx = x[1] - x[0]
    r = ALPHA * dt / dx**2
    u = np.sin(np.pi * x)
    for _ in range(int(round(T_END / dt))):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
    return x, u, r


def crank_nicolson(nx, dt):
    x = np.linspace(0, 1, nx + 1); dx = x[1] - x[0]
    r = ALPHA * dt / dx**2
    m = nx - 1
    A = np.diag((1 + r) * np.ones(m)) + np.diag(-r / 2 * np.ones(m - 1), 1) + np.diag(-r / 2 * np.ones(m - 1), -1)
    B = np.diag((1 - r) * np.ones(m)) + np.diag(r / 2 * np.ones(m - 1), 1) + np.diag(r / 2 * np.ones(m - 1), -1)
    u = np.sin(np.pi * x)
    for _ in range(int(round(T_END / dt))):
        u[1:-1] = np.linalg.solve(A, B @ u[1:-1])
    return x, u


def main():
    sizes = [10, 20, 40, 80]
    err_ex, err_cn = [], []
    for nx in sizes:
        dx = 1 / nx
        x, u, _ = explicit(nx, 0.4 * dx**2)          # r = 0.4, stable
        err_ex.append(np.max(np.abs(u - exact(x, T_END))))
        x, u = crank_nicolson(nx, dx)                # dt = dx, unconditionally stable
        err_cn.append(np.max(np.abs(u - exact(x, T_END))))
    order = lambda e: np.log2(e[-2] / e[-1])
    print(f"Explicit max error: {fmt(err_ex)}  observed order in dx: {order(err_ex):.2f}")
    print(f"Crank-Nicolson max error: {fmt(err_cn)}  observed order: {order(err_cn):.2f}")

    x, u_bad, r = explicit(40, 0.6 / 40**2)            # r = 0.6 > 1/2 -> unstable
    print(f"Explicit with r={r:.2f}: max |u| = {np.max(np.abs(u_bad)):.2e} (instability)")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].loglog([1 / n for n in sizes], err_ex, "o-", label="Explicit (r=0.4)")
    ax[0].loglog([1 / n for n in sizes], err_cn, "s-", label="Crank-Nicolson (dt=dx)")
    ax[0].set_xlabel("dx"); ax[0].set_ylabel("max error"); ax[0].legend(); ax[0].set_title("Convergence")
    xs = np.linspace(0, 1, 200)
    x, u = crank_nicolson(40, 1 / 40)
    ax[1].plot(xs, exact(xs, T_END), label="exact"); ax[1].plot(x, u, "o", ms=3, label="Crank-Nicolson")
    ax[1].set_title(f"Solution at t={T_END}"); ax[1].legend()
    fig.tight_layout(); fig.savefig("heat_results.png", dpi=120)


if __name__ == "__main__":
    main()
