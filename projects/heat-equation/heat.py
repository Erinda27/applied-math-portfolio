"""Finite-difference solvers for the 1D heat equation u_t = alpha * u_xx on [0, 1].

Course link: Numerical Methods for PDEs; Numerical Analysis and MATLAB (MSc, University of Tirana).

Three experiments:
  1. Convergence: FTCS and Crank-Nicolson against the exact solution
     u = exp(-alpha pi^2 t) sin(pi x); observed orders from a least-squares fit.
  2. Von Neumann check: the measured blow-up rate of FTCS at r = 0.6 against the
     amplification factor G(theta) = 1 - 4 r sin^2(theta / 2) of the highest grid mode.
  3. Rough data: Crank-Nicolson is A-stable but not L-stable (G -> -1 for stiff
     modes), so with a step initial condition and a large time step it leaves
     undamped oscillations. Rannacher start-up (four implicit-Euler half-steps,
     then CN) removes them while keeping second-order accuracy.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded

ALPHA, T_END = 1.0, 0.1


def exact(x, t):
    return np.exp(-ALPHA * np.pi**2 * t) * np.sin(np.pi * x)


def observed_order(h, err):
    """Slope of log(err) against log(h), fitted by least squares over all levels."""
    return np.polyfit(np.log(h), np.log(err), 1)[0]


def ftcs(u0, dx, dt, steps):
    u = u0.copy(); r = ALPHA * dt / dx**2
    for _ in range(steps):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
    return u


def theta_step(u0, dx, dt, steps, theta):
    """theta-method with Dirichlet zero boundaries: theta=1/2 is Crank-Nicolson,
    theta=1 is implicit Euler. Each step solves a tridiagonal system in O(n)."""
    u = u0.copy(); r = ALPHA * dt / dx**2; m = len(u) - 2
    ab = np.zeros((3, m))                      # banded storage of (I - theta r D2)
    ab[0, 1:] = -theta * r; ab[1, :] = 1 + 2 * theta * r; ab[2, :-1] = -theta * r
    for _ in range(steps):
        rhs = u[1:-1] + (1 - theta) * r * (u[2:] - 2 * u[1:-1] + u[:-2])
        u[1:-1] = solve_banded((1, 1), ab, rhs)
    return u


def crank_nicolson(u0, dx, dt, steps):
    return theta_step(u0, dx, dt, steps, 0.5)


def rannacher(u0, dx, dt, steps, startup=4):
    """Rannacher start-up: four implicit-Euler half-steps replace the first two
    CN steps and damp the stiff modes; CN takes over from there."""
    u = theta_step(u0, dx, dt / 2, startup, 1.0)
    return crank_nicolson(u, dx, dt, steps - startup // 2)


def step_exact(x, t, terms=4000):
    """Fourier-series solution for u0 = 1 on (1/4, 3/4), 0 elsewhere."""
    k = np.arange(1, terms + 1)[:, None]
    b = 2 / (k * np.pi) * (np.cos(k * np.pi / 4) - np.cos(3 * k * np.pi / 4))
    return np.sum(b * np.exp(-ALPHA * (k * np.pi) ** 2 * t) * np.sin(k * np.pi * x), axis=0)


def convergence():
    sizes = np.array([10, 20, 40, 80, 160])
    err_ex, err_cn = [], []
    for nx in sizes:
        x = np.linspace(0, 1, nx + 1); dx = 1 / nx
        dt = 0.4 * dx**2
        err_ex.append(np.max(np.abs(ftcs(np.sin(np.pi * x), dx, dt, round(T_END / dt)) - exact(x, T_END))))
        dt = T_END / nx                        # dt proportional to dx
        err_cn.append(np.max(np.abs(crank_nicolson(np.sin(np.pi * x), dx, dt, nx) - exact(x, T_END))))
    return 1 / sizes, np.array(err_ex), np.array(err_cn)


def von_neumann(nx=40, r=0.6, steps=200):
    x = np.linspace(0, 1, nx + 1); dx = 1 / nx; dt = r * dx**2
    u = np.sin(np.pi * x) + 1e-14 * np.random.default_rng(0).standard_normal(nx + 1)
    u[0] = u[-1] = 0
    norms = []
    for _ in range(steps):
        u = ftcs(u, dx, dt, 1); norms.append(np.max(np.abs(u)))
    measured = norms[-1] / norms[-2]
    theta = (nx - 1) * np.pi / nx              # highest mode the grid can carry
    predicted = abs(1 - 4 * r * np.sin(theta / 2) ** 2)
    return measured, predicted, norms


def rough_data(nx=100, t_end=0.05, steps=5):
    x = np.linspace(0, 1, nx + 1); dx = 1 / nx; dt = t_end / steps
    u0 = ((x > 0.25) & (x < 0.75)).astype(float)
    ref = step_exact(x, t_end)
    u_cn = crank_nicolson(u0, dx, dt, steps)
    u_ra = rannacher(u0, dx, dt, steps)
    return x, ref, u_cn, u_ra, ALPHA * dt / dx**2


def main():
    h, err_ex, err_cn = convergence()
    print(f"FTCS (r=0.4)      errors: {', '.join(f'{e:.2e}' for e in err_ex)}  order {observed_order(h, err_ex):.2f}")
    print(f"Crank-Nicolson    errors: {', '.join(f'{e:.2e}' for e in err_cn)}  order {observed_order(h, err_cn):.2f}")

    measured, predicted, norms = von_neumann()
    print(f"FTCS r=0.6: growth per step {measured:.4f}, von Neumann prediction {predicted:.4f}")

    x, ref, u_cn, u_ra, r = rough_data()
    e_cn, e_ra = np.max(np.abs(u_cn - ref)), np.max(np.abs(u_ra - ref))
    print(f"Step data, r={r:.0f}: CN error {e_cn:.3f}, Rannacher error {e_ra:.4f} ({e_cn / e_ra:.0f}x smaller)")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].loglog(h, err_ex, "o-", label=f"FTCS, r=0.4 (slope {observed_order(h, err_ex):.2f})")
    ax[0].loglog(h, err_cn, "s-", label=f"Crank-Nicolson (slope {observed_order(h, err_cn):.2f})")
    ax[0].loglog(h, 0.5 * h**2, "k:", label="$O(\\Delta x^2)$")
    ax[0].set_xlabel("$\\Delta x$"); ax[0].set_ylabel("max error"); ax[0].legend(fontsize=8)
    ax[0].set_title("Convergence")
    th = np.linspace(0, np.pi, 300)
    for rr in (0.4, 0.5, 0.6):
        ax[1].plot(th, 1 - 4 * rr * np.sin(th / 2) ** 2, label=f"FTCS, r={rr}")
    s = np.sin(th / 2) ** 2
    ax[1].plot(th, (1 - 2 * r * s) / (1 + 2 * r * s), "k--", label=f"CN, r={r:.0f}")
    ax[1].axhspan(-1, 1, color="grey", alpha=0.12)
    ax[1].set_xlabel("$\\theta = k\\Delta x$"); ax[1].set_ylabel("$G(\\theta)$")
    ax[1].set_ylim(-1.5, 1.05); ax[1].legend(fontsize=8); ax[1].set_title("Amplification factors")
    ax[2].plot(x, ref, "k", lw=2, label="exact (Fourier series)")
    ax[2].plot(x, u_cn, "r.-", ms=3, lw=0.8, label="Crank-Nicolson")
    ax[2].plot(x, u_ra, "b.-", ms=3, lw=0.8, label="Rannacher start-up")
    ax[2].set_title(f"Step initial data, t=0.05, r={r:.0f}"); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("heat_results.png", dpi=120)


if __name__ == "__main__":
    main()
