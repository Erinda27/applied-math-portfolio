# Heat Equation: Stability, Convergence and Rough Data

**Courses:** Numerical Methods for PDEs · Numerical Analysis and MATLAB (MSc, University of Tirana, 2012–2014) · Methods of Numerical Analysis (BSc)

I solve $u_t = \alpha u_{xx}$ on $[0,1]$ with zero boundary values, using the explicit FTCS scheme and Crank–Nicolson. Then I check three things the theory predicts: the order of accuracy, the exact rate at which FTCS blows up, and the weakness of Crank–Nicolson on non-smooth data.

![results](heat_results.png)

## 1. Convergence

With $u(x,0)=\sin(\pi x)$ the exact solution is $u = e^{-\alpha\pi^2 t}\sin(\pi x)$, so I can measure the error exactly. I use five grids ($\Delta x = 1/10$ to $1/160$) and fit the slope of $\log(\text{error})$ against $\log \Delta x$ across all five, rather than taking the ratio of the last two.

| Scheme | Time step | Fitted order |
|---|---|---|
| FTCS | $r = \alpha\Delta t/\Delta x^2 = 0.4$ | 2.00 |
| Crank–Nicolson | $\Delta t \propto \Delta x$ | 2.00 |

Crank–Nicolson is second order in both space and time, so it keeps second order even with $\Delta t \propto \Delta x$. FTCS needs $\Delta t \propto \Delta x^2$ just to stay stable.

## 2. Von Neumann stability, checked to four decimals

Putting a Fourier mode $e^{ik x_j}$ into FTCS gives the amplification factor

$$G(\theta) = 1 - 4r\sin^2(\theta/2), \qquad \theta = k\Delta x .$$

Stability needs $|G| \le 1$ for every mode, so $r \le 1/2$. At $r = 0.6$ the highest mode the grid can carry ($\theta = 39\pi/40$ for 40 cells) has $|G| = 1.3963$. I seed the run with rounding-sized noise and measure the growth per step once that mode dominates:

| | Growth per step |
|---|---|
| Von Neumann prediction | 1.3963 |
| Measured | 1.3963 |

So the theory predicts not just *that* FTCS fails but *how fast*, and the experiment confirms it.

## 3. Where Crank–Nicolson falls short

Crank–Nicolson is unconditionally stable, but its amplification factor

$$G_{CN}(\theta) = \frac{1 - 2r\sin^2(\theta/2)}{1 + 2r\sin^2(\theta/2)} \;\to\; -1 \quad (r\to\infty)$$

tends to $-1$ for the stiff, high-frequency modes. In other words it is A-stable but not L-stable: those modes flip sign every step instead of dying away. Smooth data hardly excite them, but a discontinuity does.

The test: a step, $u_0 = 1$ on $(1/4, 3/4)$, with $\Delta x = 0.01$ and only five time steps to $t = 0.05$ ($r = 100$). The reference is the exact Fourier-series solution with 4,000 terms.

| Method | Max error at $t = 0.05$ |
|---|---|
| Crank–Nicolson | 0.382 |
| Rannacher start-up | 0.0056 |

The right panel shows the spikes Crank–Nicolson leaves at the two jumps. The fix is Rannacher time-stepping: replace the first two Crank–Nicolson steps with four implicit-Euler half-steps. Implicit Euler is L-stable and damps the stiff modes, and Crank–Nicolson then keeps second-order accuracy for the rest of the run. The error drops 68×.

## Implementation notes

- Each implicit step is a tridiagonal solve, done in $O(n)$ with `scipy.linalg.solve_banded` instead of a dense $O(n^3)$ solve. A test checks that it agrees with the dense version to $10^{-13}$.
- Both implicit schemes come from one θ-method function ($\theta = 1/2$ is Crank–Nicolson, $\theta = 1$ is implicit Euler).

## Run

```bash
pip install -r ../requirements.txt
python heat.py
```

The script runs in about a second and prints every number in this README.
