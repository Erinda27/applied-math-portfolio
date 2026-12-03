# ODE Integrators: Accuracy Versus Long-Time Structure

**Courses:** Numerical Integration of ODEs and Models for Applications (MSc) · Integration Methods for Differential Equations (BSc)

A method's order tells you how fast the error shrinks over a short time. It says nothing about what happens over a very long run. This project measures both, and shows that the better method depends on the time horizon.

![results](ode_results.png)

## 1. Order of accuracy

On $x'' = -x$ over $[0, 1]$, with five step sizes and a least-squares fit of the slope:

| Method | Fitted order |
|---|---|
| Explicit Euler | 1.00 |
| Runge–Kutta 4 | 4.00 |

## 2. Verlet conserves a shadow energy exactly

Velocity Verlet does not conserve the energy $H = \tfrac12(x^2 + v^2)$. For the harmonic oscillator one step is the linear map

$$\begin{pmatrix} x \\ v \end{pmatrix} \mapsto \begin{pmatrix} a & h \\ -hc & a \end{pmatrix} \begin{pmatrix} x \\ v \end{pmatrix}, \qquad a = 1 - \tfrac{h^2}{2},\; c = 1 - \tfrac{h^2}{4}.$$

Because $a^2 + h^2 c = 1$, a short calculation shows the method conserves the modified energy

$$H_h = \tfrac12\left(\left(1 - \tfrac{h^2}{4}\right)x^2 + v^2\right)$$

exactly. This is backward error analysis in its simplest form: Verlet solves a nearby Hamiltonian problem exactly instead of solving the true one approximately. It also predicts the size of the true energy error, $|H - H(0)| \le h^2/8$.

| Quantity ($h = 0.05$, $t$ up to 1000) | Result |
|---|---|
| Verlet, max error in $H$ | $3.12\times10^{-4}$ (theory $h^2/8 = 3.13\times10^{-4}$) |
| Verlet, max error in $H_h$ | $7\times10^{-15}$ (rounding level) |
| RK4, error in $H$ | grows linearly, $2.2\times10^{-9}$ per unit time |

## 3. Lotka–Volterra and the horizon question

The predator–prey model $\dot x = ax - bxy$, $\dot y = cxy - dy$ has the conserved quantity

$$H(x, y) = cx - d\ln x + by - a\ln y .$$

In log variables $p = \ln x$, $q = \ln y$ it becomes a Hamiltonian system with the separable Hamiltonian $H = (c e^p - dp) + (b e^q - aq)$. So the explicit Störmer–Verlet method applies directly, and it is symplectic.

With $h = 0.2$ up to $t = 20{,}000$:

| Method | Error in $H$ |
|---|---|
| RK4 | drifts linearly at $1.1\times10^{-6}$ per unit time; $2.2\times10^{-2}$ at the end |
| Störmer–Verlet (log variables) | bounded by $8.4\times10^{-3}$ for the whole run |

Neither method wins outright. RK4 is fourth order and starts out far more accurate, but its error keeps growing. Verlet is only second order, but its error never grows. The lines cross at $t \approx 7{,}500$ (middle panel). At $h = 0.05$ the crossover moves out to $t \approx 52{,}000$. For long simulations, such as orbits, molecular dynamics or population cycles over many periods, the structure-preserving method is the safer choice.

## Run

```bash
pip install -r ../requirements.txt
python integrators.py
```

It runs in about three seconds and prints every number above.
