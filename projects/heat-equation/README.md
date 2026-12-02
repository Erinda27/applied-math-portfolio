# Heat Equation: Explicit vs Crank–Nicolson

**Courses:** Numerical Methods for PDEs · Numerical Analysis and MATLAB (MSc, University of Tirana, 2012–2014) · Methods of Numerical Analysis (BSc)

Solves $u_t = \alpha u_{xx}$ on $[0,1]$ with $u(0,t)=u(1,t)=0$, $u(x,0)=\sin(\pi x)$, and checks the result against the exact solution $u = e^{-\alpha\pi^2 t}\sin(\pi x)$.

## Results
| Scheme | Observed order | Note |
|---|---|---|
| Explicit (FTCS), $r=0.4$ | 2.00 in $\Delta x$ | stable only if $r=\alpha\Delta t/\Delta x^2 \le 1/2$ |
| Crank–Nicolson, $\Delta t=\Delta x$ | 2.01 | unconditionally stable |
| Explicit, $r=0.6$ | — | blows up to $\sim10^{21}$, confirming the von Neumann stability bound |

![results](heat_results.png)

## Run
```bash
pip install numpy matplotlib
python heat.py
```
