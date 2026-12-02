# Heat Equation: Explicit vs Crank–Nicolson

**Courses:** Numerical Methods for PDEs · Numerical Analysis and MATLAB (MSc, University of Tirana, 2012–2014) · Methods of Numerical Analysis (BSc)

The heat equation $u_t = \alpha u_{xx}$ on $[0,1]$, with the ends held at zero and $u(x,0)=\sin(\pi x)$. I picked this setup because the exact answer is known, $u = e^{-\alpha\pi^2 t}\sin(\pi x)$, so I can measure exactly how wrong each method is.

The result I like best is the last row: nudge $r$ from 0.4 to 0.6 and the explicit method goes from accurate to completely useless.

## Results
| Scheme | Observed order | Note |
|---|---|---|
| Explicit (FTCS), $r=0.4$ | 2.00 in $\Delta x$ | stable only if $r=\alpha\Delta t/\Delta x^2 \le 1/2$ |
| Crank–Nicolson, $\Delta t=\Delta x$ | 2.01 | unconditionally stable |
| Explicit, $r=0.6$ | — | blows up to about $10^{21}$, just as the von Neumann bound says |

![results](heat_results.png)

## Run
```bash
pip install numpy matplotlib
python heat.py
```
