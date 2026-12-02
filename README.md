# Applied Math Portfolio — Erinda Simakaj

**Live site: <https://erinda27.github.io/applied-math-portfolio/>**

I hold a BSc and an MSc in Computer Mathematical Engineering (University of Tirana) and an MSc in Artificial Intelligence for Business (The University of Law Business School, London). This repository has my portfolio website and four runnable applied-mathematics projects. Each one checks its numerical results against theory.

![Portfolio preview](assets/og-image.png)

## Projects

| Project | What it shows | Key result |
|---|---|---|
| [Heat equation](projects/heat-equation) | Explicit (FTCS) and Crank–Nicolson finite differences for $u_t=\alpha u_{xx}$ | Both are second-order. FTCS blows up when $r>\tfrac12$, as von Neumann analysis predicts |
| [ODE integrators](projects/ode-integrators) | Euler, RK4 and symplectic Verlet, applied to Lotka–Volterra | Observed orders 1.01 and 4.00. Verlet keeps the energy error bounded |
| [Time series forecasting](projects/time-series-forecasting) | Least-squares AR($p$), BIC order selection, Ljung–Box test | Recovers $p=2$. RMSE 1.00 against 3.45 for a seasonal-naive baseline |
| [Data-parallel neural network](projects/parallel-neural-network) | An MLP with hand-derived backprop and gradients averaged across processes | 98.6% accuracy on two spirals, the same for any number of workers |

<p align="center">
  <img src="projects/heat-equation/heat_results.png" width="49%" alt="Heat equation results">
  <img src="projects/ode-integrators/ode_results.png" width="49%" alt="ODE integrator results">
</p>

### Run the projects

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r projects/requirements.txt
cd projects/heat-equation && python heat.py
```

Each script prints its convergence or accuracy figures and saves the results plot next to itself.

## The website

The site is plain HTML, CSS and JavaScript with no build step. All its text comes from [`data/content.json`](data/content.json). The hero background integrates the Lotka–Volterra system with RK4 live in the browser ([`js/hero-field.js`](js/hero-field.js)). Inline maths is rendered with KaTeX. The site has light and dark themes and also prints as a clean CV.

To preview it locally:

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

Every push to `main` deploys to GitHub Pages through [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

## Contact

- Email: erindasimaku@gmail.com
- LinkedIn: [erinda-simakaj](https://www.linkedin.com/in/erinda-simakaj-69801654)
