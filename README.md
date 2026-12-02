# Applied Math Portfolio — Erinda Simakaj

To see the website, run it on your computer (instructions under [The website](#the-website)).

Hi, I'm Erinda. I studied Computer Mathematical Engineering at the University of Tirana (BSc and MSc), and more recently did an MSc in AI for Business at The University of Law in London.

This repo has my portfolio site and four small maths projects I wrote in Python. In each one I check the code against the theory, because a numerical method you haven't tested is just a guess.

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

Each script prints its numbers and saves its plot in the same folder.

## The website

Plain HTML, CSS and JavaScript, nothing to build. The text lives in [`data/content.json`](data/content.json). The moving lines at the top are the predator–prey equations, solved with RK4 as the page runs ([`js/hero-field.js`](js/hero-field.js)). There's a dark mode, and if you print the page you get something close to a CV.

To preview it locally:

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

Pushing to `main` publishes it through [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

## Contact

- Email: erindasimaku@gmail.com
- LinkedIn: [erinda-simakaj](https://www.linkedin.com/in/erinda-simakaj-69801654)
