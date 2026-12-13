# Applied Math Portfolio — Erinda Simakaj

[![Tests](https://github.com/Erinda27/applied-math-portfolio/actions/workflows/tests.yml/badge.svg)](https://github.com/Erinda27/applied-math-portfolio/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

To see the website, run it on your computer (instructions under [The website](#the-website)).

Hi, I'm Erinda. I studied Computer Mathematical Engineering at the University of Tirana (BSc and MSc), and more recently did an MSc in AI for Business at The University of Law in London.

This repo has my portfolio site and four applied-maths projects in Python. My rule for each one: the code has to reproduce what the theory predicts, and when it doesn't, I find out why. Two of the most useful results here came from catching my own mistakes. They are written up in the time-series project.

![Portfolio preview](assets/og-image.png)

## Projects

| Project | The question | Main result |
|---|---|---|
| [Heat equation](projects/heat-equation) | Does von Neumann analysis predict *how fast* an unstable scheme fails, and where does Crank–Nicolson break down? | Measured blow-up rate 1.3963 vs predicted 1.3963. On step data, Rannacher start-up cuts the Crank–Nicolson error 68× |
| [ODE integrators](projects/ode-integrators) | Accuracy or structure: which matters over long runs? | Verlet conserves a shadow energy to within $10^{-14}$. On Lotka–Volterra, RK4 wins until $t \approx 7{,}500$, then Verlet does |
| [Time series](projects/time-series-forecasting) | Can the forecast's uncertainty be trusted? | 95% intervals cover 94.6% of outcomes over 500 simulated series. Forecast error 30% below the seasonal-naive baseline |
| [Parallel neural network](projects/parallel-neural-network) | Is each piece of a hand-written, data-parallel network provably correct? | Backprop matches finite differences to $10^{-11}$. Weighted shard averaging is exact; the naive mean is off by $10^{-3}$ |

<p align="center">
  <img src="projects/heat-equation/heat_results.png" width="100%" alt="Heat equation results">
</p>

### Run the projects and tests

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r projects/requirements.txt
pytest projects/tests -q            # 13 tests, about 2 seconds
cd projects/heat-equation && python heat.py
```

The tests check each claim above against the theory (orders of convergence, the von Neumann growth rate, the shadow energy, interval coverage, the gradient check). They run automatically on every push.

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
