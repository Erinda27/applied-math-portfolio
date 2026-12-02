# ODE Integrators: Accuracy and Long-Time Behaviour

**Courses:** Numerical Integration of ODEs and Models for Applications (MSc) · Integration Methods for Differential Equations (BSc)

Compares explicit Euler, classical Runge–Kutta 4 and velocity Verlet (a symplectic method).

## Results
- **Convergence** on $x'' = -x$: Euler is order 1.01 and RK4 is order 4.0, matching theory.
- **Long-time energy** to $t = 200$: RK4's energy error slowly drifts. Verlet's error stays bounded, as expected for a method that preserves the Hamiltonian structure.
- **Application:** the Lotka–Volterra predator–prey model, $\dot x = ax - bxy$, $\dot y = cxy - dy$, solved with RK4, shows the classic periodic population cycles.

![results](ode_results.png)

## Run
```bash
pip install numpy matplotlib
python integrators.py
```
