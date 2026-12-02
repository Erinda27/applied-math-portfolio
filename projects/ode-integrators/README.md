# ODE Integrators: Accuracy and Long-Time Behaviour

**Courses:** Numerical Integration of ODEs and Models for Applications (MSc) · Integration Methods for Differential Equations (BSc)

Three ways to step an ODE forward in time: Euler, Runge–Kutta 4 and Verlet. I wanted to see two things for myself: whether the errors really shrink at the rates in the textbook, and what happens when you run for a long time.

## Results
- **Convergence** on $x'' = -x$: Euler comes out at order 1.01 and RK4 at 4.0, as expected.
- **Long-time energy** to $t = 200$: RK4 is more accurate step by step, but its energy slowly drifts away. Verlet wobbles a little and never drifts.
- **Application:** the Lotka–Volterra predator–prey model, $\dot x = ax - bxy$, $\dot y = cxy - dy$, solved with RK4. You get the familiar cycles where the predators peak just after the prey.

![results](ode_results.png)

## Run
```bash
pip install numpy matplotlib
python integrators.py
```
