# Data-Parallel Neural Network from Scratch

**Course:** Parallel Programming and Neural Networks (MSc, grade 9/10)

This builds on my MSc course in Parallel Programming and Neural Networks. It's a small network (2–64–64–1) in NumPy only, with the backpropagation written out by hand, no PyTorch. At each step I split the batch between worker processes. Each one computes the gradient $\nabla L$ on its part, then I average them and update $w \leftarrow w - \eta \nabla L(w)$.

## Results (two-spirals classification, 3,000 points)
| Workers | Accuracy | Time |
|---|---|---|
| 1 | 98.6% | 14.7 s |
| 2 | 98.7% | 13.7 s |
| 4 | 98.6% | 15.8 s |

The accuracy doesn't change with the number of workers, which is what should happen: the averaged gradient is the same as the full one. The speed was the honest surprise. On my machine at the time, more workers didn't help, because sending data between processes cost more than the small matrix sums saved. Parallelism pays off on bigger models, not on a toy one. Your timings will depend on your computer.

![results](mlp_results.png)

## Run
```bash
pip install numpy matplotlib
python mlp_parallel.py
```
