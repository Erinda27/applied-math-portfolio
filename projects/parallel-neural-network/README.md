# Data-Parallel Neural Network from Scratch

**Course:** Parallel Programming and Neural Networks (MSc, grade 9/10)

This builds on my MSc course in Parallel Programming and Neural Networks. It's a small network (2–64–64–1) in NumPy only, with the backpropagation written out by hand, no PyTorch. At each step I split the batch between worker processes. Each one computes the gradient $\nabla L$ on its part, then I average them and update $w \leftarrow w - \eta \nabla L(w)$.

## Results (two-spirals classification, 3,000 points)
| Workers | Accuracy | Time |
|---|---|---|
| 1 | 98.6% | 12.9 s |
| 2 | 98.7% | 9.3 s |
| 4 | 98.6% | 6.6 s |

The accuracy doesn't change with the number of workers, which is what should happen: the averaged gradient is the same as the full one. With four workers, training took about half as long (12.9 s down to 6.6 s). It isn't a perfect 4× speed-up, because the processes have to send data back and forth, and that overhead matters on a network this small. Your timings will depend on your computer.

![results](mlp_results.png)

## Run
```bash
pip install numpy matplotlib
python mlp_parallel.py
```
