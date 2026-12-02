# Data-Parallel Neural Network from Scratch

**Course:** Parallel Programming and Neural Networks (MSc, grade 9/10)

A 2–64–64–1 multilayer perceptron with tanh hidden layers and a sigmoid output, written with NumPy only. Backpropagation is derived by hand. Each training step splits the batch across worker processes, each worker computes $\nabla L$ on its shard, and the gradients are averaged before the update $w \leftarrow w - \eta \nabla L(w)$. This is synchronous data-parallel training.

## Results (two-spirals classification, 3,000 points)
| Workers | Accuracy | Time |
|---|---|---|
| 1 | 98.6% | 14.7 s |
| 2 | 98.7% | 13.7 s |
| 4 | 98.6% | 15.8 s |

Accuracy is the same for every worker count, which confirms that averaging the shard gradients gives exactly the full-batch gradient. Timings depend on the hardware. On the machine above there is no speed-up at this size because process communication costs more than the small matrix products. That is a useful practical lesson about when parallelism pays off (Amdahl's law). Larger models or batches are where it helps.

![results](mlp_results.png)

## Run
```bash
pip install numpy matplotlib
python mlp_parallel.py
```
