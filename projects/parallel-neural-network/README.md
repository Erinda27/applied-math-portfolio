# Data-Parallel Neural Network from Scratch

**Course:** Parallel Programming and Neural Networks (MSc, grade 9/10)

A 2–64–64–1 network (tanh hidden layers, sigmoid output, cross-entropy loss), written in NumPy with backpropagation derived by hand. Training is synchronous and data-parallel: at each step the data are split across worker processes, each worker computes the gradient on its shard, and the gradients are combined before the update $w \leftarrow w - \eta\nabla L(w)$. This is the same scheme used to train large models across many GPUs, at toy scale.

The aim is to show that each part is correct, not just that the final accuracy looks good.

![results](mlp_results.png)

## Correctness checks

| Check | Result |
|---|---|
| Backprop vs central finite differences, $\lVert g_{num} - g_{bp}\rVert / \lVert g_{num} + g_{bp}\rVert$ | $1.3\times10^{-11}$ |
| Serial vs 4-worker training, max weight difference after 200 epochs | $9\times10^{-13}$ |
| Test accuracy on 1,000 new points (not used in training) | 98.6% (training 98.5%) |

## Combining shard gradients correctly

For the mean loss $L = \frac1n\sum_i \ell_i$, a worker holding $n_k$ points computes $g_k = \frac{1}{n_k}\sum_{i\in k}\nabla\ell_i$. The full gradient is therefore the **weighted** average

$$\nabla L = \sum_k \frac{n_k}{n}\, g_k ,$$

not the plain mean of the $g_k$. The two agree only when every shard is the same size, which is easy to miss because equal splits hide the error. With deliberately unequal shards (700, 400 and 1,900 points):

| Combination | Error vs full-batch gradient |
|---|---|
| Weighted by $n_k/n$ | $7.6\times10^{-17}$ |
| Plain mean | $1.4\times10^{-3}$ |

## Scaling

Timings are the fastest of 7 runs of 300 epochs for each worker count. On a laptop, background work only ever adds time, so the minimum is the most reliable estimate.

| Workers | Time per 300 epochs | Speed-up |
|---|---|---|
| 1 | 1.24 s | 1.00× |
| 2 | 0.84 s | 1.47× |
| 4 | 0.57 s | 2.17× |
| 8 | 0.94 s | 1.32× |

Two effects keep this well below the ideal line:

1. **Communication.** Every step the network's weights go out to each worker and the gradients come back. With only about 4,400 weights and 3,000 points the matrix products are cheap, so the transfer cost is a large share of each step.
2. **Stragglers.** The machine has 4 performance cores and 4 efficiency cores. A synchronous step waits for the slowest worker. With 8 workers some of them run on efficiency cores, and those set the pace, which is why 8 workers is slower than 4.

Across several runs the 4-worker speed-up ranged from 1.7× to 2.2×, depending on what else the machine was doing. The correctness numbers above were identical in every run.

## Run

```bash
pip install -r ../requirements.txt
python mlp_parallel.py
```

It takes about a minute. Your timings will differ with your hardware.
