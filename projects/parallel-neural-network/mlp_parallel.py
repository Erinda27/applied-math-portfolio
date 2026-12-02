"""A multilayer perceptron written from scratch with NumPy, trained by
mini-batch gradient descent, with data-parallel gradient computation:
each worker computes the gradient on a shard and the results are averaged
(the same idea as synchronous data-parallel training on GPUs).

Course link: Parallel Programming and Neural Networks (MSc, grade 9/10).
"""
import time
import numpy as np
from multiprocessing import Pool
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def make_spirals(n=3000):
    t = rng.uniform(0, 3 * np.pi, n // 2)
    a = np.c_[t * np.cos(t), t * np.sin(t)]
    X = np.vstack([a, -a]) / 10 + rng.normal(0, 0.03, (n, 2))
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    return X, y


def init(sizes):
    return [(rng.normal(0, np.sqrt(2 / m), (m, n)), np.zeros(n)) for m, n in zip(sizes, sizes[1:])]


def forward(params, X):
    acts = [X]
    for i, (W, b) in enumerate(params):
        z = acts[-1] @ W + b
        acts.append(np.tanh(z) if i < len(params) - 1 else 1 / (1 + np.exp(-z)))
    return acts


def gradient(args):
    params, X, y = args
    acts = forward(params, X)
    delta = (acts[-1].ravel() - y)[:, None] / len(y)      # d(BCE)/dz for sigmoid output
    grads = []
    for i in reversed(range(len(params))):
        W, _ = params[i]
        grads.append((acts[i].T @ delta, delta.sum(0)))
        if i:
            delta = (delta @ W.T) * (1 - acts[i] ** 2)
    return grads[::-1]


def train(X, y, workers, epochs=3000, lr=0.3):
    params = init([2, 64, 64, 1])
    pool = Pool(workers) if workers > 1 else None
    start = time.perf_counter()
    for _ in range(epochs):
        shards = [(params, Xs, ys) for Xs, ys in zip(np.array_split(X, workers), np.array_split(y, workers))]
        results = pool.map(gradient, shards) if pool else [gradient(shards[0])]
        for i in range(len(params)):
            gW = np.mean([r[i][0] for r in results], 0); gb = np.mean([r[i][1] for r in results], 0)
            params[i] = (params[i][0] - lr * gW, params[i][1] - lr * gb)
    elapsed = time.perf_counter() - start
    if pool:
        pool.close()
    acc = np.mean((forward(params, X)[-1].ravel() > 0.5) == y)
    return params, acc, elapsed


def main():
    X, y = make_spirals()
    for w in (1, 2, 4):
        params, acc, t = train(X, y, w)
        print(f"workers={w}: accuracy={acc:.3f}, time={t:.1f}s")
    xx, yy = np.meshgrid(np.linspace(-1.1, 1.1, 200), np.linspace(-1.1, 1.1, 200))
    zz = forward(params, np.c_[xx.ravel(), yy.ravel()])[-1].reshape(xx.shape)
    plt.figure(figsize=(5, 5))
    plt.contourf(xx, yy, zz, levels=20, cmap="RdBu", alpha=0.6)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=2, cmap="RdBu")
    plt.title("MLP decision boundary (two spirals)"); plt.tight_layout()
    plt.savefig("mlp_results.png", dpi=120)


if __name__ == "__main__":
    main()
