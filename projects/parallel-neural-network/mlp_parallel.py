"""A multilayer perceptron written from scratch with NumPy, trained by full-batch
gradient descent with data-parallel gradient computation: each worker computes
the gradient on a shard and the results are combined (synchronous data
parallelism, the same idea used to train large models on many GPUs).

Course link: Parallel Programming and Neural Networks (MSc, grade 9/10).

Checks:
  * Backpropagation against central finite differences (relative error).
  * Shard gradients, weighted by shard size, reproduce the full-batch gradient
    exactly, also for unequal shards (a plain mean of shard means does not).
  * Accuracy on a held-out test set, not on the training points.
  * Serial and 4-worker training follow the same trajectory (same weights).
  * Strong scaling for p = 1, 2, 4, 8 workers. Each time is the fastest of 7
    runs: background load only ever adds time, so the minimum is the most
    reliable estimate on a shared laptop (the convention Python's timeit uses).
"""
import time
import numpy as np
from multiprocessing import Pool
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = [2, 64, 64, 1]


def make_spirals(n, rng):
    t = rng.uniform(0, 3 * np.pi, n // 2)
    a = np.c_[t * np.cos(t), t * np.sin(t)]
    X = np.vstack([a, -a]) / 10 + rng.normal(0, 0.03, (n, 2))
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    return X, y


def init(sizes, rng):
    return [(rng.normal(0, np.sqrt(2 / m), (m, n)), np.zeros(n)) for m, n in zip(sizes, sizes[1:])]


def forward(params, X):
    acts = [X]
    for i, (W, b) in enumerate(params):
        z = acts[-1] @ W + b
        acts.append(np.tanh(z) if i < len(params) - 1 else 1 / (1 + np.exp(-z)))
    return acts


def loss(params, X, y):
    """Mean binary cross-entropy."""
    p = np.clip(forward(params, X)[-1].ravel(), 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def gradient(args):
    """Backpropagation for the mean BCE loss; returns [(dW, db), ...]."""
    params, X, y = args
    acts = forward(params, X)
    delta = (acts[-1].ravel() - y)[:, None] / len(y)      # dL/dz at the sigmoid output
    grads = []
    for i in reversed(range(len(params))):
        W, _ = params[i]
        grads.append((acts[i].T @ delta, delta.sum(0)))
        if i:
            delta = (delta @ W.T) * (1 - acts[i] ** 2)
    return grads[::-1]


def combine(results, counts):
    """Exact full-batch gradient from shard gradients: weight each by n_i / n."""
    w = np.asarray(counts, float) / np.sum(counts)
    return [(sum(wi * r[i][0] for wi, r in zip(w, results)),
             sum(wi * r[i][1] for wi, r in zip(w, results))) for i in range(len(results[0]))]


def gradient_check(params, X, y, eps=1e-5, samples=60, seed=0):
    """Relative error ||num - ana|| / ||num + ana|| over randomly chosen weights,
    comparing backprop with central finite differences."""
    rng = np.random.default_rng(seed)
    analytic = gradient((params, X, y)); nums, anas = [], []
    for _ in range(samples):
        i = rng.integers(len(params)); which = rng.integers(2)
        arr = params[i][which]; idx = tuple(rng.integers(s) for s in arr.shape)
        old = arr[idx]
        arr[idx] = old + eps; lp = loss(params, X, y)
        arr[idx] = old - eps; lm = loss(params, X, y)
        arr[idx] = old
        nums.append((lp - lm) / (2 * eps)); anas.append(analytic[i][which][idx])
    nums, anas = np.array(nums), np.array(anas)
    return np.linalg.norm(nums - anas) / np.linalg.norm(nums + anas)


def shard_check(params, X, y, splits=(700, 1100)):
    """Unequal shards: weighted combination vs plain mean, against the full gradient."""
    full = gradient((params, X, y))
    shards = [(params, Xs, ys) for Xs, ys in zip(np.split(X, splits), np.split(y, splits))]
    res = [gradient(s) for s in shards]; counts = [len(s[2]) for s in shards]
    weighted = combine(res, counts); plain = combine(res, [1] * len(res))
    err = lambda g: max(np.max(np.abs(a[0] - b[0])) for a, b in zip(g, full))
    return err(weighted), err(plain)


def train(X, y, workers, epochs=3000, lr=0.3, seed=0, pool=None):
    params = init(SIZES, np.random.default_rng(seed))
    Xs, ys = np.array_split(X, workers), np.array_split(y, workers)
    counts = [len(s) for s in ys]
    start = time.perf_counter()
    for _ in range(epochs):
        shards = [(params, a, b) for a, b in zip(Xs, ys)]
        results = pool.map(gradient, shards) if workers > 1 else [gradient(shards[0])]
        g = combine(results, counts)
        params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, g)]
    return params, time.perf_counter() - start


def accuracy(params, X, y):
    return np.mean((forward(params, X)[-1].ravel() > 0.5) == y)


def main():
    rng = np.random.default_rng(0)
    X, y = make_spirals(3000, rng)
    Xt, yt = make_spirals(1000, rng)                 # independent test set

    p0 = init(SIZES, np.random.default_rng(1))
    print(f"Gradient check (backprop vs finite differences): relative error {gradient_check(p0, X[:200], y[:200]):.1e}")
    w_err, p_err = shard_check(p0, X, y)
    print(f"Unequal shards (700/400/1900): weighted combination error {w_err:.1e}, plain mean error {p_err:.1e}")

    params, t_full = train(X, y, 1)
    print(f"Full training (3000 epochs): train accuracy {accuracy(params, X, y):.3f}, "
          f"test accuracy {accuracy(params, Xt, yt):.3f}")

    # Parallel training follows the same trajectory as serial training.
    with Pool(4) as pool:
        par4, _ = train(X, y, 4, epochs=200, pool=pool)
    ser, _ = train(X, y, 1, epochs=200)
    diff = max(np.max(np.abs(a[0] - b[0])) for a, b in zip(ser, par4))
    print(f"Serial vs 4-worker weights after 200 epochs: max difference {diff:.1e}")

    # Strong scaling: fastest of 7 timed runs of 300 epochs per worker count.
    workers = [1, 2, 4, 8]; runs = {}
    for w in workers:
        pool = Pool(w) if w > 1 else None
        runs[w] = np.array([train(X, y, w, epochs=300, pool=pool)[1] for _ in range(7)])
        if pool:
            pool.close(); pool.join()
    best = {w: runs[w].min() for w in workers}
    for w in workers:
        print(f"workers={w}: best {best[w]:.2f}s per 300 epochs, speed-up {best[1] / best[w]:.2f}x")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    xx, yy = np.meshgrid(np.linspace(-1.1, 1.1, 200), np.linspace(-1.1, 1.1, 200))
    zz = forward(params, np.c_[xx.ravel(), yy.ravel()])[-1].reshape(xx.shape)
    ax[0].contourf(xx, yy, zz, levels=20, cmap="RdBu", alpha=0.6)
    ax[0].scatter(Xt[:, 0], Xt[:, 1], c=yt, s=2, cmap="RdBu")
    ax[0].set_title(f"Decision boundary, test accuracy {accuracy(params, Xt, yt):.1%}")
    ax[0].set_aspect("equal")
    pp = np.array(workers, float)
    ax[1].plot(pp, [best[1] / best[w] for w in workers], "o-", label="measured (best of 7 runs)")
    ax[1].plot(pp, pp, "k:", label="ideal")
    ax[1].set_xlabel("workers p"); ax[1].set_ylabel("speed-up S(p)"); ax[1].legend()
    ax[1].set_title("Strong scaling")
    fig.tight_layout(); fig.savefig("mlp_results.png", dpi=120)


if __name__ == "__main__":
    main()
