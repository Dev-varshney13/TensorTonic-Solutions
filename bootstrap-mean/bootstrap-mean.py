import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)

    x = np.array(x)
    n = len(x)

    # Generate bootstrap samples with replacement
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    samples = x[indices]

    # Calculate mean of each bootstrap sample
    means = np.mean(samples, axis=1)

    # Calculate average bootstrap mean
    bootstrap_mean = np.mean(means)

    # Calculate confidence interval
    alpha = (1 - ci) / 2
    lower = np.quantile(means, alpha)
    upper = np.quantile(means, 1 - alpha)

    return {
        "bootstrap_mean": float(bootstrap_mean),
        "lower": float(lower),
        "upper": float(upper)
    }