import numpy as np

def kl_divergence(p, q, eps=1e-12):
    p = np.array(p)
    q = np.array(q)

    mask = p > 0

    ans = np.sum(
        p[mask] * np.log(p[mask] / np.maximum(q[mask], eps))
    )

    return float(ans)