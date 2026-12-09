import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:

    n = len(policy_logits)

    N = np.zeros(n, dtype=np.int64)
    W = np.zeros(n, dtype=np.float64)
    Q = np.zeros(n, dtype=np.float64)
    P = np.zeros(n, dtype=np.float64)

    logits = policy_logits[legal_mask]

    m = np.max(logits)
    exp = np.exp(logits - m)

    P[legal_mask] = exp / np.sum(exp)

    return {
        "N": N,
        "W": W,
        "Q": Q,
        "P": P
    }