def gae(rewards: list, values: list, gamma: float, lam: float) -> list:

    n = len(rewards)
    ans = [0.0] * n
    a = 0.0

    for i in range(n - 1, -1, -1):
        delta = rewards[i] + gamma * values[i + 1] - values[i]
        a = delta + gamma * lam * a
        ans[i] = float(a)

    return ans