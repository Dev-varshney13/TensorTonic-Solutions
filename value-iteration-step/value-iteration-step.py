def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    result = []

    for s in range(len(values)):
        best = float('-inf')

        for a in range(len(rewards[s])):
            total = 0

            for next_s in range(len(values)):
                total += transitions[s][a][next_s] * values[next_s]

            q = rewards[s][a] + gamma * total
            best = max(best, q)

        result.append(float(best))

    return result