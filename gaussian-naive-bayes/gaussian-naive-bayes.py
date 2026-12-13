
import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    classes = set(y_train)
    n = len(y_train)
    model = {}

    # Calculate prior, mean and variance
    for c in classes:
        rows = [X_train[i] for i in range(n) if y_train[i] == c]
        prior = math.log(len(rows) / n)

        means = []
        vars = []

        for j in range(len(X_train[0])):
            col = [row[j] for row in rows]
            m = sum(col) / len(col)
            v = sum((x - m) ** 2 for x in col) / len(col)

            means.append(m)
            vars.append(v + 1e-9)

        model[c] = (prior, means, vars)

    # Predict test samples
    ans = []

    for x in X_test:
        best = None
        mx = float('-inf')

        for c in classes:
            prior, means, vars = model[c]
            p = prior

            for j in range(len(x)):
                v = vars[j]
                p += -0.5 * math.log(2 * math.pi * v)
                p -= (x[j] - means[j]) ** 2 / (2 * v)

            if p > mx:
                mx = p
                best = c

        ans.append(best)

    return ans
