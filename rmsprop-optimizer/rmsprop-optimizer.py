import numpy as np

def rmsprop_step(w, g, s, lr=0.001, beta=0.9, eps=1e-8):
    w = np.array(w)
    g = np.array(g)
    s = np.array(s)

    new_s = beta * s + (1 - beta) * (g ** 2)
    new_w = w - (lr * g) / np.sqrt(new_s + eps)

    return new_w.tolist(), new_s.tolist()