import numpy as np


def maps(B):
    # At a minimum peak h, deficits from h are on two adjacent vertices.
    n = B.shape[1]
    coeff = []
    for i in range(n):
        j = (i + 1) % n
        X = np.ones((n, 3))
        X[:, 1:] = 0
        X[i, 1] = -1
        X[j, 2] = -1
        coeff.append(X @ np.linalg.inv(B @ X))
    F = np.array(coeff)
    assert np.max(abs(B @ F - np.eye(3))) < 1e-9
    return F


def choose(B, P, F, rhs, alpha):
    x = P @ rhs
    # Maximize the dual lower bound over the six polygon edges.
    h = F[np.arange(6), (np.arange(6) + 3) % 6] @ rhs
    j = np.argmax(h)
    y = F[j] @ rhs
    if y.min() < 1.0:
        return x
    return x + alpha * (y - x)
